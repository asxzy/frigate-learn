"""Leakage and coverage diagnostics for a train/val/test split.

Two different things are checked, and they are deliberately not given the same
severity:

**Errors (leakage — the val number is a lie):**

* ``duplicate_sample_id`` — the same ``sample_id`` (image stem) appears in two
  splits. Two files named alike in ``images/train`` and ``images/val`` are the
  same sample, full stop.
* ``duplicate_content`` — two samples in different splits share the same
  *content identity*: identical label file bytes **and** the same image size
  plus the same SHA-256 over the image's first 4 KiB. That is what a re-copied
  or re-linked sample looks like under a different stem. The identity is
  intentionally cheap and image-decode-free, so it catches copies and links but
  cannot catch a re-encode (different bytes, same pixels). Passing ``deep=True``
  upgrades the image half to a SHA-256 of the whole file. Neither mode detects
  near-duplicates (same scene, different crop) — that is what the session check
  below is for, and what the builder's perceptual-hash dedup already handles at
  build time.
* ``session_leak`` — the same *session* (camera + 6h time bucket) appears in
  train and in val/test. This is the real leakage risk in this domain: several
  crops of one event land minutes apart, so a per-sample random split puts
  near-identical images on both sides and val measures memorisation.
* ``negative_outside_train`` — a background/negative sample in val or test.
  The builder emits negatives as train-only by contract, and a val split that
  contains empties changes what its precision means.

**Warnings (worth a look, not a defect):**

* ``camera_in_all_splits`` — the same camera appears in train and in val/test.
  **This is expected and correct here.** Collection is crop-domain: every
  training image is a region crop from a fixed set of cameras, and a split that
  withheld whole cameras would leave val measuring a viewpoint the model never
  saw, i.e. a different task than deployment. Camera identity is metadata for
  balancing only, never an inference input, so a shared camera is not a shared
  *input*. What must not be shared is the session (checked as an error) — a
  camera legitimately appears in all splits; one event must not.
* ``class_missing_in_train`` — a class is annotated in val/test but never in
  train. Its val metrics measure nothing (the head cannot learn it), which is a
  coverage bug rather than leakage.
* ``empty_split`` — a split with no samples (``val`` empty is handled by the
  loader, but silently training without validation is worth stating).

``holdout_candidates`` lists cameras that appear *only* in val/test: the
candidates for a leave-one-camera-out evaluation (``evaluation/holdout.py``).
They are reported separately rather than as an error because a holdout camera
is a legitimate evaluation design, not a broken split.

The module is pure Python: no ``torch``, no ``ultralytics``, no image decode by
default.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from ..interfaces import SampleMeta
from .metadata import SPLITS

ERROR = "error"
WARNING = "warning"


def validate_splits(sample_set: Any, *, deep: bool = False) -> dict[str, Any]:
    """Check one sample set for leakage and coverage problems.

    Returns ``{"ok", "errors", "warnings", "holdout_candidates", "summary"}``,
    where each finding is ``{"code", "severity", "message", "details"}``.
    """
    samples: list[SampleMeta] = list(sample_set.all())
    train = [s for s in samples if s.split == "train"]
    held = [s for s in samples if s.split in ("val", "test")]

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    errors.extend(_duplicate_ids(samples))
    errors.extend(_duplicate_content(samples, deep=deep))
    errors.extend(_session_leaks(train, held))
    errors.extend(_negatives_outside_train(samples))

    warnings.extend(_shared_cameras(train, held))
    warnings.extend(_classes_missing_in_train(train, held))
    warnings.extend(_empty_splits(samples))

    train_cameras = {s.camera for s in train if s.camera}
    held_cameras = {s.camera for s in held if s.camera}
    holdout_candidates = sorted(held_cameras - train_cameras)
    if holdout_candidates:
        warnings.append(
            _finding(
                "camera_holdout",
                WARNING,
                "cameras appear only in val/test and can serve as leave-one-camera-out holdouts",
                {
                    "cameras": holdout_candidates,
                    "samples": _camera_sample_counts(held, holdout_candidates),
                },
            )
        )

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "holdout_candidates": holdout_candidates,
        "summary": {
            "samples": len(samples),
            "per_split": {split: sum(1 for s in samples if s.split == split) for split in SPLITS},
            "cameras": sorted({s.camera for s in samples if s.camera}),
            "sessions": len({s.session for s in samples if s.session}),
            "deep_identity": bool(deep),
            "checks": [
                "duplicate_sample_id",
                "duplicate_content",
                "session_leak",
                "negative_outside_train",
                "camera_in_all_splits",
                "class_missing_in_train",
                "empty_split",
                "camera_holdout",
            ],
        },
    }


def assert_no_leakage(sample_set: Any, *, deep: bool = False) -> dict[str, Any]:
    """``validate_splits`` plus a loud failure when an error-level finding exists."""
    report = validate_splits(sample_set, deep=deep)
    if report["errors"]:
        codes = ", ".join(sorted({finding["code"] for finding in report["errors"]}))
        detail = "; ".join(finding["message"] for finding in report["errors"][:3])
        raise ValueError(f"split validation failed ({codes}): {detail}")
    return report


def _duplicate_ids(samples: Iterable[SampleMeta]) -> list[dict[str, Any]]:
    seen: dict[str, list[str]] = defaultdict(list)
    for sample in samples:
        seen[sample.sample_id].append(sample.split)
    findings = []
    for sample_id, splits in sorted(seen.items()):
        if len(splits) > 1:
            findings.append(
                _finding(
                    "duplicate_sample_id",
                    ERROR,
                    f"sample {sample_id!r} appears in splits {sorted(set(splits))}",
                    {"sample_id": sample_id, "splits": sorted(splits)},
                )
            )
    return findings


def _duplicate_content(samples: Iterable[SampleMeta], *, deep: bool) -> list[dict[str, Any]]:
    """Group samples by image identity and flag groups that span splits.

    Identity is the *image*, because that is what leakage means: two splits
    holding the same pixels are the same sample no matter what their labels say.
    One finding summarises every offending group (capped at 20 in the details) so
    a degenerate dataset cannot flood the report.

    Note what this does *not* catch: a re-encode of the same scene has different
    bytes and different size, and a different crop of the same event has
    different pixels entirely. Those are the session check's job.
    """
    groups: dict[Any, list[SampleMeta]] = defaultdict(list)
    for sample in samples:
        groups[_image_identity(sample, deep=deep)].append(sample)

    offenders = []
    for key, group in groups.items():
        splits = {sample.split for sample in group}
        if len(splits) < 2:
            continue
        offenders.append(
            {
                "identity": _jsonable(key),
                "sample_ids": sorted(s.sample_id for s in group),
                "splits": sorted(splits),
                "labels_match": len({_label_digest(s) for s in group}) == 1,
            }
        )
    if not offenders:
        return []
    offenders.sort(key=lambda entry: entry["sample_ids"])
    return [
        _finding(
            "duplicate_content",
            ERROR,
            f"{len(offenders)} group(s) of identical images appear in more than one split; "
            "the same pixels on both sides of a split make the validation number meaningless",
            {
                "groups": offenders[:20],
                "group_count": len(offenders),
                "method": "sha256(image bytes)" if deep else "image size + prefix sha256",
            },
        )
    ]


def _image_identity(sample: SampleMeta, *, deep: bool) -> Any:
    if deep:
        return _image_digest(sample.image_path)
    return (_image_size(sample.image_path), _image_prefix_digest(sample.image_path))


def _label_digest(sample: SampleMeta) -> str:
    return hashlib.sha256(_label_bytes(sample)).hexdigest()


def _label_bytes(sample: SampleMeta) -> bytes:
    try:
        return Path(sample.label_path).read_bytes()
    except OSError:
        return b"<missing>"


def _image_size(path: Path) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return -1


def _image_prefix_digest(path: Path, limit: int = 4096) -> str:
    """SHA-256 of the first ``limit`` bytes: cheap, decode-free, discriminating."""
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            digest.update(handle.read(limit))
    except OSError:
        return "<missing>"
    return digest.hexdigest()


def _image_digest(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return "<missing>"
    return digest.hexdigest()


def _session_leaks(train: list[SampleMeta], held: list[SampleMeta]) -> list[dict[str, Any]]:
    train_sessions = defaultdict(list)
    for sample in train:
        if sample.session:
            train_sessions[sample.session].append(sample.sample_id)
    held_sessions = defaultdict(list)
    for sample in held:
        if sample.session:
            held_sessions[sample.session].append((sample.split, sample.sample_id))

    findings = []
    for session in sorted(set(train_sessions) & set(held_sessions)):
        findings.append(
            _finding(
                "session_leak",
                ERROR,
                f"session {session!r} has samples in train and in "
                f"{sorted({split for split, _ in held_sessions[session]})}; "
                "crops of one event are near-duplicates, so val would measure memorisation",
                {
                    "session": session,
                    "train_sample_ids": sorted(train_sessions[session])[:10],
                    "held_sample_ids": sorted(
                        sample_id for _, sample_id in held_sessions[session]
                    )[:10],
                },
            )
        )
    return findings


def _negatives_outside_train(samples: Iterable[SampleMeta]) -> list[dict[str, Any]]:
    offenders = [s for s in samples if s.split != "train" and not s.has_objects]
    if not offenders:
        return []
    return [
        _finding(
            "negative_outside_train",
            ERROR,
            "background/negative samples exist outside train; the builder emits them "
            "train-only so that val precision keeps its meaning",
            {
                "count": len(offenders),
                "by_split": dict(Counter(s.split for s in offenders)),
                "sample_ids": sorted(s.sample_id for s in offenders)[:10],
            },
        )
    ]


def _shared_cameras(train: list[SampleMeta], held: list[SampleMeta]) -> list[dict[str, Any]]:
    shared = sorted(
        {s.camera for s in train if s.camera} & {s.camera for s in held if s.camera}
    )
    if not shared:
        return []
    return [
        _finding(
            "camera_in_all_splits",
            WARNING,
            "cameras appear in both train and val/test; this is expected for crop-domain "
            "training and is not leakage — every image is a region crop of the same fixed "
            "camera set, camera identity is metadata for balancing only and never an "
            "inference input, and withholding whole cameras would make val measure a "
            "viewpoint the model never sees. Session-level overlap is the real risk and is "
            "reported as an error",
            {"cameras": shared},
        )
    ]


def _classes_missing_in_train(
    train: list[SampleMeta], held: list[SampleMeta]
) -> list[dict[str, Any]]:
    train_classes = {label for s in train for label in s.labels}
    held_classes = {label for s in held for label in s.labels}
    missing = sorted(held_classes - train_classes)
    if not missing:
        return []
    return [
        _finding(
            "class_missing_in_train",
            WARNING,
            "classes annotated in val/test are absent from train, so their validation "
            "metrics measure nothing",
            {
                "classes": missing,
                "held_objects": {
                    name: sum(1 for s in held for label in s.labels if label == name)
                    for name in missing
                },
            },
        )
    ]


def _empty_splits(samples: Iterable[SampleMeta]) -> list[dict[str, Any]]:
    counts = Counter(s.split for s in samples)
    empty = [split for split in SPLITS if counts.get(split, 0) == 0]
    if not empty:
        return []
    return [
        _finding(
            "empty_split",
            WARNING,
            f"splits with no samples: {empty}",
            {"empty": empty, "counts": {split: counts.get(split, 0) for split in SPLITS}},
        )
    ]


def _camera_sample_counts(samples: Iterable[SampleMeta], cameras: Iterable[str]) -> dict[str, int]:
    wanted = set(cameras)
    counts = Counter(s.camera for s in samples if s.camera in wanted)
    return {camera: counts[camera] for camera in sorted(wanted)}


def _finding(code: str, severity: str, message: str, details: dict[str, Any]) -> dict[str, Any]:
    return {"code": code, "severity": severity, "message": message, "details": details}


def _jsonable(value: Any) -> Any:
    """Tuples become lists so a report round-trips through JSON unchanged."""
    if isinstance(value, tuple):
        return [_jsonable(part) for part in value]
    return value


__all__ = ["assert_no_leakage", "validate_splits"]
