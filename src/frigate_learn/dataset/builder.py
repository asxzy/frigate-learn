"""Versioned YOLO dataset builder (Phase 5).

Builds a frozen, reproducible training dataset from the SQLite pool into
``data/datasets/<version>/``:

````
datasets/<version>/
├── images/            <split>/<sample_id>.<ext>   (split in train|val|test)
├── labels/            <split>/<sample_id>.txt   (YOLO class cx cy w h)
├── train.txt | val.txt | test.txt        (deterministic split assignment)
├── dataset.yaml
├── build.json         (parameters that produced this build)
└── manifest.jsonl
````

Labels are gated by the SAM+VLM audit by default (`audited_only=True`):
a sample enters a version only when `audit/<sample_id>/decision.json` holds a
KEEP decision, labeled with the decision's audited label and the SAM-refined
box (normalized from the mask grid), falling back to the stored `frigate_*`
detection. Un-audited and DROPPED samples are excluded, and KEEP crops that
are near-duplicates of an already-emitted KEEP crop (same labels, perceptual
hash within `collection.phash_threshold`) are skipped so the same physical
object recorded across separate events cannot enter training twice. With
`hard_negatives=True` (default), DROP samples whose decision carries the
confirmed no-object condition (`"object_present"` in `failing_conditions`)
are emitted as train-only empty-label images: audited false positives become
YOLO background samples that suppress hallucinated detections. With
`audited_only=False` the legacy paths apply: verified VLM/human annotation
rows first, Frigate detections when `verified_only=False` (the
`--include-unverified` opt-in), or the stored `frigate_*` metadata recovered
as a Frigate row (crop-mode collection). Only classes in ``config.classes``
survive; everything else is dropped (and counted). ``max_images`` stops the
build after that many emitted images (a deterministic first-N of the sorted
sample rows — handy for smoke datasets).

Two further negative sources are emitted the same way, as train-only
empty-label images: samples mined as object-free background tiles
(``collection.background``, ``source="background"``) and Frigate events the
operator marked as false positives (``source="frigate_fp"``). Neither carries
an audit decision, so that branch is independent of ``audited_only``, and the
two are capped together at ``dataset.background_ratio`` of the emitted
positives.

A third family is manufactured rather than mined: padded detector-domain
canvases (``dataset.padding``), the square black-ringed inputs Frigate's
detector really receives at inference. They carry their own cap,
``dataset.padding_ratio``, because they must be able to saturate a family the
content negatives are not allowed to crowd out, and only background tiles in
the train pool become canvases — the probe pool is reserved for the
degenerate benchmark so the gate measures generalisation, not recall of
trained-on padding.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..classes import coco_index
from ..collection.dedup import dhash_file, hamming_distance
from ..config import AppConfig
from ..db import Database
from ..logutil import info
from ..models import Annotation, Sample
from .manifest import append_record, iter_manifest
from .padding import (
    TRAIN_POOL,
    degenerate_negatives,
    padding_negatives,
    padding_pool,
)
from .splits import DEFAULT_RATIOS, VALID_SPLITS, assign_split
from .yolo import YoloLine, bbox_to_yolo, write_yolo_label

SPLIT_SEED = "frigate-learn-v1"

# Sample sources that are negatives by construction rather than by audit:
# "background" tiles mined by `collection.background` (object-free crops of the
# same cameras) and "frigate_fp" events the operator marked as false positives
# in Frigate. Neither carries a label, so both become empty-label train images.
NEGATIVE_SOURCES = ("background", "frigate_fp")
BACKGROUND_NEGATIVE_SOURCES = {
    "background": "background_negative",
    "frigate_fp": "false_positive_event",
}


@dataclass
class BuildSummary:
    version: str
    root: Path
    total: int = 0
    images_written: int = 0
    hard_negatives: int = 0
    background_negatives: int = 0
    padding_negatives: int = 0
    skipped_no_box: int = 0
    skipped_class: int = 0
    skipped_cap: int = 0
    skipped_dup: int = 0
    skipped_full_crop: int = 0
    skipped_teacher_veto: int = 0
    full_crop_trimmed: int = 0
    verified: int = 0
    split_counts: dict[str, int] = field(default_factory=dict)
    image_domain: str | None = None


# A box covering this much of its crop cannot say *where* the object is; above
# the full-crop guard it is the band a hallucination lands in when Frigate clips
# a frame-filling region box. Only these are worth the teacher's opinion.
LARGE_BOX_AREA = 0.80


def _covers_most_of_crop(ann: Annotation) -> bool:
    """True when the box covers most of its crop -- the poison signature.

    This is the band the area guard does *not* drop: a box at 90-98% of the crop
    is still plausible geometry (a close-up animal), but it is also what a
    hallucination looks like when Frigate clips a frame-filling region box. Only
    these are worth the teacher's opinion; asking it about every normal box
    would cost an inference per image and change nothing.
    """
    if ann.x1 is None or ann.y1 is None or ann.x2 is None or ann.y2 is None:
        return False
    width = max(0.0, ann.x2 - ann.x1)
    height = max(0.0, ann.y2 - ann.y1)
    return width * height >= LARGE_BOX_AREA


def _teacher_supports_label(image_path: str, label: str) -> bool:
    """Does the pretrained teacher reproduce ``label`` on this crop?

    Area cannot decide a label. v022s held eight `cat` boxes above 90% of the
    crop and they split cleanly: two are genuine close-up cats, two are a food
    bowl and a porch at sunset with no cat in frame. The pretrained teacher
    separates them without ambiguity on the same crops -- none for the bowl and
    the porch, 0.37-0.87 for the real cats -- so it is the reference for what a
    class looks like, not merely a distillation target.

    Fails open. A missing checkpoint, a missing image, or an unavailable
    ultralytics install returns True: this is a veto on evidence, and a build
    must not silently discard the whole dataset because a model could not be
    loaded. The area guard still applies in that case.
    """
    weights = _teacher_weights()
    if weights is None:
        return True
    try:
        from ultralytics import YOLO

        model = _teacher_model(weights)
        result = model.predict(image_path, imgsz=320, conf=0.05, verbose=False)[0]
        for box in result.boxes:
            if result.names[int(box.cls)] == label:
                return True
        return False
    except Exception:
        return True


_TEACHER_CACHE: dict[str, Any] = {}


def _teacher_model(weights: str):
    model = _TEACHER_CACHE.get(weights)
    if model is None:
        from ultralytics import YOLO

        model = YOLO(weights)
        _TEACHER_CACHE[weights] = model
    return model


def _teacher_weights() -> str | None:
    """The pretrained checkpoint used as the reference teacher.

    ``yolov8s.pt`` is the deployment's documented teacher and the file the
    distillation run already loads. It must be the *pretrained* model: a
    previous run's checkpoint would ratify its own mistakes.
    """
    for candidate in ("yolov8s.pt",):
        if Path(candidate).is_file():
            return candidate
    return None


# A session is the unit a split must not cut. Crops of one event, and events
# minutes apart on one camera, are near-duplicates: putting them on both sides
# of a split makes val measure memorisation. Six hours is coarse enough that
# unrelated activity is not forced together and fine enough to catch the case
# that matters.
SESSION_BUCKET_SECONDS = 6 * 3600


def _session_key(sample: Sample) -> str:
    """Session identity for a sample, or a per-sample key when unknown."""
    camera = sample.camera
    timestamp = sample.timestamp
    if camera and timestamp is not None:
        return f"{camera}@{int(float(timestamp) // SESSION_BUCKET_SECONDS)}"
    return f"orphan@{sample.id}"


def _session_split_assignment(rows, seed: str) -> dict[str, str]:
    """Assign whole sessions to splits, so no session straddles two of them.

    Splits are still deterministic and ratio-preserving: sessions are ordered by
    a stable hash of their key and each is placed in the split furthest below
    its target count. Ordering by hash rather than by size keeps the result
    independent of the database's row order.

    Negatives are forced to train by the emitter regardless, so their sessions
    are left out of the balancing here; including them would let a camera that
    mines many background tiles pull its own sessions around.
    """
    grouped: dict[str, int] = {}
    for sample in rows:
        if sample.source in NEGATIVE_SOURCES:
            continue
        key = _session_key(sample)
        grouped[key] = grouped.get(key, 0) + 1
    if not grouped:
        return {}
    total = sum(grouped.values())
    targets = {split: DEFAULT_RATIOS[split] * total for split in VALID_SPLITS}
    filled = {split: 0 for split in VALID_SPLITS}
    assignment: dict[str, str] = {}
    for key in sorted(grouped, key=lambda k: _session_bucket(k, seed)):
        best = max(
            VALID_SPLITS,
            key=lambda s: (targets[s] - filled[s]) / max(targets[s], 1.0),
        )
        assignment[key] = best
        filled[best] += grouped[key]
    return assignment


def _session_bucket(key: str, seed: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()[:8], "big")


def _fills_whole_crop(ann: Annotation) -> bool:
    """True when the box covers essentially its entire crop.

    A box that fills the image cannot teach a detector *where* the object is;
    it teaches "everything in this crop is this class". On 2026-11-30 the
    deployed model answered `cat` at 0.988 on an empty food bowl, and the cause
    was here rather than in the optimiser: 12 of 148 `cat` labels in v022s
    covered 92-100% of the crop (against 0.3% of `person` and 0% of
    `car`/`dog`), and two of those crops -- a snowy yard and a porch at
    sunset -- contain no cat at all. Frigate records the whole region as the
    box when its own detection filled the region, so a detector hallucination
    became a full-frame annotation.

    The cutoff is deliberately high. A close-up animal legitimately fills its
    crop, and Frigate clips boxes to the region, so a tight box that merely
    overflows (say 95% of the crop) is still real geometry. At >=98% the box
    has stopped describing an object and is describing the crop itself.
    """
    if ann.x1 is None or ann.y1 is None or ann.x2 is None or ann.y2 is None:
        return False
    width = max(0.0, ann.x2 - ann.x1)
    height = max(0.0, ann.y2 - ann.y1)
    return width * height >= 0.98


def _require_one_domain(rows, allow_mixed: bool) -> str | None:
    """A version must not mix coordinate spaces; legacy rows are held out.

    Mixing them silently is how training and inference drifted apart in the first
    place: a snapshot crop and a detector region are different images, so a
    version containing both teaches the model to expect the wrong one. Rows
    collected before the alignment have a NULL domain and cannot be placed, so
    they are refused unless the caller explicitly opts in.
    """
    domains = {row.image_domain for row in rows}
    known = {d for d in domains if d}
    unknown = None in domains or "legacy_unknown" in known
    if allow_mixed:
        return sorted(known)[0] if len(known) == 1 and not unknown else None
    if unknown:
        raise ValueError(
            "samples without a recorded image_domain (collected before the "
            "detector-domain alignment) cannot be placed in a dataset; collect "
            "fresh samples or pass allow_mixed_domain=True to override"
        )
    if len(known) > 1:
        raise ValueError(
            "refusing to build a dataset that mixes image domains "
            f"{sorted(known)}: a snapshot crop and a detector region are "
            "different inputs, so the model would be trained on both. "
            "Rebuild from one domain or pass allow_mixed_domain=True."
        )
    return next(iter(known)) if known else None


class DatasetBuilder:
    def __init__(self, config: AppConfig, db: Database) -> None:
        self.config = config
        self.db = db

    def build(
        self,
        version: str,
        *,
        cameras: list[str] | None = None,
        labels: list[str] | None = None,
        verified_only: bool = True,
        audited_only: bool | None = None,
        hard_negatives: bool | None = None,
        background_negatives: bool | None = None,
        background_ratio: float | None = None,
        padding_negatives: bool | None = None,
        padding_ratio: float | None = None,
        max_per_class: int | None = None,
        max_images: int | None = None,
        seed: str | None = None,
        since: str | None = None,
        overwrite: bool = False,
        allow_mixed_domain: bool = False,
    ) -> BuildSummary:
        if audited_only is None:
            audited_only = self.config.dataset.audited_only
        if hard_negatives is None:
            hard_negatives = self.config.dataset.hard_negatives
        if background_negatives is None:
            background_negatives = self.config.dataset.background_negatives
        if background_ratio is None:
            background_ratio = self.config.dataset.background_ratio
        if padding_negatives is None:
            padding_negatives = self.config.dataset.padding_negatives
        if padding_ratio is None:
            padding_ratio = self.config.dataset.padding_ratio
        # A verified false positive is authoritative negative evidence even on
        # the Frigate-label path used to extend a full dataset: the reader
        # confirmed the crop holds no object, so training it as background is
        # valid regardless of how the positive label was sourced.
        effective_hn = bool(hard_negatives)
        effective_bg = bool(background_negatives)
        effective_pad = bool(padding_negatives)
        target = self.config.datasets_dir() / version
        if target.exists() and any(target.iterdir()) and not overwrite:
            raise FileExistsError(
                f"dataset version {version!r} already exists at {target}; "
                "pick a new version or pass overwrite=True"
            )
        if target.exists() and overwrite:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()

        model_classes = self.config.model_class_names()
        label_space = self.config.training.label_space
        if label_space == "coco80":
            class_id = {
                name: coco_index(name)
                for name in model_classes
                if name in self.config.classes
            }
        else:
            class_id = {name: i for i, name in enumerate(model_classes)}
        split_seed = seed or SPLIT_SEED
        summary = BuildSummary(version=version, root=target)

        images_dir = target / "images"
        labels_dir = target / "labels"
        for split in VALID_SPLITS:
            (images_dir / split).mkdir(parents=True, exist_ok=True)
            (labels_dir / split).mkdir(parents=True, exist_ok=True)

        cap_counts: dict[str, int] = {}
        emitted_hashes: list[tuple[str, frozenset[str]]] = []
        dup_threshold = self.config.collection.phash_threshold

        rows = self._query_samples(cameras, labels, since, audited_only=audited_only)
        session_splits = _session_split_assignment(rows, split_seed)
        summary.total = len(rows)
        summary.image_domain = _require_one_domain(rows, allow_mixed_domain)

        # deterministic order so per-class caps are stable across runs
        rows = sorted(rows, key=lambda s: (s.camera, s.timestamp, s.id))
        # Mined background tiles and operator-marked false positives carry no
        # audit decision and no annotation rows, so they are separated out of
        # the main pass and emitted afterwards under a ratio cap.
        background_rows = [s for s in rows if s.source in NEGATIVE_SOURCES]
        if not effective_bg:
            background_rows = []
        # The padding canvases are manufactured from the mined tiles, and the
        # degenerate probe family is built from those same tiles. Hash
        # bucketing puts each tile in exactly one pool so a padded probe is
        # never a canvas the candidate was trained on. The tile pool is picked
        # from the raw rows, not from `background_rows`, so suppressing the
        # content negatives does not also suppress the padded family.
        padding_tiles = [
            s for s in rows if s.source == "background" and padding_pool(s.id) == TRAIN_POOL
        ]
        main_rows = [s for s in rows if s.source not in NEGATIVE_SOURCES]

        info("build started", version=version, samples=summary.total)
        log_every = max(1, len(main_rows) // 10 or 1)

        for index, sample in enumerate(main_rows, start=1):
            if max_images is not None and summary.images_written >= max_images:
                break
            entry = _audit_decision(self._audit_dir(), sample)
            if effective_hn and _is_hard_negative_entry(entry):
                if self._write_negative(target, sample, summary, "hard_negative"):
                    continue
                summary.skipped_no_box += 1
                continue
            if audited_only:
                anns = _audit_annotations(self._audit_dir(), sample, entry=entry)
                if labels:
                    anns = [a for a in anns if a.label in labels]
            else:
                anns = self._best_annotations(sample, verified_only=verified_only)
            if not anns:
                summary.skipped_no_box += 1
                continue
            boxed = [
                a
                for a in anns
                if a.label in class_id
                and a.x1 is not None
                and a.x2 is not None
                and a.x2 > a.x1
                and a.y2 is not None
                and a.y1 is not None
                and a.y2 > a.y1
            ]
            if not boxed:
                summary.skipped_class += 1
                continue

            overflowing = [a for a in boxed if _fills_whole_crop(a)]
            boxed = [a for a in boxed if not _fills_whole_crop(a)]
            if not boxed:
                summary.skipped_full_crop += 1
                continue
            if overflowing:
                summary.full_crop_trimmed += len(overflowing)

            image_file = Path(sample.image_path) if sample.image_path else None
            suspicious = [a for a in boxed if _covers_most_of_crop(a)]
            if suspicious and image_file is not None and image_file.is_file():
                supported = [
                    a for a in boxed if _teacher_supports_label(str(image_file), a.label)
                ]
                if not supported:
                    summary.skipped_teacher_veto += 1
                    continue
                boxed = supported

            if audited_only and _is_near_duplicate(
                sample, boxed, emitted_hashes, dup_threshold,
            ):
                summary.skipped_dup += 1
                continue

            usable = boxed
            if max_per_class is not None:
                kept = []
                for a in boxed:
                    if cap_counts.get(a.label, 0) >= max_per_class:
                        continue
                    cap_counts[a.label] = cap_counts.get(a.label, 0) + 1
                    kept.append(a)
                if not kept:
                    summary.skipped_cap += 1
                    continue
                usable = kept

            source_path = Path(sample.image_path) if sample.image_path else None
            if source_path is None or not source_path.is_file():
                summary.skipped_no_box += 1
                continue

            ext = source_path.suffix.lower() or ".jpg"
            split = session_splits.get(_session_key(sample), assign_split(sample.id, seed=split_seed))
            image_dst = images_dir / split / f"{sample.id}{ext}"
            try:
                shutil.copy2(source_path, image_dst)
            except OSError:
                summary.skipped_no_box += 1
                continue

            lines = [_to_yolo_line(a, class_id) for a in usable]
            write_yolo_label(labels_dir / split / f"{sample.id}.txt", lines)
            if audited_only:
                phash = _sample_phash(sample)
                if phash is not None:
                    emitted_hashes.append(
                        (phash, frozenset(a.label for a in usable))
                    )

            summary.split_counts[split] = summary.split_counts.get(split, 0) + 1
            if sample.verified:
                summary.verified += 1
            summary.images_written += 1
            append_record(
                target / "manifest.jsonl",
                {
                    "sample_id": sample.id,
                    "image": f"{sample.id}{ext}",
                    "camera": sample.camera,
                    "timestamp": sample.timestamp,
                    "split": split,
                    "source": sample.source,
                    "verified": bool(sample.verified),
                    "labels": [a.label for a in usable],
                    "image_domain": sample.image_domain,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            if index % log_every == 0 or index == len(main_rows):
                info(
                    "build progress",
                    version=version,
                    processed=index,
                    total=len(main_rows),
                    written=summary.images_written,
                )

        positive_count = summary.images_written
        if effective_bg:
            self._emit_background_negatives(
                target, background_rows, summary, background_ratio=background_ratio
            )
        self._emit_padding_negatives(
            target, padding_tiles, summary, padding_ratio=padding_ratio,
            positives=positive_count, enabled=effective_pad,
        )

        from ..evaluation.golden import write_dataset_yaml as _write_dataset_yaml

        _write_dataset_yaml(
            target / "dataset.yaml",
            model_classes,
            train="images/train",
            val="images/val",
            test="images/test",
        )
        self._write_split_files(target)
        payload = {
            "version": version,
            "classes": list(self.config.classes),
            "label_space": label_space,
            "image_domain": summary.image_domain,
            "cameras": cameras,
            "labels": labels,
            "verified_only": verified_only,
            "audited_only": audited_only,
            "hard_negatives": hard_negatives,
            "background_negatives": background_negatives,
            "background_ratio": background_ratio,
            "padding_negatives": padding_negatives,
            "padding_ratio": padding_ratio,
            "max_per_class": max_per_class,
            "max_images": max_images,
            "seed": split_seed,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "total": summary.total,
                "images_written": summary.images_written,
                "hard_negatives": summary.hard_negatives,
                "background_negatives": summary.background_negatives,
                "padding_negatives": summary.padding_negatives,
                "skipped_no_box": summary.skipped_no_box,
                "skipped_class": summary.skipped_class,
                "skipped_cap": summary.skipped_cap,
                "skipped_dup": summary.skipped_dup,
                "skipped_full_crop": summary.skipped_full_crop,
                "skipped_teacher_veto": summary.skipped_teacher_veto,
                "full_crop_trimmed": summary.full_crop_trimmed,
                "split_counts": summary.split_counts,
                "verified": summary.verified,
                "image_domain": summary.image_domain,
            },
        }
        trainable = self.config.trainable_class_mask()
        if trainable is not None:
            payload["trainable"] = trainable
        self._write_build_json(target / "build.json", payload)
        info(
            "build finished",
            version=version,
            total=summary.total,
            written=summary.images_written,
            hard_negatives=summary.hard_negatives,
            background_negatives=summary.background_negatives,
            skipped_no_box=summary.skipped_no_box,
            skipped_class=summary.skipped_class,
            skipped_cap=summary.skipped_cap,
            skipped_dup=summary.skipped_dup,
            skipped_full_crop=summary.skipped_full_crop,
            skipped_teacher_veto=summary.skipped_teacher_veto,
        )
        return summary

    # --- internals --------------------------------------------------------

    def _write_negative(
        self,
        target: Path,
        sample,
        summary: BuildSummary,
        manifest_source: str,
    ) -> bool:
        """Copy one object-free sample into the train split with empty labels.

        Negatives are train-only: val/test stay box-clean so the reported
        splits keep measuring detection quality, and the background set (never
        mixed into a split) is what measures hallucination.
        """
        source_path = Path(sample.image_path) if sample.image_path else None
        if source_path is None or not source_path.is_file():
            return False
        ext = source_path.suffix.lower() or ".jpg"
        image_dst = target / "images" / "train" / f"{sample.id}{ext}"
        try:
            shutil.copy2(source_path, image_dst)
        except OSError:
            return False
        write_yolo_label(target / "labels" / "train" / f"{sample.id}.txt", [])
        if manifest_source == "hard_negative":
            summary.hard_negatives += 1
        else:
            summary.background_negatives += 1
        summary.split_counts["train"] = summary.split_counts.get("train", 0) + 1
        summary.images_written += 1
        append_record(
            target / "manifest.jsonl",
            {
                "sample_id": sample.id,
                "image": f"{sample.id}{ext}",
                "camera": sample.camera,
                "timestamp": sample.timestamp,
                "split": "train",
                "source": manifest_source,
                "verified": bool(sample.verified),
                "labels": [],
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        return True

    def _emit_background_negatives(
        self,
        target: Path,
        rows: list,
        summary: BuildSummary,
        *,
        background_ratio: float,
    ) -> None:
        """Write mined background tiles as empty-label train images.

        They are capped as a fraction of the positives already written: a
        detector fed mostly empty crops becomes trigger-shappy in the other
        direction, and the point of these images is to say "this background is
        not a cat", not to say "there is never anything here".

        Near-duplicates are dropped per camera, because a camera that fires on
        its own background re-supplies the same tile over and over: without
        this the ratio cap is spent on twenty copies of one scene and the
        budget never reaches the scene it was mined for. Grouping is per
        camera so a visually similar background on a different camera still
        earns its own slot.
        """
        if not rows:
            return
        rows = [
            s for s in rows
            if not _audit_kept(self._audit_dir(), s)
        ]
        if not rows:
            return
        positives = summary.images_written
        cap = int(max(0.0, background_ratio) * positives) if positives else 0
        threshold = self.config.collection.phash_threshold
        emitted_hashes: dict[str, list[str]] = {}
        # An operator-confirmed false positive outranks a mined tile: it records
        # the exact input that produced a known wrong answer, while a tile only
        # says the frame held no event. When the cap binds, spend it on the
        # confirmed failure first -- otherwise a busy camera's mined tiles can
        # starve the one negative training actually has to correct.
        ordered = sorted(
            rows,
            key=lambda s: (s.source != "frigate_fp", s.camera, s.timestamp, s.id),
        )
        for sample in ordered:
            if cap <= 0:
                summary.skipped_cap += 1
                continue
            phash = _sample_phash(sample)
            camera_hashes = emitted_hashes.setdefault(sample.camera, [])
            if phash is not None and any(
                hamming_distance(phash, other) <= threshold for other in camera_hashes
            ):
                summary.skipped_dup += 1
                continue
            if not self._write_negative(
                target, sample, summary, BACKGROUND_NEGATIVE_SOURCES.get(sample.source, "background_negative")
            ):
                summary.skipped_no_box += 1
                continue
            if phash is not None:
                camera_hashes.append(phash)
            cap -= 1
        info(
            "background negatives emitted",
            version=summary.version,
            rows=len(rows),
            emitted=summary.background_negatives,
            positives=positives,
        )

    def _emit_padding_negatives(
        self,
        target: Path,
        rows: list,
        summary: BuildSummary,
        *,
        padding_ratio: float,
        positives: int | None = None,
        enabled: bool = True,
    ) -> None:
        """Manufacture padded, object-free canvases as empty-label train images.

        These are the inputs the detector really receives and the snapshot path
        structurally cannot produce: a square canvas of black with the in-frame
        part of an oversized region pasted at the top-left. A candidate that
        never trains on them keeps calling that black "cat" — the deployed model
        answered ``cat 0.754`` to a pure-black tensor. The solids and blanks go
        out first because they are the exact inputs the gate scores and cost
        nothing to generate; the padded tiles follow, capped separately from the
        content negatives so this family can be saturated without starving the
        other.

        Only rows already bucketed into the train pool reach this method; the
        probe pool is reserved for the degenerate benchmark, so a gate pass
        measures generalisation to padded inputs the candidate never saw rather
        than recall of canvases it trained on. The solids and blanks need no
        tiles at all, so they are emitted even when the mined pool is empty.
        ``positives`` is the count before either negative family is written, so
        both caps are fractions of the same denominator.
        """
        if not enabled:
            return
        if positives is None:
            positives = summary.images_written
        cap = int(max(0.0, padding_ratio) * positives) if positives else 0
        if cap <= 0:
            return
        out_dir = target / "images" / "train"
        by_id = {r.id: r for r in rows}
        solids = degenerate_negatives(self.config, out_dir)
        if len(solids) > cap:
            for variant in solids[cap:]:
                variant.image_path.unlink(missing_ok=True)
            solids = solids[:cap]
        variants = list(solids)
        variants.extend(
            padding_negatives(
                self.config,
                [Path(r.image_path) for r in rows if r.image_path],
                out_dir,
                limit=max(0, cap - len(solids)),
                sample_ids={str(r.image_path): r.id for r in rows if r.image_path},
            )
        )
        for variant in variants:
            source = by_id.get(variant.source_id or "")
            label_path = target / "labels" / "train" / f"{variant.name}.txt"
            write_yolo_label(label_path, [])
            summary.padding_negatives += 1
            summary.split_counts["train"] = summary.split_counts.get("train", 0) + 1
            summary.images_written += 1
            append_record(
                target / "manifest.jsonl",
                {
                    "sample_id": variant.name,
                    "image": variant.image_path.name,
                    "camera": source.camera if source else "",
                    "timestamp": float(source.timestamp) if source else 0.0,
                    "split": "train",
                    "source": variant.kind,
                    "verified": False,
                    "labels": [],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        info(
            "padding negatives emitted",
            version=summary.version,
            tiles=len(rows),
            emitted=summary.padding_negatives,
            cap=cap,
            positives=positives,
        )

    def _audit_dir(self) -> Path:
        return self.config.resolve(self.config.audit.output)

    def _query_samples(
        self,
        cameras: list[str] | None,
        labels: list[str] | None,
        since: str | None = None,
        audited_only: bool = False,
    ):
        from ..models import Annotation

        session = self.db.session()
        query = session.query(Sample)
        query = query.filter(Sample.status == "collected")
        if since is not None:
            query = query.filter(Sample.created_at >= since)
        if cameras:
            query = query.filter(Sample.camera.in_(cameras))
        if labels and not audited_only:
            with_label = (
                session.query(Annotation.sample_id)
                .filter(Annotation.label.in_(labels))
            )
            query = query.filter(Sample.id.in_(with_label))
        return query.all()

    def _best_annotations(self, sample: Sample, verified_only: bool):
        """Prefer verified (VLM/human) annotations; fall back to Frigate rows.

        Verified annotations win outright; the unverified fallback is deduped
        against them so one physical object is never emitted twice.
        """
        from ..models import Annotation

        with self.db.session() as session:
            anns = (
                session.query(Annotation)
                .filter(Annotation.sample_id == sample.id)
                .order_by(Annotation.verified.desc(), Annotation.created_at.asc())
                .all()
            )
            verified_anns = [a for a in anns if a.verified == 1]
            if verified_only:
                return verified_anns
            if not anns:
                recovered = _recover_frigate_annotation(sample)
                if recovered is None:
                    return []
                return _dedupe_annotations([recovered])
            return _dedupe_annotations(verified_anns + [a for a in anns if a.verified != 1])

    @staticmethod
    def _write_split_files(target: Path) -> None:
        splits: dict[str, list[str]] = {s: [] for s in VALID_SPLITS}
        for rec in iter_manifest(target / "manifest.jsonl"):
            split = rec.get("split", "train")
            splits.setdefault(split, []).append(f"images/{split}/{rec['image']}")
        for split, lines in splits.items():
            if not lines:
                continue
            (target / f"{split}.txt").write_text(
                "\n".join(sorted(lines)) + "\n", encoding="utf-8"
            )

    @staticmethod
    def _write_build_json(path: Path, payload: dict) -> None:
        path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _to_yolo_line(ann, class_id: dict[str, int]) -> YoloLine:
    cx, cy, w, h = bbox_to_yolo(ann.x1, ann.y1, ann.x2, ann.y2)
    return YoloLine(class_id=class_id[ann.label], cx=cx, cy=cy, w=w, h=h)


def _read_json(path: Path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _sample_phash(sample) -> str | None:
    """dHash of the stored crop, or None when the image is unreadable."""
    if not sample.image_path:
        return None
    try:
        return dhash_file(Path(sample.image_path))
    except (OSError, ValueError):
        return None


def _is_near_duplicate(sample, boxed, emitted_hashes, threshold: int) -> bool:
    """True when this KEEP crop repeats an already-emitted sample.

    The audit never compares crops against each other, so the same physical
    object recorded across separate Frigate events would each KEEP and enter
    training twice. Samples are deduped when their crop hash is within
    ``threshold`` Hamming bits of an emitted sample with the same label set.
    """
    if not emitted_hashes:
        return False
    phash = _sample_phash(sample)
    if phash is None:
        return False
    labels = frozenset(a.label for a in boxed)
    for other_hash, other_labels in emitted_hashes:
        if other_labels == labels and hamming_distance(phash, other_hash) <= threshold:
            return True
    return False


def _audit_decision(audit_dir: Path, sample) -> dict | None:
    """The sample's audit decision entry (nested ``decision`` unwrapped), or
    None when no decision.json exists."""
    decision = _read_json(audit_dir / sample.id / "decision.json")
    if decision is None:
        return None
    return decision.get("decision") or decision


def _audit_kept(audit_dir: Path, sample) -> bool:
    """True when the audit reviewed this sample and kept it.

    The background pass emits ``frigate_fp`` rows without consulting the audit,
    so a mark the reader later overturned was written as an empty-label image,
    teaching the detector that a real object is background. A KEEP is a
    reviewed statement about the pixels; the mark is only what someone believed
    before the crop was read, so the review wins.
    """
    entry = _audit_decision(audit_dir, sample)
    return bool(entry) and entry.get("status") == "KEEP"


def _is_hard_negative_entry(entry) -> bool:
    """Reader-confirmed false positive: DROP with the no-object condition.

    Mirrors ``audit.pipeline.AuditPipeline._is_hard_negative``: the
    stage-2 presence check produced no object for the Frigate box, i.e.
    nothing is present in the crop.
    """
    return bool(entry) and entry.get("status") == "DROP" and "object_present" in (
        entry.get("failing_conditions") or []
    )


def _audit_annotations(audit_dir: Path, sample, entry=None) -> list:
    """Audited training row for a sample, or none when the audit rejects it.

    The audit gate: `<audit_dir>/<sample_id>/decision.json` must exist with a
    KEEP status. The label is the decision's audited ``training_label``; the
    box is SAM-refined (pixel bbox normalized by the mask grid), falling back
    to the stored ``frigate_*`` box when ``sam.json`` is unavailable.
    """
    if entry is None:
        entry = _audit_decision(audit_dir, sample)
    if not entry or entry.get("status") != "KEEP":
        return []
    label = (entry.get("training_label") or sample.frigate_label or "").strip()
    if not label:
        return []
    x1 = y1 = x2 = y2 = None
    sam = _read_json(audit_dir / sample.id / "sam.json")
    if sam is not None:
        result = sam.get("result") or {}
        bbox = result.get("bbox")
        shape = result.get("mask_shape")
        if (
            bbox
            and len(bbox) == 4
            and shape
            and len(shape) == 2
            and shape[0] > 0
            and shape[1] > 0
        ):
            h, w = float(shape[0]), float(shape[1])
            x1, y1, x2, y2 = bbox[0] / w, bbox[1] / h, bbox[2] / w, bbox[3] / h
    if x1 is None:
        x1, y1, x2, y2 = (
            sample.frigate_x1,
            sample.frigate_y1,
            sample.frigate_x2,
            sample.frigate_y2,
        )
    if x1 is None or y1 is None or x2 is None or y2 is None:
        return []
    if not (x2 > x1 and y2 > y1):
        return []
    return [
        _RecoveredAnnotation(
            id=f"{sample.id}:audit",
            sample_id=sample.id,
            event_id=sample.event_id,
            source="audit",
            label=label,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=None,
            verified=1,
            created_at=sample.created_at or "",
        )
    ]


@dataclass
class _RecoveredAnnotation:
    id: str
    sample_id: str
    event_id: str | None
    source: str
    label: str
    x1: float | None
    y1: float | None
    x2: float | None
    y2: float | None
    confidence: float | None
    verified: int
    created_at: str


def _recover_frigate_annotation(sample):
    """Materialize a sample's Frigate detection from its stored metadata.

    Crop-mode collection stores the event label and box only as frigate_*
    sample columns without annotation rows; rebuilding the equivalent
    source='frigate' row keeps verified_only=False builds consuming detector
    labels after the VLM verify stage is gone.
    """
    label = (sample.frigate_label or "").strip()
    box = (sample.frigate_x1, sample.frigate_y1, sample.frigate_x2, sample.frigate_y2)
    if not label or any(c is None for c in box):
        return None
    x1, y1, x2, y2 = box
    if not (x2 > x1 and y2 > y1):
        return None
    return _RecoveredAnnotation(
        id=f"{sample.id}:frigate",
        sample_id=sample.id,
        event_id=sample.event_id,
        source="frigate",
        label=label,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        confidence=sample.frigate_score,
        verified=0,
        created_at=sample.created_at or "",
    )


_SOURCE_RANK = {"vlm": 0, "human": 1, "external": 2, "frigate": 3}


def _dedupe_annotations(anns):
    """Keep one box per physical object: suppress lower-priority annotations.

    Priority is verified first, then source (vlm/human > external > frigate),
    then created_at/id for determinism. A lower-priority annotation is dropped
    when an already-selected annotation has the same label and IoU > 0.5.
    Different-label boxes are never suppressed, even when they overlap (a
    person on a motorcycle is still two objects). Boxes are normalized, so IoU
    is computed directly from x1/y1/x2/y2.
    """
    ordered = sorted(
        anns,
        key=lambda a: (
            -int(a.verified),
            _SOURCE_RANK.get(a.source, 10),
            a.created_at or "",
            a.id,
        ),
    )
    selected: list = []
    for ann in ordered:
        if any(_same_label_overlap(a, ann) for a in selected):
            continue
        selected.append(ann)
    return selected


def _same_label_overlap(a, b) -> bool:
    if a.label != b.label:
        return False
    coords = (a.x1, a.y1, a.x2, a.y2, b.x1, b.y1, b.x2, b.y2)
    if any(c is None for c in coords):
        return False
    ax1, ay1, ax2, ay2, bx1, by1, bx2, by2 = coords
    inter_w = min(ax2, bx2) - max(ax1, bx1)
    inter_h = min(ay2, by2) - max(ay1, by1)
    if inter_w <= 0 or inter_h <= 0:
        return False
    inter = inter_w * inter_h
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    if union <= 0:
        return False
    return inter / union > 0.5


__all__ = ["DatasetBuilder", "BuildSummary"]