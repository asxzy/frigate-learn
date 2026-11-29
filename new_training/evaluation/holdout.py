"""Leave-one-camera-out evaluation and the three evaluation modes.

Three different questions, three different protocols — and the most common
reporting error in this pipeline would be to present one as another:

``split``
    *Validation / test split of the same dataset the model trained on.* The
    samples were held out by ``dataset/splits.py`` from the same cameras, so it
    measures "did the model fit this distribution?" and says nothing about a
    camera it has never seen. This is what ``validator.validate`` does.

``leave_one_camera_out`` (LOCO)
    *Generalization to an unseen camera.* Every sample of the held-out camera
    is removed from training — across all original splits, because a val sample
    of that camera is still a sample of that camera — and used as the evaluation
    set. The remaining cameras keep their original ``train``/``val`` assignment
    so early stopping still has an honest validation set. The number this
    produces is the only evidence that the student generalizes to a new
    installation; it is systematically lower than the split number, and the gap
    is the point.

``full_data``
    *The model actually deployed.* Trains on everything available, including
    the cameras LOCO held out. It has no held-out camera, so it must not be
    reported as generalization evidence; its split metrics are the deployment
    estimate and its per-camera table shows which cameras it saw.

The report keeps these separate rather than merging them into one table, and the
per-camera table marks each camera ``trained_on`` or ``held_out`` so a
generalization gap is read directly instead of inferred.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml

from ..interfaces import SampleMeta, SampleSet

SPLIT_EVALUATION = "split"
LEAVE_ONE_CAMERA_OUT = "leave_one_camera_out"
FULL_DATA = "full_data"

MODE_DESCRIPTIONS: dict[str, str] = {
    SPLIT_EVALUATION: (
        "Validation/test split of the training dataset: same cameras as "
        "training. Measures fit to the known distribution; NOT generalization "
        "to a new camera."
    ),
    LEAVE_ONE_CAMERA_OUT: (
        "One camera's samples are excluded from training entirely and used as "
        "the evaluation set. Measures generalization to an unseen camera; "
        "expected to be lower than the split number."
    ),
    FULL_DATA: (
        "Training on all available samples, including cameras held out during "
        "LOCO. This is the deployed model; its metrics are a deployment "
        "estimate and must not be quoted as generalization evidence."
    ),
}

UNKNOWN_CAMERA = "unknown"

Evaluator = Callable[[Path, str], Mapping[str, Any]]


def _camera_of(sample: SampleMeta) -> str:
    return sample.camera or UNKNOWN_CAMERA


def _dedupe(values: Iterable[str]) -> tuple[str, ...]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return tuple(seen)


@dataclass(frozen=True)
class HoldoutSelection:
    """Train/eval subsets produced by holding out one or more cameras."""

    held_out_cameras: tuple[str, ...]
    train: tuple[SampleMeta, ...]
    evaluation: tuple[SampleMeta, ...]
    available_cameras: tuple[str, ...]
    missing_cameras: tuple[str, ...] = ()
    mode: str = LEAVE_ONE_CAMERA_OUT

    @property
    def training_cameras(self) -> tuple[str, ...]:
        return _dedupe(_camera_of(s) for s in self.train)

    def camera_counts(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for sample in self.train:
            row = counts.setdefault(_camera_of(sample), {"train": 0, "eval": 0})
            row["train"] += 1
        for sample in self.evaluation:
            row = counts.setdefault(_camera_of(sample), {"train": 0, "eval": 0})
            row["eval"] += 1
        return counts

    def split_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for sample in self.train:
            counts[sample.split] = counts.get(sample.split, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "held_out_cameras": list(self.held_out_cameras),
            "training_cameras": list(self.training_cameras),
            "available_cameras": list(self.available_cameras),
            "missing_cameras": list(self.missing_cameras),
            "train_samples": len(self.train),
            "eval_samples": len(self.evaluation),
            "train_by_split": self.split_counts(),
            "per_camera_counts": self.camera_counts(),
            "train_sample_ids": [s.sample_id for s in self.train],
            "eval_sample_ids": [s.sample_id for s in self.evaluation],
        }


def select_holdout(
    samples: SampleSet | Sequence[SampleMeta],
    held_out_cameras: Sequence[str],
    *,
    mode: str = LEAVE_ONE_CAMERA_OUT,
) -> HoldoutSelection:
    """Split a sample set into (train, evaluation) by camera.

    A sample with no camera metadata can never be held out (there is nothing to
    identify), so it always lands in the training subset. Requesting a camera
    that does not occur in the set is not an error but is recorded in
    ``missing_cameras``: an operator typo would otherwise silently produce a
    holdout of zero samples and a meaningless report.
    """
    if mode not in MODE_DESCRIPTIONS:
        raise ValueError(f"unknown evaluation mode {mode!r}")
    items = list(samples.all() if isinstance(samples, SampleSet) else samples)
    wanted = _dedupe(str(c) for c in held_out_cameras)
    available = _dedupe(
        _camera_of(sample) for sample in items if sample.camera is not None
    )
    missing = tuple(c for c in wanted if c not in available)
    held = set(wanted)

    train = tuple(s for s in items if s.camera is None or s.camera not in held)
    evaluation = tuple(s for s in items if s.camera is not None and s.camera in held)

    if not wanted:
        raise ValueError(
            "held_out_cameras is empty: a leave-one-camera-out run without a "
            "held-out camera measures nothing (use mode='split' for the "
            "validation-split protocol instead)"
        )
    if wanted and not evaluation:
        raise ValueError(
            f"none of the held-out cameras {list(wanted)} occur in the sample "
            f"set (available: {list(available)}); refusing to produce an empty "
            "holdout report"
        )
    if not train:
        raise ValueError(
            f"holding out {list(wanted)} leaves no training samples; the "
            "holdout must leave at least one camera to train on"
        )

    return HoldoutSelection(
        held_out_cameras=wanted,
        train=train,
        evaluation=evaluation,
        available_cameras=available,
        missing_cameras=missing,
        mode=mode,
    )


def _class_names(samples: Sequence[SampleMeta], classes: Sequence[str] | None) -> list[str]:
    if classes is not None:
        return [str(c) for c in classes]
    names: list[str] = []
    for sample in samples:
        for label in sample.labels:
            if label not in names:
                names.append(label)
    return sorted(names)


def materialize_holdout(
    selection: HoldoutSelection,
    destination: Path,
    *,
    classes: Sequence[str] | None = None,
    link: bool = False,
) -> Path:
    """Write the selection as a YOLO dataset directory and return its yaml.

    ``train`` samples keep their original split name so a trainer can still use
    a val subset for early stopping, except that a training sample originally in
    the source ``test`` split is written to ``val``: the materialised dataset's
    ``test`` directory *is* the held-out camera set, and letting a training
    sample land there would silently put it back into the evaluation set.
    Held-out samples all go to ``test``. Images and labels are copied (or
    symlinked) — the source dataset is never touched.

    ``classes`` only *names* the label space: label rows are copied verbatim, so
    the sequence must be in the source dataset's own class-id order. Passing a
    permutation would silently reinterpret every class id in every label file,
    so it is documented as a naming list rather than a mapping.
    """
    destination = Path(destination)
    names = _class_names(selection.train + selection.evaluation, classes)

    def _place(sample: SampleMeta, split: str) -> None:
        image_dir = destination / "images" / split
        label_dir = destination / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        image_target = image_dir / f"{sample.sample_id}{sample.image_path.suffix or '.jpg'}"
        label_target = label_dir / f"{sample.sample_id}.txt"
        _link_or_copy(sample.image_path, image_target, link)
        rows = []
        source = sample.label_path
        if source.is_file():
            rows = [
                line
                for line in source.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        label_target.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")

    for sample in selection.train:
        _place(sample, "val" if sample.split == "test" else sample.split)
    for sample in selection.evaluation:
        _place(sample, "test")

    payload = {
        "path": str(destination),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(names)},
    }
    dataset_yaml = destination / "dataset.yaml"
    dataset_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return dataset_yaml


def _link_or_copy(source: Path, target: Path, link: bool) -> None:
    if target.exists():
        target.unlink()
    if link:
        target.symlink_to(source.resolve())
    else:
        shutil.copyfile(source, target)


@dataclass
class HoldoutReport:
    """Result of evaluating one holdout selection."""

    selection: HoldoutSelection
    mode: str
    train_payload: dict[str, Any] = field(default_factory=dict)
    eval_payload: dict[str, Any] = field(default_factory=dict)
    camera_table: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "mode_description": MODE_DESCRIPTIONS[self.mode],
            "selection": self.selection.to_dict(),
            "train": dict(self.train_payload),
            "eval": dict(self.eval_payload),
            "per_camera": [dict(row) for row in self.camera_table],
            "notes": list(self.notes),
        }


def _camera_rows(
    selection: HoldoutSelection,
    eval_payload: Mapping[str, Any],
    train_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    held = set(selection.held_out_cameras)
    eval_cameras = (eval_payload.get("per_camera") or {})
    train_cameras = (train_payload.get("per_camera") or {})
    counts = selection.camera_counts()
    rows = []
    for camera in sorted(set(counts) | set(eval_cameras) | set(train_cameras)):
        is_held_out = camera in held
        source = eval_cameras.get(camera) if is_held_out else train_cameras.get(camera)
        row = {
            "camera": camera,
            "held_out": is_held_out,
            "trained_on": not is_held_out,
            "samples_train": counts.get(camera, {}).get("train", 0),
            "samples_eval": counts.get(camera, {}).get("eval", 0),
            "measured_on": "holdout_eval" if is_held_out else "training_set",
            "measured": source is not None,
        }
        if source:
            for metric in ("precision", "recall", "f1", "map50", "map50_95"):
                if metric in source:
                    row[metric] = float(source[metric])
        rows.append(row)
    return rows


def evaluate_holdout(
    selection: HoldoutSelection,
    evaluator: Evaluator,
    *,
    destination: Path,
    classes: Sequence[str] | None = None,
    link: bool = False,
    train_split: str = "val",
) -> HoldoutReport:
    """Materialise the selection, evaluate both sides, and build the report.

    ``evaluator`` is called as ``evaluator(dataset_yaml, split)`` and must
    return a payload with ``precision``/``recall``/``map50`` and a
    ``per_camera`` mapping (``camera_metrics`` produces exactly that). It is
    injected rather than imported so this module stays torch-free and so the
    same function works for a YOLO model, an ONNX export or a mock.
    """
    dataset_yaml = materialize_holdout(
        selection, destination, classes=classes, link=link
    )
    train_payload = dict(evaluator(dataset_yaml, train_split))
    eval_payload = dict(evaluator(dataset_yaml, "test"))
    report = HoldoutReport(
        selection=selection,
        mode=selection.mode,
        train_payload=train_payload,
        eval_payload=eval_payload,
        camera_table=_camera_rows(selection, eval_payload, train_payload),
    )
    report.notes.append(MODE_DESCRIPTIONS[selection.mode])
    if selection.missing_cameras:
        report.notes.append(
            f"held-out cameras not present in the sample set: "
            f"{list(selection.missing_cameras)}"
        )
    held_recalls = [
        row.get("recall")
        for row in report.camera_table
        if row["held_out"] and row.get("recall") is not None
    ]
    seen_recalls = [
        row.get("recall")
        for row in report.camera_table
        if row["trained_on"] and row.get("recall") is not None
    ]
    if held_recalls and seen_recalls:
        gap = sum(seen_recalls) / len(seen_recalls) - sum(held_recalls) / len(held_recalls)
        report.notes.append(
            f"mean recall trained-on cameras {sum(seen_recalls) / len(seen_recalls):.4f} "
            f"vs held-out cameras {sum(held_recalls) / len(held_recalls):.4f} "
            f"(generalization gap {gap:+.4f})"
        )
    return report


def mode_summary() -> dict[str, str]:
    """The three modes and what each is allowed to claim."""
    return dict(MODE_DESCRIPTIONS)


def to_markdown(report: HoldoutReport) -> str:
    lines = [f"# Holdout evaluation ({report.mode})", ""]
    lines.append(MODE_DESCRIPTIONS[report.mode])
    lines.append("")
    lines.append(
        f"Held out: {', '.join(report.selection.held_out_cameras) or 'none'}; "
        f"trained on: {', '.join(report.selection.training_cameras) or 'none'}"
    )
    lines.append("")
    lines.append("| camera | role | samples (train/eval) | measured on | recall | precision | mAP50 |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in report.camera_table:
        role = "held out" if row["held_out"] else "trained on"
        recall = f"{row['recall']:.4f}" if row.get("recall") is not None else "n/a"
        precision = f"{row['precision']:.4f}" if row.get("precision") is not None else "n/a"
        map50 = f"{row['map50']:.4f}" if row.get("map50") is not None else "n/a"
        lines.append(
            f"| {row['camera']} | {role} | {row['samples_train']}/{row['samples_eval']} | "
            f"{row['measured_on']} | {recall} | {precision} | {map50} |"
        )
    lines.append("")
    if report.notes:
        lines.append("## Notes")
        lines.append("")
        for note in report.notes:
            lines.append(f"- {note}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "Evaluator",
    "FULL_DATA",
    "HoldoutReport",
    "HoldoutSelection",
    "LEAVE_ONE_CAMERA_OUT",
    "MODE_DESCRIPTIONS",
    "SPLIT_EVALUATION",
    "UNKNOWN_CAMERA",
    "evaluate_holdout",
    "materialize_holdout",
    "mode_summary",
    "select_holdout",
    "to_markdown",
]
