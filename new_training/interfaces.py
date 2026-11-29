"""Typed contracts that cross module boundaries.

Every other module in ``new_training`` depends on this file and on nothing else
in the package, which keeps the dependency graph acyclic. The dataclasses are
plain and picklable so they can be written to JSONL or embedded in a
checkpoint without a custom encoder.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

Box = tuple[float, float, float, float]


class Stage(str, Enum):
    """Where a measurement was taken. Never optional: a metric without a stage
    is not comparable to one taken elsewhere."""

    PRE_NMS = "pre_nms"
    POST_NMS = "post_nms"


class FnCategory(str, Enum):
    """GT-centric false-negative taxonomy (see evaluation/gt_matching.py)."""

    DETECTED = "detected"
    NO_CANDIDATE = "no_candidate"
    LOW_CONFIDENCE = "low_confidence"
    POOR_LOCALIZATION = "poor_localization"
    WRONG_CLASS = "wrong_class"


class RunStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    RESUMED = "resumed"


@dataclass(frozen=True)
class SampleMeta:
    """One training sample. ``camera`` is metadata for balancing/diagnostics
    only and is never an inference input."""

    sample_id: str
    image_path: Path
    label_path: Path
    split: str
    source: str = "frigate"
    camera: str | None = None
    timestamp: float | None = None
    session: str | None = None
    labels: tuple[str, ...] = ()
    box_areas: tuple[float, ...] = ()

    @property
    def has_objects(self) -> bool:
        return bool(self.labels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "image_path": str(self.image_path),
            "label_path": str(self.label_path),
            "split": self.split,
            "source": self.source,
            "camera": self.camera,
            "timestamp": self.timestamp,
            "session": self.session,
            "labels": list(self.labels),
            "box_areas": list(self.box_areas),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SampleMeta":
        return cls(
            sample_id=data["sample_id"],
            image_path=Path(data["image_path"]),
            label_path=Path(data["label_path"]),
            split=data["split"],
            source=data.get("source", "frigate"),
            camera=data.get("camera"),
            timestamp=data.get("timestamp"),
            session=data.get("session"),
            labels=tuple(data.get("labels") or ()),
            box_areas=tuple(data.get("box_areas") or ()),
        )


@runtime_checkable
class SampleIndex(Protocol):
    """Read-only view over a dataset version (+ optional replay set)."""

    def __len__(self) -> int: ...

    def all(self) -> list[SampleMeta]: ...

    def by_split(self, split: str) -> list[SampleMeta]: ...

    def signature(self) -> str: ...


@dataclass
class SampleSet:
    """Concrete ``SampleIndex``: an ordered, immutable-by-convention list."""

    samples: list[SampleMeta] = field(default_factory=list)
    _signature: str | None = None

    def __len__(self) -> int:
        return len(self.samples)

    def all(self) -> list[SampleMeta]:
        return list(self.samples)

    def by_split(self, split: str) -> list[SampleMeta]:
        return [s for s in self.samples if s.split == split]

    def signature(self) -> str:
        if self._signature is None:
            self._signature = compute_signature(self.samples)
        return self._signature


@dataclass
class LoaderBundle:
    """The loaders a training run needs, built by ``data/loader.py``.

    ``set_epoch`` is the only mutable interaction the trainer has with the
    sampler: it must be a pure function of ``(dataset signature, seed, epoch)``
    so a resumed run reproduces the same order.
    """

    train: Any
    val: Any
    len_train: int
    len_val: int
    batches_per_epoch: int
    sampling_report: dict[str, Any] = field(default_factory=dict)

    def set_epoch(self, epoch: int) -> None:
        for loader in (self.train, self.val):
            sampler = getattr(loader, "sampler", None)
            set_epoch = getattr(sampler, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(epoch)
        self._apply_mosaic(epoch)

    def _apply_mosaic(self, epoch: int) -> None:
        """Drive the mosaic schedule, if one was built.

        Kept separate from the sampler loop because a bundle may be constructed
        without a schedule (the loader builder attaches it), and because the
        transform rebuild must happen in the main process before workers fork.
        """
        schedule = getattr(self, "mosaic_schedule", None)
        if schedule is None:
            return
        dataset = getattr(self.train, "dataset", None)
        if dataset is None:
            return
        schedule.apply(epoch, dataset)


def compute_signature(samples: Iterable[SampleMeta]) -> str:
    """Stable dataset identity: order-independent, path-independent, content-aware.

    Labels are hashed by *content*, so re-copying an identical dataset to a
    different root yields the same signature, while editing one label changes it.
    """
    digest = hashlib.sha256()
    entries: list[str] = []
    for sample in samples:
        label_digest = hashlib.sha256()
        try:
            label_digest.update(sample.label_path.read_bytes())
        except OSError:
            label_digest.update(b"<missing>")
        entries.append(
            "\x1f".join(
                (
                    sample.sample_id,
                    sample.split,
                    sample.source,
                    sample.camera or "",
                    str(sample.timestamp or ""),
                    label_digest.hexdigest(),
                )
            )
        )
    for entry in sorted(entries):
        digest.update(entry.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass
class LossContext:
    """Everything a loss term may read. ``preds``/``teacher_preds`` are raw
    head dictionaries, never post-NMS outputs."""

    batch: dict[str, Any]
    preds: dict[str, Any]
    teacher_preds: dict[str, Any] | None
    criterion: Any
    student: Any
    teacher: Any | None
    epoch: int
    step: int
    imgsz: int


@dataclass
class LossOutput:
    total: Any
    components: dict[str, float] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)

    def merged(self, other: "LossOutput") -> "LossOutput":
        return LossOutput(
            total=self.total + other.total,
            components={**self.components, **other.components},
            weights={**self.weights, **other.weights},
        )


@dataclass(frozen=True)
class MaskSpec:
    """Which class columns a run is allowed to learn, and why.

    ``enabled=False`` means the head was built at the dataset's own ``nc`` and
    every column is trainable, so no mask is applied. ``enabled=True`` means the
    head is wider than the configured class set (the ``coco80`` case) and
    ``indices`` are the only columns that may receive gradient.

    ``reason`` is carried into the run log: the number of trainable classes is
    trivial to know at launch and impossible to reconstruct later, and it is the
    first thing to check when a model stops detecting a class it used to.
    """

    enabled: bool
    indices: tuple[int, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        if self.enabled and not self.indices:
            raise ValueError("an enabled mask must name at least one trainable class")

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "indices": list(self.indices),
            "trainable": len(self.indices),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GTRecord:
    image_id: str
    label: str
    box: Box
    camera: str | None = None
    area: float = 0.0


@dataclass(frozen=True)
class Detection:
    image_id: str
    label: str
    box: Box
    confidence: float
    stage: Stage = Stage.POST_NMS


@dataclass
class EvaluationSettings:
    """The inference configuration, recorded with every measurement."""

    confidence: float = 0.25
    iou: float = 0.7
    imgsz: int = 320
    max_det: int = 300
    classes: tuple[str, ...] = ()
    device: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence": self.confidence,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "max_det": self.max_det,
            "classes": list(self.classes),
            "device": self.device,
        }


@dataclass
class MatchSummary:
    """GT-centric matching result for one (model, dataset) evaluation."""

    total_gt: int = 0
    detected: int = 0
    no_candidate: int = 0
    low_confidence: int = 0
    poor_localization: int = 0
    wrong_class: int = 0
    false_positives: int = 0
    per_camera: dict[str, dict[str, int]] = field(default_factory=dict)
    per_class: dict[str, dict[str, int]] = field(default_factory=dict)

    def category_counts(self) -> dict[str, int]:
        return {
            FnCategory.DETECTED.value: self.detected,
            FnCategory.NO_CANDIDATE.value: self.no_candidate,
            FnCategory.LOW_CONFIDENCE.value: self.low_confidence,
            FnCategory.POOR_LOCALIZATION.value: self.poor_localization,
            FnCategory.WRONG_CLASS.value: self.wrong_class,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_gt": self.total_gt,
            "categories": self.category_counts(),
            "false_positives": self.false_positives,
            "per_camera": self.per_camera,
            "per_class": self.per_class,
        }


@dataclass
class RunPaths:
    """Resolved run directory layout. One place decides where artifacts go."""

    root: Path
    weights: Path
    checkpoints: Path
    periodic: Path
    logs: Path
    evaluation: Path
    diagnostics: Path
    documentation: Path

    @classmethod
    def under(cls, root: Path) -> "RunPaths":
        root = Path(root)
        return cls(
            root=root,
            weights=root / "weights",
            checkpoints=root / "checkpoints",
            periodic=root / "checkpoints" / "periodic",
            logs=root / "logs",
            evaluation=root / "evaluation",
            diagnostics=root / "diagnostics",
            documentation=root / "documentation",
        )

    def create(self) -> "RunPaths":
        for path in (
            self.root,
            self.weights,
            self.checkpoints,
            self.periodic,
            self.logs,
            self.evaluation / "baseline",
            self.evaluation / "validation",
            self.evaluation / "final",
            self.evaluation / "reports",
            self.diagnostics / "dataset",
            self.diagnostics / "sampling",
            self.diagnostics / "false_negatives",
            self.diagnostics / "confidence",
            self.documentation,
        ):
            path.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class EpochRecord:
    """One row of the training history; serialised to metrics.jsonl."""

    epoch: int
    global_step: int
    lr: float
    losses: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    fitness: float = 0.0
    elapsed_s: float = 0.0
    is_best: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "lr": self.lr,
            "losses": dict(self.losses),
            "metrics": dict(self.metrics),
            "fitness": self.fitness,
            "elapsed_s": self.elapsed_s,
            "is_best": self.is_best,
        }


def box_area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


__all__ = [
    "Box",
    "Detection",
    "EpochRecord",
    "EvaluationSettings",
    "FnCategory",
    "GTRecord",
    "LoaderBundle",
    "LossContext",
    "LossOutput",
    "MatchSummary",
    "RunPaths",
    "RunStatus",
    "SampleIndex",
    "SampleMeta",
    "SampleSet",
    "Stage",
    "box_area",
    "compute_signature",
]
