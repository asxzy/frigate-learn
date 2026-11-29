"""Per-sample metadata index over a frozen dataset version.

The pipeline never re-derives what a sample *is*: this module turns the on-disk
artifact layout produced by ``frigate_learn.dataset.builder`` into the
:class:`~new_training.interfaces.SampleMeta` list every later stage consumes.

Sources, in order of authority:

1. ``dataset.yaml`` — the model class space (``names``) and the split entry
   points (``train``/``val``/``test``). A split entry may be a directory or a
   ``.txt`` file list (both shapes occur in this repository).
2. ``manifest.jsonl`` — ``camera``, ``timestamp``, ``split``, ``source``. The
   manifest is *optional*: a dataset version copied without it still loads, with
   ``camera``/``timestamp`` absent, and sampling degrades accordingly.
3. ``labels/<split>/<stem>.txt`` — the annotation, parsed tolerantly. A missing
   or empty file is a background/negative sample (``has_objects is False``), not
   an error: hard negatives and mined background tiles are exactly that.

Derived fields:

* ``labels`` — class **names** resolved through the ``names`` mapping, so a
  caller never has to know whether the version was built in ``coco80`` or
  ``subset`` label space.
* ``box_areas`` — normalized ``w * h`` per box, same order as ``labels``.
* ``session`` — ``<camera>@<floor(timestamp / 6h)>``, only when both the camera
  and the timestamp exist. A session is the unit the leakage checks care about:
  crops of the same event recorded minutes apart are near-duplicates, and
  splitting them across train/val is leakage even when their camera is shared
  legitimately.
* ``split`` — the manifest wins; otherwise the directory the image was found in.

Shared dependencies (documented because the pipeline may not import project
training code): ``frigate_learn.dataset.manifest.iter_manifest``,
``frigate_learn.dataset.yolo.parse_yolo_line``, ``frigate_learn.logutil.warning``.
No ``frigate_learn.training.*`` import, and no ``torch``/``ultralytics`` import
anywhere in this module.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from frigate_learn.dataset.manifest import iter_manifest
from frigate_learn.dataset.yolo import parse_yolo_line
from frigate_learn.logutil import warning

from ..interfaces import SampleMeta, SampleSet

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
SPLITS = ("train", "val", "test")
SESSION_BUCKET_SECONDS = 6 * 3600
SMALL_MAX_AREA = 0.0025
MEDIUM_MAX_AREA = 0.02
SIZE_BUCKETS = ("small", "medium", "large")
UNKNOWN_CAMERA = "__unknown__"


def size_bucket(area: float) -> str:
    """Bucket a normalized box area: small < 0.0025 <= medium <= 0.02 < large.

    The thresholds are the project's crop-domain convention (a 0.0025 area is a
    32x32 object in a 640x640 crop). They are shared with the dataset inspector
    and the sampler so a reported histogram and a sampling weight can never
    disagree about which bucket a box is in.
    """
    if area < SMALL_MAX_AREA:
        return "small"
    if area <= MEDIUM_MAX_AREA:
        return "medium"
    return "large"


def sample_size_bucket(sample: SampleMeta) -> str | None:
    """Bucket of the sample's mean box area, or None when it has no boxes."""
    if not sample.box_areas:
        return None
    return size_bucket(sum(sample.box_areas) / len(sample.box_areas))


def session_for(camera: str | None, timestamp: float | None) -> str | None:
    """Coarse session identity: camera plus a 6h time bucket.

    A finer bucket would flag unrelated activity as leakage; a coarser one would
    miss the case that matters (the same event collected twice, or two crops of
    one event assigned to different splits).
    """
    if camera is None or timestamp is None:
        return None
    bucket = int(timestamp // SESSION_BUCKET_SECONDS)
    return f"{camera}@{bucket}"


def label_path_for(image_path: Path) -> Path:
    """The YOLO label that sits beside an image: ``.../images/... -> .../labels/...``.

    Mirrors ``ultralytics.data.utils.img2label_paths`` (last ``images`` path
    component is replaced, extension becomes ``.txt``), so the metadata index and
    the loader can never disagree about which label file belongs to an image.
    """
    parts = list(image_path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


@dataclass(frozen=True)
class DatasetSpec:
    """The parts of ``dataset.yaml`` this pipeline reads."""

    root: Path
    names: tuple[str, ...]
    splits: Mapping[str, tuple[Path, ...]]
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return len(self.names)


@dataclass
class DatasetSampleSet(SampleSet):
    """A :class:`SampleSet` that remembers which dataset version produced it.

    ``SampleSet`` is frozen by the interface contract, so the extra facts a
    later stage needs (class space for replay compatibility checks, requested
    replay ratio for the sampler) travel on this additive subclass. Everything
    that types against ``SampleSet`` accepts it unchanged.
    """

    dataset_dir: Path | None = None
    classes: tuple[str, ...] = ()
    replay_ratio: float = 0.0
    notes: list[str] = field(default_factory=list)


def read_dataset_yaml(path: Path) -> DatasetSpec:
    """Parse ``dataset.yaml``: class names plus resolved split entry points.

    ``names`` may be a ``{index: name}`` mapping (what this repository writes)
    or a plain list; both are normalised to a tuple ordered by class id.
    """
    path = Path(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    root = Path(payload.get("path") or path.parent)
    if not root.is_absolute():
        root = (path.parent / root).resolve()

    names_raw = payload.get("names") or {}
    if isinstance(names_raw, Mapping):
        ordered = sorted(names_raw.items(), key=lambda item: int(item[0]))
        indices = [int(key) for key, _ in ordered]
        labels = tuple(str(value) for _, value in ordered)
        if indices != list(range(len(indices))):
            raise ValueError(
                f"{path}: 'names' keys must be contiguous from 0; got {indices}. A "
                "dataset with gaps (for example a coco80 subset that lists only "
                "class 0 and class 15) cannot be flattened into a positional tuple "
                "without mislabelling every annotation, so it must be renumbered "
                "to a contiguous space before training."
            )
        names = labels
    elif isinstance(names_raw, Sequence) and not isinstance(names_raw, (str, bytes)):
        names = tuple(str(name) for name in names_raw)
    else:
        raise ValueError(f"{path}: 'names' must be a mapping or a list")
    if not names:
        raise ValueError(f"{path}: 'names' is empty; a dataset needs a class space")

    splits: dict[str, tuple[Path, ...]] = {}
    for split in SPLITS:
        value = payload.get(split)
        if value is None:
            continue
        entries = value if isinstance(value, (list, tuple)) else [value]
        resolved = tuple(_resolve_entry(root, entry) for entry in entries)
        splits[split] = resolved
    return DatasetSpec(root=root, names=names, splits=splits, raw=dict(payload))


def _resolve_entry(root: Path, entry: Any) -> Path:
    candidate = Path(str(entry))
    return candidate if candidate.is_absolute() else (root / candidate)


def dataset_classes(dataset_dir: Path) -> tuple[str, ...]:
    return read_dataset_yaml(Path(dataset_dir) / "dataset.yaml").names


def dataset_dir_for(project_root: Path | str, version: str) -> Path:
    """Locate a dataset version under a project root.

    An absolute ``version`` is used as-is. Otherwise the layouts this project
    actually produces are tried in order (``data/datasets/<v>``,
    ``datasets/<v>``, ``<root>/<v>``) and the first existing one wins; when none
    exists the canonical ``<root>/data/datasets/<v>`` is returned so the caller's
    own ``FileNotFoundError`` names the path an operator expects.
    """
    candidate = Path(version)
    if candidate.is_absolute():
        return candidate
    root = Path(project_root)
    for layout in (("data", "datasets"), ("datasets",), ()):
        path = root.joinpath(*layout, version)
        if path.is_dir():
            return path
    return root / "data" / "datasets" / version


def build_sample_index(
    dataset_dir: Path,
    *,
    replay_dir: Path | None = None,
    replay_ratio: float = 0.0,
) -> DatasetSampleSet:
    """Build the sample index for one dataset version (+ optional replay set).

    Raises ``FileNotFoundError`` when the version directory or its
    ``dataset.yaml`` is missing, matching the legacy trainer's behaviour.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"dataset version not found: {dataset_dir}")
    yaml_path = dataset_dir / "dataset.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"dataset version has no dataset.yaml: {yaml_path}")

    spec = read_dataset_yaml(yaml_path)
    samples = _collect(dataset_dir, spec, force_source=None)
    base = DatasetSampleSet(
        samples=samples, dataset_dir=dataset_dir, classes=spec.names, replay_ratio=0.0
    )
    if replay_dir is None:
        if replay_ratio > 0:
            raise ValueError(
                "replay_ratio > 0 requires replay_dir; dropping replay silently would "
                "hide the anti-forgetting risk"
            )
        return base

    from .replay import mix_replay

    replay_dir = Path(replay_dir)
    if not (replay_dir / "dataset.yaml").is_file():
        raise FileNotFoundError(f"replay dataset has no dataset.yaml: {replay_dir}")
    replay_spec = read_dataset_yaml(replay_dir / "dataset.yaml")
    replay_samples = _collect(replay_dir, replay_spec, force_source="replay")
    replay = DatasetSampleSet(
        samples=replay_samples, dataset_dir=replay_dir, classes=replay_spec.names
    )
    return mix_replay(base, replay, replay_ratio, model_classes=spec.names)


def _collect(
    dataset_dir: Path, spec: DatasetSpec, *, force_source: str | None
) -> list[SampleMeta]:
    manifest_path = dataset_dir / "manifest.jsonl"
    records = list(iter_manifest(manifest_path)) if manifest_path.is_file() else []
    by_id: dict[str, dict[str, Any]] = {}
    by_image: dict[str, dict[str, Any]] = {}
    for record in records:
        sample_id = record.get("sample_id")
        if sample_id is not None:
            by_id[str(sample_id)] = record
        image = record.get("image")
        if image is not None:
            by_image[Path(str(image)).name] = record
    if not records:
        warning(
            "dataset manifest missing; camera metadata absent",
            dataset=str(dataset_dir),
            fallback="images/<split> walk",
        )

    samples: list[SampleMeta] = []
    seen: set[tuple[str, str]] = set()
    manifest_ids_used: set[str] = set()
    missing_labels = 0
    bad_lines = 0
    duplicates = 0

    for split in SPLITS:
        entries = _split_entries(dataset_dir, spec, split)
        for image_path in _images_from(entries):
            sample_id = image_path.stem
            record = by_id.get(sample_id) or by_image.get(image_path.name)
            if record is not None:
                manifest_ids_used.add(str(record.get("sample_id", sample_id)))
            resolved_split = str((record or {}).get("split") or split)
            key = (resolved_split, sample_id)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)

            camera = (record or {}).get("camera")
            camera = str(camera) if camera not in (None, "") else None
            timestamp = _as_timestamp((record or {}).get("timestamp"))
            source = force_source or str((record or {}).get("source") or "frigate")
            label_path = label_path_for(image_path)
            labels, areas, bad = _read_labels(label_path, spec.names)
            bad_lines += bad
            if not label_path.is_file():
                missing_labels += 1
            samples.append(
                SampleMeta(
                    sample_id=sample_id,
                    image_path=image_path,
                    label_path=label_path,
                    split=resolved_split,
                    source=source,
                    camera=camera,
                    timestamp=timestamp,
                    session=session_for(camera, timestamp),
                    labels=labels,
                    box_areas=areas,
                )
            )

    if records:
        orphaned = [key for key in by_id if key not in manifest_ids_used]
        if orphaned:
            warning(
                "manifest records without an image on disk",
                count=len(orphaned),
                examples=sorted(orphaned)[:5],
            )
    if duplicates:
        warning("duplicate sample ids within a split ignored", count=duplicates)
    if missing_labels:
        warning("images without a label file treated as background", count=missing_labels)
    if bad_lines:
        warning("malformed label lines ignored", count=bad_lines)

    samples.sort(key=lambda s: (SPLITS.index(s.split) if s.split in SPLITS else 99, s.sample_id))
    return samples


def _split_entries(dataset_dir: Path, spec: DatasetSpec, split: str) -> tuple[Path, ...]:
    if split in spec.splits:
        return spec.splits[split]
    fallback = dataset_dir / "images" / split
    return (fallback,) if fallback.is_dir() else ()


def _images_from(entries: Iterable[Path]) -> list[Path]:
    images: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen:
            return
        if not resolved.is_file():
            return
        seen.add(resolved)
        images.append(resolved)

    for entry in entries:
        entry = Path(entry)
        if entry.is_dir():
            for path in sorted(entry.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    add(path)
        elif entry.is_file() and entry.suffix.lower() == ".txt":
            for line in entry.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                candidate = Path(line)
                add(candidate if candidate.is_absolute() else entry.parent / candidate)
        elif entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES:
            add(entry)
    return images


def _read_labels(
    path: Path, names: Sequence[str]
) -> tuple[tuple[str, ...], tuple[float, ...], int]:
    """Tolerant label read: bad lines are counted and skipped, never fatal.

    The metadata index is a diagnostic surface — a single malformed annotation
    must not stop a run from reporting what the rest of the dataset looks like.
    """
    labels: list[str] = []
    areas: list[float] = []
    bad = 0
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return (), (), 0
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            line = parse_yolo_line(raw, num_classes=len(names))
        except ValueError:
            bad += 1
            continue
        labels.append(names[line.class_id])
        areas.append(max(0.0, line.w) * max(0.0, line.h))
    return tuple(labels), tuple(areas), bad


def _as_timestamp(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def source_counts(samples: Iterable[SampleMeta]) -> dict[str, int]:
    return dict(Counter(sample.source for sample in samples))


def camera_counts(samples: Iterable[SampleMeta]) -> dict[str, int]:
    return dict(Counter(sample.camera or UNKNOWN_CAMERA for sample in samples))


__all__ = [
    "DatasetSampleSet",
    "DatasetSpec",
    "IMAGE_SUFFIXES",
    "MEDIUM_MAX_AREA",
    "SESSION_BUCKET_SECONDS",
    "SIZE_BUCKETS",
    "SMALL_MAX_AREA",
    "SPLITS",
    "UNKNOWN_CAMERA",
    "build_sample_index",
    "camera_counts",
    "dataset_classes",
    "dataset_dir_for",
    "label_path_for",
    "read_dataset_yaml",
    "sample_size_bucket",
    "session_for",
    "size_bucket",
    "source_counts",
]
