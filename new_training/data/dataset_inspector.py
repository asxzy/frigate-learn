"""Dataset statistics as plain JSON-serialisable dicts.

The inspector answers "what is in this version?" without judging it: counts per
split, per camera, per class, per camera-per-class, an object-size histogram,
background/negative counts and empty-split detection. Judgement lives in
:mod:`new_training.data.split_validator`; keeping the two apart means a run
report can carry the distribution even when validation raises.

Every number is derived from :class:`~new_training.interfaces.SampleMeta`, i.e.
from the label files and the manifest — never from pixels. Object counts are
*box* counts (one multi-object crop contributes one count per box), while image
counts are sample counts; the two are reported separately so a camera with many
objects per crop is not mistaken for a camera with many crops.

Size buckets use the thresholds in :mod:`new_training.data.metadata`
(``small < 0.0025``, ``medium <= 0.02``, ``large`` above), computed per box.
A sample whose boxes straddle buckets contributes to each.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Sequence

from ..interfaces import SampleMeta
from .metadata import (
    SESSION_BUCKET_SECONDS,
    SIZE_BUCKETS,
    SPLITS,
    UNKNOWN_CAMERA,
    size_bucket,
)


def inspect_dataset(sample_set: Any, *, classes: Sequence[str] | None = None) -> dict[str, Any]:
    """Return the full statistics payload for one sample set.

    ``classes`` names the class space to report; when omitted the classes seen in
    the data are used, so a dataset that references an unexpected class name is
    visible rather than silently dropped.
    """
    samples: list[SampleMeta] = list(sample_set.all())
    class_order = _class_order(samples, classes)

    per_split: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        subset = [s for s in samples if s.split == split]
        per_split[split] = _split_stats(subset, class_order)

    per_camera: dict[str, dict[str, Any]] = {}
    for camera in sorted({s.camera or UNKNOWN_CAMERA for s in samples}):
        subset = [s for s in samples if (s.camera or UNKNOWN_CAMERA) == camera]
        per_camera[camera] = {
            "images": len(subset),
            "objects": sum(len(s.labels) for s in subset),
            "background": sum(1 for s in subset if not s.has_objects),
            "splits": dict(Counter(s.split for s in subset)),
            "classes": dict(Counter(label for s in subset for label in s.labels)),
        }

    per_class = {
        name: {
            "images": sum(1 for s in samples if name in s.labels),
            "objects": sum(1 for s in samples for label in s.labels if label == name),
            "splits": dict(
                Counter(s.split for s in samples for label in s.labels if label == name)
            ),
        }
        for name in class_order
    }

    per_camera_class: dict[str, dict[str, int]] = {}
    for camera in sorted({s.camera or UNKNOWN_CAMERA for s in samples}):
        counts: dict[str, int] = {}
        for s in samples:
            if (s.camera or UNKNOWN_CAMERA) != camera:
                continue
            for label in s.labels:
                counts[label] = counts.get(label, 0) + 1
        per_camera_class[camera] = dict(sorted(counts.items()))

    size_histogram: dict[str, int] = {bucket: 0 for bucket in SIZE_BUCKETS}
    for s in samples:
        for area in s.box_areas:
            size_histogram[size_bucket(area)] += 1

    empty_splits = [split for split in SPLITS if not per_split[split]["images"]]
    sessions = {s.session for s in samples if s.session}

    return {
        "totals": {
            "images": len(samples),
            "objects": sum(len(s.labels) for s in samples),
            "background": sum(1 for s in samples if not s.has_objects),
            "classes_present": sum(1 for name in class_order if per_class[name]["objects"]),
            "cameras": len(per_camera),
            "sessions": len(sessions),
        },
        "classes": list(class_order),
        "per_split": per_split,
        "per_camera": per_camera,
        "per_class": per_class,
        "per_camera_class": per_camera_class,
        "size_histogram": size_histogram,
        "background": {
            "total": sum(1 for s in samples if not s.has_objects),
            "by_split": {
                split: sum(1 for s in samples if s.split == split and not s.has_objects)
                for split in SPLITS
            },
            "by_source": dict(
                Counter(s.source for s in samples if not s.has_objects)
            ),
        },
        "sources": dict(Counter(s.source for s in samples)),
        "splits": {
            "present": [split for split in SPLITS if per_split[split]["images"]],
            "empty": empty_splits,
            "empty_count": len(empty_splits),
            "has_val": bool(per_split["val"]["images"]),
        },
        "camera_metadata": {
            "present": any(s.camera is not None for s in samples),
            "unknown_images": sum(1 for s in samples if s.camera is None),
            "session_bucket_seconds": SESSION_BUCKET_SECONDS,
        },
    }


def _split_stats(subset: list[SampleMeta], class_order: Sequence[str]) -> dict[str, Any]:
    counts = Counter(label for s in subset for label in s.labels)
    return {
        "images": len(subset),
        "objects": sum(len(s.labels) for s in subset),
        "background": sum(1 for s in subset if not s.has_objects),
        "cameras": len({s.camera or UNKNOWN_CAMERA for s in subset}),
        "sessions": len({s.session for s in subset if s.session}),
        "classes": {name: counts.get(name, 0) for name in class_order if counts.get(name, 0)},
        "class_counts": {name: counts[name] for name in sorted(counts)},
        "mean_boxes_per_image": (
            sum(len(s.labels) for s in subset) / len(subset) if subset else 0.0
        ),
    }


def _class_order(samples: Iterable[SampleMeta], classes: Sequence[str] | None) -> tuple[str, ...]:
    if classes:
        ordered = list(classes)
        seen = set(ordered)
        for sample in samples:
            for label in sample.labels:
                if label not in seen:
                    ordered.append(label)
                    seen.add(label)
        return tuple(ordered)
    return tuple(sorted({label for sample in samples for label in sample.labels}))


def summarize_for_log(report: dict[str, Any]) -> dict[str, Any]:
    """Compact subset suitable for a structured log line or a run manifest."""
    return {
        "images": report["totals"]["images"],
        "objects": report["totals"]["objects"],
        "background": report["totals"]["background"],
        "cameras": report["totals"]["cameras"],
        "split_images": {split: report["per_split"][split]["images"] for split in SPLITS},
        "empty_splits": report["splits"]["empty"],
    }


__all__ = ["inspect_dataset", "summarize_for_log"]
