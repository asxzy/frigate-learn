"""False-negative diagnostics: where recall is lost, and how close the model was.

The taxonomy itself lives in :mod:`new_training.evaluation.gt_matching`. This
module turns it into the four things an operator actually looks at:

1. **Counts** of each FN category, overall and sliced by camera and by class.
   "Recall is 0.71" is not actionable; "12 of the 29 misses are
   ``low_confidence`` on cam-b" is.
2. **Confidence distributions** of true positives versus false positives, with
   explicit bin edges so two runs are comparable. A student whose TP mass sits
   just above the deployment threshold is fragile in a way the mean score does
   not show.
3. **IoU distribution of matched GT**, i.e. how tight the accepted boxes are.
4. **A recall-vs-confidence curve** around the fixed deployment threshold.

The deployment threshold is never tuned
---------------------------------------
The curve is *information only*. Nothing in this module changes
``EvaluationSettings.confidence``, and no reported number is a maximum over the
curve: the headline recall is the one measured at the deployment threshold the
model will actually run at. Sweeping the threshold to find a better operating
point is a deployment decision that must be made explicitly, with the resulting
false-positive cost, not a silent artefact of a report.

Why the curve uses coverage, not assignment
-------------------------------------------
Greedy one-to-one assignment is not monotone in the detection set: dropping a
low-confidence box can free a high-confidence box for a different GT, so the
*assigned* count can rise as the threshold rises. A curve with that artefact
would be unreadable. The curve therefore reports, for each threshold, how many
GT rows have **at least one** same-class detection at or above that threshold
with IoU >= ``iou_threshold`` (a coverage ceiling, monotone by construction),
and the payload separately records ``deployment_recall`` from the real
one-to-one assignment at the deployment threshold. The two differ only where
one detection would have to serve two GT rows — i.e. duplicate annotations —
and ``duplicate_evidence`` in the GT detail names exactly those rows.

Stage
-----
Both stages are supported and the payload always says which one it used. On
``pre_nms`` candidates the false-positive histogram is meaningless (nearly
every candidate is a false positive by construction) and is recorded as
``not_meaningful`` rather than printed as a quality signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from frigate_learn.evaluation.metrics import iou

from ..interfaces import Detection, EvaluationSettings, FnCategory, GTRecord, Stage
from .gt_matching import (
    CATEGORY_SEVERITY,
    UNKNOWN_STAGE,
    match_detailed,
)

CONFIDENCE_BIN_EDGES: tuple[float, ...] = (
    0.0,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    1.0,
)
IOU_BIN_EDGES: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
DEFAULT_SWEEP_STEPS: tuple[float, ...] = (
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
)


def histogram(
    values: Sequence[float], edges: Sequence[float]
) -> dict[str, Any]:
    """Fixed-edge histogram. ``sum(counts) == len(values)`` always.

    Values outside the edges are clamped into the first/last bin rather than
    dropped, because a silently shortened histogram is worse than a coarse one.
    """
    ordered = tuple(float(e) for e in edges)
    if len(ordered) < 2:
        raise ValueError("histogram needs at least two bin edges")
    counts = [0] * (len(ordered) - 1)
    for value in values:
        index = len(ordered) - 2
        for i in range(len(ordered) - 1):
            if ordered[i] <= value < ordered[i + 1]:
                index = i
                break
            if value < ordered[0]:
                index = 0
                break
        counts[index] += 1
    return {
        "edges": list(ordered),
        "counts": counts,
        "total": sum(counts),
    }


@dataclass
class FnReport:
    """FN diagnostics payload. Serialisable as-is."""

    total_gt: int = 0
    detected: int = 0
    categories: dict[str, int] = field(default_factory=dict)
    per_camera: dict[str, dict[str, int]] = field(default_factory=dict)
    per_class: dict[str, dict[str, int]] = field(default_factory=dict)
    confidence_histograms: dict[str, dict[str, Any]] = field(default_factory=dict)
    matched_iou_histogram: dict[str, Any] = field(default_factory=dict)
    recall_vs_confidence: list[dict[str, Any]] = field(default_factory=list)
    worst_false_negatives: list[dict[str, Any]] = field(default_factory=list)
    false_positives: int = 0
    duplicate_evidence: int = 0
    stage: str = ""
    conf_threshold: float = 0.0
    iou_threshold: float = 0.5
    settings: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.detected / self.total_gt if self.total_gt else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "settings": dict(self.settings),
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "total_gt": self.total_gt,
            "detected": self.detected,
            "recall": self.recall,
            "false_positives": self.false_positives,
            "duplicate_evidence": self.duplicate_evidence,
            "categories": dict(self.categories),
            "per_camera": {k: dict(v) for k, v in self.per_camera.items()},
            "per_class": {k: dict(v) for k, v in self.per_class.items()},
            "confidence_histograms": {
                key: dict(value) for key, value in self.confidence_histograms.items()
            },
            "matched_iou_histogram": dict(self.matched_iou_histogram),
            "recall_vs_confidence": [dict(row) for row in self.recall_vs_confidence],
            "worst_false_negatives": [dict(row) for row in self.worst_false_negatives],
            "notes": list(self.notes),
        }


def _coverage_recall(
    detections: Sequence[Detection],
    gt: Sequence[GTRecord],
    *,
    threshold: float,
    iou_threshold: float,
) -> float:
    if not gt:
        return 0.0
    by_image: dict[str, list[Detection]] = {}
    for det in detections:
        if det.confidence >= threshold:
            by_image.setdefault(det.image_id, []).append(det)
    covered = 0
    for record in gt:
        for det in by_image.get(record.image_id, ()):
            if det.label == record.label and iou(record.box, det.box) >= iou_threshold:
                covered += 1
                break
    return covered / len(gt)


def _sweep_thresholds(
    conf_threshold: float, extra: Iterable[float] | None
) -> list[float]:
    values = set(DEFAULT_SWEEP_STEPS)
    values.add(round(conf_threshold, 6))
    if extra:
        values.update(round(float(v), 6) for v in extra)
    return sorted(v for v in values if 0.0 <= v <= 1.0)


def false_negative_report(
    detections: Sequence[Detection],
    gt: Sequence[GTRecord],
    *,
    settings: EvaluationSettings | None = None,
    conf_threshold: float | None = None,
    iou_threshold: float = 0.5,
    confidence_edges: Sequence[float] = CONFIDENCE_BIN_EDGES,
    iou_edges: Sequence[float] = IOU_BIN_EDGES,
    sweep_thresholds: Iterable[float] | None = None,
    worst_limit: int = 25,
    stage: Stage | str | None = None,
) -> FnReport:
    """Build the FN diagnostics payload for one evaluation.

    ``stage`` defaults to ``None``, meaning "take it from the detections";
    mixed stages raise, and an empty detection list falls back to ``post_nms``
    (the population ``predict()`` returns) so the payload never claims a stage
    its detections do not have.
    """
    settings = settings or EvaluationSettings()
    threshold = settings.confidence if conf_threshold is None else conf_threshold
    details = match_detailed(
        detections,
        gt,
        conf_threshold=threshold,
        iou_threshold=iou_threshold,
        stage=stage,
    )
    summary = details.summary

    matched_detections = {
        m.matched_detection for m in details.matches if m.matched_detection is not None
    }
    tp_confidences = [
        detections[i].confidence for i in sorted(matched_detections)
    ]
    fp_indices = [
        i
        for i, det in enumerate(detections)
        if i not in matched_detections and det.confidence >= threshold
    ]
    fp_confidences = [detections[i].confidence for i in fp_indices]
    all_confidences = [det.confidence for det in detections]

    histograms = {
        "true_positives": histogram(tp_confidences, confidence_edges),
        "false_positives": histogram(fp_confidences, confidence_edges),
        "all_detections": histogram(all_confidences, confidence_edges),
    }
    matched_ious = [m.matched_iou for m in details.matches if m.matched_iou is not None]

    notes: list[str] = []
    stage_name = details.stage
    if stage_name == UNKNOWN_STAGE:
        stage_name = Stage.POST_NMS.value
        notes.append(
            "no detections were supplied, so stage falls back to post_nms; the "
            "empty payload is not evidence about any population"
        )
    if stage_name == Stage.PRE_NMS.value:
        notes.append(
            "pre-NMS stage: false positives are near-universal by construction "
            "(every anchor is a candidate), so the FP histogram is recorded but "
            "is not a precision signal. FN categories are the meaningful output."
        )

    curve = []
    for value in _sweep_thresholds(threshold, sweep_thresholds):
        curve.append(
            {
                "threshold": value,
                "coverage_recall": _coverage_recall(
                    detections, gt, threshold=value, iou_threshold=iou_threshold
                ),
                "is_deployment_threshold": abs(value - threshold) < 1e-9,
            }
        )
    curve.sort(key=lambda row: row["threshold"])

    failing = [m for m in details.matches if not m.is_detected]
    failing.sort(
        key=lambda m: (
            CATEGORY_SEVERITY[m.category],
            -m.best_any_class_iou,
            -m.best_any_class_confidence,
            m.image_id,
            m.label,
        )
    )
    worst = [
        {
            "image_id": m.image_id,
            "label": m.label,
            "category": m.category.value,
            "camera": m.camera,
            "area": m.area,
            "best_iou": m.best_any_class_iou,
            "best_confidence": m.best_any_class_confidence,
            "best_same_class_iou": m.best_same_class_iou,
            "best_same_class_confidence": m.best_same_class_confidence,
            "wrong_class_label": m.wrong_class_label,
            "duplicate_evidence": m.duplicate_evidence,
        }
        for m in failing[:worst_limit]
    ]

    if summary.total_gt and summary.detected == 0:
        notes.append(
            "recall is zero across the whole set: check that the class space of "
            "the model matches the dataset before reading the taxonomy"
        )
    if details.duplicates:
        notes.append(
            f"{len(details.duplicates)} GT row(s) had their only evidence claimed "
            "by another GT row (duplicate annotations of one object); they are "
            "counted as no_candidate but flagged duplicate_evidence=True"
        )

    return FnReport(
        total_gt=summary.total_gt,
        detected=summary.detected,
        categories=summary.category_counts(),
        per_camera=summary.per_camera,
        per_class=summary.per_class,
        confidence_histograms=histograms,
        matched_iou_histogram=histogram(matched_ious, iou_edges),
        recall_vs_confidence=curve,
        worst_false_negatives=worst,
        false_positives=summary.false_positives,
        duplicate_evidence=len(details.duplicates),
        stage=stage_name,
        conf_threshold=threshold,
        iou_threshold=iou_threshold,
        settings=settings.to_dict(),
        notes=notes,
    )


def category_table(report: FnReport) -> list[dict[str, Any]]:
    """One row per FN category with share of total GT, worst-first."""
    rows = []
    total = report.total_gt or 1
    for category in (
        FnCategory.NO_CANDIDATE,
        FnCategory.POOR_LOCALIZATION,
        FnCategory.LOW_CONFIDENCE,
        FnCategory.WRONG_CLASS,
        FnCategory.DETECTED,
    ):
        count = report.categories.get(category.value, 0)
        rows.append(
            {
                "category": category.value,
                "count": count,
                "share_of_gt": count / total,
            }
        )
    return rows


__all__ = [
    "CONFIDENCE_BIN_EDGES",
    "DEFAULT_SWEEP_STEPS",
    "FnReport",
    "IOU_BIN_EDGES",
    "category_table",
    "false_negative_report",
    "histogram",
]
