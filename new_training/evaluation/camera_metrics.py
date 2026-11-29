"""Per-camera, per-class and object-size breakdown of detection quality.

Why this module exists
----------------------
Camera imbalance is structural in this deployment: a handful of cameras produce
most events, and a student that improves the global mean while destroying one
camera's recall looks identical to a genuine improvement in the aggregate
numbers. The aggregate is therefore never the whole story, and this module is
the part that makes a *localized* regression visible.

Method
------
Everything is computed from one GT/detection pairing:

* Overall and per-group precision / recall / F1 / AP50 / AP50-95 come from
  ``frigate_learn.evaluation.metrics.evaluate`` — the repo's audited
  detector-agnostic COCO implementation. It is called once per subgroup with
  that subgroup's predictions and ground truth, which is the only correct way
  to get a per-camera AP (pooling all cameras and slicing afterwards is not the
  same number, and would let one camera's easy positives inflate another's AP).
* Size-stratified recall and the detected/undetected split come from
  ``gt_matching.match`` so that a GT counted as detected here is exactly a GT
  counted as detected in the FN taxonomy. Two different definitions of
  "detected" in one report is how contradictory dashboards happen.

Thresholds
----------
``conf_threshold`` is the deployment confidence and is never tuned here. The
size buckets are the COCO convention expressed as a fraction of the crop area,
because this pipeline's images are Frigate region crops, not full frames:
``small < 0.0025``, ``medium < 0.02``, ``large >= 0.02`` (the same
``small_object_max_area`` default the metrics module uses).

Missing metadata
----------------
Camera identity is optional metadata. When every GT lacks it, the report
contains exactly one group named ``unknown`` and says so; it never invents
groups or silently drops samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from frigate_learn.evaluation.metrics import (
    DetectionMetrics,
    GroundTruth,
    Prediction,
    box_area,
    evaluate,
)

from ..interfaces import Detection, EvaluationSettings, GTRecord, Stage
from .gt_matching import UNKNOWN_CAMERA, UNKNOWN_STAGE, match_detailed

SMALL_MAX_AREA = 0.0025
MEDIUM_MAX_AREA = 0.02
SIZE_BUCKETS = ("small", "medium", "large")


def size_bucket(area: float) -> str:
    """COCO-style size class of a normalized box area."""
    if area < SMALL_MAX_AREA:
        return "small"
    if area < MEDIUM_MAX_AREA:
        return "medium"
    return "large"


def _to_predictions(detections: Sequence[Detection]) -> list[Prediction]:
    return [
        Prediction(
            label=d.label, box=d.box, confidence=d.confidence, image_id=d.image_id
        )
        for d in detections
    ]


def _to_ground_truth(records: Sequence[GTRecord]) -> list[GroundTruth]:
    return [
        GroundTruth(label=g.label, box=g.box, image_id=g.image_id) for g in records
    ]


def _metrics_dict(metrics: DetectionMetrics, overall: DetectionMetrics | None) -> dict[str, Any]:
    payload = metrics.to_dict()
    if overall is not None:
        payload["delta_vs_overall"] = {
            "precision": metrics.precision - overall.precision,
            "recall": metrics.recall - overall.recall,
            "f1": metrics.f1 - overall.f1,
            "map50": metrics.map50 - overall.map50,
            "map50_95": metrics.map50_95 - overall.map50_95,
        }
    return payload


@dataclass
class CameraGroup:
    """One camera (or the single ``unknown`` group) evaluated in isolation."""

    camera: str
    metrics: DetectionMetrics
    per_class: dict[str, DetectionMetrics] = field(default_factory=dict)
    size_recall: dict[str, float] = field(default_factory=dict)
    size_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self, overall: DetectionMetrics | None = None) -> dict[str, Any]:
        payload = _metrics_dict(self.metrics, overall)
        payload["camera"] = self.camera
        payload["per_class"] = {
            label: _metrics_dict(metrics, None)
            for label, metrics in sorted(self.per_class.items())
        }
        payload["size_recall"] = dict(self.size_recall)
        payload["size_counts"] = dict(self.size_counts)
        return payload


@dataclass
class CameraReport:
    """Full per-camera / per-class / per-size breakdown for one evaluation."""

    overall: DetectionMetrics
    cameras: dict[str, CameraGroup] = field(default_factory=dict)
    per_class: dict[str, DetectionMetrics] = field(default_factory=dict)
    size_recall: dict[str, float] = field(default_factory=dict)
    size_counts: dict[str, int] = field(default_factory=dict)
    worst_camera: str | None = None
    worst_criterion: str = "recall"
    camera_metadata_available: bool = True
    stage: str = ""
    settings: dict[str, Any] = field(default_factory=dict)
    conf_threshold: float = 0.0
    iou_threshold: float = 0.5
    notes: list[str] = field(default_factory=list)

    @property
    def worst(self) -> CameraGroup | None:
        return self.cameras.get(self.worst_camera) if self.worst_camera else None

    def worst_camera_report(self) -> dict[str, Any] | None:
        group = self.worst
        if group is None:
            return None
        payload = group.to_dict(self.overall)
        payload["criterion"] = self.worst_criterion
        payload["delta_vs_overall"] = {
            "precision": group.metrics.precision - self.overall.precision,
            "recall": group.metrics.recall - self.overall.recall,
            "f1": group.metrics.f1 - self.overall.f1,
            "map50": group.metrics.map50 - self.overall.map50,
            "map50_95": group.metrics.map50_95 - self.overall.map50_95,
        }
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "settings": dict(self.settings),
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "camera_metadata_available": self.camera_metadata_available,
            "overall": self.overall.to_dict(),
            "per_class": {
                label: _metrics_dict(metrics, self.overall)
                for label, metrics in sorted(self.per_class.items())
            },
            "per_camera": {
                camera: group.to_dict(self.overall)
                for camera, group in sorted(self.cameras.items())
            },
            "worst_camera": self.worst_camera_report(),
            "size_recall": dict(self.size_recall),
            "size_counts": dict(self.size_counts),
            "notes": list(self.notes),
        }


def _size_recall(records: Sequence[GTRecord], detected: Sequence[bool]) -> tuple[dict[str, float], dict[str, int]]:
    totals = {bucket: 0 for bucket in SIZE_BUCKETS}
    hits = {bucket: 0 for bucket in SIZE_BUCKETS}
    for record, is_detected in zip(records, detected):
        bucket = size_bucket(record.area or box_area(record.box))
        totals[bucket] += 1
        if is_detected:
            hits[bucket] += 1
    recall = {
        bucket: (hits[bucket] / totals[bucket] if totals[bucket] else 0.0)
        for bucket in SIZE_BUCKETS
    }
    return recall, totals


def _group(
    camera: str,
    detections: Sequence[Detection],
    records: Sequence[GTRecord],
    *,
    conf_threshold: float,
    iou_threshold: float,
    ap_detections: Sequence[Detection] | None = None,
    allowed: set[str] | None = None,
) -> CameraGroup:
    metrics = evaluate(_to_predictions(detections), _to_ground_truth(records))
    if ap_detections is not None:
        ap_metrics = evaluate(_to_predictions(ap_detections), _to_ground_truth(records))
        metrics.map50 = ap_metrics.map50
        metrics.map50_95 = ap_metrics.map50_95
    per_class: dict[str, DetectionMetrics] = {}
    for label in sorted({g.label for g in records}):
        if allowed is not None and label not in allowed:
            continue
        class_gt = [g for g in records if g.label == label]
        class_det = [d for d in detections if d.label == label]
        class_ap = (
            [d for d in ap_detections if d.label == label]
            if ap_detections is not None
            else class_det
        )
        per_class[label] = evaluate(
            _to_predictions(class_det), _to_ground_truth(class_gt), classes=[label]
        )
        if ap_detections is not None:
            ap_class = evaluate(
                _to_predictions(class_ap), _to_ground_truth(class_gt), classes=[label]
            )
            per_class[label].map50 = ap_class.map50
            per_class[label].map50_95 = ap_class.map50_95
    details = match_detailed(
        detections,
        records,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    detected = [m.is_detected for m in details.matches]
    recall, counts = _size_recall(records, detected)
    return CameraGroup(
        camera=camera,
        metrics=metrics,
        per_class=per_class,
        size_recall=recall,
        size_counts=counts,
    )


def _worst_key(group: CameraGroup, criterion: str) -> tuple[float, float]:
    if criterion == "f1":
        return (group.metrics.f1, group.metrics.recall)
    if criterion == "map50":
        return (group.metrics.map50, group.metrics.recall)
    return (group.metrics.recall, group.metrics.f1)


def camera_metrics(
    detections: Sequence[Detection],
    gt: Sequence[GTRecord],
    *,
    settings: EvaluationSettings | None = None,
    conf_threshold: float | None = None,
    iou_threshold: float = 0.5,
    worst_criterion: str = "recall",
    stage: Stage | str | None = None,
    ap_detections: Sequence[Detection] | None = None,
) -> CameraReport:
    """Per-camera / per-class / per-size metrics from one GT/detection pairing.

    ``conf_threshold`` defaults to ``settings.confidence`` (the deployment
    threshold); it is used only for the detected/undetected split that drives
    size-stratified recall, never to filter the detections handed to
    ``evaluate`` (those are whatever population the caller produced, and
    filtering them again would hide the model's own thresholding).

    ``ap_detections`` supplies a *separate*, lower-confidence population for
    AP only. AP is an integral over the whole confidence range, so computing it
    from detections already truncated at the deployment confidence discards the
    low-confidence tail and changes the number (KI-019: measured 0.3899 vs
    0.5047 on the same checkpoint). Precision, recall, F1 and the FP/FN counts
    are defined *at* a threshold and keep using ``detections``.

    ``stage`` defaults to ``None``, meaning "take it from the detections".
    Mixed stages raise, and an empty detection list falls back to ``post_nms``
    (the population ``predict()`` produces) so a payload never claims a stage
    its detections do not have.
    """
    settings = settings or EvaluationSettings()
    threshold = settings.confidence if conf_threshold is None else conf_threshold
    if worst_criterion not in {"recall", "f1", "map50"}:
        raise ValueError(
            f"worst_criterion must be recall|f1|map50, got {worst_criterion!r}"
        )
    declared_stage = stage if stage is not None else None

    details = match_detailed(
        detections,
        gt,
        conf_threshold=threshold,
        iou_threshold=iou_threshold,
        stage=declared_stage,
    )
    stage_name = details.stage
    if stage_name == UNKNOWN_STAGE:
        stage_name = Stage.POST_NMS.value
        notes_stage_fallback = True
    else:
        notes_stage_fallback = False
    overall = evaluate(_to_predictions(detections), _to_ground_truth(gt))
    if ap_detections is not None:
        ap_overall = evaluate(_to_predictions(ap_detections), _to_ground_truth(gt))
        overall.map50 = ap_overall.map50
        overall.map50_95 = ap_overall.map50_95

    per_class: dict[str, DetectionMetrics] = {}
    top_allowed = set(settings.classes) if settings.classes else None
    for label in sorted({g.label for g in gt}):
        if top_allowed is not None and label not in top_allowed:
            continue
        class_gt = [g for g in gt if g.label == label]
        class_det = [d for d in detections if d.label == label]
        class_ap = (
            [d for d in ap_detections if d.label == label]
            if ap_detections is not None
            else class_det
        )
        per_class[label] = evaluate(
            _to_predictions(class_det), _to_ground_truth(class_gt), classes=[label]
        )
        if ap_detections is not None:
            ap_class = evaluate(
                _to_predictions(class_ap), _to_ground_truth(class_gt), classes=[label]
            )
            per_class[label].map50 = ap_class.map50
            per_class[label].map50_95 = ap_class.map50_95

    by_camera: dict[str, list[GTRecord]] = {}
    for record in gt:
        by_camera.setdefault(record.camera or UNKNOWN_CAMERA, []).append(record)
    images_by_camera: dict[str, set[str]] = {}
    for camera, records in by_camera.items():
        images_by_camera[camera] = {r.image_id for r in records}
    known_images = {r.image_id for r in gt}

    cameras: dict[str, CameraGroup] = {}
    for camera, records in sorted(by_camera.items()):
        images = images_by_camera[camera]
        camera_detections = [d for d in detections if d.image_id in images]
        camera_ap = (
            [d for d in ap_detections if d.image_id in images]
            if ap_detections is not None
            else None
        )
        cameras[camera] = _group(
            camera,
            camera_detections,
            records,
            conf_threshold=threshold,
            iou_threshold=iou_threshold,
            ap_detections=camera_ap,
            allowed=set(settings.classes) if settings.classes else None,
        )

    notes: list[str] = []
    if notes_stage_fallback:
        notes.append(
            "no detections were supplied, so stage falls back to post_nms "
            "(the population predict() produces); the empty payload is not "
            "evidence about any population"
        )
    metadata_available = any(record.camera for record in gt)
    if not metadata_available:
        notes.append(
            "camera metadata absent: every ground truth was grouped under "
            f"{UNKNOWN_CAMERA!r}; per-camera numbers are not available for this "
            "dataset (see new_training/data/metadata.py)"
        )
    orphan_images = {d.image_id for d in detections} - known_images
    if orphan_images:
        notes.append(
            f"{len(orphan_images)} image(s) had detections but no ground truth; "
            "their false positives are counted in the overall metrics but in no "
            "camera group"
        )

    detected = [m.is_detected for m in details.matches]
    size_recall, size_counts = _size_recall(gt, detected)

    worst_camera: str | None = None
    if len(cameras) > 1:
        worst_camera = min(cameras, key=lambda name: _worst_key(cameras[name], worst_criterion))
    elif cameras:
        worst_camera = next(iter(cameras))

    return CameraReport(
        overall=overall,
        cameras=cameras,
        per_class=per_class,
        size_recall=size_recall,
        size_counts=size_counts,
        worst_camera=worst_camera,
        worst_criterion=worst_criterion,
        camera_metadata_available=metadata_available,
        stage=stage_name,
        settings=settings.to_dict(),
        conf_threshold=threshold,
        iou_threshold=iou_threshold,
        notes=notes,
    )


def camera_table(report: CameraReport) -> list[dict[str, Any]]:
    """Flat rows for a markdown/CSV table: one per camera, worst first."""
    rows = []
    for camera, group in report.cameras.items():
        rows.append(
            {
                "camera": camera,
                "gt": group.metrics.total_gt,
                "pred": group.metrics.total_pred,
                "precision": group.metrics.precision,
                "recall": group.metrics.recall,
                "f1": group.metrics.f1,
                "map50": group.metrics.map50,
                "map50_95": group.metrics.map50_95,
                "recall_delta": group.metrics.recall - report.overall.recall,
                "precision_delta": group.metrics.precision - report.overall.precision,
            }
        )
    rows.sort(key=lambda row: (row["recall"], row["f1"], row["camera"]))
    return rows


__all__ = [
    "CameraGroup",
    "CameraReport",
    "MEDIUM_MAX_AREA",
    "SIZE_BUCKETS",
    "SMALL_MAX_AREA",
    "camera_metrics",
    "camera_table",
    "size_bucket",
]
