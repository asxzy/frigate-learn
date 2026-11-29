"""Evaluation and diagnostics for the independent training pipeline.

What lives here
---------------
``validator``
    Ultralytics ``DetectionValidator`` wrapped into a normalised payload
    (``post_nms`` stage). The reference P/R/mAP numbers, and the only module
    that touches Ultralytics at import time.

``gt_matching``
    The core: GT-centric matching into the five-category FN taxonomy, one-to-one
    greedy assignment, and pre-NMS candidate decoding from raw head outputs.

``camera_metrics``
    Per-camera / per-class / per-size breakdown plus the worst camera.

``false_negatives``
    Category counts, TP/FP confidence histograms, matched-IoU histogram, the
    recall-vs-confidence curve (information only) and the worst FN images.

``comparison``
    Original-vs-student acceptance report with an explicit verdict policy and a
    mandatory precision/recall tradeoff disclosure.

``holdout``
    Leave-one-camera-out selection and reporting, kept explicitly distinct from
    the train/val/test split protocol and from full-data training.

Shared metric primitives
------------------------
COCO-style metrics (``evaluate``), ``iou`` and ``box_area`` are **not**
reimplemented here: they come from ``frigate_learn.evaluation.metrics``, the
repo's audited detector-agnostic module (listed in
``new_training.SHARED_DEPENDENCIES``). A second COCO implementation would drift
from the one the deployment gate already consumes.

Stage discipline
----------------
Every payload carries ``stage`` (``pre_nms`` | ``post_nms``) plus the
``EvaluationSettings`` that produced it. Pre-NMS candidates and post-NMS
detections are different populations: a number without its stage is not
comparable to anything, and ``match`` refuses to mix them.

Threshold discipline
--------------------
The deployment confidence threshold is an *input* everywhere in this package.
It is never tuned, never optimised over, and never silently replaced by the
best point on a curve. Curves are diagnostics; the headline number is always the
one measured at the threshold the model will run at.

Torch-free import
-----------------
Only ``validator`` (lazily) and ``gt_matching.candidates_from_raw`` /
``decode_boxes`` (lazily, inside the function) need torch. Importing this
package, running ``match``, ``camera_metrics``, ``false_negative_report``,
``compare_evaluations`` and ``select_holdout`` works on a collection-only
install.
"""

from __future__ import annotations

from .camera_metrics import (
    CameraGroup,
    CameraReport,
    camera_metrics,
    camera_table,
    size_bucket,
)
from .comparison import (
    ACCEPT,
    INCOMPARABLE,
    REJECT,
    TRADEOFF,
    ComparisonPolicy,
    ComparisonReport,
    MetricDelta,
    build_payload,
    compare_evaluations,
)
from .false_negatives import (
    CONFIDENCE_BIN_EDGES,
    IOU_BIN_EDGES,
    FnReport,
    category_table,
    false_negative_report,
    histogram,
)
from .gt_matching import (
    CATEGORY_SEVERITY,
    DECODE_NOTES,
    DEFAULT_LOCALIZATION_FLOOR,
    STAGE_NOTES,
    GTMatch,
    MatchDetails,
    candidates_from_raw,
    decode_boxes,
    match,
    match_detailed,
)
from .holdout import (
    FULL_DATA,
    LEAVE_ONE_CAMERA_OUT,
    MODE_DESCRIPTIONS,
    SPLIT_EVALUATION,
    HoldoutReport,
    HoldoutSelection,
    evaluate_holdout,
    materialize_holdout,
    mode_summary,
    select_holdout,
)
from .validator import per_class_table, validate

__all__ = [
    "ACCEPT",
    "CATEGORY_SEVERITY",
    "CONFIDENCE_BIN_EDGES",
    "CameraGroup",
    "CameraReport",
    "ComparisonPolicy",
    "ComparisonReport",
    "DECODE_NOTES",
    "DEFAULT_LOCALIZATION_FLOOR",
    "FULL_DATA",
    "FnReport",
    "GTMatch",
    "HoldoutReport",
    "HoldoutSelection",
    "INCOMPARABLE",
    "IOU_BIN_EDGES",
    "LEAVE_ONE_CAMERA_OUT",
    "MODE_DESCRIPTIONS",
    "MatchDetails",
    "MetricDelta",
    "REJECT",
    "SPLIT_EVALUATION",
    "STAGE_NOTES",
    "TRADEOFF",
    "build_payload",
    "camera_metrics",
    "camera_table",
    "candidates_from_raw",
    "category_table",
    "compare_evaluations",
    "decode_boxes",
    "evaluate_holdout",
    "false_negative_report",
    "histogram",
    "match",
    "match_detailed",
    "materialize_holdout",
    "mode_summary",
    "per_class_table",
    "select_holdout",
    "size_bucket",
    "validate",
]
