"""Loss terms: the native detection loss plus optional regularisers.

Every term here operates on raw detection-head outputs and the native assignment,
never on post-NMS results. The composite assembles them into one tensor so the
trainer performs exactly one backward per step.
"""

from __future__ import annotations

from .composite import CompositeLoss, CompositeLossError
from .detection import Assignment, CriterionError, NativeDetectionLoss
from .distillation import (
    DEFAULT_BOX_THRESHOLD,
    DEFAULT_SCORE_THRESHOLD,
    DistillationLoss,
    DistillationShapeError,
    objectness_proxy,
    objectness_proxy_logit,
)
from .fn_auxiliary import FnAuxCounts, FnAuxiliaryLoss, FnAuxShapeError
from .l2_sp import L2SP, L2SPSelectionError

__all__ = [
    "DEFAULT_BOX_THRESHOLD",
    "DEFAULT_SCORE_THRESHOLD",
    "Assignment",
    "CompositeLoss",
    "CompositeLossError",
    "CriterionError",
    "DistillationLoss",
    "DistillationShapeError",
    "FnAuxCounts",
    "FnAuxShapeError",
    "FnAuxiliaryLoss",
    "L2SP",
    "L2SPSelectionError",
    "NativeDetectionLoss",
    "objectness_proxy",
    "objectness_proxy_logit",
]
