"""Composite loss: one backward, every term accounted for separately.

Composition
-----------
``total = detection + kd + l2_sp + fn``, where the detection addend is the
Ultralytics criterion output unchanged (already scaled by batch size, exactly as
the native trainer does it) and each optional addend is returned by its own term
already carrying its configured weight. Weights live in exactly one place per
term — ``DistillationLoss.config``, ``L2SP.weight``, ``FnAuxiliaryLoss.weight`` —
so there is no second multiplication to keep in sync.

Invariants the class enforces
-----------------------------
* **Disabled means absent, not zero.** A disabled term is never constructed and
  never called, so it costs no compute and cannot contribute a gradient by
  accident. Its logged value is a literal ``0.0`` and its weight is ``0.0``.
* **A single backward.** ``total`` is one tensor with one graph. No term performs
  its own backward, and the composite never detaches ``total``.
* **Enabled KD without a teacher raises** instead of silently degrading to a
  plain fine-tune. That is the difference between "distillation ran" and
  "distillation was configured", and the run manifest must not be able to claim
  the former when the latter happened.
* **Components are detached** for logging, so the trainer can read them without
  keeping the graph alive.

Detection scaling deserves one note. The native criterion returns a 3-vector
``[box, cls, dfl]`` scaled by ``B``; :class:`NativeDetectionLoss` sums it into the
scalar Ultralytics' own trainer would backward, so ``total`` is a scalar with the
verified magnitude. The criterion's ``items`` dict is already a per-image mean
(its denominators are ``target_scores_sum``, never ``B``), so the logged
components are those values unchanged — they are directly comparable between a
batch of 2 and a batch of 16.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from ..interfaces import LossContext, LossOutput
from .detection import NativeDetectionLoss
from .distillation import DistillationLoss
from .fn_auxiliary import FnAuxiliaryLoss
from .l2_sp import L2SP


class CompositeLossError(RuntimeError):
    """The configured loss composition cannot be assembled."""


class CompositeLoss:
    """Assemble the native detection loss with the optional regularisers."""

    def __init__(
        self,
        detection: NativeDetectionLoss,
        *,
        student: Any,
        distillation: DistillationLoss | None = None,
        l2_sp: L2SP | None = None,
        fn_auxiliary: FnAuxiliaryLoss | None = None,
    ) -> None:
        self.detection = detection
        self.student = student
        self.distillation = distillation
        self.l2_sp = l2_sp
        self.fn_auxiliary = fn_auxiliary
        if self.distillation is not None:
            config = self.distillation.config
            if not (config.cls_weight or config.obj_weight or config.box_weight):
                raise CompositeLossError(
                    "distillation is enabled with all three weights at zero; "
                    "disable it instead of paying for a teacher forward"
                )

    @classmethod
    def build(
        cls,
        detection: NativeDetectionLoss,
        *,
        student: Any,
        distillation_config: Any | None = None,
        l2_sp_config: Any | None = None,
        fn_config: Any | None = None,
        teacher_available: bool = False,
        l2_sp_reference: Mapping[str, torch.Tensor] | None = None,
        score_threshold: float | None = None,
        box_threshold: float | None = None,
    ) -> "CompositeLoss":
        """Build from config objects, honouring every ``enabled`` flag.

        ``teacher_available`` is passed in rather than inferred from a teacher
        object so the "enabled but absent" case raises here, before a single batch
        is read, instead of on the first forward.
        """
        distillation: DistillationLoss | None = None
        if distillation_config is not None and getattr(
            distillation_config, "enabled", False
        ):
            if not teacher_available:
                raise CompositeLossError(
                    "new_training.distillation.enabled is true but no teacher was "
                    "built; either provide the teacher weights or set "
                    "distillation.enabled: false"
                )
            extra: dict[str, float] = {}
            if score_threshold is None:
                score_threshold = getattr(distillation_config, "score_threshold", None)
            if box_threshold is None:
                box_threshold = getattr(distillation_config, "box_threshold", None)
            if score_threshold is not None:
                extra["score_threshold"] = float(score_threshold)
            if box_threshold is not None:
                extra["box_threshold"] = float(box_threshold)
            distillation = DistillationLoss(
                distillation_config,
                criterion=detection.criterion,
                class_mask=getattr(detection, "class_mask", None),
                **extra,
            )

        l2_sp: L2SP | None = None
        if l2_sp_config is not None and getattr(l2_sp_config, "enabled", False):
            weight = float(getattr(l2_sp_config, "weight", 0.0))
            if weight > 0:
                model = getattr(student, "model", student)
                l2_sp = L2SP(
                    model,
                    weight=weight,
                    reference=l2_sp_reference,
                    include=getattr(l2_sp_config, "include", None),
                    exclude=getattr(l2_sp_config, "exclude", None),
                )

        fn_auxiliary: FnAuxiliaryLoss | None = None
        if fn_config is not None and getattr(fn_config, "enabled", False):
            weight = float(getattr(fn_config, "weight", 0.0))
            if weight > 0:
                fn_auxiliary = FnAuxiliaryLoss(
                    weight=weight,
                    pos_iou=float(getattr(fn_config, "pos_iou", 0.5)),
                    detection=detection,
                )

        return cls(
            detection,
            student=student,
            distillation=distillation,
            l2_sp=l2_sp,
            fn_auxiliary=fn_auxiliary,
        )

    @property
    def active(self) -> dict[str, bool]:
        return {
            "detection": True,
            "distillation": self.distillation is not None,
            "l2_sp": self.l2_sp is not None,
            "fn_auxiliary": self.fn_auxiliary is not None,
        }

    def describe(self) -> dict[str, Any]:
        """Manifest-ready description of the active terms and effective weights."""
        weights: dict[str, float] = {"detection": 1.0}
        details: dict[str, Any] = {"detection": {"name": "detection"}}
        if self.distillation is not None:
            config = self.distillation.config
            weights["kd_cls"] = float(config.cls_weight)
            weights["kd_obj"] = float(config.obj_weight)
            weights["kd_box"] = float(config.box_weight)
            details["distillation"] = self.distillation.describe()
        else:
            weights.update({"kd_cls": 0.0, "kd_obj": 0.0, "kd_box": 0.0})
        if self.l2_sp is not None:
            weights["l2_sp"] = self.l2_sp.weight
            details["l2_sp"] = self.l2_sp.describe()
        else:
            weights["l2_sp"] = 0.0
        if self.fn_auxiliary is not None:
            weights["fn_aux"] = self.fn_auxiliary.weight
            details["fn_auxiliary"] = self.fn_auxiliary.describe()
        else:
            weights["fn_aux"] = 0.0
        return {"active": self.active, "weights": weights, "terms": details}

    def __call__(self, ctx: LossContext) -> LossOutput:
        total, components, weights = self._compute(ctx)
        return LossOutput(
            total=total,
            components={key: _as_float(value) for key, value in components.items()},
            weights=weights,
        )

    def compute_tensor(
        self, ctx: LossContext
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, float]]:
        """Return the live total tensor plus detached components and weights."""
        return self._compute(ctx)

    def _compute(
        self, ctx: LossContext
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, float]]:
        detection_loss, detection_items = self.detection(ctx.preds, ctx.batch)

        components: dict[str, torch.Tensor] = {
            key: value.detach() for key, value in detection_items.items()
        }
        weights: dict[str, float] = {
            "detection": 1.0,
            "kd_cls": 0.0,
            "kd_obj": 0.0,
            "kd_box": 0.0,
            "l2_sp": 0.0,
            "fn_aux": 0.0,
        }
        total = detection_loss

        if self.distillation is not None:
            kd_total, kd_components = self.distillation(ctx)
            total = total + kd_total
            components.update(kd_components)
            config = self.distillation.config
            weights.update(
                {
                    "kd_cls": float(config.cls_weight),
                    "kd_obj": float(config.obj_weight),
                    "kd_box": float(config.box_weight),
                }
            )

        if self.l2_sp is not None:
            sp_value, sp_components = self.l2_sp(ctx)
            total = total + sp_value
            components.update(sp_components)
            weights["l2_sp"] = self.l2_sp.weight

        if self.fn_auxiliary is not None:
            fn_value, fn_components = self.fn_auxiliary(ctx)
            total = total + fn_value
            components.update(fn_components)
            weights["fn_aux"] = self.fn_auxiliary.weight

        return total, components, weights


def _as_float(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach())
    return float(value)


__all__ = ["CompositeLoss", "CompositeLossError"]
