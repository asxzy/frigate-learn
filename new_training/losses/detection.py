"""Adapter around Ultralytics' native detection loss.

This module deliberately reimplements nothing. It exists so that every other
loss term in the pipeline consumes the *same* target assignment the native loss
used, instead of inventing a second one — two assignments would let the KD and
FN terms optimise anchors the detector is not actually being trained on.

Verified call conventions on 8.4.220:

* ``criterion(preds_dict, batch)`` returns ``(loss * batch_size, items_dict)``.
  The multiplication is explicit in ``v8DetectionLoss.loss``; the per-image
  mean is therefore restored by dividing by ``B`` when a value is wanted for
  logging or for a term that must not scale with batch size.
* ``criterion.get_assigned_targets_and_loss(preds_dict, batch)`` returns
  ``((fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
  loss[box, cls, dfl], {box_loss, cls_loss, dfl_loss})`` where the loss tensor is
  **not** multiplied by batch size. Probed: ``loss * B`` from that path is
  bit-identical to the ``__call__`` result, which is what makes it safe to call
  the assignment path twice (once for the loss, once for the shared assignment)
  or to reuse one call for both.
* ``criterion.bbox_decode(anchor_points, pred_distri)`` returns **xyxy in anchor
  units**, so it must be multiplied by ``stride_tensor`` to reach input pixels.
  The native loss does exactly that before computing IoU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ..compat import require_ml

GAIN_KEYS = ("box", "cls", "dfl")


class CriterionError(RuntimeError):
    """The native criterion is not the verified shape or rejects the inputs."""


@dataclass
class Assignment:
    """The native assignment, plus the pieces needed to re-derive it cheaply.

    ``target_bboxes`` is broadcast to every anchor by the assigner (all anchors
    of one image see the same padded GT tensor), so per-GT queries must go
    through ``target_gt_idx`` rather than assuming a per-anchor GT.
    """

    fg_mask: torch.Tensor
    target_gt_idx: torch.Tensor
    target_bboxes: torch.Tensor
    anchor_points: torch.Tensor
    stride_tensor: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.fg_mask.shape[0])

    @property
    def num_anchors(self) -> int:
        return int(self.fg_mask.shape[1])

    def positives_per_gt(self, gt_boxes: torch.Tensor, mask_gt: torch.Tensor) -> torch.Tensor:
        """Count positive anchors assigned to each GT, shaped ``(B, max_gt)``."""
        counts = torch.zeros_like(mask_gt, dtype=torch.long)
        for image in range(self.batch_size):
            selected = self.fg_mask[image]
            if not bool(selected.any()):
                continue
            indices = self.target_gt_idx[image][selected]
            valid = indices >= 0
            if not bool(valid.any()):
                continue
            counts[image].scatter_add_(
                0,
                indices[valid].clamp_(max=counts.shape[1] - 1),
                torch.ones_like(indices[valid], dtype=torch.long),
            )
        return counts

    def anchor_ious(self, pred_bboxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
        """IoU of every predicted box against every GT box, shaped ``(B, A, G)``.

        ``pred_bboxes`` is in input pixels (already multiplied by the stride);
        ``gt_boxes`` is the padded pixel-space GT tensor from ``preprocess``.
        ``bbox_iou`` with ``xywh=False`` returns a trailing singleton dimension,
        which is squeezed here so callers index ``[image, anchor, gt]`` directly.
        """
        from ultralytics.utils.metrics import bbox_iou

        ious = bbox_iou(
            pred_bboxes.unsqueeze(2), gt_boxes.unsqueeze(1), xywh=False
        )
        return ious.squeeze(-1)


class NativeDetectionLoss:
    """The Ultralytics criterion, built once and reused for loss and assignment."""

    def __init__(
        self,
        model: Any,
        criterion: Any | None = None,
        *,
        class_mask: Any | None = None,
        positive_only: bool = False,
    ) -> None:
        require_ml()
        self.model = model
        self.criterion = criterion if criterion is not None else self._init(model)
        self._check_gains()
        self.class_mask = class_mask
        self.positive_only = bool(positive_only)
        if self.positive_only and class_mask is None:
            raise CriterionError(
                "positive_only requires a class mask: without one there is no "
                "trainable column set to decide which columns a sample supports, "
                "and every column would be treated as trainable"
            )
        if class_mask is not None:
            expected = self.nc
            if int(class_mask.numel()) != expected:
                raise CriterionError(
                    f"class mask has {int(class_mask.numel())} entries but the head "
                    f"has {expected} classes; a mask of the wrong width would "
                    "silently freeze the wrong columns"
                )

    @staticmethod
    def _init(model: Any) -> Any:
        args = getattr(model, "args", None)
        if args is None or isinstance(args, dict):
            raise CriterionError(
                "model.args must be an ultralytics config namespace before "
                "init_criterion(); build the model through "
                "new_training.models.model_factory.build_student, or call "
                "model_factory.cfg_namespace(model) and assign the result"
            )
        missing = [key for key in GAIN_KEYS if not hasattr(args, key)]
        if missing:
            raise CriterionError(
                f"model.args has no loss gains {missing}; the namespace was built "
                "with get_cfg(<dict>) instead of get_cfg(overrides=<dict>), which "
                "replaces the defaults instead of extending them"
            )
        return model.init_criterion()

    def _check_gains(self) -> None:
        hyp = getattr(self.criterion, "hyp", None)
        missing = [key for key in GAIN_KEYS if not hasattr(hyp, key)]
        if missing:
            raise CriterionError(
                f"criterion hyperparameters have no {missing}; the installed "
                "ultralytics build is not the verified 8.4.220 layout"
            )

    @property
    def device(self) -> torch.device:
        return torch.device(self.criterion.device)

    @property
    def nc(self) -> int:
        return int(self.criterion.nc)

    @property
    def reg_max(self) -> int:
        return int(self.criterion.reg_max)

    @property
    def stride(self) -> torch.Tensor:
        return self.criterion.stride

    def __call__(
        self, preds: dict[str, Any], batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return ``(loss, items)``.

        The native criterion returns a **3-vector** ``[box, cls, dfl]`` scaled by
        batch size, not a scalar — the Ultralytics trainer reduces it with
        ``loss.sum()`` right before ``backward``. This adapter performs that same
        reduction here so ``loss`` is a single scalar ready for one backward, and
        reports the per-term gains in ``items``.

        ``items`` comes from the criterion's own ``loss_names`` dict and is
        therefore *unscaled* by batch size — the criterion divides them by
        ``target_scores_sum`` and never multiplies by ``B``. So the returned scalar
        is ``B``-scaled while the logged components are not, which is exactly how
        the native trainer reports them: its own progress bar prints the unscaled
        items while the backward pass sees the sum.

        That asymmetry is the whole point of returning both. Comparing a scalar to
        an item, or scaling one without the other, re-balances the objective
        silently — the defect EXP-019 fixed for the masked path.
        """
        raw = self.parse(preds)
        if self.class_mask is not None:
            return self._masked_loss(raw, batch)
        loss, items = self.criterion(raw, batch)
        if not torch.is_tensor(loss):
            raise CriterionError(
                f"the native criterion returned {type(loss).__name__} instead of a "
                f"loss tensor"
            )
        if loss.ndim > 0:
            loss = loss.sum()
        return loss, dict(items)

    def parse(self, preds: dict[str, Any]) -> dict[str, Any]:
        """Accept either the raw dict or the eval-mode tuple."""
        return self.criterion.parse_output(preds)

    def assign(
        self, preds: dict[str, Any], batch: dict[str, Any]
    ) -> tuple[Assignment, torch.Tensor, dict[str, torch.Tensor]]:
        """Return the native assignment and the *unscaled* per-image loss.

        The returned loss tensor is ``loss[box, cls, dfl]`` before the batch-size
        multiplication, i.e. the value the native ``loss`` method multiplies.
        Callers that only need the assignment should ignore it.
        """
        result = self.criterion.get_assigned_targets_and_loss(self.parse(preds), batch)
        if not isinstance(result, tuple) or len(result) < 3:
            raise CriterionError(
                "get_assigned_targets_and_loss did not return (assignment, loss, "
                f"items); got {type(result).__name__}"
            )
        assignment_tuple, loss, items = result[0], result[1], result[2]
        if len(assignment_tuple) < 5:
            raise CriterionError(
                "the assignment tuple has fewer than 5 entries: "
                f"{len(assignment_tuple)}"
            )
        assignment = Assignment(
            fg_mask=assignment_tuple[0],
            target_gt_idx=assignment_tuple[1],
            target_bboxes=assignment_tuple[2],
            anchor_points=assignment_tuple[3],
            stride_tensor=assignment_tuple[4],
        )
        return assignment, loss, dict(items)

    def _masked_loss(
        self, raw: dict[str, Any], batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the native loss with the class term restricted to trainable columns.

        This is a faithful replication of ``v8DetectionLoss.get_assigned_targets_and_loss``
        (verified against the installed 8.4.220 source) with exactly one change: the
        class term goes through :func:`mask_cls_loss` instead of
        ``bce_loss.sum() / target_scores_sum``. Everything else — anchor generation,
        target preprocessing, the assigner call, the bbox loss, and the three gains —
        is the native sequence, so the box and DFL terms are numerically identical to
        an unmasked run.

        Replication rather than post-editing the native result is deliberate. The
        native class loss is ``bce_loss.sum() / target_scores_sum``: the frozen
        columns' BCE is already *inside* that sum, and their targets are already
        inside that denominator. Scaling or subtracting after the fact cannot remove
        gradient that was already added to the graph. The only correct place to
        intervene is before the sum.

        The final ``* batch_size`` is the one place this function must *not* mirror
        ``get_assigned_targets_and_loss``, because that helper is not what the native
        path returns: ``v8DetectionLoss.loss`` multiplies the helper's result by the
        batch size, and ``v8DetectionLoss.__call__`` returns that product. Dropping
        it makes the detection term ``1/B`` of its documented value, which silently
        multiplies every regulariser by ``B`` relative to ``L_det`` and shrinks the
        detection gradient by ``B`` — measured as a gradient ratio of exactly ``4.00``
        at ``B=4`` and ``16.00`` at ``B=16`` (EXP-019). The all-ones-mask test in
        ``compatibility/test_mask_parity.py`` pins this: an all-ones mask must be
        bit-identical to the native path at every batch size.
        """
        from .class_space import mask_cls_loss, mask_cls_loss_supported
        from ultralytics.utils.tal import make_anchors

        criterion = self.criterion
        loss = torch.zeros(3, device=criterion.device)
        pred_distri = raw["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = raw["scores"].permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = make_anchors(raw["feats"], criterion.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = int(pred_scores.shape[0])
        imgsz = (
            torch.tensor(raw["feats"][0].shape[2:], device=criterion.device, dtype=dtype)
            * criterion.stride[0]
        )

        targets = torch.cat(
            (
                batch["batch_idx"].view(-1, 1),
                batch["cls"].view(-1, 1),
                batch["bboxes"],
            ),
            1,
        )
        processed = criterion.preprocess(
            targets.to(criterion.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]]
        )
        gt_labels, gt_bboxes = processed.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = criterion.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, _ = criterion.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = target_scores.sum().clamp_(min=1)

        bce_loss = criterion.bce(pred_scores, target_scores.to(dtype))
        if getattr(criterion, "class_weights", None) is not None:
            bce_loss = bce_loss * criterion.class_weights
        if self.positive_only:
            supported = self.sample_support(batch, batch_size, dtype=dtype)
            loss[1] = mask_cls_loss_supported(
                bce_loss, target_scores, self.class_mask, supported
            )
        else:
            loss[1] = mask_cls_loss(bce_loss, target_scores, self.class_mask)

        loss[0], loss[2] = criterion.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        loss[0] *= criterion.hyp.box
        loss[1] *= criterion.hyp.cls
        loss[2] *= criterion.hyp.dfl
        items = dict(zip(criterion.loss_names, loss.detach()))
        return loss.sum() * batch_size, items

    def sample_support(
        self, batch: dict[str, Any], batch_size: int, *, dtype: Any = None
    ) -> Any:
        """``(batch, nc)`` flags: 1 where the sample contains that class.

        Derived from ``batch["cls"]`` and ``batch["batch_idx"]``, the same tensors
        the assigner consumes, so the flag cannot disagree with the supervision
        actually applied. Background images (no objects at all) support nothing and
        contribute no class gradient — which is the whole point: their only possible
        contribution is "none of these classes are present", and for a class with
        no positives anywhere that statement is false.
        """
        import torch

        nc = self.nc
        flags = torch.zeros(
            int(batch_size), nc, dtype=dtype or torch.float32, device=self.criterion.device
        )
        cls = batch.get("cls")
        idx = batch.get("batch_idx")
        if cls is None or idx is None or int(cls.numel()) == 0:
            return flags
        labels = cls.view(-1).long().to(flags.device)
        images = idx.view(-1).long().to(flags.device)
        valid = (labels >= 0) & (labels < nc) & (images >= 0) & (images < int(batch_size))
        flags[images[valid], labels[valid]] = 1.0
        return flags

    def decode_boxes(
        self, pred_distri: torch.Tensor, anchor_points: torch.Tensor, stride: torch.Tensor
    ) -> torch.Tensor:
        """Decode raw box distances to pixel-space xyxy.

        ``bbox_decode`` returns xyxy in anchor units, so the stride multiply is
        required; without it the boxes are wrong by a factor of 8/16/32 per level
        and any IoU-based term silently compares incomparable geometry.
        """
        decoded = self.criterion.bbox_decode(anchor_points, pred_distri)
        return decoded * stride

    def preprocess_targets(
        self, batch: dict[str, Any], *, batch_size: int, imgsz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(gt_labels, gt_bboxes, mask_gt)`` in pixel space.

        Mirrors the first half of ``get_assigned_targets_and_loss`` so terms that
        need GT geometry (FN auxiliary) see the exact tensors the assigner saw,
        including its padding convention.
        """
        targets = torch.cat(
            (
                batch["batch_idx"].view(-1, 1),
                batch["cls"].view(-1, 1),
                batch["bboxes"],
            ),
            1,
        )
        processed = self.criterion.preprocess(
            targets.to(self.criterion.device),
            batch_size,
            scale_tensor=imgsz[[1, 0, 1, 0]],
        )
        gt_labels, gt_bboxes = processed.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        return gt_labels, gt_bboxes, mask_gt

    def image_size(self, preds: dict[str, Any]) -> torch.Tensor:
        """Input size implied by the feature maps, as the native loss derives it."""
        feats = self.parse(preds)["feats"]
        return torch.tensor(
            feats[0].shape[2:],
            device=self.criterion.device,
            dtype=torch.float32,
        ) * self.criterion.stride[0]


def raw_batch_size(preds: dict[str, Any]) -> int:
    boxes = preds["boxes"] if isinstance(preds, dict) else preds[1]["boxes"]
    return int(boxes.shape[0])


def resolve_criterion(obj: Any) -> Any:
    """Return the raw Ultralytics criterion from an adapter or the criterion itself.

    ``LossContext.criterion`` is specified as the ``v8DetectionLoss`` instance, but
    the trainer naturally holds the :class:`NativeDetectionLoss` adapter. Terms
    accept either so that a caller cannot wire the wrong one by accident and get an
    ``AttributeError`` halfway through a batch.
    """
    if obj is None:
        return None
    inner = getattr(obj, "criterion", None)
    if inner is not None and hasattr(inner, "bbox_decode"):
        return inner
    if hasattr(obj, "bbox_decode"):
        return obj
    raise CriterionError(
        f"{type(obj).__name__} is neither a v8DetectionLoss nor a "
        f"NativeDetectionLoss adapter"
    )


def as_adapter(obj: Any) -> "NativeDetectionLoss":
    """Return something exposing the :class:`NativeDetectionLoss` query surface.

    Duck-typed on purpose: the FN term only needs ``assign``, ``image_size``,
    ``preprocess_targets``, ``decode_boxes`` and ``criterion``. Requiring the exact
    class would make the term untestable without a real model and would couple it
    to an implementation detail rather than to the contract it uses.
    """
    if isinstance(obj, NativeDetectionLoss):
        return obj
    if obj is None:
        raise CriterionError("no detection loss was supplied")
    required = ("assign", "image_size", "preprocess_targets", "decode_boxes")
    if all(hasattr(obj, name) for name in required):
        return obj
    if hasattr(obj, "bbox_decode") and hasattr(obj, "get_assigned_targets_and_loss"):
        return NativeDetectionLoss(model=None, criterion=obj)
    raise CriterionError(
        f"{type(obj).__name__} exposes neither the NativeDetectionLoss query "
        f"surface ({', '.join(required)}) nor a v8DetectionLoss"
    )


__all__ = [
    "Assignment",
    "CriterionError",
    "GAIN_KEYS",
    "NativeDetectionLoss",
    "raw_batch_size",
]
