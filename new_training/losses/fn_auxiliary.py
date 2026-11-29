"""Optional false-negative-aware auxiliary loss, computed on the native assignment.

Default: **disabled**. It is an experiment, not part of the baseline recipe.

The problem it targets
----------------------
The native loss is anchor-positive driven: it is computed over anchors the
assigner selected, and a ground-truth box that receives no positive anchor
contributes nothing at all. In a fine-tune on a small, camera-specific dataset
that is exactly the failure worth attacking — the detector has learned that
"this camera never shows a `cat`" and produces no candidate there, so the
gradient has no reason to change its mind.

What it does *not* do
---------------------
It does not use post-NMS output, and it does not invent a second assignment.
Everything here reads the assigner's own tensors (``fg_mask``, ``target_gt_idx``,
the padded GT tensor, ``anchor_points``, ``stride_tensor``), so it sees the same
anchors the native loss sees, at the same resolution, with no threshold that
belongs to inference. When the composite loss already computed the assignment for
the detection term it is passed in rather than recomputed.

The three GT states, distinguished explicitly
---------------------------------------------
For each valid GT (``mask_gt`` true):

1. **Assigned.** At least one anchor was selected as a positive for it. The native
   loss already optimises those anchors, so this loss contributes **nothing** —
   otherwise it would double count and silently raise the effective learning rate
   on the easiest objects.
2. **Candidate exists, confidence suppressed.** No positive anchor was assigned,
   but at least one anchor's predicted box has ``IoU >= pos_iou`` with the GT. The
   detector *can* localise the object; it just did not commit to it. These are the
   only GTs that receive a gradient, and the penalty is

       ``-mean(log(s_i^+ + eps))``

   with ``s_i^+`` the maximum sigmoid score in the GT's own class column over its
   eligible anchors. Maximising that score is the direct fix for "candidate
   present, confidence too low".
3. **No reachable anchor.** No anchor's box reaches ``pos_iou`` at all. The
   current assignment geometry cannot express this GT, so no anchor score can fix
   it — the object lies outside what the anchor grid can represent at this
   ``imgsz``. These GTs are **counted and skipped**, never folded into case 2.
   Treating them as low-confidence would push scores up on anchors that do not
   localise the object, which teaches confident false positives. The count is
   returned so the trainer can report how often the assignment geometry, rather
   than the classifier, is the bottleneck.

Why a score-only penalty is safe
--------------------------------
The gradient flows only into ``scores`` (through ``sigmoid``), never into box
regression. Box quality is what the native ``box``/``dfl`` losses optimise;
adding a second, differently-normalised box gradient from a term that fires only
on failures would make the effective box learning rate data-dependent in a way
the native loss was not tuned for.

An empty batch (every GT assigned) yields a term that is exactly ``0.0`` but still
connected to ``scores``, so a composite backward never sees a graph without the
student in it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .detection import Assignment

SCORE_EPS = 1e-6


class FnAuxShapeError(ValueError):
    """The FN auxiliary term cannot interpret the assignment it was given."""


@dataclass
class FnAuxCounts:
    """Per-batch bookkeeping, returned alongside the loss value."""

    total_gt: int = 0
    assigned: int = 0
    eligible: int = 0
    unreachable: int = 0
    per_class_eligible: dict[int, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, int]:
        return {
            "fn_total_gt": self.total_gt,
            "fn_assigned": self.assigned,
            "fn_eligible": self.eligible,
            "fn_unreachable": self.unreachable,
        }


class FnAuxiliaryLoss:
    """Penalise GTs whose localisable candidate was never assigned a positive."""

    name = "fn_auxiliary"

    def __init__(
        self,
        *,
        weight: float = 0.1,
        pos_iou: float = 0.5,
        detection: Any | None = None,
    ) -> None:
        if weight < 0:
            raise ValueError(f"fn_auxiliary weight must be >= 0, got {weight!r}")
        if not 0.0 < pos_iou <= 1.0:
            raise ValueError(f"pos_iou must be in (0, 1], got {pos_iou!r}")
        self.weight = float(weight)
        self.pos_iou = float(pos_iou)
        self.detection = detection
        self.enabled = True

    def __call__(self, ctx: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        detection = getattr(ctx, "criterion", None) or self.detection
        if detection is None:
            raise FnAuxShapeError(
                "fn_auxiliary needs the native detection adapter to reproduce the "
                "assignment"
            )
        value, counts = self.compute(ctx.preds, ctx.batch, detection)
        return self.weight * value, {
            "fn_aux": value.detach(),
            **{
                key: torch.as_tensor(float(number), device=value.device)
                for key, number in counts.as_dict().items()
            },
        }

    def compute(
        self,
        preds: dict[str, Any],
        batch: dict[str, Any],
        detection: Any,
        *,
        assignment: Assignment | None = None,
    ) -> tuple[torch.Tensor, FnAuxCounts]:
        """Return ``(unweighted_loss, counts)``; the loss is 0.0 when nothing applies."""
        from .detection import as_adapter

        detection = as_adapter(detection)
        scores = preds["scores"]
        batch_size = int(scores.shape[0])
        if assignment is None:
            assignment, _, _ = detection.assign(preds, batch)

        imgsz = detection.image_size(preds)
        gt_labels, gt_boxes, mask_gt = detection.preprocess_targets(
            batch, batch_size=batch_size, imgsz=imgsz
        )

        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_boxes = detection.decode_boxes(
            pred_distri, assignment.anchor_points, assignment.stride_tensor
        )
        ious = assignment.anchor_ious(pred_boxes, gt_boxes)
        if ious.shape[0] != batch_size or ious.shape[2] != gt_boxes.shape[1]:
            raise FnAuxShapeError(
                f"IoU tensor has shape {tuple(ious.shape)} but expected "
                f"({batch_size}, anchors, {gt_boxes.shape[1]})"
            )

        probs = scores.sigmoid()
        counts = FnAuxCounts()
        penalties: list[torch.Tensor] = []

        for image in range(batch_size):
            for gt_index in range(gt_boxes.shape[1]):
                if not bool(mask_gt[image, gt_index, 0]):
                    continue
                counts.total_gt += 1
                positives = assignment.fg_mask[image] & (
                    assignment.target_gt_idx[image] == gt_index
                )
                if bool(positives.any()):
                    counts.assigned += 1
                    continue
                candidates = ious[image, :, gt_index] >= self.pos_iou
                if not bool(candidates.any()):
                    counts.unreachable += 1
                    continue
                counts.eligible += 1
                class_index = int(gt_labels[image, gt_index, 0].item())
                if not 0 <= class_index < probs.shape[1]:
                    raise FnAuxShapeError(
                        f"GT class index {class_index} is outside the model's "
                        f"{probs.shape[1]} classes"
                    )
                class_mask = getattr(detection, "class_mask", None)
                if class_mask is not None and float(class_mask.view(-1)[class_index]) == 0.0:
                    raise FnAuxShapeError(
                        f"a ground-truth box is labelled class {class_index}, which "
                        "the class-space mask freezes. The FN term would push that "
                        "frozen column's score up, re-opening the hole the mask "
                        "closes (EXP-015/EXP-016). Either the dataset's class space "
                        "and label_space disagree, or the mask is wrong."
                    )
                counts.per_class_eligible[class_index] = (
                    counts.per_class_eligible.get(class_index, 0) + 1
                )
                best = probs[image, class_index][candidates].max()
                penalties.append(-torch.log(best + SCORE_EPS))

        if not penalties:
            return scores.sum() * 0.0, counts
        return torch.stack(penalties).mean(), counts

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weight": self.weight,
            "pos_iou": self.pos_iou,
        }


__all__ = ["FnAuxCounts", "FnAuxShapeError", "FnAuxiliaryLoss"]
