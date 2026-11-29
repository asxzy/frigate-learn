"""The FN auxiliary term must not touch a class column the mask freezes.

`fn_auxiliary` is off by default, but when it is on it raises the score of a
ground-truth class at anchors near that box. It reads exactly one class column —
the GT's own — so it looks structurally safe. It is safe *only if* that column is
trainable. Nothing enforced that before these tests: a dataset whose labels used
a class the `coco80` mask froze (a label-space mismatch, which is easy to
produce) would have the FN term quietly pushing a frozen column's score up,
re-opening the hole the mask exists to close (EXP-015/EXP-016).

So the term now refuses that case loudly, and these tests are what make the
refusal real. They use a stub detection adapter rather than a model because the
condition under test is about *which column is frozen*, not about real
predictions; a stub lets the test name the exact situation instead of hoping a
random batch produces it.

The stub is deliberately minimal: `as_adapter` duck-types on
``assign``/``image_size``/``preprocess_targets``/``decode_boxes``, so a
four-method object is the whole contract the term depends on.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from new_training.losses.class_space import build_mask
from new_training.losses.fn_auxiliary import FnAuxiliaryLoss, FnAuxShapeError

NC = 80
TRAINABLE = [0, 1]


class _Assignment:
    """Every anchor is an IoU candidate and none is assigned."""

    def __init__(self, anchors: int = 4) -> None:
        self.fg_mask = torch.zeros(1, anchors, dtype=torch.bool)
        self.target_gt_idx = torch.zeros(1, anchors, dtype=torch.long)
        self.anchor_points = torch.arange(anchors, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
        self.stride_tensor = torch.ones(anchors, 1)

    def anchor_ious(self, pred_boxes, gt_boxes):
        return torch.ones(1, self.fg_mask.shape[1], 1)


class _StubDetection:
    """The four-method surface `as_adapter` accepts, with a chosen GT class."""

    def __init__(self, class_id: int, mask) -> None:
        self.class_id = class_id
        self.class_mask = mask
        self.assignment = _Assignment()

    def assign(self, preds, batch):
        return self.assignment, None, None

    def image_size(self, preds):
        return torch.tensor([320.0, 320.0])

    def preprocess_targets(self, batch, *, batch_size, imgsz):
        labels = torch.tensor([[[float(self.class_id)]]])
        boxes = torch.tensor([[[10.0, 10.0, 50.0, 50.0]]])
        mask_gt = torch.tensor([[[1.0]]])
        return labels, boxes, mask_gt

    def decode_boxes(self, pred_distri, anchor_points, stride):
        return torch.zeros(1, 4, 4)


def _preds(anchors: int = 4) -> dict:
    return {
        "scores": torch.zeros(1, NC, anchors),
        "boxes": torch.zeros(1, 64, anchors),
        "feats": [],
    }


def _batch() -> dict:
    return {
        "cls": torch.tensor([[0.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        "batch_idx": torch.tensor([0.0]),
    }


def _loss(mask, class_id: int) -> tuple[FnAuxiliaryLoss, _StubDetection]:
    detection = _StubDetection(class_id, mask)
    return FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=detection), detection


def test_a_trainable_gt_class_is_accepted():
    """The guard must not refuse the normal case."""
    loss, detection = _loss(build_mask(TRAINABLE, NC), class_id=1)
    value, counts = loss.compute(_preds(), _batch(), detection)
    assert counts.eligible == 1, (
        "the stub was supposed to produce one eligible GT; if eligible is 0 the "
        "refusal test below is vacuous because the code path never ran"
    )
    assert torch.isfinite(value)


def test_a_frozen_gt_class_is_refused():
    """Class 5 is not in the mask, so the FN term must refuse rather than leak."""
    loss, detection = _loss(build_mask(TRAINABLE, NC), class_id=5)
    with pytest.raises(FnAuxShapeError) as caught:
        loss.compute(_preds(), _batch(), detection)
    message = str(caught.value)
    assert "frozen" in message.lower(), (
        f"the refusal did not explain that the column is frozen: {message!r}"
    )
    assert "5" in message, (
        f"the refusal did not name the offending class: {message!r}"
    )


def test_no_mask_accepts_every_class():
    """With no mask (subset mode) every column is trainable, so nothing is refused."""
    loss, detection = _loss(None, class_id=5)
    value, counts = loss.compute(_preds(), _batch(), detection)
    assert counts.eligible == 1
    assert torch.isfinite(value)
