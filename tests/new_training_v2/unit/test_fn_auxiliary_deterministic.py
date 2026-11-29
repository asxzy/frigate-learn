"""Deterministic tests of the FN auxiliary loss over a synthetic assignment.

These complement ``test_fn_auxiliary.py``: they construct the ``Assignment``
directly so the three GT states (assigned / candidate-suppressed / unreachable)
are each exercised on purpose rather than depending on what the task-aligned
assigner happens to do with a random initialisation. The real assigner is still
exercised there for the "assigned" path and for shape agreement.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from new_training.losses.detection import Assignment, NativeDetectionLoss  # noqa: E402
from new_training.losses.fn_auxiliary import FnAuxiliaryLoss  # noqa: E402

NC = 2
ANCHORS = 4


class StubDetection:
    """Minimal stand-in for ``NativeDetectionLoss`` over a hand-built assignment.

    Provides exactly the surface ``FnAuxiliaryLoss.compute`` uses, with geometry
    chosen so IoU against each GT is known by construction:

    * anchor 0 box == GT box            -> IoU 1.0
    * anchor 1 box far away             -> IoU 0.0
    * anchors 2, 3 partially overlapping -> IoU ~0.14

    All boxes are in pixel space with ``imgsz`` = 64, so a 32x32 GT is
    ``[16, 16, 48, 48]`` and a 16x16 box centred on it is ``[24, 24, 40, 40]``.
    """

    def __init__(self, fg_mask: torch.Tensor, target_gt_idx: torch.Tensor, gt_boxes: torch.Tensor):
        self._fg_mask = fg_mask
        self._target_gt_idx = target_gt_idx
        self._gt_boxes = gt_boxes

    def assign(self, preds, batch):
        raise AssertionError("the assignment must be supplied explicitly in this test")

    def image_size(self, preds):
        return torch.tensor([64.0, 64.0])

    def preprocess_targets(self, batch, *, batch_size, imgsz):
        count = self._gt_boxes.shape[1]
        gt_labels = torch.zeros(batch_size, count, 1)
        for index in range(count):
            gt_labels[0, index, 0] = float(index % NC)
        mask_gt = self._gt_boxes.sum(2, keepdim=True).gt_(0.0)
        return gt_labels, self._gt_boxes, mask_gt

    def decode_boxes(self, pred_distri, anchor_points, stride_tensor):
        return self._pred_boxes

    def __call__(self, preds, batch):
        raise AssertionError("not used")

    @property
    def criterion(self):
        return self


def make_scene(assigned: bool, reachable: bool):
    """One image, one GT, four anchors, with the desired state by construction."""
    gt_boxes = torch.tensor([[[16.0, 16.0, 48.0, 48.0]]])
    if reachable:
        pred_boxes = torch.tensor(
            [[[16.0, 16.0, 48.0, 48.0], [0.0, 0.0, 8.0, 8.0],
              [24.0, 24.0, 40.0, 40.0], [24.0, 24.0, 40.0, 40.0]]]
        )
    else:
        pred_boxes = torch.tensor(
            [[[0.0, 0.0, 8.0, 8.0], [56.0, 56.0, 64.0, 64.0],
              [0.0, 56.0, 8.0, 64.0], [56.0, 0.0, 64.0, 8.0]]]
        )
    fg_mask = torch.zeros(1, ANCHORS, dtype=torch.bool)
    target_gt_idx = torch.zeros(1, ANCHORS, dtype=torch.long)
    if assigned:
        fg_mask[0, 0] = True
    stub = StubDetection(fg_mask, target_gt_idx, gt_boxes)
    stub._pred_boxes = pred_boxes
    return stub, gt_boxes


def make_preds(scores: torch.Tensor):
    return {
        "boxes": torch.zeros(1, 64, ANCHORS),
        "scores": scores,
        "feats": [torch.zeros(1, 8, 8, 8)],
    }


def make_assignment(stub) -> Assignment:
    return Assignment(
        fg_mask=stub._fg_mask,
        target_gt_idx=stub._target_gt_idx,
        target_bboxes=stub._gt_boxes,
        anchor_points=torch.zeros(ANCHORS, 2),
        stride_tensor=torch.ones(ANCHORS, 1),
    )


def batch_for_gt():
    return {
        "batch_idx": torch.zeros(1),
        "cls": torch.zeros(1, 1),
        "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]]),
    }


class TestAssignedState:
    def test_assigned_gt_is_skipped_entirely(self):
        stub, _ = make_scene(assigned=True, reachable=True)
        scores = torch.full((1, NC, ANCHORS), -10.0)
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, counts = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        assert float(value) == 0.0
        assert counts.total_gt == 1
        assert counts.assigned == 1
        assert counts.eligible == 0
        assert counts.unreachable == 0

    def test_assigned_gt_contributes_no_gradient(self):
        stub, _ = make_scene(assigned=True, reachable=True)
        scores = torch.full((1, NC, ANCHORS), -10.0, requires_grad=True)
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, _ = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        value.backward()
        assert scores.grad is not None
        assert float(scores.grad.abs().sum()) == 0.0


class TestEligibleState:
    def test_unassigned_but_reachable_gt_is_eligible(self):
        stub, _ = make_scene(assigned=False, reachable=True)
        scores = torch.full((1, NC, ANCHORS), -10.0)
        scores[0, 0, 0] = 2.0
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, counts = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        assert counts.eligible == 1
        assert counts.unreachable == 0
        assert float(value) > 0.0

    def test_value_equals_negative_log_of_best_eligible_score(self):
        stub, _ = make_scene(assigned=False, reachable=True)
        scores = torch.full((1, NC, ANCHORS), -10.0)
        scores[0, 0, 0] = 2.0
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, _ = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        best = torch.sigmoid(torch.tensor(2.0))
        expected = -torch.log(best + 1e-6)
        assert float(value) == pytest.approx(float(expected), rel=1e-5)

    def test_only_the_gt_class_column_is_read(self):
        """A high score in another class must not lower the penalty."""
        stub, _ = make_scene(assigned=False, reachable=True)
        scores = torch.full((1, NC, ANCHORS), -10.0)
        scores[0, 1, 0] = 9.0
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, _ = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        silent = torch.sigmoid(torch.tensor(-10.0))
        assert float(value) == pytest.approx(float(-torch.log(silent + 1e-6)), rel=1e-4)

    def test_lowering_the_eligible_score_raises_the_penalty(self):
        stub, _ = make_scene(assigned=False, reachable=True)
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        assignment = make_assignment(stub)

        high = torch.full((1, NC, ANCHORS), -10.0)
        high[0, 0, 0] = 4.0
        low = torch.full((1, NC, ANCHORS), -10.0)
        low[0, 0, 0] = -2.0

        high_value, _ = loss.compute(
            make_preds(high), batch_for_gt(), stub, assignment=assignment
        )
        low_value, _ = loss.compute(
            make_preds(low), batch_for_gt(), stub, assignment=assignment
        )
        assert float(low_value) > float(high_value)

    def test_gradient_is_nonzero_on_the_eligible_anchor(self):
        stub, _ = make_scene(assigned=False, reachable=True)
        scores = torch.full((1, NC, ANCHORS), -10.0, requires_grad=True)
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, _ = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        value.backward()
        assert scores.grad is not None
        assert float(scores.grad.abs().sum()) > 0.0
        assert float(scores.grad[0, 0, 0]) < 0.0

    def test_box_regression_gets_no_gradient(self):
        stub, _ = make_scene(assigned=False, reachable=True)
        scores = torch.full((1, NC, ANCHORS), -10.0, requires_grad=True)
        boxes = torch.zeros(1, 64, ANCHORS, requires_grad=True)
        preds = {"boxes": boxes, "scores": scores, "feats": [torch.zeros(1, 8, 8, 8)]}
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, _ = loss.compute(
            preds, batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        value.backward()
        assert boxes.grad is None or float(boxes.grad.abs().sum()) == 0.0


class TestUnreachableState:
    def test_unreachable_gt_is_counted_and_skipped(self):
        stub, _ = make_scene(assigned=False, reachable=False)
        scores = torch.full((1, NC, ANCHORS), -10.0)
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, counts = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        assert float(value) == 0.0
        assert counts.unreachable == 1
        assert counts.eligible == 0

    def test_unreachable_gt_gets_no_gradient(self):
        """The critical distinction: no localisable anchor means no score push."""
        stub, _ = make_scene(assigned=False, reachable=False)
        scores = torch.full((1, NC, ANCHORS), -10.0, requires_grad=True)
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, _ = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        value.backward()
        assert scores.grad is not None
        assert float(scores.grad.abs().sum()) == 0.0

    def test_a_high_score_does_not_rescue_an_unreachable_gt(self):
        stub, _ = make_scene(assigned=False, reachable=False)
        scores = torch.full((1, NC, ANCHORS), 20.0)
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        value, counts = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        assert float(value) == 0.0
        assert counts.unreachable == 1

    def test_states_partition_the_gts(self):
        stub, _ = make_scene(assigned=False, reachable=False)
        scores = torch.full((1, NC, ANCHORS), -10.0)
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=0.5, detection=stub)
        _, counts = loss.compute(
            make_preds(scores), batch_for_gt(), stub, assignment=make_assignment(stub)
        )
        assert counts.assigned + counts.eligible + counts.unreachable == counts.total_gt


class TestAgainstTheRealAdapter:
    def test_synthetic_assignment_matches_the_adapter_contract(self):
        """The stub must expose the same fields ``Assignment`` is built from."""
        assignment = make_assignment(make_scene(True, True)[0])
        assert assignment.batch_size == 1
        assert assignment.num_anchors == ANCHORS
        assert assignment.fg_mask.dtype == torch.bool

    def test_native_adapter_exposes_the_fields_the_term_needs(self):
        from new_training.models import build_student

        model, student = build_student(
            "yolov8n.yaml", nc=NC, names={0: "person", 1: "cat"}, imgsz=64
        )
        detection = NativeDetectionLoss(model)
        for attribute in (
            "assign",
            "image_size",
            "preprocess_targets",
            "decode_boxes",
            "criterion",
        ):
            assert hasattr(detection, attribute), attribute
        student.set_train_mode()
        preds = student.raw_forward(torch.randn(1, 3, 64, 64))
        assert detection.image_size(preds).tolist() == [64.0, 64.0]
