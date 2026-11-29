"""Unit tests: FN auxiliary loss, assignment behaviour and the unreachable-GT case.

The distinction this file exists to pin down is between a GT whose candidate
exists but was suppressed (gradient) and a GT no anchor can localise at all
(counted, no gradient). Conflating them teaches confident false positives.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from new_training.losses.detection import NativeDetectionLoss  # noqa: E402
from new_training.losses.fn_auxiliary import (  # noqa: E402
    FnAuxShapeError,
    FnAuxiliaryLoss,
)

IMGSZ = 128
UNREACHABLE_SIZE = 0.01
FIXTURE_SEED = 11
ELIGIBLE_IOU = 0.0001


@pytest.fixture(scope="module")
def detector():
    """A randomly initialised ``yolov8n`` with its construction RNG pinned.

    ``yolov8n.yaml`` has no weights, so every parameter is drawn from the global
    torch RNG. Seeding only the *input* left the model's own weights dependent on
    how many random numbers earlier tests happened to draw, and assignment
    depends on the decoded predictions. Measured: with the same seeded input,
    adding a single extra ``torch.randn(1000)`` before construction flipped
    ``fg_mask`` from 0 to 1, which turns ``TestUnreachableCase`` from a real
    assertion into a spurious failure. Seeding here makes the fixture
    independent of test order.
    """
    from new_training.models import build_student

    with torch.random.fork_rng():
        torch.manual_seed(FIXTURE_SEED)
        model, student = build_student(
            "yolov8n.yaml", nc=2, names={0: "person", 1: "cat"}, imgsz=IMGSZ
        )
    detection = NativeDetectionLoss(model)
    return model, student, detection


def _fixed_input() -> "torch.Tensor":
    """A deterministic input for the assertion-heavy cases.

    Assignment depends on the *decoded* predictions, so an unseeded
    ``torch.randn`` makes "is this GT assignable" depend on how many random
    numbers earlier tests happened to draw. That is the same fragility that let
    eight tests skip conditionally for so long (EXP-024): the fixture, not the
    code under test, decided whether the assertion ran.
    """
    generator = torch.Generator().manual_seed(FIXTURE_SEED)
    return torch.randn(1, 3, IMGSZ, IMGSZ, generator=generator)


def make_batch(boxes, classes=None):
    count = len(boxes)
    if classes is None:
        classes = [0] * count
    return {
        "batch_idx": torch.zeros(count),
        "cls": torch.tensor([[float(value)] for value in classes]),
        "bboxes": torch.tensor(boxes, dtype=torch.float32),
    }


class TestConstructor:
    def test_negative_weight_rejected(self):
        with pytest.raises(ValueError, match="weight must be >= 0"):
            FnAuxiliaryLoss(weight=-0.1)

    def test_invalid_pos_iou_rejected(self):
        with pytest.raises(ValueError, match="pos_iou"):
            FnAuxiliaryLoss(weight=0.1, pos_iou=0.0)

    def test_pos_iou_above_one_rejected(self):
        with pytest.raises(ValueError, match="pos_iou"):
            FnAuxiliaryLoss(weight=0.1, pos_iou=1.5)

    def test_describe_reports_settings(self):
        described = FnAuxiliaryLoss(weight=0.3, pos_iou=0.4).describe()
        assert described["weight"] == 0.3
        assert described["pos_iou"] == 0.4


class TestAssignmentBehaviour:
    def test_assigned_gt_contributes_nothing(self, detector):
        """A GT with positive anchors must not be double counted."""
        _, student, detection = detector
        student.set_train_mode()
        images = torch.randn(1, 3, IMGSZ, IMGSZ)
        preds = student.raw_forward(images)
        batch = make_batch([[0.5, 0.5, 0.3, 0.3]])
        assignment, _, _ = detection.assign(preds, batch)
        assert bool(assignment.fg_mask.sum() > 0)

        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=0.5, detection=detection)
        value, counts = loss.compute(preds, batch, detection, assignment=assignment)
        assert float(value) == 0.0
        assert counts.total_gt == 1
        assert counts.assigned == 1
        assert counts.eligible == 0
        assert counts.unreachable == 0

    def test_all_assigned_gives_exactly_zero(self, detector):
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(torch.randn(2, 3, IMGSZ, IMGSZ))
        batch = make_batch(
            [[0.5, 0.5, 0.3, 0.3], [0.2, 0.3, 0.1, 0.1]], classes=[0, 1]
        )
        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=0.5, detection=detection)
        value, counts = loss.compute(preds, batch, detection)
        assert float(value) == 0.0
        assert counts.assigned == counts.total_gt

    def test_counts_are_reported(self, detector):
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = make_batch([[0.5, 0.5, 0.2, 0.2]])
        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=0.5, detection=detection)
        _, counts = loss.compute(preds, batch, detection)
        reported = counts.as_dict()
        assert set(reported) == {
            "fn_total_gt",
            "fn_assigned",
            "fn_eligible",
            "fn_unreachable",
        }
        assert reported["fn_total_gt"] == 1


class TestUnreachableCase:
    def test_unreachable_gt_is_counted_and_skipped(self, detector):
        """With pos_iou above any achievable IoU, nothing is eligible."""
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = make_batch([[0.5, 0.5, UNREACHABLE_SIZE, UNREACHABLE_SIZE]])
        assignment, _, _ = detection.assign(preds, batch)
        assert int(assignment.fg_mask.sum()) == 0, (
            "the fixture failed to construct the case under test: a "
            f"{UNREACHABLE_SIZE} box was assigned to {int(assignment.fg_mask.sum())} "
            "anchors. Raising pos_iou cannot make an *assigned* GT unreachable, so "
            "the test would then assert nothing (this is how all eight of these "
            "tests used to skip unconditionally — EXP-024)."
        )

        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=0.999, detection=detection)
        value, counts = loss.compute(preds, batch, detection, assignment=assignment)
        assert float(value) == 0.0
        assert counts.unreachable == 1
        assert counts.eligible == 0

    def test_unreachable_gt_produces_no_gradient(self, detector):
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        preds["scores"].retain_grad()
        batch = make_batch([[0.5, 0.5, UNREACHABLE_SIZE, UNREACHABLE_SIZE]])
        assignment, _, _ = detection.assign(preds, batch)
        assert int(assignment.fg_mask.sum()) == 0, (
            "the fixture failed to construct the case under test: a "
            f"{UNREACHABLE_SIZE} box was assigned to {int(assignment.fg_mask.sum())} "
            "anchors. Raising pos_iou cannot make an *assigned* GT unreachable, so "
            "the test would then assert nothing (this is how all eight of these "
            "tests used to skip unconditionally — EXP-024)."
        )

        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=0.999, detection=detection)
        value, _ = loss.compute(preds, batch, detection, assignment=assignment)
        value.backward()
        assert preds["scores"].grad is None or not bool(
            preds["scores"].grad.abs().sum() > 0
        )

    def test_unreachable_is_not_reported_as_eligible(self, detector):
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = make_batch([[0.5, 0.5, UNREACHABLE_SIZE, UNREACHABLE_SIZE]])
        assignment, _, _ = detection.assign(preds, batch)
        assert int(assignment.fg_mask.sum()) == 0, (
            "the fixture failed to construct the case under test: a "
            f"{UNREACHABLE_SIZE} box was assigned to {int(assignment.fg_mask.sum())} "
            "anchors. Raising pos_iou cannot make an *assigned* GT unreachable, so "
            "the test would then assert nothing (this is how all eight of these "
            "tests used to skip unconditionally — EXP-024)."
        )
        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=0.999, detection=detection)
        _, counts = loss.compute(preds, batch, detection, assignment=assignment)
        assert counts.unreachable + counts.eligible + counts.assigned == counts.total_gt


class TestEligibleCase:
    def test_low_pos_iou_makes_an_unassigned_gt_eligible(self, detector):
        """pos_iou=ELIGIBLE_IOU makes almost every anchor a candidate for the GT."""
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = make_batch([[0.5, 0.5, UNREACHABLE_SIZE, UNREACHABLE_SIZE]])
        assignment, _, _ = detection.assign(preds, batch)
        assert int(assignment.fg_mask.sum()) == 0, (
            "the fixture failed to construct the case under test: a "
            f"{UNREACHABLE_SIZE} box was assigned to {int(assignment.fg_mask.sum())} "
            "anchors. Raising pos_iou cannot make an *assigned* GT unreachable, so "
            "the test would then assert nothing (this is how all eight of these "
            "tests used to skip unconditionally — EXP-024)."
        )

        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=ELIGIBLE_IOU, detection=detection)
        value, counts = loss.compute(preds, batch, detection, assignment=assignment)
        assert counts.eligible == 1
        assert float(value) > 0.0

    def test_gradient_flows_to_scores(self, detector):
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        preds["scores"].retain_grad()
        batch = make_batch([[0.5, 0.5, UNREACHABLE_SIZE, UNREACHABLE_SIZE]])
        assignment, _, _ = detection.assign(preds, batch)
        assert int(assignment.fg_mask.sum()) == 0, (
            "the fixture failed to construct the case under test: a "
            f"{UNREACHABLE_SIZE} box was assigned to {int(assignment.fg_mask.sum())} "
            "anchors. Raising pos_iou cannot make an *assigned* GT unreachable, so "
            "the test would then assert nothing (this is how all eight of these "
            "tests used to skip unconditionally — EXP-024)."
        )

        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=ELIGIBLE_IOU, detection=detection)
        value, _ = loss.compute(preds, batch, detection, assignment=assignment)
        value.backward()
        assert preds["scores"].grad is not None
        assert bool(preds["scores"].grad.abs().sum() > 0)

    def test_gradient_does_not_reach_box_regression(self, detector):
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        preds["boxes"].retain_grad()
        batch = make_batch([[0.5, 0.5, UNREACHABLE_SIZE, UNREACHABLE_SIZE]])
        assignment, _, _ = detection.assign(preds, batch)
        assert int(assignment.fg_mask.sum()) == 0, (
            "the fixture failed to construct the case under test: a "
            f"{UNREACHABLE_SIZE} box was assigned to {int(assignment.fg_mask.sum())} "
            "anchors. Raising pos_iou cannot make an *assigned* GT unreachable, so "
            "the test would then assert nothing (this is how all eight of these "
            "tests used to skip unconditionally — EXP-024)."
        )
        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=ELIGIBLE_IOU, detection=detection)
        value, _ = loss.compute(preds, batch, detection, assignment=assignment)
        value.backward()
        assert preds["boxes"].grad is None or not bool(
            preds["boxes"].grad.abs().sum() > 0
        )


class TestNumericalForm:
    def test_value_is_negative_log_of_the_best_eligible_score(self, detector):
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = make_batch([[0.5, 0.5, UNREACHABLE_SIZE, UNREACHABLE_SIZE]])
        assignment, _, _ = detection.assign(preds, batch)
        assert int(assignment.fg_mask.sum()) == 0, (
            "the fixture failed to construct the case under test: a "
            f"{UNREACHABLE_SIZE} box was assigned to {int(assignment.fg_mask.sum())} "
            "anchors. Raising pos_iou cannot make an *assigned* GT unreachable, so "
            "the test would then assert nothing (this is how all eight of these "
            "tests used to skip unconditionally — EXP-024)."
        )

        pos_iou = ELIGIBLE_IOU
        loss = FnAuxiliaryLoss(weight=1.0, pos_iou=pos_iou, detection=detection)
        value, counts = loss.compute(preds, batch, detection, assignment=assignment)
        assert counts.eligible == 1

        imgsz = detection.image_size(preds)
        _, gt_boxes, mask_gt = detection.preprocess_targets(
            batch, batch_size=1, imgsz=imgsz
        )
        decoded = detection.decode_boxes(
            preds["boxes"].permute(0, 2, 1).contiguous(),
            assignment.anchor_points,
            assignment.stride_tensor,
        )
        ious = assignment.anchor_ious(decoded, gt_boxes)
        candidates = ious[0, :, 0] >= pos_iou
        class_index = int(batch["cls"][0, 0].item())
        best = preds["scores"][0, class_index].sigmoid()[candidates].max()
        expected = -torch.log(best + 1e-6)
        assert float(value) == pytest.approx(float(expected), rel=1e-5)

    def test_weight_does_not_change_the_value_compute_returns(self, detector):
        """`FnAuxiliaryLoss.compute` returns the *unweighted* term, on purpose.

        The weight is applied by `CompositeLoss`, which records it under
        ``fn_aux`` and scales the term there, so applying it here as well would
        square it. This test pins the contract so a later "obvious" fix does not
        double-apply it; the weighted total is asserted in
        ``test_an_all_ones_mask``-style composite tests instead.

        Until EXP-024 this test asserted the opposite (that `weight=2.0` doubles
        the value) and only passed because it skipped unconditionally, so the
        contradiction was never visible.
        """
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = make_batch([[0.5, 0.5, UNREACHABLE_SIZE, UNREACHABLE_SIZE]])
        assignment, _, _ = detection.assign(preds, batch)
        assert int(assignment.fg_mask.sum()) == 0, (
            f"the fixture failed to reach the eligible branch (fg_mask="
            f"{int(assignment.fg_mask.sum())}), so this asserts nothing"
        )
        plain = FnAuxiliaryLoss(weight=1.0, pos_iou=ELIGIBLE_IOU, detection=detection)
        doubled = FnAuxiliaryLoss(weight=2.0, pos_iou=ELIGIBLE_IOU, detection=detection)
        plain_value, plain_counts = plain.compute(
            preds, batch, detection, assignment=assignment
        )
        doubled_value, doubled_counts = doubled.compute(
            preds, batch, detection, assignment=assignment
        )
        assert plain_counts.eligible == 1 and doubled_counts.eligible == 1, (
            "neither variant reached the eligible branch, so equal values would "
            "prove nothing about the weight"
        )
        assert float(plain_value) > 0.0, (
            f"the eligible branch produced {float(plain_value)!r}; a zero here "
            "means the penalty list was empty and the comparison is vacuous"
        )
        assert float(doubled_value) == pytest.approx(float(plain_value), rel=1e-5), (
            "compute() must return the unweighted term; CompositeLoss applies "
            f"`weight` ({float(plain_value)!r} vs {float(doubled_value)!r})"
        )
    def test_empty_gt_batch_is_finite(self, detector):
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = {
            "batch_idx": torch.zeros(0),
            "cls": torch.zeros(0, 1),
            "bboxes": torch.zeros(0, 4),
        }
        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=0.5, detection=detection)
        value, counts = loss.compute(preds, batch, detection)
        assert float(value) == 0.0
        assert counts.total_gt == 0
        assert torch.isfinite(value)

    def test_empty_batch_stays_connected_to_scores(self, detector):
        """A zero term must still be part of the student's graph."""
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = {
            "batch_idx": torch.zeros(0),
            "cls": torch.zeros(0, 1),
            "bboxes": torch.zeros(0, 4),
        }
        preds["scores"].retain_grad()
        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=0.5, detection=detection)
        value, _ = loss.compute(preds, batch, detection)
        assert value.requires_grad
        value.backward()
        assert preds["scores"].grad is not None


class TestFailureModes:
    def test_missing_detection_adapter_raises(self):
        from types import SimpleNamespace

        loss = FnAuxiliaryLoss(weight=0.1, pos_iou=0.5)
        context = SimpleNamespace(preds={}, batch={}, criterion=None)
        with pytest.raises(FnAuxShapeError, match="native detection adapter"):
            loss(context)

    def test_class_index_outside_the_head_raises(self, detector):
        """A label space wider than the head is rejected, not silently indexed.

        The native assigner itself raises first on an out-of-range label, so this
        asserts that the failure is loud on the path the pipeline actually takes.
        """
        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = make_batch([[0.5, 0.5, 0.2, 0.2]], classes=[99])
        with pytest.raises(IndexError):
            detection.assign(preds, batch)

    def test_call_returns_weighted_value_and_counts(self, detector):
        from types import SimpleNamespace

        _, student, detection = detector
        student.set_train_mode()
        preds = student.raw_forward(_fixed_input())
        batch = make_batch([[0.5, 0.5, 0.2, 0.2]])
        loss = FnAuxiliaryLoss(weight=0.5, pos_iou=0.5, detection=detection)
        context = SimpleNamespace(preds=preds, batch=batch, criterion=detection)
        value, components = loss(context)
        assert torch.is_tensor(value)
        assert "fn_aux" in components
        assert "fn_total_gt" in components
        assert all(not component.requires_grad for component in components.values())
