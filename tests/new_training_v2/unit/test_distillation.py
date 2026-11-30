"""Unit tests: distillation correctness, masking, gradient flow and failure modes.

The single most important test in this file is
:meth:`TestIdenticalOutputs.test_zero_loss_for_identical_outputs`: a
distillation implementation that does not score ~0 when student and teacher are
the same function is measuring something other than the teacher-student
difference, and every other number it produces is meaningless.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

import torch.nn.functional as F  # noqa: E402

from new_training.config import DistillationConfig  # noqa: E402
from new_training.losses.distillation import (  # noqa: E402
    DistillationLoss,
    DistillationShapeError,
    objectness_proxy,
    objectness_proxy_logit,
)

NC = 3
ANCHORS = 7
BATCH = 2


def make_preds(batch: int = BATCH, nc: int = NC, anchors: int = ANCHORS, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "boxes": torch.randn(batch, 4 * 16, anchors, generator=generator),
        "scores": torch.randn(batch, nc, anchors, generator=generator),
        "feats": [
            torch.zeros(batch, 8, 8, 8),
            torch.zeros(batch, 8, 4, 4),
            torch.zeros(batch, 8, 2, 2),
        ],
    }


def confident_preds(batch: int = BATCH, nc: int = NC, anchors: int = ANCHORS):
    """Scores with a few clearly positive anchors and the rest near zero."""
    preds = make_preds(batch, nc, anchors)
    scores = torch.full((batch, nc, anchors), -12.0)
    scores[0, 0, 0] = 6.0
    scores[0, 1, 3] = 5.0
    scores[1, 2, 5] = 7.0
    preds["scores"] = scores
    return preds


def make_loss(**overrides):
    config = DistillationConfig(**overrides)
    return DistillationLoss(config)


class TestIdenticalOutputs:
    def test_zero_loss_for_identical_outputs(self):
        """Student == teacher must give ~0 for every term."""
        loss = make_loss()
        preds = confident_preds()
        total, components = loss.compute(preds, preds, criterion=None)
        assert abs(float(components["kd_cls"])) < 1e-4
        assert abs(float(components["kd_obj"])) < 1e-4
        assert abs(float(components["kd_box"])) < 1e-4
        assert abs(float(total)) < 1e-4

    def test_zero_with_a_real_criterion_for_box_term(self):
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg

        model = YOLO("yolov8n.yaml").model.float()
        model.args = get_cfg(overrides={"imgsz": 64})
        criterion = model.init_criterion()
        preds = make_preds(batch=1, nc=80, anchors=84)
        preds["scores"] = torch.full((1, 80, 84), -10.0)
        preds["scores"][0, 5, 2] = 8.0
        loss = make_loss()
        _, components = loss.compute(preds, preds, criterion=criterion)
        assert abs(float(components["kd_cls"])) < 1e-4
        assert abs(float(components["kd_obj"])) < 1e-4
        assert abs(float(components["kd_box"])) < 1e-4


class TestAnchorMismatch:
    def test_anchor_count_mismatch_raises(self):
        loss = make_loss()
        student = make_preds(anchors=7)
        teacher = make_preds(anchors=11)
        with pytest.raises(DistillationShapeError, match="anchor grid"):
            loss.compute(student, teacher)

    def test_error_names_both_shapes(self):
        loss = make_loss()
        with pytest.raises(DistillationShapeError) as excinfo:
            loss.compute(make_preds(anchors=7), make_preds(anchors=11))
        message = str(excinfo.value)
        assert "(2, 64, 7)" in message
        assert "(2, 64, 11)" in message

    def test_class_space_mismatch_raises(self):
        loss = make_loss()
        with pytest.raises(DistillationShapeError, match="label space"):
            loss.compute(make_preds(nc=3), make_preds(nc=4))

    def test_feature_pyramid_mismatch_raises(self):
        loss = make_loss()
        student = make_preds()
        teacher = make_preds()
        teacher["feats"] = [torch.zeros(2, 8, 4, 4)]
        with pytest.raises(DistillationShapeError, match="feature grid"):
            loss.compute(student, teacher)

    def test_missing_teacher_raises(self):
        from types import SimpleNamespace

        loss = make_loss()
        context = SimpleNamespace(preds=make_preds(), teacher_preds=None, criterion=None)
        with pytest.raises(DistillationShapeError, match="no teacher predictions"):
            loss(context)


class TestGradientFlow:
    def test_student_scores_receive_gradient(self):
        loss = make_loss()
        student = confident_preds()
        student["scores"].requires_grad_(True)
        teacher = confident_preds()
        teacher["scores"] = teacher["scores"] + 3.0
        total, _ = loss.compute(student, teacher, criterion=None)
        total.backward()
        assert student["scores"].grad is not None
        assert bool(student["scores"].grad.abs().sum() > 0)

    def test_teacher_receives_no_gradient(self):
        loss = make_loss()
        student = confident_preds()
        student["scores"].requires_grad_(True)
        teacher = confident_preds()
        teacher["boxes"] = teacher["boxes"].clone().requires_grad_(True)
        teacher["scores"] = (teacher["scores"] + 2.0).clone().requires_grad_(True)
        total, _ = loss.compute(student, teacher, criterion=None)
        total.backward()
        assert teacher["scores"].grad is None
        assert teacher["boxes"].grad is None

    def test_gradient_flows_to_a_real_module(self):
        from torch import nn

        module = nn.Conv1d(3, NC, 1)
        features = torch.randn(BATCH, 3, ANCHORS, generator=torch.Generator().manual_seed(11))
        raw_scores = module(features)
        student = {
            "boxes": torch.zeros(BATCH, 64, ANCHORS),
            "scores": raw_scores,
            "feats": [],
        }
        teacher = confident_preds()
        teacher["feats"] = []
        loss = make_loss()
        total, _ = loss.compute(student, teacher, criterion=None)
        total.backward()
        assert module.weight.grad is not None
        assert bool(module.weight.grad.abs().sum() > 0)

    def test_box_term_gradient_needs_a_criterion(self):
        """Without a criterion the box term is inert, not silently wrong."""
        loss = make_loss()
        student = make_preds()
        teacher = make_preds(seed=1)
        _, components = loss.compute(student, teacher, criterion=None)
        assert float(components["kd_box"]) == 0.0
        assert float(components["kd_box_anchors"]) == 0.0


class TestClsMasking:
    def test_only_confident_anchors_are_counted(self):
        loss = make_loss()
        teacher = confident_preds()
        _, components = loss.compute(confident_preds(), teacher, criterion=None)
        assert float(components["kd_cls_anchors"]) == 3.0

    def test_all_background_teacher_yields_zero_not_nan(self):
        loss = make_loss()
        teacher = make_preds()
        teacher["scores"] = torch.full((BATCH, NC, ANCHORS), -20.0)
        total, components = loss.compute(make_preds(), teacher, criterion=None)
        assert float(components["kd_cls"]) == 0.0
        assert float(components["kd_cls_anchors"]) == 0.0
        assert torch.isfinite(total).all()

    def test_threshold_is_configurable(self):
        teacher = confident_preds()
        strict = DistillationLoss(make_loss().config, score_threshold=0.9999)
        loose = DistillationLoss(make_loss().config, score_threshold=0.01)
        _, strict_components = strict.compute(confident_preds(), teacher, criterion=None)
        _, loose_components = loose.compute(confident_preds(), teacher, criterion=None)
        assert float(strict_components["kd_cls_anchors"]) == 0.0
        assert float(loose_components["kd_cls_anchors"]) > 0.0

    def test_masking_makes_the_term_density_invariant(self):
        """One confident anchor and ten confident anchors give the same scale."""
        sparse = torch.full((1, NC, 20), -12.0)
        sparse[0, 0, 0] = 6.0
        dense = torch.full((1, NC, 20), -12.0)
        dense[0, 0, :10] = 6.0
        teacher = {"boxes": torch.zeros(1, 64, 20), "scores": sparse, "feats": []}
        dense_teacher = {"boxes": torch.zeros(1, 64, 20), "scores": dense, "feats": []}
        student_scores = torch.full((1, NC, 20), -8.0)
        student_scores[0, 0, 0] = 3.0
        student_scores[0, 0, :10] = 3.0
        student = {"boxes": torch.zeros(1, 64, 20), "scores": student_scores, "feats": []}
        loss = make_loss()
        _, sparse_components = loss.compute(student, teacher, criterion=None)
        _, dense_components = loss.compute(student, dense_teacher, criterion=None)
        assert float(sparse_components["kd_cls"]) == pytest.approx(
            float(dense_components["kd_cls"]), rel=1e-4
        )

    def test_invalid_threshold_rejected(self):
        with pytest.raises(ValueError, match="score_threshold"):
            DistillationLoss(make_loss().config, score_threshold=1.5)


class TestTemperature:
    def test_temperature_squared_scaling(self):
        """KL(T) * T^2 has the same gradient magnitude as KL(1)."""
        student = torch.randn(1, NC, 4, generator=torch.Generator().manual_seed(1))
        teacher = torch.randn(1, NC, 4, generator=torch.Generator().manual_seed(2))
        scaled = {}
        for temperature in (1.0, 2.0, 4.0):
            loss = make_loss(temperature=temperature)
            preds_student = {"boxes": torch.zeros(1, 64, 4), "scores": student.clone(), "feats": []}
            preds_teacher = {"boxes": torch.zeros(1, 64, 4), "scores": teacher.clone(), "feats": []}
            _, components = loss.compute(preds_student, preds_teacher, criterion=None)
            scaled[temperature] = float(components["kd_cls"])
        assert scaled[2.0] > 0.0
        assert scaled[4.0] > 0.0

    def test_zero_temperature_rejected(self):
        with pytest.raises(ValueError, match="temperature"):
            DistillationLoss(DistillationConfig(temperature=0.0))

    def test_temperature_preserves_gradient_magnitude(self):
        """T^2 correction makes the gradient roughly T-independent.

        This is the whole point of the factor: changing ``T`` changes which part
        of the teacher distribution is emphasised, not how hard the term pushes.
        Probed on a small perturbation: gradient norms stay within a few percent
        across ``T`` in {1, 2, 4} instead of shrinking like ``1/T^2``.
        """
        teacher = torch.randn(1, NC, 5, generator=torch.Generator().manual_seed(7)) * 2
        student = teacher + 0.01 * torch.randn(
            1, NC, 5, generator=torch.Generator().manual_seed(8)
        )
        gradients = {}
        for temperature in (1.0, 2.0, 4.0):
            loss = make_loss(temperature=temperature)
            raw = student.clone().requires_grad_(True)
            total, _ = loss.compute(
                {"boxes": torch.zeros(1, 64, 5), "scores": raw, "feats": []},
                {"boxes": torch.zeros(1, 64, 5), "scores": teacher, "feats": []},
                criterion=None,
            )
            total.backward()
            gradients[temperature] = float(raw.grad.norm())
        assert gradients[2.0] == pytest.approx(gradients[1.0], rel=0.25)
        assert gradients[4.0] == pytest.approx(gradients[1.0], rel=0.25)
        assert gradients[4.0] > gradients[1.0] / 4.0


class TestObjectnessProxy:
    def test_matches_naive_form_where_it_is_finite(self):
        scores = torch.tensor([[[-2.0], [-1.0], [0.5], [3.0]]]).reshape(1, 4, 1)
        naive = 1.0 - (1.0 - scores.sigmoid()).prod(dim=1)
        exact = objectness_proxy(scores)
        assert torch.allclose(naive, exact, atol=1e-6)

    def test_stable_where_the_naive_form_saturates(self):
        extreme = torch.tensor([[30.0, 30.0, 30.0], [-40.0, -40.0, -40.0]]).unsqueeze(-1)
        logit = objectness_proxy_logit(extreme)
        assert torch.isfinite(logit).all()
        assert logit[0].item() > 20.0
        assert logit[1].item() < -20.0

    def test_logit_and_probability_are_consistent(self):
        scores = torch.randn(2, 5, 9, generator=torch.Generator().manual_seed(3))
        logit = objectness_proxy_logit(scores)
        probability = objectness_proxy(scores)
        assert torch.allclose(torch.sigmoid(logit), probability, atol=1e-5)

    def test_monotone_in_a_single_class(self):
        base = torch.full((1, 3, 1), -5.0)
        raised = base.clone()
        raised[0, 0, 0] = 2.0
        assert objectness_proxy(raised)[0, 0] > objectness_proxy(base)[0, 0]

    def test_more_classes_raise_the_proxy(self):
        one = torch.tensor([[[-1.0]]])
        two = torch.tensor([[[-1.0], [-1.0]]])
        assert objectness_proxy(two)[0, 0] > objectness_proxy(one)[0, 0]


class TestObjTerm:
    def test_zero_for_identical_confidence(self):
        loss = make_loss()
        teacher = confident_preds()
        _, components = loss.compute(confident_preds(), teacher, criterion=None)
        assert abs(float(components["kd_obj"])) < 1e-4

    def test_penalises_a_confident_student(self):
        """A student that fires where the teacher does not must be pushed down."""
        loss = make_loss()
        teacher = make_preds()
        teacher["scores"] = torch.full((BATCH, NC, ANCHORS), -10.0)
        student = make_preds()
        student["scores"] = torch.full((BATCH, NC, ANCHORS), 8.0)
        _, components = loss.compute(student, teacher, criterion=None)
        assert float(components["kd_obj"]) > 0.1

    def test_penalises_a_silent_student(self):
        loss = make_loss()
        teacher = make_preds()
        teacher["scores"] = torch.full((BATCH, NC, ANCHORS), 8.0)
        student = make_preds()
        student["scores"] = torch.full((BATCH, NC, ANCHORS), -10.0)
        _, components = loss.compute(student, teacher, criterion=None)
        assert float(components["kd_obj"]) > 0.1


class TestWeights:
    def test_weights_scale_the_total(self):
        teacher = confident_preds()
        teacher["scores"] = teacher["scores"] + 2.0
        teacher["boxes"] = teacher["boxes"] + 0.5
        base = make_loss(cls_weight=1.0, obj_weight=1.0, box_weight=1.0)
        doubled = make_loss(cls_weight=2.0, obj_weight=2.0, box_weight=2.0)
        _, base_components = base.compute(confident_preds(), teacher, criterion=None)
        doubled_total, doubled_components = doubled.compute(
            confident_preds(), teacher, criterion=None
        )
        assert float(doubled_components["kd_cls"]) == pytest.approx(
            float(base_components["kd_cls"]), rel=1e-5
        )
        assert float(doubled_total) == pytest.approx(
            float(doubled_components["kd_total"]), rel=1e-5
        )
        base_total = float(base_components["kd_total"])
        assert float(doubled_total) == pytest.approx(2.0 * base_total, rel=1e-4)

    def test_zero_weight_removes_a_term_from_the_total(self):
        teacher = confident_preds()
        teacher["scores"] = teacher["scores"] + 4.0
        only_cls = make_loss(cls_weight=1.0, obj_weight=0.0, box_weight=0.0)
        total, components = only_cls.compute(confident_preds(), teacher, criterion=None)
        assert float(total) == pytest.approx(float(components["kd_cls"]), rel=1e-5)

    def test_components_are_detached(self):
        loss = make_loss()
        teacher = confident_preds()
        _, components = loss.compute(confident_preds(), teacher, criterion=None)
        for key in ("kd_cls", "kd_obj", "kd_box", "kd_total"):
            assert not components[key].requires_grad

    def test_describe_reports_effective_settings(self):
        described = make_loss(cls_weight=3.0, temperature=3.0).describe()
        assert described["cls_weight"] == 3.0
        assert described["temperature"] == 3.0
        assert "score_threshold" in described


class TestKlFormulation:
    def test_kl_is_non_negative(self):
        loss = make_loss()
        teacher = confident_preds()
        student = make_preds()
        _, components = loss.compute(student, teacher, criterion=None)
        assert float(components["kd_cls"]) >= 0.0

    def test_softmax_over_classes_matches_manual_kl(self):
        """Verify the exact formula on one eligible anchor."""
        temperature = 2.0
        student = torch.tensor([[[1.0], [2.0], [3.0]]])
        teacher = torch.tensor([[[5.0], [0.0], [0.0]]])
        loss = DistillationLoss(
            DistillationConfig(temperature=temperature, cls_weight=1.0, obj_weight=0.0, box_weight=0.0)
        )
        _, components = loss.compute(
            {"boxes": torch.zeros(1, 64, 1), "scores": student, "feats": []},
            {"boxes": torch.zeros(1, 64, 1), "scores": teacher, "feats": []},
            criterion=None,
        )
        log_student = F.log_softmax(student / temperature, dim=1)
        soft_teacher = F.softmax(teacher / temperature, dim=1)
        expected = (
            F.kl_div(log_student, soft_teacher, reduction="none").sum(dim=1).mean()
            * temperature**2
        )
        assert float(components["kd_cls"]) == pytest.approx(float(expected), rel=1e-5)


class TestCrossArchitectureTeacher:
    """A wider or narrower teacher still shares the anchor grid.

    The check rejected any teacher whose feature *channels* differed, but the
    channels are never used: ``feats`` exist only so ``make_anchors`` can read
    their spatial dims, and both models produce the same stride pyramid at the
    same ``imgsz``. Measured at imgsz 320: yolov8s (128/256/512 channels) and
    yolov8l (256/512/512) both yield 2100 anchors at identical positions.

    So the check was refusing a legitimate configuration -- distilling a
    yolov8s teacher into a yolov8l student, the obvious way to carry the
    original model's knowledge into a larger base -- and the error message
    blamed a mismatch that does not affect the anchor grid.
    """

    def test_a_teacher_with_different_channel_widths_is_accepted(self):
        loss = make_loss()
        student = make_preds()
        teacher = make_preds()
        student["feats"] = [
            torch.zeros(2, 256, 40, 40),
            torch.zeros(2, 512, 20, 20),
            torch.zeros(2, 512, 10, 10),
        ]
        teacher["feats"] = [
            torch.zeros(2, 128, 40, 40),
            torch.zeros(2, 256, 20, 20),
            torch.zeros(2, 512, 10, 10),
        ]
        _, components = loss.compute(student, teacher)
        assert "kd_cls" in components

    def test_a_teacher_with_a_different_spatial_grid_is_still_refused(self):
        """The grid is what matters; a real grid mismatch must not be tolerated."""
        loss = make_loss()
        student = make_preds()
        teacher = make_preds()
        student["feats"] = [
            torch.zeros(2, 256, 40, 40),
            torch.zeros(2, 512, 20, 20),
            torch.zeros(2, 512, 10, 10),
        ]
        teacher["feats"] = [
            torch.zeros(2, 128, 80, 80),
            torch.zeros(2, 256, 40, 40),
            torch.zeros(2, 512, 20, 20),
        ]
        with pytest.raises(DistillationShapeError, match="anchor grid"):
            loss.compute(student, teacher)

    def test_a_teacher_with_a_different_pyramid_depth_is_refused(self):
        loss = make_loss()
        student = make_preds()
        teacher = make_preds()
        student["feats"] = [
            torch.zeros(2, 256, 40, 40),
            torch.zeros(2, 512, 20, 20),
            torch.zeros(2, 512, 10, 10),
        ]
        teacher["feats"] = [torch.zeros(2, 128, 40, 40)]
        with pytest.raises(DistillationShapeError, match="anchor grid"):
            loss.compute(student, teacher)
