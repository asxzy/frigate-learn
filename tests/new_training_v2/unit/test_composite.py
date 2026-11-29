"""Unit tests: composite loss composition, disabled-term guarantees and describe()."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from new_training.config import (  # noqa: E402
    DistillationConfig,
    FnAuxConfig,
    L2SpConfig,
)
from new_training.interfaces import LossContext  # noqa: E402
from new_training.losses.composite import CompositeLoss, CompositeLossError  # noqa: E402
from new_training.losses.detection import NativeDetectionLoss  # noqa: E402

IMGSZ = 128
NC = 2


@pytest.fixture(scope="module")
def scene():
    from new_training.models import Teacher, build_student

    model, student = build_student(
        "yolov8n.yaml", nc=NC, names={0: "person", 1: "cat"}, imgsz=IMGSZ
    )
    teacher = Teacher(model, nc=NC, names={0: "person", 1: "cat"})
    detection = NativeDetectionLoss(model)
    return model, student, teacher, detection


def make_batch():
    return {
        "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
        "cls": torch.tensor([[0.0], [1.0], [0.0]]),
        "bboxes": torch.tensor(
            [[0.5, 0.5, 0.2, 0.3], [0.2, 0.3, 0.1, 0.1], [0.6, 0.6, 0.3, 0.3]]
        ),
    }


def make_context(scene, *, with_teacher: bool = True):
    model, student, teacher, detection = scene
    student.set_train_mode()
    images = torch.randn(2, 3, IMGSZ, IMGSZ)
    preds = student.raw_forward(images)
    teacher_preds = teacher.raw_forward(images) if with_teacher else None
    return LossContext(
        batch=make_batch(),
        preds=preds,
        teacher_preds=teacher_preds,
        criterion=detection,
        student=student,
        teacher=teacher if with_teacher else None,
        epoch=0,
        step=0,
        imgsz=IMGSZ,
    )


class TestDetectionOnly:
    def test_total_is_finite(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss(detection, student=student)
        output = composite(make_context(scene))
        assert torch.isfinite(output.total)
        assert output.total.requires_grad

    def test_detection_components_present(self, scene):
        _, student, _, detection = scene
        output = CompositeLoss(detection, student=student)(make_context(scene))
        assert "box_loss" in output.components
        assert "cls_loss" in output.components
        assert "dfl_loss" in output.components

    def test_single_backward_works(self, scene):
        model, student, _, detection = scene
        composite = CompositeLoss(detection, student=student)
        output = composite(make_context(scene))
        model.zero_grad()
        output.total.backward()
        assert any(
            parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
            for parameter in model.parameters()
        )

    def test_weights_report_detection_only(self, scene):
        _, student, _, detection = scene
        described = CompositeLoss(detection, student=student).describe()
        assert described["active"]["detection"] is True
        assert described["active"]["distillation"] is False
        assert described["weights"]["kd_cls"] == 0.0
        assert described["weights"]["l2_sp"] == 0.0
        assert described["weights"]["fn_aux"] == 0.0


class TestDisabledTerms:
    def test_disabled_terms_are_exactly_zero(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=False),
            l2_sp_config=L2SpConfig(enabled=False),
            fn_config=FnAuxConfig(enabled=False),
        )
        output = composite(make_context(scene))
        assert output.weights["kd_cls"] == 0.0
        assert output.weights["kd_obj"] == 0.0
        assert output.weights["kd_box"] == 0.0
        assert output.weights["l2_sp"] == 0.0
        assert output.weights["fn_aux"] == 0.0
        assert "kd_cls" not in output.components
        assert "l2_sp" not in output.components
        assert "fn_aux" not in output.components

    def test_disabled_terms_do_not_change_the_total(self, scene):
        _, student, _, detection = scene
        bare = CompositeLoss(detection, student=student)
        disabled = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=False),
            l2_sp_config=L2SpConfig(enabled=False),
            fn_config=FnAuxConfig(enabled=False),
        )
        context = make_context(scene)
        bare_output = bare(context)
        disabled_output = disabled(context)
        assert torch.allclose(bare_output.total, disabled_output.total, atol=1e-6)

    def test_disabled_terms_are_never_constructed(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=False),
            l2_sp_config=L2SpConfig(enabled=False),
            fn_config=FnAuxConfig(enabled=False),
        )
        assert composite.distillation is None
        assert composite.l2_sp is None
        assert composite.fn_auxiliary is None

    def test_zero_l2_sp_weight_disables_the_term(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            l2_sp_config=L2SpConfig(enabled=True, weight=0.0),
        )
        assert composite.l2_sp is None

    def test_zero_fn_weight_disables_the_term(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            fn_config=FnAuxConfig(enabled=True, weight=0.0),
        )
        assert composite.fn_auxiliary is None


class TestTeacherRequirement:
    def test_enabled_kd_without_teacher_raises(self, scene):
        _, student, _, detection = scene
        with pytest.raises(CompositeLossError, match="no teacher was built"):
            CompositeLoss.build(
                detection,
                student=student,
                distillation_config=DistillationConfig(enabled=True),
                teacher_available=False,
            )

    def test_enabled_kd_with_teacher_is_built(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=True),
            teacher_available=True,
        )
        assert composite.distillation is not None

    def test_all_weights_zero_raises(self, scene):
        _, student, _, detection = scene
        with pytest.raises(CompositeLossError, match="all three weights at zero"):
            CompositeLoss.build(
                detection,
                student=student,
                distillation_config=DistillationConfig(
                    enabled=True, cls_weight=0.0, obj_weight=0.0, box_weight=0.0
                ),
                teacher_available=True,
            )

    def test_missing_teacher_preds_at_call_time_raises(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=True),
            teacher_available=True,
        )
        context = make_context(scene, with_teacher=False)
        with pytest.raises(Exception, match="no teacher predictions"):
            composite(context)


class TestFullComposition:
    def test_all_terms_compose_and_backward_once(self, scene):
        model, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=True),
            l2_sp_config=L2SpConfig(enabled=True, weight=1e-4),
            fn_config=FnAuxConfig(enabled=True, weight=0.1, pos_iou=0.5),
            teacher_available=True,
        )
        context = make_context(scene)
        model.zero_grad()
        output = composite(context)
        assert torch.isfinite(output.total)
        output.total.backward()
        trained = sum(
            1
            for parameter in model.parameters()
            if parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
        )
        assert trained > 0

    def test_every_active_term_is_logged(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=True),
            l2_sp_config=L2SpConfig(enabled=True),
            fn_config=FnAuxConfig(enabled=True),
            teacher_available=True,
        )
        output = composite(make_context(scene))
        for key in ("box_loss", "cls_loss", "dfl_loss", "kd_cls", "kd_obj", "kd_box", "l2_sp"):
            assert key in output.components, key

    def test_components_are_floats_for_logging(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=True),
            teacher_available=True,
        )
        output = composite(make_context(scene))
        assert all(isinstance(value, float) for value in output.components.values())

    def test_l2_sp_is_nonzero_after_a_step(self, scene):
        model, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            l2_sp_config=L2SpConfig(enabled=True, weight=1.0),
        )
        context = make_context(scene)
        first = composite(context)
        assert first.components["l2_sp"] == pytest.approx(0.0, abs=1e-9)

        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        optimizer.zero_grad()
        first.total.backward()
        optimizer.step()

        second = composite(make_context(scene))
        assert second.components["l2_sp"] > 0.0

    def test_describe_lists_active_terms_and_weights(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(
                enabled=True, cls_weight=2.0, obj_weight=0.4, box_weight=0.3
            ),
            l2_sp_config=L2SpConfig(enabled=True, weight=5e-4),
            fn_config=FnAuxConfig(enabled=True, weight=0.2),
            teacher_available=True,
        )
        described = composite.describe()
        assert described["active"] == {
            "detection": True,
            "distillation": True,
            "l2_sp": True,
            "fn_auxiliary": True,
        }
        assert described["weights"]["kd_cls"] == 2.0
        assert described["weights"]["kd_obj"] == 0.4
        assert described["weights"]["kd_box"] == 0.3
        assert described["weights"]["l2_sp"] == 5e-4
        assert described["weights"]["fn_aux"] == 0.2
        assert "distillation" in described["terms"]
        assert "l2_sp" in described["terms"]
        assert "fn_auxiliary" in described["terms"]

    def test_describe_is_json_serialisable(self, scene):
        import json

        _, student, _, detection = scene
        composite = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=True),
            teacher_available=True,
        )
        json.dumps(composite.describe())

    def test_l2_sp_reference_can_be_supplied(self, scene):
        model, student, _, detection = scene
        reference = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        composite = CompositeLoss.build(
            detection,
            student=student,
            l2_sp_config=L2SpConfig(enabled=True, weight=1.0),
            l2_sp_reference=reference,
        )
        output = composite(make_context(scene))
        assert output.components["l2_sp"] == pytest.approx(0.0, abs=1e-9)


class TestComponentTensorAccess:
    def test_compute_tensor_returns_live_tensor(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss(detection, student=student)
        total, components, weights = composite.compute_tensor(make_context(scene))
        assert total.requires_grad
        assert all(not value.requires_grad for value in components.values())
        assert weights["detection"] == 1.0

    def test_total_matches_loss_output(self, scene):
        _, student, _, detection = scene
        composite = CompositeLoss(detection, student=student)
        context = make_context(scene)
        total, _, _ = composite.compute_tensor(context)
        output = composite(context)
        assert torch.allclose(total, output.total, atol=1e-6)
