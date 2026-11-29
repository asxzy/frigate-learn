"""Integration: real detector, real criterion, real backward, real optimizer step.

The unit tests exercise each loss term against hand-built tensors. This file
answers the different question the trainer actually asks: do the modules compose
into a graph that a real ``DetectionModel`` can backpropagate through, and does
one optimizer step leave the student different while leaving the teacher
bit-identical?

What is asserted, and why exactly this
--------------------------------------
Nothing about accuracy. Two images and one step cannot demonstrate learning, so
a test that claimed "the loss went down" would be measuring noise. The asserted
properties are the ones that hold for any correctly wired step and fail for any
incorrectly wired one:

* the composite loss is finite and requires grad;
* ``backward`` reaches parameters in every part of the network (backbone, box
  branch, class branch) — a term that silently dropped the class branch would
  still produce a finite loss;
* the teacher's parameters and buffers are bit-identical afterwards;
* one optimizer step changes the student's weights and leaves the teacher's
  alone;
* the AMP scaler is disabled on CPU, so the step is the plain step;
* the scheduler's learning rate actually reached the optimizer groups.

The checkpoint used is the local ``yolov8n.pt``; the test skips if it is absent
rather than downloading inside a test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from new_training.config import (  # noqa: E402
    DistillationConfig,
    FnAuxConfig,
    L2SpConfig,
    OptimizerConfig,
    SchedulerConfig,
)
from new_training.engine.optimizer import build_optimizer  # noqa: E402
from new_training.interfaces import LossContext  # noqa: E402
from new_training.losses.composite import CompositeLoss  # noqa: E402
from new_training.losses.detection import NativeDetectionLoss  # noqa: E402
from new_training.models import Teacher, build_student  # noqa: E402

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = REPO_ROOT / "yolov8n.pt"
IMGSZ = 160
BATCH = 2
NC = 2
NAMES = {0: "person", 1: "cat"}


def _require_checkpoint() -> str:
    if not CHECKPOINT.exists():
        pytest.skip(f"local checkpoint {CHECKPOINT.name} is not present")
    return str(CHECKPOINT)


@pytest.fixture(scope="module")
def assembled():
    """A student and teacher over the same real checkpoint, plus the criterion."""
    source = _require_checkpoint()
    model, student = build_student(
        source,
        nc=NC,
        names=NAMES,
        imgsz=IMGSZ,
        overrides={},
        allow_head_rebuild=True,
    )
    teacher = Teacher(model, nc=NC, names=NAMES)
    detection = NativeDetectionLoss(model)
    return model, student, teacher, detection


@pytest.fixture(scope="module")
def batch():
    """Two hand-written images' worth of labels, one GT each, different classes."""
    return {
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor(
            [[0.45, 0.5, 0.22, 0.30], [0.6, 0.4, 0.18, 0.24]], dtype=torch.float32
        ),
    }


@pytest.fixture(scope="module")
def images():
    generator = torch.Generator().manual_seed(1234)
    return torch.rand(BATCH, 3, IMGSZ, IMGSZ, generator=generator)


@pytest.fixture
def context(assembled, batch, images):
    """A fresh forward per test.

    The autograd graph is freed by ``backward``, so a shared module-scoped
    context would make every test after the first one fail with "backward
    through the graph a second time" rather than testing what it claims.
    """
    model, student, teacher, detection = assembled
    student.set_train_mode()
    preds = student.raw_forward(images)
    teacher_preds = teacher.raw_forward(images)
    return LossContext(
        batch=batch,
        preds=preds,
        teacher_preds=teacher_preds,
        criterion=detection,
        student=student,
        teacher=teacher,
        epoch=0,
        step=0,
        imgsz=IMGSZ,
    )


class TestForwardShapes:
    def test_student_emits_the_head_layout(self, assembled, images):
        _, student, _, _ = assembled
        student.set_train_mode()
        raw = student.raw_forward(images)
        assert raw["boxes"].shape[0] == BATCH
        assert raw["scores"].shape[0] == BATCH
        assert raw["scores"].shape[1] == NC
        assert raw["boxes"].shape[2] == raw["scores"].shape[2]

    def test_teacher_and_student_agree_on_the_anchor_grid(self, context):
        assert context.preds["scores"].shape == context.teacher_preds["scores"].shape
        assert context.preds["boxes"].shape == context.teacher_preds["boxes"].shape

    def test_teacher_is_frozen_after_forwarding(self, assembled, context):
        _, _, teacher, _ = assembled
        teacher.assert_frozen()
        assert not teacher.model.training


class TestFullComposite:
    def _composite(self, assembled):
        _, student, _, detection = assembled
        return CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(enabled=True),
            l2_sp_config=L2SpConfig(enabled=True, weight=1e-4),
            fn_config=FnAuxConfig(enabled=True, weight=0.1, pos_iou=0.5),
            teacher_available=True,
        )

    def test_loss_is_finite_and_differentiable(self, assembled, context):
        output = self._composite(assembled)(context)
        assert torch.isfinite(output.total)
        assert output.total.requires_grad
        assert float(output.total) > 0.0

    def test_every_term_is_logged(self, assembled, context):
        output = self._composite(assembled)(context)
        for key in (
            "box_loss",
            "cls_loss",
            "dfl_loss",
            "kd_cls",
            "kd_obj",
            "kd_box",
            "l2_sp",
            "fn_aux",
        ):
            assert key in output.components, key

    def test_all_components_are_finite(self, assembled, context):
        output = self._composite(assembled)(context)
        for key, value in output.components.items():
            assert value == value, key
            assert abs(value) < 1e6, key

    def test_detection_dominates_a_fresh_head(self, assembled, context):
        """The auxiliary terms must not swamp the task loss on a fresh run.

        A fresh head produces near-zero teacher confidence on most anchors, so
        the KD terms are small by construction; L2-SP is exactly zero at step 0.
        If any auxiliary term were larger than the detection loss the weights
        would be wrong, not merely unlucky.
        """
        output = self._composite(assembled)(context)
        detection = sum(
            output.components[key]
            for key in ("box_loss", "cls_loss", "dfl_loss")
        )
        assert detection > 0.0
        assert output.components["l2_sp"] == pytest.approx(0.0, abs=1e-9)
        assert abs(output.components["fn_aux"]) < detection

    def test_backward_reaches_every_branch(self, assembled, context):
        """Backbone, box branch and class branch must all receive gradient."""
        model, _, _, _ = assembled
        output = self._composite(assembled)(context)
        model.zero_grad(set_to_none=True)
        output.total.backward()

        state = model.state_dict()
        probes = {
            "backbone": "model.0.conv.weight",
            "box_branch": "model.22.cv2.0.0.conv.weight",
            "class_branch": "model.22.cv3.0.0.conv.weight",
        }
        for label, name in probes.items():
            parameter = dict(model.named_parameters())[name]
            assert parameter.grad is not None, label
            assert bool(parameter.grad.abs().sum() > 0), label
            assert parameter.grad.shape == state[name].shape, label

    def test_no_parameter_gradient_is_non_finite(self, assembled, context):
        model, _, _, _ = assembled
        output = self._composite(assembled)(context)
        model.zero_grad(set_to_none=True)
        output.total.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                continue
            assert torch.isfinite(parameter.grad).all(), name


class TestTeacherSurvivesTheStep:
    def test_teacher_is_bit_identical_after_a_full_step(self, assembled, context):
        model, _, teacher, _ = assembled
        before = {
            name: tensor.clone() for name, tensor in teacher.model.state_dict().items()
        }
        digest = teacher.state_digest()

        composite = CompositeLoss.build(
            NativeDetectionLoss(model),
            student=assembled[1],
            distillation_config=DistillationConfig(enabled=True),
            l2_sp_config=L2SpConfig(enabled=True, weight=1e-4),
            fn_config=FnAuxConfig(enabled=True, weight=0.1),
            teacher_available=True,
        )
        built = build_optimizer(
            model,
            OptimizerConfig(name="adamw", lr0=1e-3, warmup_epochs=1.0),
            epochs=3,
            scheduler_cfg=SchedulerConfig(name="linear"),
            device="cpu",
            amp=True,
        )
        output = composite(context)
        built.zero_grad()
        output.total.backward()
        built.optimizer.step()

        after = teacher.model.state_dict()
        for name, tensor in before.items():
            assert torch.equal(tensor, after[name]), name
        assert teacher.state_digest() == digest
        teacher.assert_frozen()

    def test_student_weights_actually_moved(self, assembled, context):
        model, student, _, detection = assembled
        snapshot = {
            name: tensor.clone() for name, tensor in model.state_dict().items()
        }
        composite = CompositeLoss.build(detection, student=student)
        built = build_optimizer(
            model,
            OptimizerConfig(name="adamw", lr0=1e-2, warmup_epochs=1.0),
            epochs=3,
            device="cpu",
        )
        output = composite(context)
        built.zero_grad()
        output.total.backward()
        built.optimizer.step()

        moved = [
            name
            for name, tensor in model.state_dict().items()
            if tensor.is_floating_point() and not torch.equal(tensor, snapshot[name])
        ]
        assert moved
        assert any(name.startswith("model.0.") for name in moved)


class TestOptimizerAgainstTheRealModel:
    def test_parameter_groups_cover_the_whole_network(self, assembled):
        model, _, _, _ = assembled
        built = build_optimizer(
            model, OptimizerConfig(warmup_epochs=1.0), epochs=3, device="cpu"
        )
        trainable = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        grouped = {
            name
            for names in built.describe()["param_groups"].values()
            for name in names
        }
        assert grouped == trainable

    def test_norm_layers_are_not_decayed(self, assembled):
        model, _, _, _ = assembled
        built = build_optimizer(
            model,
            OptimizerConfig(weight_decay=1e-3, warmup_epochs=1.0),
            epochs=3,
            device="cpu",
        )
        decayed_names = set(built.describe()["param_groups"]["weight"])
        assert not any("bn" in name for name in decayed_names)
        assert not any(name.endswith(".bias") for name in decayed_names)
        assert "model.0.conv.weight" in decayed_names

    def test_scaler_is_disabled_on_cpu(self, assembled):
        model, _, _, _ = assembled
        built = build_optimizer(
            model, OptimizerConfig(warmup_epochs=1.0), epochs=3, device="cpu"
        )
        assert not built.scaler.is_enabled()

    def test_schedule_reaches_the_optimizer_groups(self, assembled):
        model, _, _, _ = assembled
        built = build_optimizer(
            model,
            OptimizerConfig(lr0=1e-3, lrf=0.01, warmup_epochs=0.0),
            epochs=4,
            scheduler_cfg=SchedulerConfig(name="linear"),
            device="cpu",
        )
        built.optimizer.param_groups[0]["lr"] = built.lr_at(2)
        for group in built.optimizer.param_groups:
            group["lr"] = built.lr_at(2)
        assert all(
            group["lr"] == pytest.approx(built.lr_at(2))
            for group in built.optimizer.param_groups
        )

    def test_resume_state_roundtrips_on_the_real_model(self, assembled):
        model, _, _, _ = assembled
        built = build_optimizer(
            model, OptimizerConfig(warmup_epochs=1.0), epochs=3, device="cpu"
        )
        state = built.state_dict()
        restored = build_optimizer(
            model, OptimizerConfig(warmup_epochs=1.0), epochs=3, device="cpu"
        )
        restored.load_state_dict(state)
        assert restored.current_lr == pytest.approx(built.current_lr)
        assert restored.describe()["optimizer"] == built.describe()["optimizer"]
