"""Unit tests: model construction, class-space safety and teacher freezing."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from new_training.models import (  # noqa: E402
    HeadSpaceError,
    Teacher,
    arch_hash,
    build_student,
    cfg_namespace,
    model_nc,
    resolve_source,
)

NAMES = {0: "person", 1: "cat"}


@pytest.fixture(scope="module")
def tiny_model():
    model, student = build_student(
        "yolov8n.yaml", nc=2, names=NAMES, imgsz=128, overrides={}
    )
    return model, student


class TestResolveSource:
    def test_bare_candidate_name_gets_pt_suffix(self):
        assert resolve_source("yolov8n") == ("weights", "yolov8n.pt")

    def test_existing_local_path_is_used_verbatim(self, tmp_path):
        path = tmp_path / "custom.pt"
        path.write_bytes(b"stub")
        assert resolve_source(str(path)) == ("weights", str(path))

    def test_existing_yaml_is_a_yaml_source(self, tmp_path):
        path = tmp_path / "custom.yaml"
        path.write_text("nc: 2\n", encoding="utf-8")
        assert resolve_source(str(path)) == ("yaml", str(path))

    def test_missing_explicit_pt_path_is_not_rewritten(self):
        assert resolve_source("checkpoints/mine.pt") == ("weights", "checkpoints/mine.pt")

    def test_empty_source_rejected(self):
        from new_training.models import ModelBuildError

        with pytest.raises(ModelBuildError, match="empty"):
            resolve_source("  ")


class TestCfgNamespace:
    def test_has_loss_gains(self, tiny_model):
        model, _ = tiny_model
        namespace = cfg_namespace(model)
        assert namespace.box > 0
        assert namespace.cls > 0
        assert namespace.dfl > 0

    def test_overrides_apply(self, tiny_model):
        model, _ = tiny_model
        namespace = cfg_namespace(model, {"imgsz": 96, "box": 3.0})
        assert namespace.imgsz == 96
        assert namespace.box == 3.0

    def test_positional_get_cfg_would_drop_defaults(self):
        """Documents the trap this helper exists to avoid."""
        from ultralytics.cfg import get_cfg

        broken = get_cfg({"imgsz": 160})
        assert not hasattr(broken, "box")
        fixed = get_cfg(overrides={"imgsz": 160})
        assert hasattr(fixed, "box")


class TestBuildStudent:
    def test_yaml_source_builds_requested_class_space(self, tiny_model):
        model, student = tiny_model
        assert model_nc(model) == 2
        assert student.nc == 2
        assert student.names == NAMES
        assert model.model[-1].nc == 2

    def test_model_args_is_a_namespace_with_gains(self, tiny_model):
        model, _ = tiny_model
        assert not isinstance(model.args, dict)
        assert model.args.box > 0

    def test_parameters_are_trainable(self, tiny_model):
        model, _ = tiny_model
        assert all(parameter.requires_grad for parameter in model.parameters())

    def test_bad_names_rejected(self):
        from new_training.models import ModelBuildError

        with pytest.raises(ModelBuildError, match="class indices"):
            build_student("yolov8n.yaml", nc=2, names={0: "a"}, imgsz=128)

    def test_non_positive_nc_rejected(self):
        from new_training.models import ModelBuildError

        with pytest.raises(ModelBuildError, match="nc must be positive"):
            build_student("yolov8n.yaml", nc=0, names={}, imgsz=128)

    def test_teacher_and_student_do_not_share_storage(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        student_ptrs = {parameter.data_ptr() for parameter in model.parameters()}
        teacher_ptrs = {parameter.data_ptr() for parameter in teacher.parameters()}
        assert not (student_ptrs & teacher_ptrs)


class TestHeadSpace:
    def test_mismatched_checkpoint_raises_by_default(self, tmp_path):
        source = tmp_path / "eighty.pt"
        from ultralytics import YOLO

        YOLO("yolov8n.yaml").save(str(source))
        with pytest.raises(HeadSpaceError, match="does not match the dataset"):
            build_student(str(source), nc=2, names=NAMES, imgsz=128)

    def test_error_explains_the_rebuild_consequence(self, tmp_path):
        source = tmp_path / "eighty.pt"
        from ultralytics import YOLO

        YOLO("yolov8n.yaml").save(str(source))
        with pytest.raises(HeadSpaceError) as excinfo:
            build_student(str(source), nc=2, names=NAMES, imgsz=128)
        message = str(excinfo.value)
        assert "class branch" in message
        assert "allow_head_rebuild=True" in message

    def test_rebuild_keeps_backbone_and_box_branch(self, tmp_path):
        from ultralytics import YOLO

        source = tmp_path / "eighty.pt"
        YOLO("yolov8n.yaml").save(str(source))
        original = YOLO(str(source)).model

        model, _ = build_student(
            str(source), nc=2, names=NAMES, imgsz=128, allow_head_rebuild=True
        )
        assert model.model[-1].nc == 2
        before = original.state_dict()
        after = model.state_dict()
        assert torch.equal(after["model.0.conv.weight"], before["model.0.conv.weight"])
        assert torch.equal(
            after["model.22.cv2.0.0.conv.weight"], before["model.22.cv2.0.0.conv.weight"]
        )
        assert not torch.equal(
            after["model.22.cv3.0.0.conv.weight"], before["model.22.cv3.0.0.conv.weight"]
        )


class TestArchHash:
    def test_stable_across_instances(self):
        first, _ = build_student("yolov8n.yaml", nc=2, names=NAMES, imgsz=128)
        second, _ = build_student("yolov8n.yaml", nc=2, names=NAMES, imgsz=128)
        assert arch_hash(first) == arch_hash(second)

    def test_changes_with_class_space(self):
        two, _ = build_student("yolov8n.yaml", nc=2, names=NAMES, imgsz=128)
        three, _ = build_student(
            "yolov8n.yaml", nc=3, names={0: "a", 1: "b", 2: "c"}, imgsz=128
        )
        assert arch_hash(two) != arch_hash(three)

    def test_ignores_values(self):
        model, _ = build_student("yolov8n.yaml", nc=2, names=NAMES, imgsz=128)
        before = arch_hash(model)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.5)
        assert arch_hash(model) == before


class TestTeacher:
    def test_all_parameters_frozen(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        assert not any(parameter.requires_grad for parameter in teacher.parameters())

    def test_train_call_is_a_no_op(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        teacher.train()
        assert not teacher.model.training
        assert not teacher.model.model[-1].training

    def test_batch_norm_stays_in_eval(self, tiny_model):
        from torch import nn

        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        teacher.train()
        batch_norms = [
            module for module in teacher.model.modules() if isinstance(module, nn.BatchNorm2d)
        ]
        assert batch_norms
        assert not any(module.training for module in batch_norms)

    def test_raw_forward_returns_raw_dict(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        raw = teacher.raw_forward(torch.randn(1, 3, 128, 128))
        assert set(raw) >= {"boxes", "scores", "feats"}
        assert raw["scores"].shape[1] == 2

    def test_raw_forward_matches_eval_tuple_bitwise(self, tiny_model):
        """``train_bn=False`` reproduces the eval-mode function exactly."""
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        images = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            _, eval_raw = teacher.model(images)
        toggled = teacher.raw_forward(images, train_bn=False)
        assert torch.equal(toggled["boxes"], eval_raw["boxes"])
        assert torch.equal(toggled["scores"], eval_raw["scores"])

    def test_default_forward_uses_batch_statistics(self, tiny_model):
        """The KD regime differs from the eval function; that is the whole point."""
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        images = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            _, eval_raw = teacher.model(images)
        kd_raw = teacher.raw_forward(images)
        assert not torch.equal(kd_raw["scores"], eval_raw["scores"])

    def test_default_forward_matches_a_train_mode_student(self, tiny_model):
        """The default regime must equal the student's, which is what KD compares.

        This is the positive half of the regime test: the KD forward is only
        meaningful if a teacher and a student holding the same weights produce the
        same raw outputs. Measured bit-identical, so the assertion is exact rather
        than a tolerance.
        """
        model, student = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        images = torch.randn(2, 3, 128, 128)

        student.set_train_mode()
        student_raw = student.raw_forward(images)
        kd_raw = teacher.raw_forward(images)

        assert torch.equal(kd_raw["boxes"], student_raw["boxes"])
        assert torch.equal(kd_raw["scores"], student_raw["scores"])

    def test_eval_regime_forward_does_not_match_a_train_mode_student(self, tiny_model):
        """Guards against silently switching the default back to eval statistics."""
        model, student = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        images = torch.randn(2, 3, 128, 128)

        student.set_train_mode()
        student_raw = student.raw_forward(images)
        eval_raw = teacher.raw_forward(images, train_bn=False)

        assert not torch.equal(eval_raw["scores"], student_raw["scores"])

    def test_default_forward_leaves_every_buffer_bit_identical(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        before = {
            name: value.clone() for name, value in teacher.model.named_buffers()
        }
        teacher.raw_forward(torch.randn(2, 3, 128, 128))
        after = dict(teacher.model.named_buffers())
        for name, reference in before.items():
            assert torch.equal(after[name], reference), name
        teacher.assert_frozen()

    def test_forward_restores_eval_mode_afterwards(self, tiny_model):
        from torch import nn

        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        teacher.raw_forward(torch.randn(2, 3, 128, 128))
        batch_norms = [
            module for module in teacher.model.modules() if isinstance(module, nn.BatchNorm2d)
        ]
        assert not any(module.training for module in batch_norms)
        assert not any(module.track_running_stats is False for module in batch_norms)

    def test_raw_forward_restores_mode(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        teacher.raw_forward(torch.randn(1, 3, 128, 128))
        assert not teacher.model.training
        assert not teacher.model.model[-1].training

    def test_assert_frozen_passes_initially(self, tiny_model):
        model, _ = tiny_model
        Teacher(model, nc=2, names=NAMES).assert_frozen()

    def test_assert_frozen_detects_moved_parameter(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        with torch.no_grad():
            next(teacher.model.parameters()).add_(1.0)
        with pytest.raises(RuntimeError, match="parameters changed"):
            teacher.assert_frozen()

    def test_assert_frozen_detects_a_one_ulp_change(self, tiny_model):
        """The check is exact, not tolerance-based.

        A teacher that drifted by one representable float would still be "almost"
        the right reference, but the invariant is that it cannot drift at all; a
        tolerance would let a real bug hide under it.
        """
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        parameter = next(teacher.model.parameters())
        with torch.no_grad():
            flat = parameter.view(-1)
            flat[0] = torch.nextafter(flat[0], torch.tensor(float("inf")))
        with pytest.raises(RuntimeError, match="parameters changed"):
            teacher.assert_frozen()

    def test_assert_frozen_detects_a_shared_storage_alias(self, tiny_model):
        """A teacher weight aliased by a live tensor is drift waiting to happen."""
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        alias = teacher.model.model[0].conv.weight
        with torch.no_grad():
            alias.add_(0.25)
        with pytest.raises(RuntimeError, match="parameters changed"):
            teacher.assert_frozen()

    def test_assert_frozen_detects_a_removed_parameter(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        del teacher.model.model[0]
        with pytest.raises(RuntimeError, match="parameters changed"):
            teacher.assert_frozen()

    def test_parameter_snapshot_costs_bytes_not_a_weight_copy(self, tiny_model):
        """The snapshot must not double the teacher's memory.

        A full clone would cost one float per weight; fingerprinting costs 32
        bytes per parameter. Asserted on the recorded size so a future change back
        to cloning fails here rather than silently doubling RAM on a real model.
        """
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        snapshot = teacher._parameter_snapshot
        total_parameters = sum(
            parameter.numel() for parameter in model.parameters()
        )
        stored = sum(len(shape) * 8 + len(digest) for shape, digest in snapshot.values())
        clone_bytes = total_parameters * 4
        assert stored < clone_bytes / 100
        assert all(len(digest) == 32 for _, digest in snapshot.values())

    def test_assert_frozen_has_no_false_positive_after_kd_forwards(self, tiny_model):
        """Batch-statistics forwards must not look like drift.

        ``raw_forward`` runs BN with the batch's statistics; if that regime leaked
        into a buffer the teacher would be flagged on the next check, and the
        KD path would be unusable.
        """
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        for _ in range(3):
            teacher.raw_forward(torch.randn(2, 3, 128, 128))
        teacher.assert_frozen()

    def test_assert_frozen_detects_buffer_drift(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        buffer = next(teacher.model.buffers())
        with torch.no_grad():
            buffer.add_(1.0)
        with pytest.raises(RuntimeError, match="buffers changed"):
            teacher.assert_frozen()

    def test_assert_frozen_detects_a_gradient(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        parameter = next(teacher.model.parameters())
        parameter.grad = torch.ones_like(parameter)
        with pytest.raises(RuntimeError, match="gradients"):
            teacher.assert_frozen()

    def test_param_count_is_positive(self, tiny_model):
        model, _ = tiny_model
        assert Teacher(model, nc=2, names=NAMES).param_count() > 0

    def test_state_digest_is_stable(self, tiny_model):
        model, _ = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        assert teacher.state_digest() == teacher.state_digest()


class TestTeacherSurvivesAStudentStep:
    def test_teacher_bit_identical_after_optimizer_step(self, tiny_model):
        model, student = tiny_model
        teacher = Teacher(model, nc=2, names=NAMES)
        before = {name: value.clone() for name, value in teacher.model.state_dict().items()}
        digest_before = teacher.state_digest()

        images = torch.randn(2, 3, 128, 128)
        optimizer = torch.optim.SGD(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=0.1,
        )
        student.set_train_mode()
        raw = student.raw_forward(images)
        loss = raw["scores"].pow(2).mean() + raw["boxes"].pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        after = teacher.model.state_dict()
        for name, value in before.items():
            assert torch.equal(value, after[name]), name
        assert teacher.state_digest() == digest_before
        teacher.assert_frozen()
        assert not teacher.model.training
