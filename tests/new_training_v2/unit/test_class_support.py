"""Class-support masking: a class with no positives must not be trained by negatives.

The failure this prevents was measured on the real ``v022s`` run (KI-026):
``bicycle`` had zero training instances, received only "not a bicycle" signal
from 9 609 background images, and collapsed to the neutral logit. The student
then emitted zero bicycle detections at any threshold where the original emitted
522. No amount of KD or L2-SP recovered it, because both anchor to a teacher
output that the primary loss outvotes on nearly every anchor.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from new_training.losses.class_space import (  # noqa: E402
    build_mask,
    mask_cls_loss,
    mask_cls_loss_supported,
)


COCO_INDEX = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "airplane": 4,
    "bus": 5,
    "train": 6,
    "truck": 7,
    "boat": 8,
    "cat": 15,
    "dog": 16,
}


def _image_path():
    import tempfile
    from pathlib import Path

    from PIL import Image

    if not hasattr(_image_path, "_path"):
        handle = Path(tempfile.mkdtemp()) / "sample.png"
        Image.new("RGB", (64, 64), (128, 128, 128)).save(handle)
        _image_path._path = handle
    return _image_path._path


def _fixture(batch=2, anchors=5, nc=8):
    generator = torch.Generator().manual_seed(5)
    bce = torch.rand(batch, anchors, nc, generator=generator, requires_grad=True)
    targets = torch.zeros(batch, anchors, nc)
    return bce, targets


class TestSupportedMaskSilencesUnsupportedColumns:
    def test_a_column_absent_from_every_sample_receives_no_gradient(self):
        bce, targets = _fixture()
        targets[0, 0, 0] = 1.0
        targets[1, 0, 1] = 1.0
        mask = build_mask(list(range(8)), 8)
        supported = torch.zeros(2, 8)
        supported[0, 0] = 1.0
        supported[1, 1] = 1.0

        loss = mask_cls_loss_supported(bce, targets, mask, supported)
        loss.backward()
        assert bce.grad[..., 2].abs().sum().item() == pytest.approx(0.0)

    def test_the_same_column_does_receive_gradient_without_the_flag(self):
        bce, targets = _fixture()
        targets[0, 0, 0] = 1.0
        targets[1, 0, 1] = 1.0
        mask = build_mask(list(range(8)), 8)

        loss = mask_cls_loss(bce, targets, mask)
        loss.backward()
        assert bce.grad[..., 2].abs().sum().item() > 0.0

    def test_supported_columns_still_receive_gradient(self):
        bce, targets = _fixture()
        targets[0, 0, 0] = 1.0
        targets[1, 0, 1] = 1.0
        mask = build_mask(list(range(8)), 8)
        supported = torch.zeros(2, 8)
        supported[0, 0] = 1.0
        supported[1, 1] = 1.0

        loss = mask_cls_loss_supported(bce, targets, mask, supported)
        loss.backward()
        assert bce.grad[0, :, 0].abs().sum().item() > 0.0
        assert bce.grad[1, :, 1].abs().sum().item() > 0.0

    def test_a_column_supported_in_one_image_is_trained_there_only(self):
        bce, targets = _fixture()
        targets[0, 0, 2] = 1.0
        mask = build_mask(list(range(8)), 8)
        supported = torch.zeros(2, 8)
        supported[0, 2] = 1.0

        loss = mask_cls_loss_supported(bce, targets, mask, supported)
        loss.backward()
        assert bce.grad[0, :, 2].abs().sum().item() > 0.0
        assert bce.grad[1, :, 2].abs().sum().item() == pytest.approx(0.0)

    def test_a_sample_supporting_nothing_contributes_zero_not_nan(self):
        bce, targets = _fixture()
        mask = build_mask(list(range(8)), 8)
        supported = torch.zeros(2, 8)

        loss = mask_cls_loss_supported(bce, targets, mask, supported)
        assert torch.isfinite(loss).all()
        assert float(loss) == pytest.approx(0.0)

    def test_an_all_true_support_matches_the_plain_masked_loss(self):
        bce, targets = _fixture()
        targets[0, 0, 0] = 1.0
        targets[1, 1, 3] = 1.0
        mask = build_mask(list(range(8)), 8)
        supported = torch.ones(2, 8)

        plain = mask_cls_loss(bce, targets, mask)
        flagged = mask_cls_loss_supported(bce, targets, mask, supported)
        assert float(plain) == pytest.approx(float(flagged), rel=1e-6)

    def test_frozen_columns_stay_frozen_even_if_marked_supported(self):
        bce, targets = _fixture()
        targets[0, 0, 0] = 1.0
        mask = build_mask([0, 1], 8)
        supported = torch.ones(2, 8)

        loss = mask_cls_loss_supported(bce, targets, mask, supported)
        loss.backward()
        assert bce.grad[..., 5].abs().sum().item() == pytest.approx(0.0)


class TestSampleSupportFlags:
    def _criterion(self):
        class Hyp:
            box = 7.5
            cls = 0.5
            dfl = 1.5

        class Criterion:
            device = torch.device("cpu")
            stride = torch.tensor([8.0, 16.0, 32.0])
            nc = 8
            reg_max = 16
            hyp = Hyp()

        return Criterion()

    def _loss(self):
        from new_training.losses.detection import NativeDetectionLoss

        class Model:
            nc = 8
            names = {index: f"c{index}" for index in range(8)}
            args = None

        loss = NativeDetectionLoss.__new__(NativeDetectionLoss)
        loss.model = Model()
        loss.criterion = self._criterion()
        loss.class_mask = torch.ones(1, 1, 8)
        loss.positive_only = True
        return loss

    def test_flags_follow_the_batch_labels(self):
        loss = self._loss()
        batch = {
            "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
            "cls": torch.tensor([[2.0], [3.0], [5.0]]),
        }
        flags = loss.sample_support(batch, 2)
        assert flags.shape == (2, 8)
        assert flags[0, 2].item() == 1.0
        assert flags[0, 3].item() == 1.0
        assert flags[1, 5].item() == 1.0
        assert flags[0, 5].item() == 0.0
        assert flags[1, 2].item() == 0.0

    def test_an_empty_batch_supports_nothing(self):
        loss = self._loss()
        batch = {"batch_idx": torch.zeros(0), "cls": torch.zeros(0, 1)}
        flags = loss.sample_support(batch, 3)
        assert flags.shape == (3, 8)
        assert float(flags.sum()) == 0.0

    def test_out_of_range_labels_are_ignored_not_indexed(self):
        loss = self._loss()
        batch = {
            "batch_idx": torch.tensor([0.0, 0.0, 9.0]),
            "cls": torch.tensor([[2.0], [99.0], [1.0]]),
        }
        flags = loss.sample_support(batch, 2)
        assert flags[0, 2].item() == 1.0
        assert float(flags.sum()) == 1.0

    def test_positive_only_without_a_mask_is_refused(self):
        from new_training.losses.detection import CriterionError, NativeDetectionLoss

        class Model:
            nc = 8
            args = None

        with pytest.raises(CriterionError, match="positive_only requires a class mask"):
            NativeDetectionLoss(Model(), criterion=self._criterion(), positive_only=True)


class TestConfig:
    def test_positive_only_defaults_off(self):
        from new_training.config import ClassSupportConfig

        assert ClassSupportConfig().positive_only is False

    def test_the_block_parses(self):
        from new_training.config import ClassSupportConfig

        assert ClassSupportConfig(positive_only=True).positive_only is True


class TestTeacherSilenceIsVisibleAtLaunch:
    """A class the teacher never predicts cannot be preserved by distillation.

    Measured on `v022s`: across 400 training crops the teacher emitted zero
    bicycles — it called them person, boat and chair. The student then lost
    bicycles entirely while the aggregate KD ratio looked healthy (0.41x native).
    Nothing in the run log distinguished that from a class that was merely rare,
    so the count is now taken before training starts.
    """

    def _trainer(self, predicted: dict[str, float]):
        import torch

        class Teacher:
            def __call__(self, images):
                scores = torch.full((1, 80, 4), -20.0)
                for name, value in predicted.items():
                    index = COCO_INDEX[name]
                    scores[0, index, :] = float(torch.logit(torch.tensor(value)))
                return {"scores": scores}

        class Trainer:
            config = type(
                "Config",
                (),
                {"classes": tuple(COCO_INDEX), "imgsz": 320},
            )()
            _teacher = None
            _device = torch.device("cpu")

        trainer = Trainer()
        trainer._teacher = Teacher()
        return trainer

    def _call(self, trainer, names):
        from new_training.engine.trainer import Trainer

        sample = type("Sample", (), {"image_path": _image_path()})()
        trainer._sample_set = type(
            "SampleSet", (), {"by_split": lambda self, split: [sample]}
        )()
        return Trainer._teacher_silent_classes(trainer, names)

    def test_a_class_the_teacher_never_predicts_is_reported(self):
        trainer = self._trainer({"person": 0.9, "car": 0.8})
        names = {index: name for index, name in enumerate(COCO_INDEX)}
        silent = self._call(trainer, names)
        assert "bicycle" in silent
        assert "person" not in silent
        assert "car" not in silent

    def test_a_class_the_teacher_predicts_is_not_reported(self):
        trainer = self._trainer({"person": 0.9, "car": 0.8, "bicycle": 0.7})
        names = {index: name for index, name in enumerate(COCO_INDEX)}
        silent = self._call(trainer, names)
        assert "bicycle" not in silent

    def test_the_threshold_matches_the_kd_gate(self):
        from new_training.losses.distillation import DEFAULT_SCORE_THRESHOLD

        trainer = self._trainer({"person": DEFAULT_SCORE_THRESHOLD - 0.05})
        names = {index: name for index, name in enumerate(COCO_INDEX)}
        silent = self._call(trainer, names)
        assert "person" in silent

    def test_no_training_samples_reports_nothing_rather_than_everything(self):
        from new_training.engine.trainer import Trainer

        trainer = self._trainer({"person": 0.9})
        trainer._sample_set = type(
            "SampleSet", (), {"by_split": lambda self, split: []}
        )()
        names = {index: name for index, name in enumerate(COCO_INDEX)}
        assert Trainer._teacher_silent_classes(trainer, names) == []


class TestSupportDerivedMask:
    """A configured class the data cannot train must not be left trainable.

    D-045: a zero-support class must be *removed*, not left in the mask. Today
    that is only a warning in the run log, so a config listing ``bicycle`` on a
    dataset with no bicycles still trains its column and destroys it (KI-027:
    measured collapse from 522 detections to zero). The policy belongs in the
    mask, where a class the data cannot support keeps its frozen row and
    therefore keeps the teacher's behaviour by construction.
    """

    def test_a_class_below_the_support_floor_is_excluded_from_the_mask(self):
        from new_training.losses.class_space import spec_for, supported_classes

        kept, dropped = supported_classes(
            ["person", "car", "bicycle"],
            {"person": 3704, "car": 1781, "bicycle": 0},
            min_samples=1,
        )
        assert kept == ["person", "car"]
        assert dropped == ["bicycle"]
        spec = spec_for("coco80", kept, list(COCO_INDEX))
        assert 1 not in spec.indices, "bicycle (index 1) must be frozen, not trainable"

    def test_a_sparse_class_above_the_floor_stays_trainable(self):
        from new_training.losses.class_space import supported_classes

        kept, dropped = supported_classes(
            ["person", "cat", "dog"],
            {"person": 3704, "cat": 108, "dog": 15},
            min_samples=10,
        )
        assert kept == ["person", "cat", "dog"]
        assert dropped == []

    def test_a_sparse_class_below_the_floor_is_excluded(self):
        from new_training.losses.class_space import supported_classes

        kept, dropped = supported_classes(
            ["person", "cat", "dog"],
            {"person": 3704, "cat": 108, "dog": 3},
            min_samples=10,
        )
        assert kept == ["person", "cat"]
        assert dropped == ["dog"]

    def test_the_floor_defaults_to_one_so_only_true_zero_support_is_dropped(self):
        from new_training.config import ClassSupportConfig

        assert ClassSupportConfig().min_train_samples == 1

    def test_a_negative_floor_is_refused(self):
        from new_training.config import ClassSupportConfig, ConfigError

        with pytest.raises(ConfigError, match="min_train_samples"):
            ClassSupportConfig(min_train_samples=-1).validate()

    def test_the_block_parses_the_floor(self):
        from new_training.config import parse_new_training

        settings = parse_new_training({"class_support": {"min_train_samples": 10}})
        assert settings.class_support.min_train_samples == 10

    def test_an_unsupported_class_is_not_silently_dropped_from_a_strict_run(self):
        """Dropping a class changes what the model reports; it must be visible."""
        from new_training.losses.class_space import supported_classes

        kept, dropped = supported_classes(
            ["person", "car", "bicycle"], {"person": 5, "car": 5, "bicycle": 0},
            min_samples=1,
        )
        assert dropped == ["bicycle"]
        assert "bicycle" not in kept


class TestTeacherSilenceLooksAtTheWholeTrainingSet:
    """Probing 64 crops finds rare classes only by luck.

    The silence check read ``train[:64]``, and train is ordered by camera. On
    v023ss that window held 1 `cat` crop out of 103, and the teacher does fire
    on cat (39 of 40 crops checked directly). The check reported cat silent, and
    the launch warning told the operator that distillation could not preserve the
    one class the false-positive work was about -- a false alarm that costs a
    real class its credibility.

    A class this rare is exactly the one worth asking about, so the probe must
    reach every class that has training samples rather than the first N rows.
    """

    def _trainer(self, fires_on: set[str], cat_marker: float = 0.9):
        import torch

        class Teacher:
            def __call__(self, images):
                scores = torch.full((images.shape[0], 80, 4), -20.0)
                for row in range(images.shape[0]):
                    red = float(images[row, 0].mean())
                    for name in fires_on:
                        if name == "cat" and red < cat_marker:
                            continue
                        scores[row, COCO_INDEX[name], :] = float(
                            torch.logit(torch.tensor(0.9))
                        )
                return {"scores": scores}

        class Trainer:
            config = type(
                "TrainerConfig", (), {"classes": tuple(COCO_INDEX), "imgsz": 320}
            )()
            _device = torch.device("cpu")
            _teacher = None

        trainer = Trainer()
        trainer._teacher = Teacher()
        return trainer

    def _call(self, trainer, samples):
        from new_training.engine.trainer import Trainer

        trainer._sample_set = type(
            "SampleSet", (), {"by_split": lambda self, split: samples}
        )()
        names = {index: name for name, index in COCO_INDEX.items()}
        return Trainer._teacher_silent_classes(trainer, names)

    def _sample(self, index, labels, red=0.0):
        import tempfile
        from pathlib import Path

        from PIL import Image

        if not hasattr(self, "_dir"):
            self._dir = Path(tempfile.mkdtemp())
        path = self._dir / f"s{index}.png"
        Image.new("RGB", (64, 64), (int(red * 255), 40, 40)).save(path)
        return type(
            "Sample",
            (),
            {"sample_id": f"s{index}", "image_path": path, "labels": labels},
        )()

    def test_a_rare_class_beyond_the_first_probe_window_is_not_called_silent(self):
        samples = [self._sample(i, ("person",)) for i in range(120)]
        samples.append(self._sample(999, ("cat",), red=1.0))
        trainer = self._trainer({"person", "cat"})
        silent = self._call(trainer, samples)
        assert "cat" not in silent

    def test_a_class_with_samples_the_teacher_never_fires_on_is_still_silent(self):
        samples = [self._sample(i, ("person",)) for i in range(100)]
        samples.append(self._sample(999, ("bicycle",)))
        trainer = self._trainer({"person"})
        silent = self._call(trainer, samples)
        assert "bicycle" in silent
