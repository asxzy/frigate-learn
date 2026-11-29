"""Structural retention: a frozen trunk keeps frozen class rows meaningful.

The measured failure this prevents (EXP-038, KI-030): the 50-epoch run lost 25 of
28 classes even though the unconfigured class rows were bit-identical to the
teacher (cosine ``1.0000``, bias delta ``0.0000``). The rows were preserved and
the classes still died, because the shared trunk they read through had moved --
running variance drifted by a median of ``101x``. Restoring the trunk from the
teacher reproduced all 12 measurable frozen classes *exactly* on 250 val images.

These tests pin the two properties that make that reproduction possible:

* only the per-class projection rows stay trainable;
* the trunk's BatchNorm cannot normalise differently in training than at inference.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from new_training.config import ClassSupportConfig, ConfigError  # noqa: E402
from new_training.engine.trainer import (  # noqa: E402
    _freeze_trunk,
    _hold_frozen_batch_norm,
    _is_class_row,
    _pin_batch_norm,
)


def _head_model():
    """A miniature v8-shaped head: two cv3 levels plus a box branch and a backbone."""
    from torch import nn

    class Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cv2 = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1))
            self.cv3 = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(8, 8, 3, padding=1),
                        nn.BatchNorm2d(8),
                        nn.Conv2d(8, 4, 1),
                    )
                    for _ in range(3)
                ]
            )

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8)
            )
            self.model = nn.ModuleList([self.backbone, Head()])

        def forward(self, x):
            features = self.backbone(x)
            return torch.cat(
                [level(features).flatten(1) for level in self.model[1].cv3], dim=1
            )

    return Tiny()


def _v8_row_names():
    return {
        f"model.1.cv3.{level}.2.{part}"
        for level in range(3)
        for part in ("weight", "bias")
    }


class TestClassRowSelection:
    def test_selects_exactly_the_projection_rows(self):
        model = _head_model()
        selected = {
            name for name, _ in model.named_parameters() if _is_class_row(name)
        }
        assert selected == _v8_row_names()

    def test_hidden_convs_are_not_rows(self):
        assert not _is_class_row("model.22.cv3.0.0.conv.weight")
        assert not _is_class_row("model.22.cv3.0.1.bn.weight")
        assert not _is_class_row("model.22.cv2.0.2.weight")

    def test_batchnorm_parameters_are_not_rows(self):
        assert not _is_class_row("model.22.cv3.2.2.bn.weight")

    def test_box_branch_rows_are_not_rows(self):
        assert not _is_class_row("model.22.cv2.2.2.weight")


class TestFreezeTrunk:
    def test_only_class_rows_remain_trainable(self):
        model = _head_model()
        trainable, frozen = _freeze_trunk(model)

        assert set(trainable) == _v8_row_names()
        assert not set(trainable) & set(frozen)

        for name, parameter in model.named_parameters():
            assert parameter.requires_grad == _is_class_row(name), name

    def test_every_parameter_is_accounted_for(self):
        model = _head_model()
        trainable, frozen = _freeze_trunk(model)
        assert len(trainable) + len(frozen) == len(list(model.parameters()))

    def test_backbone_is_frozen(self):
        model = _head_model()
        _freeze_trunk(model)
        assert not model.backbone[0].weight.requires_grad
        assert not model.backbone[1].weight.requires_grad


class TestBatchNormPinning:
    def test_momentum_zero_means_statistics_cannot_move(self):
        model = _head_model()
        pinned = _pin_batch_norm(model)
        assert pinned

        model.train()
        before = {
            name: module.running_var.clone()
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.BatchNorm2d)
        }
        for _ in range(4):
            model(torch.randn(4, 3, 8, 8) * 7 + 3)
        after = {
            name: module.running_var
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.BatchNorm2d)
        }
        for name in before:
            assert torch.equal(before[name], after[name]), name

    def test_frozen_batch_norm_is_held_in_eval_mode(self):
        model = _head_model()
        names = _pin_batch_norm(model)
        model.train()
        held = _hold_frozen_batch_norm(model, names)

        assert held == len(names)
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                assert not module.training, name

    def test_holding_survives_a_train_mode_call(self):
        model = _head_model()
        names = _pin_batch_norm(model)
        model.train()
        _hold_frozen_batch_norm(model, names)
        model.train()
        _hold_frozen_batch_norm(model, names)

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                assert not module.training, name

    def test_holding_an_empty_selection_is_a_no_op(self):
        model = _head_model()
        model.train()
        assert _hold_frozen_batch_norm(model, []) == 0
        assert all(
            module.training
            for module in model.modules()
            if isinstance(module, torch.nn.BatchNorm2d)
        )


class TestTrunkConfig:
    def test_default_is_train(self):
        assert ClassSupportConfig().trunk == "train"

    def test_frozen_is_accepted(self):
        ClassSupportConfig(trunk="frozen").validate()

    def test_unknown_policy_is_rejected(self):
        with pytest.raises(ConfigError, match="trunk"):
            ClassSupportConfig(trunk="half").validate()


class TestFrozenRowIdentity:
    """A frozen row over a frozen feature must be bit-identical to the original.

    This is the property the whole policy rests on, asserted numerically: with the
    trunk held, training cannot move the features a class row reads, so a row whose
    gradient is masked off produces exactly the logit it produced before.
    """

    def test_frozen_trunk_features_are_bit_identical(self):
        torch.manual_seed(0)
        model = _head_model()
        _freeze_trunk(model)
        names = _pin_batch_norm(model)
        model.train()
        _hold_frozen_batch_norm(model, names)

        inputs = torch.randn(4, 3, 8, 8)
        features_before = model.backbone(inputs).detach().clone()
        frozen_before = model.backbone[0].weight.detach().clone()

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(trainable, lr=0.5)
        for _ in range(3):
            optimizer.zero_grad()
            model(inputs).pow(2).mean().backward()
            optimizer.step()

        assert torch.equal(model.backbone[0].weight, frozen_before)
        assert torch.equal(model.backbone(inputs), features_before)

    def test_masked_row_is_bit_identical_while_selected_row_moves(self):
        torch.manual_seed(0)
        model = _head_model()
        _freeze_trunk(model)
        names = _pin_batch_norm(model)
        model.train()
        _hold_frozen_batch_norm(model, names)

        layer = model.model[1].cv3[0][2]
        selected = 0
        masked = 2

        inputs = torch.randn(4, 3, 8, 8)
        row_before = layer.weight.detach().clone()

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(trainable, lr=0.5)
        for _ in range(3):
            optimizer.zero_grad()
            model(inputs).pow(2).mean().backward()
            for parameter in model.parameters():
                if parameter.grad is not None and parameter.shape == layer.weight.shape:
                    gradient = parameter.grad
                    gradient[masked] = 0.0
            optimizer.step()

        row_after = layer.weight.detach()
        assert torch.equal(row_after[masked], row_before[masked])
        assert not torch.equal(row_after[selected], row_before[selected])

    def test_masked_row_logits_unchanged_on_a_single_level(self):
        torch.manual_seed(0)
        model = _head_model()
        _freeze_trunk(model)
        names = _pin_batch_norm(model)
        model.train()
        _hold_frozen_batch_norm(model, names)

        level = model.model[1].cv3[0]
        selected, masked = 0, 2
        inputs = torch.randn(4, 3, 8, 8)

        features = model.backbone(inputs).detach()
        before = level(features).detach().clone()

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(trainable, lr=0.5)
        for _ in range(3):
            optimizer.zero_grad()
            model(inputs).pow(2).mean().backward()
            layer = level[2]
            if layer.weight.grad is not None:
                layer.weight.grad[masked] = 0.0
                layer.bias.grad[masked] = 0.0
            optimizer.step()

        with torch.no_grad():
            after = level(model.backbone(inputs).detach())

        assert torch.equal(after[:, masked], before[:, masked])
        assert not torch.equal(after[:, selected], before[:, selected])

    def test_trainable_rows_do_move(self):
        torch.manual_seed(0)
        model = _head_model()
        _freeze_trunk(model)
        names = _pin_batch_norm(model)
        model.train()
        _hold_frozen_batch_norm(model, names)

        inputs = torch.randn(4, 3, 8, 8)
        row_before = model.model[1].cv3[0][2].weight.detach().clone()

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(trainable, lr=0.5)
        optimizer.zero_grad()
        model(inputs).pow(2).mean().backward()
        optimizer.step()

        assert not torch.equal(model.model[1].cv3[0][2].weight, row_before)


class TestYamlWiring:
    """The policy must be reachable from the YAML block, not only from Python.

    KI-030 survived a full 50-epoch production run partly because no test asserted
    that a `new_training:` setting reached the trainer. These tests close that gap:
    they parse the block the operator actually writes.
    """

    def test_trunk_policy_parses_from_the_yaml_block(self):
        from new_training.config import parse_new_training

        settings = parse_new_training({"class_support": {"trunk": "frozen"}})
        assert settings.class_support.trunk == "frozen"

    def test_absent_block_defaults_to_a_trainable_trunk(self):
        from new_training.config import parse_new_training

        assert parse_new_training(None).class_support.trunk == "train"
        assert parse_new_training({}).class_support.trunk == "train"

    def test_both_policies_can_be_set_together(self):
        from new_training.config import parse_new_training

        settings = parse_new_training(
            {"class_support": {"trunk": "frozen", "positive_only": True}}
        )
        assert settings.class_support.trunk == "frozen"
        assert settings.class_support.positive_only is True

    def test_an_invalid_policy_is_rejected_at_parse_time(self):
        from new_training.config import ConfigError, parse_new_training

        with pytest.raises(ConfigError, match="trunk"):
            parse_new_training({"class_support": {"trunk": "partial"}})


class TestMaskedRowsDoNotDrift:
    """A zero gradient is not a freeze when the optimizer is AdamW.

    AdamW applies decoupled weight decay to every parameter in the optimizer, so
    a class row the mask excludes still shrinks by `lr * weight_decay` per step.
    Measured on the two 12-epoch runs: unmasked rows drifted up to 2.8e-3 with
    identically zero gradients, while the bias rows (no decay) did not move at
    all. That is decoupled decay, not a gradient leak.

    The drift is small per step and large over a run, and it lands on exactly the
    classes retention is supposed to protect, so it is pinned here.
    """

    def _model_and_mask(self):
        from ultralytics import YOLO

        from new_training.engine.trainer import _freeze_trunk
        from new_training.losses.class_space import build_mask

        model = YOLO("yolov8s.pt").model.float()
        _freeze_trunk(model)
        mask = build_mask([0, 2, 15], 80)
        return model, mask

    def test_adamw_moves_a_zero_gradient_row_without_a_guard(self):
        """The failure the guard exists for, demonstrated on the raw optimizer."""
        import torch

        parameter = torch.nn.Parameter(torch.full((80, 4), 0.05))
        optimizer = torch.optim.AdamW([parameter], lr=0.01, weight_decay=0.001)
        before = parameter.detach().clone()
        for _ in range(600):
            optimizer.zero_grad()
            parameter.grad = torch.zeros_like(parameter)
            optimizer.step()
        assert (parameter.detach() - before).abs().max().item() > 1e-4

    def test_the_guard_keeps_masked_rows_bit_identical(self):
        import torch

        from new_training.engine.trainer import (
            _restore_masked_rows,
            _snapshot_masked_rows,
        )

        model, mask = self._model_and_mask()
        snapshot = _snapshot_masked_rows(model, mask)
        trainable = torch.as_tensor(mask).bool().reshape(-1)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=0.01,
            weight_decay=0.001,
        )
        for _ in range(50):
            optimizer.zero_grad()
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.grad = torch.zeros_like(parameter)
            optimizer.step()
            _restore_masked_rows(snapshot)

        for parameter, _, original in snapshot:
            assert torch.equal(parameter.detach()[~trainable], original[~trainable])

    def test_the_guard_leaves_trainable_rows_free_to_move(self):
        import torch

        from new_training.engine.trainer import (
            _restore_masked_rows,
            _snapshot_masked_rows,
        )

        model, mask = self._model_and_mask()
        snapshot = _snapshot_masked_rows(model, mask)
        trainable = torch.as_tensor(mask).bool().reshape(-1)

        target = next(
            p for n, p in model.named_parameters() if n.endswith("cv3.0.2.bias")
        )
        before = target.detach().clone()
        optimizer = torch.optim.AdamW([target], lr=0.05, weight_decay=0.0)
        for _ in range(10):
            optimizer.zero_grad()
            target.grad = torch.ones_like(target)
            optimizer.step()
            _restore_masked_rows(snapshot)
        assert (target.detach()[trainable] - before[trainable]).abs().max().item() > 0

    def test_a_snapshot_of_everything_trainable_is_empty(self):
        from new_training.engine.trainer import _snapshot_masked_rows

        model, _ = self._model_and_mask()
        assert _snapshot_masked_rows(model, None) == []
        all_on = __import__("torch").ones(1, 1, 80)
        assert _snapshot_masked_rows(model, all_on) == []
