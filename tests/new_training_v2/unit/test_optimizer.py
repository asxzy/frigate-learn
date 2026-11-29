"""Unit tests: optimizer parameter groups, schedule semantics and AMP gating."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from new_training.config import OptimizerConfig, SchedulerConfig  # noqa: E402
from new_training.engine.optimizer import (  # noqa: E402
    LearningRateSchedule,
    OptimizerConfigError,
    build_optimizer,
    build_scaler,
    split_parameter_groups,
)


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, bias=True)
        self.norm = nn.BatchNorm2d(4)
        self.head = nn.Linear(4, 2, bias=True)
        self.frozen = nn.Linear(4, 4, bias=True)
        for parameter in self.frozen.parameters():
            parameter.requires_grad_(False)

    def forward(self, x):
        x = self.norm(self.conv(x))
        return self.head(x.mean(dim=(2, 3)))


def config(**overrides):
    return OptimizerConfig(**overrides)


def step_once(model, built) -> None:
    """One optimizer step, so the scheduler is advanced in its normal order."""
    loss = model(torch.randn(1, 3, 8, 8)).mean()
    built.zero_grad()
    loss.backward()
    built.optimizer.step()


class TestParameterGroups:
    def test_bias_goes_to_the_bias_group(self):
        groups = split_parameter_groups(Net())
        assert "conv.bias" in groups.names()["bias"]
        assert "head.bias" in groups.names()["bias"]

    def test_norm_parameters_go_to_the_norm_group(self):
        groups = split_parameter_groups(Net())
        assert "norm.weight" in groups.names()["norm"]
        assert "norm.bias" in groups.names()["norm"]

    def test_conv_and_linear_weights_go_to_the_weight_group(self):
        groups = split_parameter_groups(Net())
        assert "conv.weight" in groups.names()["weight"]
        assert "head.weight" in groups.names()["weight"]

    def test_frozen_parameters_are_absent(self):
        groups = split_parameter_groups(Net())
        all_names = {
            name for names in groups.names().values() for name in names
        }
        assert not any(name.startswith("frozen.") for name in all_names)

    def test_every_trainable_parameter_appears_exactly_once(self):
        model = Net()
        groups = split_parameter_groups(model)
        listed = [name for names in groups.names().values() for name in names]
        expected = [
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        ]
        assert sorted(listed) == sorted(expected)
        assert len(listed) == len(set(listed))


class TestWeightDecay:
    def test_no_decay_on_bias_or_norm(self):
        model = Net()
        optimizer = build_optimizer(model, config(), epochs=10).optimizer
        decayed: set[str] = set()
        undecayed: set[str] = set()
        name_by_id = dict(model.named_parameters())
        id_by_name = {name: id(parameter) for name, parameter in name_by_id.items()}
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                name = next(
                    key for key, value in id_by_name.items() if value == id(parameter)
                )
                if group["weight_decay"] > 0:
                    decayed.add(name)
                else:
                    undecayed.add(name)
        assert "conv.weight" in decayed
        assert "head.weight" in decayed
        assert "conv.bias" in undecayed
        assert "head.bias" in undecayed
        assert "norm.weight" in undecayed
        assert "norm.bias" in undecayed

    def test_configured_weight_decay_is_applied(self):
        optimizer = build_optimizer(
            Net(), config(weight_decay=0.123), epochs=10
        ).optimizer
        decays = {group["weight_decay"] for group in optimizer.param_groups}
        assert 0.123 in decays
        assert 0.0 in decays

    def test_frozen_parameters_absent_from_the_optimizer(self):
        model = Net()
        optimizer = build_optimizer(model, config(), epochs=10).optimizer
        optimized = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        for name, parameter in model.named_parameters():
            if name.startswith("frozen."):
                assert id(parameter) not in optimized


class TestOptimizerChoice:
    def test_auto_resolves_to_adamw(self):
        assert build_optimizer(Net(), config(name="auto"), epochs=10).name == "adamw"

    def test_explicit_sgd(self):
        optimizer = build_optimizer(Net(), config(name="sgd"), epochs=10).optimizer
        assert isinstance(optimizer, torch.optim.SGD)

    def test_explicit_adam(self):
        optimizer = build_optimizer(Net(), config(name="adam"), epochs=10).optimizer
        assert isinstance(optimizer, torch.optim.Adam)

    def test_unknown_optimizer_rejected(self):
        with pytest.raises(OptimizerConfigError, match="not one of"):
            build_optimizer(Net(), config(name="lbfgs"), epochs=10)

    def test_fully_frozen_model_rejected(self):
        model = Net()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with pytest.raises(OptimizerConfigError, match="no trainable parameters"):
            build_optimizer(model, config(), epochs=10)

    def test_zero_epochs_rejected(self):
        with pytest.raises(OptimizerConfigError, match="epochs must be >= 1"):
            build_optimizer(Net(), config(), epochs=0)


class TestSchedule:
    def test_linear_reaches_lrf_at_the_last_epoch(self):
        schedule = LearningRateSchedule(
            lr0=1.0, lrf=0.01, epochs=10, warmup_epochs=0, mode="linear"
        )
        assert schedule.lr_at(0) == pytest.approx(1.0)
        assert schedule.lr_at(9) == pytest.approx(0.01)
        assert schedule.lr_at(4) == pytest.approx(1.0 - (4 / 9) * 0.99)

    def test_cosine_endpoints(self):
        schedule = LearningRateSchedule(
            lr0=1.0, lrf=0.01, epochs=10, warmup_epochs=0, mode="cosine"
        )
        assert schedule.lr_at(0) == pytest.approx(1.0)
        assert schedule.lr_at(9) == pytest.approx(0.01, rel=1e-6)
        midpoint = schedule.lr_at(5)
        assert 0.01 < midpoint < 1.0

    def test_cosine_is_monotone_decreasing(self):
        schedule = LearningRateSchedule(
            lr0=1.0, lrf=0.0, epochs=20, warmup_epochs=0, mode="cosine"
        )
        values = [schedule.lr_at(epoch) for epoch in range(20)]
        assert all(later <= earlier + 1e-12 for earlier, later in zip(values, values[1:]))

    def test_constant_holds_lr0(self):
        schedule = LearningRateSchedule(
            lr0=1.0, lrf=0.5, epochs=10, warmup_epochs=0, mode="constant"
        )
        assert all(schedule.lr_at(epoch) == pytest.approx(1.0) for epoch in range(10))

    def test_warmup_rises_to_lr0(self):
        schedule = LearningRateSchedule(
            lr0=1.0, lrf=0.01, epochs=10, warmup_epochs=3, mode="linear"
        )
        assert schedule.lr_at(0) < schedule.lr_at(1) < schedule.lr_at(2)
        assert schedule.lr_at(3) == pytest.approx(1.0)

    def test_warmup_never_overshoots_lr0(self):
        """A fractional warmup must not produce a learning rate above ``lr0``.

        Warmup progress was ``(epoch + 1) / warmup_epochs``. With an integral
        warmup that tops out at exactly 1.0 on the last warmup epoch, but the
        trainer clamps warmup to ``(epochs - 1) / 2`` so a short run still has a
        decay phase, which yields fractional values: a 2-epoch smoke run gets
        ``warmup_epochs=0.5``, progress ``2.0``, and ``lr = 1.9 * lr0`` — the
        first epoch of the run trained at nearly twice the configured rate.
        """
        for epochs, warmup in ((2, 0.5), (3, 1.0), (4, 1.5), (10, 3)):
            schedule = LearningRateSchedule(
                lr0=1.0, lrf=0.01, epochs=epochs, warmup_epochs=warmup, mode="linear"
            )
            peak = max(schedule.lr_at(e) for e in range(epochs))
            assert peak <= 1.0 + 1e-9, (
                f"epochs={epochs} warmup={warmup}: peak lr {peak} exceeds lr0"
            )

    def test_warmup_then_decay(self):
        schedule = LearningRateSchedule(
            lr0=1.0, lrf=0.0, epochs=10, warmup_epochs=2, mode="linear"
        )
        assert schedule.lr_at(2) == pytest.approx(1.0)
        assert schedule.lr_at(9) == pytest.approx(0.0)

    def test_schedule_is_a_pure_function_of_the_epoch(self):
        schedule = LearningRateSchedule(
            lr0=0.01, lrf=0.1, epochs=10, warmup_epochs=2, mode="linear"
        )
        assert schedule.lr_at(5) == schedule.lr_at(5)

    def test_auto_resolves_to_linear(self):
        built = build_optimizer(
            Net(), config(), epochs=10, scheduler_cfg=SchedulerConfig(name="auto")
        )
        assert built.scheduler_name == "linear"

    def test_cosine_is_selectable(self):
        built = build_optimizer(
            Net(), config(), epochs=10, scheduler_cfg=SchedulerConfig(name="cosine")
        )
        assert built.scheduler_name == "cosine"

    def test_unknown_scheduler_rejected(self):
        with pytest.raises(OptimizerConfigError, match="not one of"):
            build_optimizer(
                Net(), config(), epochs=10, scheduler_cfg=SchedulerConfig(name="step")
            )

    def test_warmup_longer_than_the_run_rejected(self):
        with pytest.raises(OptimizerConfigError, match="never leaves warmup"):
            build_optimizer(Net(), config(warmup_epochs=10), epochs=10)

    def test_scheduler_steps_per_epoch(self):
        model = Net()
        built = build_optimizer(
            model, config(lr0=1.0, lrf=0.0, warmup_epochs=0), epochs=10
        )
        start = built.current_lr
        step_once(model, built)
        after_one = built.step_scheduler()
        assert after_one < start
        assert after_one == pytest.approx(built.lr_at(1), rel=1e-6)

    def test_lr_at_matches_the_scheduler(self):
        model = Net()
        built = build_optimizer(
            model, config(lr0=0.5, lrf=0.1, warmup_epochs=0), epochs=8
        )
        for _ in range(3):
            step_once(model, built)
            built.step_scheduler()
        assert built.current_lr == pytest.approx(built.lr_at(3), rel=1e-6)


class TestScaler:
    def test_disabled_on_cpu(self):
        assert not build_scaler(device="cpu", amp=True).is_enabled()

    def test_disabled_on_mps(self):
        assert not build_scaler(device="mps", amp=True).is_enabled()

    def test_disabled_when_amp_is_off(self):
        assert not build_scaler(device="cuda:0", amp=False).is_enabled()

    def test_disabled_when_device_is_unknown(self):
        assert not build_scaler(device=None, amp=True).is_enabled()

    def test_optimizer_on_cpu_has_a_disabled_scaler(self):
        built = build_optimizer(Net(), config(), epochs=10, device="cpu", amp=True)
        assert not built.scaler.is_enabled()

    def test_scaler_has_a_state_dict(self):
        assert build_scaler(device="cpu", amp=True).state_dict() == {}


class TestResumability:
    def test_state_dict_roundtrip(self):
        model = Net()
        first = build_optimizer(model, config(), epochs=10)
        step_once(model, first)
        first.step_scheduler()
        state = first.state_dict()
        assert set(state) >= {"optimizer", "scheduler", "scaler"}

        second = build_optimizer(Net(), config(), epochs=10)
        second.load_state_dict(state)
        assert second.current_lr == pytest.approx(first.current_lr)

    def test_state_dict_is_plain_python(self):
        import json

        state = build_optimizer(Net(), config(), epochs=10).state_dict()
        json.dumps({key: value for key, value in state.items() if key != "optimizer"})

    def test_describe_reports_amp_and_groups(self):
        described = build_optimizer(Net(), config(), epochs=10, device="cpu").describe()
        assert described["optimizer"] == "adamw"
        assert described["scheduler"] == "linear"
        assert described["amp_enabled"] is False
        assert described["trainable_tensors"] > 0
        assert set(described["param_groups"]) == {"weight", "bias", "norm"}

    def test_unpacks_as_a_triple(self):
        optimizer, scheduler, scaler = build_optimizer(Net(), config(), epochs=10)
        assert isinstance(optimizer, torch.optim.Optimizer)
        assert hasattr(scheduler, "step")
        assert hasattr(scaler, "scale")

    def test_explicit_arguments_override_config(self):
        built = build_optimizer(
            Net(), config(lr0=0.9, lrf=0.9), epochs=10, lr0=0.25, lrf=0.5
        )
        assert built.lr0 == 0.25
        assert built.lrf == 0.5

    def test_defaults_used_when_config_is_null(self):
        built = build_optimizer(Net(), config(lr0=None, lrf=None), epochs=10)
        assert built.lr0 == pytest.approx(0.001)
        assert built.lrf == pytest.approx(0.01)
