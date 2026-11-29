"""Optimizer, learning-rate schedule and AMP scaler construction.

Every choice here is a deliberate departure from (or preservation of) the
Ultralytics trainer, and each is documented where it is made.

Parameter groups and weight decay
---------------------------------
Three groups, mirroring the native trainer's split but built from
``named_parameters`` so frozen parameters can be excluded:

===========  ==================  ==========================================
group        members             weight decay
===========  ==================  ==========================================
``weight``   conv/linear weights  configured ``weight_decay``
``bias``     every ``*.bias``    0
``norm``     normalization and   0
             ``logit_scale``
===========  ==================  ==========================================

Weight decay is an L2 penalty on the weights, and applying it to a bias or to a
BatchNorm scale parameter is not the same regularisation at all: a BN scale of
``gamma`` is fitted to normalise the layer's output, and decaying it toward zero
shrinks the layer's signal rather than limiting its complexity. Biases are one
parameter per channel with no interaction structure to regularise. Both are
excluded, which is what the Ultralytics trainer does and what every standard
convnet recipe does.

Frozen parameters are never placed in a group. A parameter with
``requires_grad=False`` accumulates no gradient, so Adam-family optimizers would
still create and update ``exp_avg`` state for it (wasted memory) and SGD with
weight decay would still decay it. Leaving them out makes "frozen" mean frozen.

Optimizer choice
----------------
``auto`` resolves to ``AdamW``. Ultralytics' own ``auto`` picks between AdamW and
MuSGD by iteration count, but MuSGD's parameter-group handling rewrites the
groups this module builds, and its ``lr`` fit equation is tied to the native
trainer's ``iterations`` estimate. AdamW is the safe, documented default for a
fine-tune of a pre-trained detector; the config can name ``adam``, ``sgd`` or
``adamw`` explicitly.

Decoupled decay (``AdamW``) rather than ``Adam`` + L2 is deliberate: L2-in-loss
interacts with the adaptive denominator and makes the effective decay
learning-rate dependent, which is the wrong property for a short fine-tune.

Scheduler
---------
``auto`` resolves to ``linear``, matching the native trainer's default and its
``lrf`` semantics: ``lr(epoch) = lr0 * (1 - progress * (1 - lrf))`` where
``progress`` runs from 0 to 1 over ``epochs``. ``cosine`` interpolates the same
endpoints with ``(1 + cos(pi * progress)) / 2``; ``constant`` holds ``lr0``.

Warmup is a separate, earlier phase: for the first ``warmup_epochs`` epochs the
learning rate rises linearly from ``warmup_bias_lr``-style small values to
``lr0``. It exists because a freshly initialised head produces large, poorly
directed gradients and AdamW's second-moment estimate is still meaningless at
step 1; a warm start stops the first few batches from dominating. Warmup and the
main schedule are composed into a single ``LambdaLR`` so the trainer only ever
calls ``scheduler.step()`` once per epoch, and the lambda is a pure function of
the epoch index — which is what makes the schedule reproducible after a resume
without storing the scheduler's internals as the source of truth.

AMP
---
``torch.amp.GradScaler`` is enabled **only on CUDA**. On MPS, ``GradScaler`` is
constructed with ``enabled=False``: autocast on MPS is not exercised by this
pipeline and MPS fp16 numerics are not verified here, so claiming AMP support
would be an untested claim. On CPU it is also disabled — bf16 autocast on CPU is
a throughput optimisation with no memory benefit at this model size, and the
scaler is meaningless without fp16 gradients.

Resumability
------------
``torch.optim.Optimizer`` and ``torch.optim.lr_scheduler.LRScheduler`` both
provide ``state_dict()``/``load_state_dict()``; ``GradScaler`` does too. The
trainer persists all three in ``resume_state.pt`` and restores them, and because
the schedule is a pure function of the epoch index, a restored scheduler and a
recomputed lambda agree by construction. :class:`TrainingOptimizer` exposes the
three objects plus ``state_dict()``/``load_state_dict()`` so the trainer has one
call site per direction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

DEFAULT_LR0 = 0.001
DEFAULT_LRF = 0.01
DEFAULT_WEIGHT_DECAY = 5e-4
DEFAULT_MOMENTUM = 0.937
DEFAULT_WARMUP_EPOCHS = 3.0

NORM_TYPES: tuple[type[nn.Module], ...] = tuple(
    value
    for name, value in vars(nn).items()
    if isinstance(value, type) and issubclass(value, nn.Module) and "Norm" in name
)

VALID_OPTIMIZERS = ("auto", "adamw", "adam", "sgd")
VALID_SCHEDULERS = ("auto", "linear", "cosine", "constant")


class OptimizerConfigError(ValueError):
    """The requested optimizer/scheduler/AMP configuration cannot be honoured."""


@dataclass
class ParamGroups:
    """The three groups, kept addressable for inspection and for tests."""

    weight: list[tuple[str, nn.Parameter]] = field(default_factory=list)
    bias: list[tuple[str, nn.Parameter]] = field(default_factory=list)
    norm: list[tuple[str, nn.Parameter]] = field(default_factory=list)

    def names(self) -> dict[str, list[str]]:
        return {
            "weight": [name for name, _ in self.weight],
            "bias": [name for name, _ in self.bias],
            "norm": [name for name, _ in self.norm],
        }

    def total(self) -> int:
        return len(self.weight) + len(self.bias) + len(self.norm)


def split_parameter_groups(
    model: nn.Module, *, include_frozen: bool = False
) -> ParamGroups:
    """Split parameters into decayed weights, undecayed biases and undecayed norms.

    Matching is done on the fully qualified name so nested and shared modules are
    classified the same way the native trainer classifies them.
    """
    groups = ParamGroups()
    norm_ids = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, NORM_TYPES)
        for parameter in module.parameters(recurse=False)
    }
    seen: set[int] = set()
    for name, parameter in model.named_parameters():
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        if not include_frozen and not parameter.requires_grad:
            continue
        if id(parameter) in norm_ids or "logit_scale" in name:
            groups.norm.append((name, parameter))
        elif name.endswith(".bias") or name == "bias":
            groups.bias.append((name, parameter))
        else:
            groups.weight.append((name, parameter))
    return groups


def build_optimizer(
    model: nn.Module,
    cfg: Any,
    *,
    epochs: int,
    scheduler_cfg: Any | None = None,
    lr0: float | None = None,
    lrf: float | None = None,
    weight_decay: float | None = None,
    warmup_epochs: float | None = None,
    momentum: float | None = None,
    device: str | None = None,
    amp: bool = True,
) -> "TrainingOptimizer":
    """Build the optimizer, schedule and scaler for a training run.

    ``cfg`` is the ``OptimizerConfig`` from ``new_training.config`` and
    ``scheduler_cfg`` its ``SchedulerConfig`` (kept separate because the frozen
    config schema separates them). Explicit keyword arguments win over both, which
    is how a CLI override reaches this function without mutating a config object.

    The returned :class:`TrainingOptimizer` holds the three stateful objects. It
    also unpacks as ``(optimizer, scheduler, scaler)`` for callers that prefer the
    tuple form; both spellings refer to the same objects.
    """
    if epochs < 1:
        raise OptimizerConfigError(f"epochs must be >= 1, got {epochs!r}")
    name = str(getattr(cfg, "name", "auto")).lower()
    if name not in VALID_OPTIMIZERS:
        raise OptimizerConfigError(
            f"optimizer {name!r} is not one of {list(VALID_OPTIMIZERS)}"
        )
    resolved = "adamw" if name == "auto" else name

    resolved_lr0 = _first(lr0, getattr(cfg, "lr0", None), DEFAULT_LR0)
    resolved_lrf = _first(lrf, getattr(cfg, "lrf", None), DEFAULT_LRF)
    resolved_wd = _first(weight_decay, getattr(cfg, "weight_decay", None), DEFAULT_WEIGHT_DECAY)
    resolved_warmup = _first(
        warmup_epochs, getattr(cfg, "warmup_epochs", None), DEFAULT_WARMUP_EPOCHS
    )
    resolved_momentum = _first(
        momentum, getattr(cfg, "momentum", None), DEFAULT_MOMENTUM
    )
    for label, value in (
        ("lr0", resolved_lr0),
        ("lrf", resolved_lrf),
        ("weight_decay", resolved_wd),
        ("warmup_epochs", resolved_warmup),
    ):
        if value < 0:
            raise OptimizerConfigError(f"{label} must be >= 0, got {value!r}")
    if resolved_warmup >= epochs:
        raise OptimizerConfigError(
            f"warmup_epochs ({resolved_warmup}) must be smaller than epochs "
            f"({epochs}); a schedule that never leaves warmup is not a schedule"
        )

    groups = split_parameter_groups(model)
    if groups.total() == 0:
        raise OptimizerConfigError(
            "no trainable parameters found; the model is fully frozen, so there is "
            "nothing to optimise"
        )

    decay_params = [parameter for _, parameter in groups.weight]
    no_decay = [parameter for _, parameter in groups.bias] + [
        parameter for _, parameter in groups.norm
    ]
    parameter_groups: list[dict[str, Any]] = []
    if decay_params:
        parameter_groups.append(
            {
                "params": decay_params,
                "weight_decay": resolved_wd,
                "param_group": "weight",
            }
        )
    if no_decay:
        parameter_groups.append(
            {"params": no_decay, "weight_decay": 0.0, "param_group": "no_decay"}
        )

    optimizer = _make_optimizer(
        resolved, parameter_groups, lr=resolved_lr0, momentum=resolved_momentum
    )

    scheduler_name = str(getattr(scheduler_cfg, "name", "auto") if scheduler_cfg is not None else "auto").lower()
    if scheduler_name not in VALID_SCHEDULERS:
        raise OptimizerConfigError(
            f"scheduler {scheduler_name!r} is not one of {list(VALID_SCHEDULERS)}"
        )
    resolved_scheduler = "linear" if scheduler_name == "auto" else scheduler_name

    schedule = LearningRateSchedule(
        lr0=resolved_lr0,
        lrf=resolved_lrf,
        epochs=epochs,
        warmup_epochs=resolved_warmup,
        mode=resolved_scheduler,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule.factor)

    scaler = build_scaler(device=device, amp=amp)

    return TrainingOptimizer(
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        schedule=schedule,
        groups=groups,
        name=resolved,
        scheduler_name=resolved_scheduler,
        weight_decay=resolved_wd,
        momentum=resolved_momentum,
        lr0=resolved_lr0,
        lrf=resolved_lrf,
        warmup_epochs=resolved_warmup,
    )


def _first(*values: Any) -> float:
    for value in values:
        if value is not None:
            return float(value)
    raise OptimizerConfigError("no value available")


def _make_optimizer(
    name: str, parameter_groups: list[dict[str, Any]], *, lr: float, momentum: float
) -> torch.optim.Optimizer:
    if name == "adamw":
        return torch.optim.AdamW(parameter_groups, lr=lr, betas=(momentum, 0.999))
    if name == "adam":
        return torch.optim.Adam(parameter_groups, lr=lr, betas=(momentum, 0.999))
    if name == "sgd":
        return torch.optim.SGD(
            parameter_groups, lr=lr, momentum=momentum, nesterov=True
        )
    raise OptimizerConfigError(f"unsupported optimizer {name!r}")


@dataclass(frozen=True)
class LearningRateSchedule:
    """Pure ``epoch -> multiplier`` function, shared by warmup and the main phase."""

    lr0: float
    lrf: float
    epochs: int
    warmup_epochs: float
    mode: str

    def factor(self, epoch: int) -> float:
        """Multiplier applied to ``lr0`` at the *start* of ``epoch`` (0-based).

        ``progress`` reaches exactly ``1.0`` at ``epoch == epochs - 1``, so the
        main phase hits ``lrf`` on the last epoch rather than overshooting it.
        The denominator is therefore ``epochs - 1 - warmup_epochs``, not
        ``epochs - warmup_epochs``: with the latter the final value would be
        ``lrf + (1 - lrf) / (epochs - warmup)`` and the configured ``lrf`` would
        never actually be reached.
        """
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            start = 0.1
            progress = min((epoch + 1) / self.warmup_epochs, 1.0)
            return start + (1.0 - start) * progress
        span = max(self.epochs - 1 - self.warmup_epochs, 1e-9)
        progress = min(max((epoch - self.warmup_epochs) / span, 0.0), 1.0)
        if self.mode == "constant":
            return 1.0
        if self.mode == "cosine":
            return self.lrf + (1.0 - self.lrf) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0 - progress * (1.0 - self.lrf)

    def lr_at(self, epoch: int) -> float:
        """Absolute learning rate at the start of ``epoch``."""
        return self.lr0 * self.factor(epoch)


def build_scaler(*, device: str | None, amp: bool) -> torch.amp.GradScaler:
    """Return a ``GradScaler``, enabled only where fp16 AMP is verified.

    Only CUDA is enabled. MPS is constructed disabled rather than omitted so
    callers always have an object with the same interface; CPU likewise.
    """
    target = "cpu"
    enabled = False
    if device is not None:
        text = str(device).lower()
        if text.startswith("cuda") or (text.isdigit()):
            target = "cuda"
            enabled = bool(amp)
    try:
        return torch.amp.GradScaler(target, enabled=enabled)
    except (TypeError, RuntimeError):
        return torch.amp.GradScaler("cuda", enabled=False)


@dataclass
class TrainingOptimizer:
    """The three stateful objects plus the schedule that explains them."""

    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    scaler: torch.amp.GradScaler
    schedule: LearningRateSchedule
    groups: ParamGroups
    name: str
    scheduler_name: str
    weight_decay: float
    momentum: float
    lr0: float
    lrf: float
    warmup_epochs: float

    def lr_at(self, epoch: int) -> float:
        return self.schedule.lr_at(epoch)

    @property
    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def step_scheduler(self) -> float:
        """Advance one epoch and return the learning rate now in effect."""
        self.scheduler.step()
        return self.current_lr

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epochs": self.schedule.epochs,
            "name": self.name,
            "scheduler_name": self.scheduler_name,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore all three; the schedule itself is reconstructed, not stored."""
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        scaler_state = state.get("scaler")
        if scaler_state:
            self.scaler.load_state_dict(scaler_state)

    def describe(self) -> dict[str, Any]:
        return {
            "optimizer": self.name,
            "scheduler": self.scheduler_name,
            "lr0": self.lr0,
            "lrf": self.lrf,
            "weight_decay": self.weight_decay,
            "momentum": self.momentum,
            "warmup_epochs": self.warmup_epochs,
            "amp_enabled": bool(self.scaler.is_enabled()),
            "trainable_tensors": self.groups.total(),
            "param_groups": self.groups.names(),
        }

    def __iter__(self):
        """Allow ``optimizer, scheduler, scaler = build_optimizer(...)``."""
        return iter((self.optimizer, self.scheduler, self.scaler))


__all__ = [
    "DEFAULT_LR0",
    "DEFAULT_LRF",
    "DEFAULT_MOMENTUM",
    "DEFAULT_WARMUP_EPOCHS",
    "DEFAULT_WEIGHT_DECAY",
    "LearningRateSchedule",
    "OptimizerConfigError",
    "ParamGroups",
    "TrainingOptimizer",
    "build_optimizer",
    "build_scaler",
    "split_parameter_groups",
]
