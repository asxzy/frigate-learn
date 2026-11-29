"""Training engine: device resolution, optimizer/schedule/AMP construction.

``state.py``, ``checkpoint.py``, ``resume.py`` and ``trainer.py`` are owned by
other work streams; only ``optimizer`` is exported here so that a partially
integrated tree still imports cleanly. ``device`` is imported on demand because it
needs torch.
"""

from __future__ import annotations

from .optimizer import (
    DEFAULT_LR0,
    DEFAULT_LRF,
    DEFAULT_MOMENTUM,
    DEFAULT_WARMUP_EPOCHS,
    DEFAULT_WEIGHT_DECAY,
    LearningRateSchedule,
    OptimizerConfigError,
    ParamGroups,
    TrainingOptimizer,
    build_optimizer,
    build_scaler,
    split_parameter_groups,
)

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
