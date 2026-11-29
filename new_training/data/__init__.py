"""Data pipeline: metadata index, statistics, leakage checks, sampling, loaders.

Nothing here is training code: the modules read a frozen dataset version, decide
an epoch composition and hand batches to the engine. Only ``loader.py`` needs
``torch``/``ultralytics`` (imported lazily inside it); everything else is pure
Python so the diagnostics stay usable on a collection-only install.

The one shared dependency surface is ``frigate_learn.dataset.{manifest,yolo}``
(label and manifest formats), ``frigate_learn.logutil`` (structured warnings) and
``new_training.config`` (``ConfigError``/``SamplingConfig``). No module imports
``frigate_learn.training.*``.
"""

from __future__ import annotations

from .dataset_inspector import inspect_dataset, summarize_for_log
from .metadata import (
    DatasetSampleSet,
    DatasetSpec,
    build_sample_index,
    dataset_classes,
    dataset_dir_for,
    label_path_for,
    read_dataset_yaml,
    sample_size_bucket,
    session_for,
    size_bucket,
)
from .replay import (
    REPLAY_ID_PREFIX,
    REPLAY_SOURCE,
    check_class_space,
    mix_replay,
    replay_classes,
    replay_counts,
    replay_fraction,
)
from .sampler import (
    BASE_GROUP,
    CAMERA_BALANCED,
    CLASS_BALANCED,
    HYBRID,
    MODES,
    UNIFORM,
    CameraAwareSampler,
    SamplingPlan,
    sampling_report,
)
from .split_validator import assert_no_leakage, validate_splits

_LAZY = {"build_loaders", "LoaderReport"}


def __getattr__(name: str):
    """``loader`` needs torch/ultralytics, so it is imported on first use only."""
    if name in _LAZY:
        from . import loader

        return getattr(loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BASE_GROUP",
    "CAMERA_BALANCED",
    "CLASS_BALANCED",
    "CameraAwareSampler",
    "DatasetSampleSet",
    "DatasetSpec",
    "HYBRID",
    "LoaderReport",
    "MODES",
    "REPLAY_ID_PREFIX",
    "REPLAY_SOURCE",
    "SamplingPlan",
    "UNIFORM",
    "assert_no_leakage",
    "build_loaders",
    "build_sample_index",
    "check_class_space",
    "dataset_classes",
    "dataset_dir_for",
    "inspect_dataset",
    "label_path_for",
    "mix_replay",
    "read_dataset_yaml",
    "replay_classes",
    "replay_counts",
    "replay_fraction",
    "sample_size_bucket",
    "sampling_report",
    "session_for",
    "size_bucket",
    "summarize_for_log",
    "validate_splits",
]
