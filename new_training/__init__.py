"""Independent training pipeline for the Frigate Learn detector.

This package is deliberately *separate* from ``frigate_learn.training``: it owns
its own training lifecycle, sampler, loss composition, checkpoint format for
resumability and evaluation, and it never imports the existing project-specific
training implementation. It is interface-compatible with it (same CLI surface,
same configuration fields, same run directory layout, same deployment
checkpoint conventions) but not implementation-compatible.

Only genuinely generic, non-training project modules are shared, and each one is
listed in ``SHARED_DEPENDENCIES`` below so the dependency surface stays audited.

See ``docs/new_training/MASTER_HANDOFF.md`` first, then
``docs/new_training/01_architecture.md``.
"""

from __future__ import annotations

__version__ = "1.0.0"

SHARED_DEPENDENCIES: dict[str, str] = {
    "frigate_learn.config": "AppConfig / load_config - configuration schema and env interpolation",
    "frigate_learn.logutil": "key=value structured logging used across the repo",
    "frigate_learn.classes": "COCO-80 class order (label space definition)",
    "frigate_learn.dataset.yolo": "YOLO label text format helpers (detector-agnostic)",
    "frigate_learn.dataset.manifest": "append-only JSONL manifest reader",
    "frigate_learn.dataset.splits": "deterministic sample_id split assignment",
    "frigate_learn.evaluation.metrics": "detector-agnostic COCO-style metrics",
    "frigate_learn.evaluation.golden": "immutable golden dataset reader",
}

__all__ = ["__version__", "SHARED_DEPENDENCIES"]
