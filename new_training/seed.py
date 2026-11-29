"""Deterministic seeding and RNG state capture/restore.

A resume is only genuine if the RNG stream continues rather than restarting, so
capture/restore is a first-class part of the checkpoint contract, not a
debugging aid.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np

_SEEDED = False


def seed_everything(seed: int, *, deterministic: bool = True) -> dict[str, Any]:
    """Seed python/numpy/torch/cuda and optionally request deterministic kernels.

    Returns the settings actually applied so the run manifest can record them
    (deterministic mode is a *request*: some ops have no deterministic kernel).
    """
    global _SEEDED
    random.seed(seed)
    np.random.seed(seed % (2**32))

    applied: dict[str, Any] = {"seed": seed, "deterministic_requested": deterministic}
    try:
        import torch
    except ImportError:
        applied["torch"] = "absent"
        _SEEDED = True
        return applied

    torch.manual_seed(seed)
    applied["torch"] = "seeded"
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        applied["cuda"] = "seeded"

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            applied["deterministic_algorithms"] = "warn_only"
        except (RuntimeError, TypeError):  # pragma: no cover - very old torch
            applied["deterministic_algorithms"] = "unavailable"
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        torch.backends.cudnn.benchmark = True
        applied["deterministic_algorithms"] = "off"
    _SEEDED = True
    return applied


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: derive each worker's seed from torch's."""
    import torch

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng() -> dict[str, Any]:
    """Snapshot every RNG a training step can consume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch
    except ImportError:
        return state
    state["torch"] = torch.get_rng_state()
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict[str, Any] | None) -> bool:
    """Restore a snapshot from :func:`capture_rng`. Returns False if absent."""
    if not state:
        return False
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    try:
        import torch
    except ImportError:
        return True
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    return True


def seeded(seed: int) -> bool:
    return _SEEDED


__all__ = ["capture_rng", "restore_rng", "seed_everything", "seed_worker", "seeded"]
