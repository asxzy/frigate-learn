"""Ultralytics / PyTorch compatibility gate.

Every assumption this pipeline makes about ultralytics is recorded here and
checked against the installed version *before* training starts, so an
untested version fails loudly instead of producing silently wrong losses.

Verified against ultralytics 8.4.220 / torch 2.15.0 (see
``docs/new_training/00_repository_and_interface_analysis.md`` section 8).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

TESTED_ULTRALYTICS = ("8.4.220",)
MIN_ULTRALYTICS = (8, 4, 0)
MAX_ULTRALYTICS_EXCLUSIVE = (9, 0, 0)

MISSING_ML_HINT = (
    "ultralytics/torch not installed; install the 'ml' extra on the training "
    "machine (pip install -e '.[ml]')"
)


class CompatError(RuntimeError):
    """The installed library stack does not match what this pipeline verifies."""


@dataclass(frozen=True)
class Versions:
    ultralytics: str
    torch: str
    python: str


def _parse(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in str(version).split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or (0,)


def require_ml() -> tuple[object, object]:
    """Import torch and ultralytics, or raise the repo-standard install hint."""
    try:
        import torch
        import ultralytics
    except ImportError as exc:
        raise RuntimeError(MISSING_ML_HINT) from exc
    return torch, ultralytics


def versions() -> Versions:
    torch, ultralytics = require_ml()
    import sys

    return Versions(
        ultralytics=str(ultralytics.__version__),
        torch=str(torch.__version__),
        python=".".join(str(v) for v in sys.version_info[:3]),
    )


def check_versions(*, allow_untested: bool = False) -> Versions:
    """Verify the stack is inside the tested range.

    ``allow_untested=True`` downgrades an untested-but-in-range version to a
    warning, which is what a deliberate operator upgrade should look like.
    Out-of-range versions always raise: the loss/head API is not stable across
    major releases and this pipeline depends on the exact shapes documented in
    the interface analysis.
    """
    found = versions()
    parsed = _parse(found.ultralytics)
    if parsed < MIN_ULTRALYTICS or parsed >= MAX_ULTRALYTICS_EXCLUSIVE:
        raise CompatError(
            f"ultralytics {found.ultralytics} is outside the supported range "
            f">={'.'.join(map(str, MIN_ULTRALYTICS))},<"
            f"{'.'.join(map(str, MAX_ULTRALYTICS_EXCLUSIVE))}; verified versions: "
            f"{', '.join(TESTED_ULTRALYTICS)}"
        )
    if found.ultralytics not in TESTED_ULTRALYTICS and not allow_untested:
        raise CompatError(
            f"ultralytics {found.ultralytics} is in range but untested; "
            f"verified: {', '.join(TESTED_ULTRALYTICS)}. Pass "
            "--allow-untested-ultralytics to proceed at your own risk."
        )
    return found


def probe_apis() -> dict[str, str]:
    """Import the exact symbols the pipeline uses and record their locations.

    This is not a formality: it turns an ImportError at the bottom of a training
    run into a startup failure naming the missing symbol.
    """
    torch, _ = require_ml()
    probes = {
        "YOLO": ("ultralytics", "YOLO"),
        "DetectionModel": ("ultralytics.nn.tasks", "DetectionModel"),
        "load_checkpoint": ("ultralytics.nn.tasks", "load_checkpoint"),
        "v8DetectionLoss": ("ultralytics.utils.loss", "v8DetectionLoss"),
        "TaskAlignedAssigner": ("ultralytics.utils.tal", "TaskAlignedAssigner"),
        "make_anchors": ("ultralytics.utils.tal", "make_anchors"),
        "dist2bbox": ("ultralytics.utils.tal", "dist2bbox"),
        "bbox_iou": ("ultralytics.utils.metrics", "bbox_iou"),
        "build_yolo_dataset": ("ultralytics.data.build", "build_yolo_dataset"),
        "YOLODataset": ("ultralytics.data.dataset", "YOLODataset"),
        "check_det_dataset": ("ultralytics.data.utils", "check_det_dataset"),
        "DetectionValidator": ("ultralytics.models.yolo.detect", "DetectionValidator"),
        "ModelEMA": ("ultralytics.utils.torch_utils", "ModelEMA"),
        "strip_optimizer": ("ultralytics.utils.torch_utils", "strip_optimizer"),
        "get_cfg": ("ultralytics.cfg", "get_cfg"),
    }
    found: dict[str, str] = {}
    missing: list[str] = []
    for name, (module_name, attr) in probes.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            missing.append(f"{module_name}.{attr}")
            continue
        if not hasattr(module, attr):
            missing.append(f"{module_name}.{attr}")
            continue
        found[name] = f"{module_name}.{attr}"
    if missing:
        raise CompatError(
            "installed ultralytics is missing required symbols: " + ", ".join(missing)
        )
    found["torch"] = f"torch {torch.__version__}"
    return found


def describe() -> dict[str, object]:
    """Machine-readable summary for the run manifest."""
    try:
        found = versions()
    except RuntimeError as exc:
        return {"available": False, "reason": str(exc)}
    return {
        "available": True,
        "ultralytics": found.ultralytics,
        "torch": found.torch,
        "python": found.python,
        "tested_ultralytics": list(TESTED_ULTRALYTICS),
    }


__all__ = [
    "CompatError",
    "MISSING_ML_HINT",
    "MIN_ULTRALYTICS",
    "MAX_ULTRALYTICS_EXCLUSIVE",
    "TESTED_ULTRALYTICS",
    "Versions",
    "check_versions",
    "describe",
    "probe_apis",
    "require_ml",
    "versions",
]
