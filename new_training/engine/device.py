"""Training device resolution.

Re-implemented for this pipeline (decision D-004) rather than imported from
``frigate_learn.training.device``: the independence rule forbids importing
project-specific training helpers. The *policy* is deliberately identical, and
``tests/new_training/compatibility/test_device_parity.py`` asserts parity
against the legacy resolver so the two cannot drift silently.

The policy, and why each part exists:

* ``None`` / ``""`` / ``"auto"`` / ``"-1"`` mean "the best accelerator present".
  Ultralytics' own default is cuda-else-cpu and never picks MPS, so an M-series
  Mac would silently train on CPU without this.
* ``"mps"`` forces Apple Metal. YOLO's loss raises ``NotImplementedError``
  mid-epoch on MPS unless ``PYTORCH_ENABLE_MPS_FALLBACK=1`` is set, so the
  resolver sets it when MPS is actually chosen.
* A request for an accelerator the machine lacks warns and falls back to the
  best available rather than failing the run.
* Anything unrecognised (``hailo``, ``npu``, ``0,1``) is passed through
  verbatim: this pipeline does not claim to understand every device string
  ultralytics accepts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from frigate_learn.logutil import info, warning

AUTO = "auto"
CPU = "cpu"
MPS = "mps"
CUDA = "cuda"

AUTO_ALIASES = frozenset({AUTO, "-1", "", "none"})
MPS_REQUESTS = frozenset({MPS, f"{MPS}:0"})


@dataclass(frozen=True)
class TorchProbe:
    """What the installed torch can actually run on."""

    cuda: bool = False
    cuda_count: int = 0
    mps: bool = False
    mps_built: bool = False

    @property
    def best(self) -> str:
        if self.cuda and self.cuda_count > 0:
            return f"{CUDA}:0"
        if self.mps:
            return MPS
        return CPU

    def describe(self) -> str:
        parts = [f"{self.cuda_count} cuda" if self.cuda else "no cuda"]
        if self.mps:
            parts.append("mps")
        elif self.mps_built:
            parts.append("mps-unavailable")
        else:
            parts.append("no mps")
        return ",".join(parts)


def probe_torch() -> TorchProbe | None:
    try:
        import torch
    except ImportError:
        return None
    cuda = False
    count = 0
    try:
        cuda = bool(torch.cuda.is_available())
        count = int(torch.cuda.device_count()) if cuda else 0
    except Exception:
        cuda, count = False, 0
    backend = getattr(getattr(torch, "backends", None), "mps", None)
    mps_built = backend is not None
    mps = False
    if mps_built:
        try:
            mps = bool(backend.is_available())
        except Exception:
            mps = False
    return TorchProbe(cuda=cuda, cuda_count=count, mps=mps, mps_built=mps_built)


def _is_cuda_request(request: str) -> bool:
    if request == CUDA or request.startswith(f"{CUDA}:"):
        return True
    return all(part.isdigit() for part in request.split(",") if part)


def _enable_mps_fallback() -> None:
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "").strip():
        return
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    info("enabled PYTORCH_ENABLE_MPS_FALLBACK for unsupported mps ops")


def _fallback(probe: TorchProbe, reason: str, raw: str) -> str:
    resolved = probe.best
    warning(
        "requested training device unavailable",
        device=raw,
        reason=reason,
        using=resolved,
    )
    return resolved


def _resolve_cuda(request: str, probe: TorchProbe, raw: str) -> str:
    if not probe.cuda or probe.cuda_count <= 0:
        return _fallback(probe, "torch reports no cuda device", raw)
    if request == CUDA:
        return raw
    body = request.split(":", 1)[1] if ":" in request else request
    indices = [int(part) for part in body.split(",") if part]
    if not indices:
        return raw
    if any(index >= probe.cuda_count for index in indices):
        return _fallback(
            probe,
            f"cuda index {max(indices)} out of range ({probe.cuda_count} visible)",
            raw,
        )
    return raw


def resolve_device(
    requested: str | None = None, *, probe: TorchProbe | None = None
) -> str | None:
    """Resolve a requested device to a concrete ultralytics device string.

    Returns ``None`` only when torch is absent and the request was implicit,
    which tells the caller to omit the key and leave the choice to ultralytics.
    """
    raw = "" if requested is None else str(requested).strip()
    request = raw.lower()
    if request in AUTO_ALIASES:
        request = AUTO
    if request == CPU:
        return CPU

    if probe is None:
        probe = probe_torch()
    if probe is None:
        if request == AUTO:
            return None
        warning("torch not installed; device request passed through", device=raw)
        return raw

    if request == AUTO:
        resolved = probe.best
    elif request in MPS_REQUESTS:
        if probe.mps:
            resolved = MPS
        else:
            reason = (
                "this torch build has no mps"
                if probe.mps_built
                else "mps needs a macOS torch build"
            )
            resolved = _fallback(probe, reason, raw)
    elif _is_cuda_request(request):
        resolved = _resolve_cuda(request, probe, raw)
    else:
        return raw

    if resolved == MPS:
        _enable_mps_fallback()
    return resolved


def torch_device(resolved: str | None):
    """Map a resolved device string to a ``torch.device``."""
    import torch

    if resolved is None:
        return torch.device("cpu")
    text = str(resolved)
    if text.isdigit():
        return torch.device(f"cuda:{text}")
    return torch.device(text)


__all__ = [
    "AUTO",
    "CPU",
    "CUDA",
    "MPS",
    "TorchProbe",
    "probe_torch",
    "resolve_device",
    "torch_device",
]
