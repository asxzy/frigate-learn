"""Training device resolution: a request becomes the device this machine has.

ultralytics resolves an empty ``device`` to cuda-else-cpu, so a Mac trains the
nightly run on CPU unless the literal string ``"mps"`` is passed. This module
owns that choice for *training*: ``resolve_device`` turns ``None`` / ``"auto"``
/ ``"mps"`` / ``"cuda"`` into the best accelerator actually present, warns and
falls back when the requested one is missing, and passes anything it does not
recognise (hailo, npu, xpu, multi-GPU lists) through verbatim.

Benchmarks deliberately do **not** use this resolver: latency feeds the
deployment gate, and an auto-picked MPS would move that number for every
operator who happened to set ``device: auto``. See
``evaluation.backends._bench_device``.

torch is imported lazily and only to probe, so a collection-only install never
pays for it, and tests can hand :func:`resolve_device` a :class:`TorchProbe`
instead of a real machine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from ..logutil import info, warning

AUTO = "auto"
CPU = "cpu"
MPS = "mps"
CUDA = "cuda"

# Requests that mean "whatever this machine has best". ``-1`` is ultralytics'
# own spelling of auto-select, so it is accepted as the same request.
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
        parts = []
        parts.append(f"{self.cuda_count} cuda" if self.cuda else "no cuda")
        if self.mps:
            parts.append("mps")
        elif self.mps_built:
            parts.append("mps-unavailable")
        else:
            parts.append("no mps")
        return ",".join(parts)


def probe_torch() -> TorchProbe | None:
    """Inspect the installed torch, or return ``None`` when it is absent."""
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
    """Let torch route ops MPS has no kernel for to the CPU.

    YOLO's loss and a few preprocessing kernels raise ``NotImplementedError``
    mid-epoch on MPS without this; the variable is read at op dispatch, so
    setting it here (long before training starts) is enough. Only an *unset*
    variable is filled in — an operator who set ``0`` is deliberately opting
    out of the fallback and must keep it.
    """
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "").strip():
        return
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    info("enabled PYTORCH_ENABLE_MPS_FALLBACK for unsupported mps ops")


def resolve_device(requested: str | None = None, *, probe: TorchProbe | None = None) -> str | None:
    """Resolve a requested device to a concrete ultralytics device string.

    ``None``, ``""`` and ``"auto"`` probe for the best available accelerator
    (cuda, then mps, then cpu). A request for an accelerator this machine does
    not have is warned about and falls back to that same best-available choice
    rather than failing the run. Unrecognised requests are returned untouched.

    Returns ``None`` when nothing can be probed and the request was implicit,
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
            reason = "this torch build has no mps" if probe.mps_built else "mps needs a macOS torch build"
            resolved = _fallback(probe, reason, raw)
    elif _is_cuda_request(request):
        resolved = _resolve_cuda(request, probe, raw)
    else:
        return raw

    if resolved == MPS:
        _enable_mps_fallback()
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


def _fallback(probe: TorchProbe, reason: str, raw: str) -> str:
    resolved = probe.best
    warning("requested training device unavailable", device=raw, reason=reason, using=resolved)
    return resolved


__all__ = [
    "AUTO",
    "CPU",
    "MPS",
    "TorchProbe",
    "probe_torch",
    "resolve_device",
]
