"""Training device resolution: auto / mps / cuda / cpu."""

from __future__ import annotations

import pytest

from frigate_learn.training.device import TorchProbe, probe_torch, resolve_device

CUDA_BOX = TorchProbe(cuda=True, cuda_count=1)
TWO_GPU = TorchProbe(cuda=True, cuda_count=2)
MPS_BOX = TorchProbe(mps=True, mps_built=True)
INTEL_BOX = TorchProbe(mps_built=True)
NO_MPS_BUILD = TorchProbe()
CPU_ONLY = TorchProbe()


def test_auto_prefers_cuda_over_mps():
    probe = TorchProbe(cuda=True, cuda_count=1, mps=True, mps_built=True)
    assert resolve_device(None, probe=probe) == "cuda:0"
    assert resolve_device("auto", probe=probe) == "cuda:0"


def test_auto_falls_back_to_mps_then_cpu():
    assert resolve_device(None, probe=MPS_BOX) == "mps"
    assert resolve_device(None, probe=CPU_ONLY) == "cpu"
    assert resolve_device(None, probe=INTEL_BOX) == "cpu"


@pytest.mark.parametrize("spelling", [None, "", "auto", "-1", "AUTO", " none "])
def test_auto_aliases(spelling):
    assert resolve_device(spelling, probe=MPS_BOX) == "mps"


def test_explicit_cpu_wins_over_probe():
    assert resolve_device("cpu", probe=CUDA_BOX) == "cpu"
    assert resolve_device("CPU", probe=MPS_BOX) == "cpu"


def test_explicit_mps_honored(monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    assert resolve_device("mps", probe=MPS_BOX) == "mps"
    assert resolve_device("mps:0", probe=MPS_BOX) == "mps"


def test_mps_enables_torch_fallback_env(monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    resolve_device("mps", probe=MPS_BOX)
    import os

    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"


def test_mps_keeps_operator_fallback_env(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    resolve_device("mps", probe=MPS_BOX)
    import os

    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"


def test_unavailable_mps_falls_back_to_best(monkeypatch):
    assert resolve_device("mps", probe=CPU_ONLY) == "cpu"
    assert resolve_device("mps", probe=CUDA_BOX) == "cuda:0"


def test_cuda_request_passes_through():
    assert resolve_device("cuda", probe=CUDA_BOX) == "cuda"
    assert resolve_device("cuda:1", probe=TWO_GPU) == "cuda:1"
    assert resolve_device("0,1", probe=TWO_GPU) == "0,1"


def test_cuda_index_out_of_range_falls_back():
    assert resolve_device("cuda:1", probe=CUDA_BOX) == "cuda:0"
    assert resolve_device("cuda:3", probe=TWO_GPU) == "cuda:0"


def test_cuda_request_without_cuda_falls_back():
    assert resolve_device("cuda:0", probe=CPU_ONLY) == "cpu"
    assert resolve_device("0", probe=MPS_BOX) == "mps"


def test_unknown_request_passes_through():
    assert resolve_device("hailo", probe=CUDA_BOX) == "hailo"
    assert resolve_device("npu:0", probe=CPU_ONLY) == "npu:0"


def test_non_string_request_from_yaml():
    assert resolve_device(0, probe=CUDA_BOX) == "0"
    assert resolve_device(1, probe=CPU_ONLY) == "cpu"


def test_no_torch_leaves_auto_unset(monkeypatch):
    monkeypatch.setattr("frigate_learn.training.device.probe_torch", lambda: None)
    assert resolve_device(None) is None
    assert resolve_device("auto") is None
    assert resolve_device("mps") == "mps"


def test_probe_torch_returns_probe_or_none():
    probe = probe_torch()
    assert probe is None or isinstance(probe, TorchProbe)
    if probe is not None:
        assert probe.best in {"cpu", "mps", "cuda:0"}
        assert "cuda" in probe.describe()
