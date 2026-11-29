"""Device resolution parity with the legacy training helper.

``new_training.engine.device`` re-implements ``frigate_learn.training.device``
(decision D-004) because the independence rule forbids importing project
training helpers. Re-implementation is only safe if the two agree, so this test
pins them to each other across every documented request and probe state.
"""

from __future__ import annotations

import os

import pytest

from new_training.engine import device as new_device

legacy = pytest.importorskip("frigate_learn.training.device")

PROBE_STATES = [
    new_device.TorchProbe(cuda=False, cuda_count=0, mps=False, mps_built=True),
    new_device.TorchProbe(cuda=False, cuda_count=0, mps=True, mps_built=True),
    new_device.TorchProbe(cuda=True, cuda_count=1, mps=False, mps_built=False),
    new_device.TorchProbe(cuda=True, cuda_count=2, mps=False, mps_built=True),
]

REQUESTS = [
    None,
    "",
    "auto",
    "-1",
    "none",
    "cpu",
    "CPU",
    "mps",
    "mps:0",
    "cuda",
    "cuda:0",
    "cuda:1",
    "cuda:5",
    "0",
    "0,1",
    "hailo",
    "npu",
]


def _legacy_probe(state: new_device.TorchProbe):
    return legacy.TorchProbe(
        cuda=state.cuda,
        cuda_count=state.cuda_count,
        mps=state.mps,
        mps_built=state.mps_built,
    )


@pytest.mark.parametrize("state", PROBE_STATES, ids=lambda s: s.describe())
@pytest.mark.parametrize("device_request", REQUESTS, ids=lambda r: str(r))
def test_resolution_matches_legacy(state, device_request, monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    expected = legacy.resolve_device(device_request, probe=_legacy_probe(state))
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    actual = new_device.resolve_device(device_request, probe=state)
    assert actual == expected


@pytest.mark.parametrize("state", PROBE_STATES, ids=lambda s: s.describe())
def test_mps_selection_enables_fallback_env(state, monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    resolved = new_device.resolve_device("mps", probe=state)
    if resolved == "mps":
        assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
    else:
        assert "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ


def test_explicit_fallback_env_is_not_overwritten(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    state = new_device.TorchProbe(cuda=False, cuda_count=0, mps=True, mps_built=True)
    new_device.resolve_device("mps", probe=state)
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"


def test_torch_absent_and_implicit_request_returns_none(monkeypatch):
    monkeypatch.setattr(new_device, "probe_torch", lambda: None)
    assert new_device.resolve_device("auto") is None


def test_torch_absent_and_explicit_request_passes_through(monkeypatch):
    monkeypatch.setattr(new_device, "probe_torch", lambda: None)
    assert new_device.resolve_device("cuda:3") == "cuda:3"


def test_best_property_order():
    assert (
        new_device.TorchProbe(cuda=True, cuda_count=1, mps=True, mps_built=True).best
        == "cuda:0"
    )
    assert new_device.TorchProbe(cuda=False, mps=True, mps_built=True).best == "mps"
    assert new_device.TorchProbe(cuda=False, mps=False, mps_built=True).best == "cpu"
