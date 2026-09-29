"""Model backend instantiation tests (input-size alignment)."""

from __future__ import annotations

import pytest

from frigate_learn.evaluation.backends import UltralyticsBackend


def test_ultralytics_backend_requires_explicit_imgsz():
    with pytest.raises(TypeError):
        UltralyticsBackend(weights="yolov8n.pt")


def test_ultralytics_backend_stores_imgsz():
    backend = UltralyticsBackend(weights="yolov8n.pt", imgsz=320)
    assert backend.imgsz == 320


def test_benchmark_drops_the_auto_device_sentinel():
    for sentinel in (None, "auto", "AUTO", " auto ", "-1", "none", ""):
        assert UltralyticsBackend("yolov8n.pt", imgsz=320, device=sentinel).device is None


def test_benchmark_keeps_an_explicit_device():
    assert UltralyticsBackend("yolov8n.pt", imgsz=320, device="mps").device == "mps"
    assert UltralyticsBackend("yolov8n.pt", imgsz=320, device="cuda:0").device == "cuda:0"