"""decider-2b-vision audit source tests.

The reconciler is wired into the pipeline only through config
(``audit.models.decider.enabled``, default off). These tests cover the
stage mappings (agree/presence), the cache key, the runner selection, and
the transport error path; the weight download and on-device forward are
too heavy for CI and are gated behind an env var.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from frigate_learn.audit.decider import DeciderReconciler
from frigate_learn.audit.runner import build_reconciler
from frigate_learn.audit.vlm import (
    OmlixReconciler,
    VlmResultError,
    VlmTransportError,
)
from frigate_learn.config import AppConfig


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "box.png"
    Image.new("RGB", (64, 64), (40, 40, 40)).save(path)
    return path


def test_reconciler_cache_key_isolates_model_and_max_side():
    a = DeciderReconciler()
    assert a.vlm_key.startswith("decider:")
    assert "Mapika/decider-2b-vision" in a.vlm_key
    b = DeciderReconciler(model="x/y", max_side=512)
    assert b.vlm_key != a.vlm_key
    assert a.vlm_key.endswith(":1024")
    assert b.vlm_key.endswith(":512")


def test_decider_disabled_by_default_keeps_omlx_reconciler():
    cfg = AppConfig()
    assert cfg.audit.decider.enabled is False
    reconciler = build_reconciler(cfg.audit)
    assert isinstance(reconciler, OmlixReconciler)


def test_decider_enabled_selects_local_reconciler_without_loading_model():
    cfg = AppConfig()
    cfg.audit.decider.enabled = True
    reconciler = build_reconciler(cfg.audit)
    assert isinstance(reconciler, DeciderReconciler)
    assert reconciler.vlm_key.startswith("decider:")
    assert reconciler.max_side == 1024


def test_reconcile_missing_image_raises_transport():
    reconciler = DeciderReconciler()
    with pytest.raises(VlmTransportError):
        reconciler.agree("/nonexistent/box.png", "person")
    with pytest.raises(VlmTransportError):
        reconciler.presence("/nonexistent/box.png")


def test_exception_hierarchy_for_pipeline_mapping():
    assert issubclass(VlmTransportError, VlmResultError)


def test_agree_maps_slots_to_verdict(tmp_path, monkeypatch):
    import frigate_learn.audit.decider as decider_mod

    seen = {}

    def fake_run(model_repo, image, questions):
        seen["questions"] = questions
        return [[0.9, 0.1], [0.2, 0.8]]

    monkeypatch.setattr(decider_mod, "_run", fake_run)
    result = DeciderReconciler().agree(_image(tmp_path), "truck")
    assert result.label_agrees is True
    assert result.box_covers_object is False
    assert len(seen["questions"]) == 2
    assert "truck" in seen["questions"][0][0]
    assert "cover" in seen["questions"][1][0].lower()


def test_agree_disagrees_on_label_slot(tmp_path, monkeypatch):
    import frigate_learn.audit.decider as decider_mod

    monkeypatch.setattr(
        decider_mod,
        "_run",
        lambda *a, **k: [[0.1, 0.9], [0.8, 0.2]],
    )
    result = DeciderReconciler().agree(_image(tmp_path), "car")
    assert result.label_agrees is False
    assert result.box_covers_object is True


def test_presence_maps_slot_to_verdict(tmp_path, monkeypatch):
    import frigate_learn.audit.decider as decider_mod

    seen = {}

    def fake_run(model_repo, image, questions):
        seen["questions"] = questions
        return [[0.9, 0.1]]

    monkeypatch.setattr(decider_mod, "_run", fake_run)
    result = DeciderReconciler().presence(_image(tmp_path))
    assert result.object_present is True
    assert len(seen["questions"]) == 1
    assert "any object" in seen["questions"][0][0].lower()


def test_presence_no_object(tmp_path, monkeypatch):
    import frigate_learn.audit.decider as decider_mod

    monkeypatch.setattr(
        decider_mod,
        "_run",
        lambda *a, **k: [[0.2, 0.8]],
    )
    result = DeciderReconciler().presence(_image(tmp_path))
    assert result.object_present is False


def test_agree_wrong_slot_count_raises(tmp_path, monkeypatch):
    import frigate_learn.audit.decider as decider_mod

    monkeypatch.setattr(
        decider_mod,
        "_run",
        lambda *a, **k: [[0.5, 0.5]],
    )
    with pytest.raises(VlmResultError):
        DeciderReconciler().agree(_image(tmp_path), "person")


@pytest.mark.skipif(
    not os.environ.get("DECIDER_MLX_TEST"),
    reason="on-device decider run needs the 4 GB weights and an MPS/GPU host",
)
def test_agree_real_model(tmp_path: Path) -> None:
    from frigate_learn.audit.decider import _get_model

    image = Image.new("RGB", (64, 64), (40, 40, 40))
    path = tmp_path / "box.png"
    image.save(path)
    reconciler = DeciderReconciler()
    result = reconciler.agree(path, "person")
    assert result.label_agrees in (True, False)
    assert isinstance(result.box_covers_object, bool)
    assert result.raw["model"] == reconciler.model
    _get_model(reconciler.model)