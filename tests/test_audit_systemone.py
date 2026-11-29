"""SystemOne typed-decision reconciler tests.

``POST /v1/systemone`` is mocked with respx: a typed answer carries a
probability per option instead of generated text, so the tests pin the
probability-to-verdict mapping, the optional VLM second opinion and the
config/runner selection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
import respx
from httpx import Response
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frigate_learn.audit.systemone import FallbackReconciler, SystemOneReconciler
from frigate_learn.audit.types import PresenceVerdict, VlmResult
from frigate_learn.audit.vlm import VlmResultError, VlmTransportError
from frigate_learn.config import load_config

URL = "http://omlx:4001/v1/systemone"


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "crop.png"
    Image.new("RGB", (64, 48), (30, 120, 200)).save(path)
    return path


def _answers(noul: dict[str, float] | None = None) -> dict:
    payload = {}
    for key, value in (noul or {}).items():
        payload[key] = {"type": "noul", "noul": value}
    return {"model": "clef-oQ4e", "answers": payload, "usage": {"input_tokens": 1}}


def test_agree_maps_probabilities_to_verdict(tmp_path):
    recon = SystemOneReconciler(base_url="http://omlx:4001", model="clef-oQ4e", max_retries=0)
    with respx.mock() as m:
        m.post(URL).mock(
            return_value=Response(200, json=_answers({"label_agrees": 0.93, "box_covers_object": 0.81}))
        )
        result = recon.agree(_image(tmp_path), "person")
    assert isinstance(result, VlmResult)
    assert result.label_agrees is True
    assert result.box_covers_object is True
    assert result.raw["reader"] == "systemone"
    assert result.raw["label_noul"] == 0.93


def test_agree_below_half_is_negative(tmp_path):
    recon = SystemOneReconciler(base_url="http://omlx:4001", model="clef-oQ4e", max_retries=0)
    with respx.mock() as m:
        m.post(URL).mock(
            return_value=Response(200, json=_answers({"label_agrees": 0.02, "box_covers_object": 0.4}))
        )
        result = recon.agree(_image(tmp_path), "person")
    assert result.label_agrees is False
    assert result.box_covers_object is False


def test_presence_maps_probability(tmp_path):
    recon = SystemOneReconciler(base_url="http://omlx:4001", model="clef-oQ4e", max_retries=0)
    with respx.mock() as m:
        m.post(URL).mock(return_value=Response(200, json=_answers({"object_present": 0.71})))
        verdict = recon.presence(_image(tmp_path))
    assert isinstance(verdict, PresenceVerdict)
    assert verdict.object_present is True
    assert verdict.raw["presence_noul"] == 0.71


def test_base_url_with_v1_suffix_is_not_doubled(tmp_path):
    recon = SystemOneReconciler(base_url="http://omlx:4001/v1", model="clef-oQ4e", max_retries=0)
    with respx.mock() as m:
        route = m.post(URL).mock(return_value=Response(200, json=_answers({"label_agrees": 0.9, "box_covers_object": 0.9})))
        recon.agree(_image(tmp_path), "car")
    assert route.called


def test_identify_returns_choice_and_probabilities(tmp_path):
    recon = SystemOneReconciler(base_url="http://omlx:4001", model="clef-oQ4e", max_retries=0)
    body = {
        "model": "clef-oQ4e",
        "answers": {
            "kind": {
                "type": "choice",
                "choice": "bird",
                "confidence": 0.72,
                "probabilities": {"person": 0.01, "bird": 0.72},
            }
        },
    }
    with respx.mock() as m:
        m.post(URL).mock(return_value=Response(200, json=body))
        name, confidence, probs = recon.identify(_image(tmp_path), {"person": "a human", "bird": "a bird"})
    assert name == "bird"
    assert confidence == 0.72
    assert probs["bird"] == 0.72


def test_missing_noul_is_a_result_error(tmp_path):
    recon = SystemOneReconciler(base_url="http://omlx:4001", model="clef-oQ4e", max_retries=0)
    with respx.mock() as m:
        m.post(URL).mock(return_value=Response(200, json={"answers": {"label_agrees": {"type": "noul"}}}))
        with pytest.raises(VlmResultError, match="no noul probability"):
            recon.agree(_image(tmp_path), "person")


def test_http_error_raises_transport_error(tmp_path):
    recon = SystemOneReconciler(base_url="http://omlx:4001", model="clef-oQ4e", max_retries=0)
    with respx.mock() as m:
        m.post(URL).mock(return_value=Response(500, json={"detail": "boom"}))
        with pytest.raises(VlmTransportError, match="systemone transport failed"):
            recon.presence(_image(tmp_path))


def test_authorization_header_is_sent(tmp_path):
    recon = SystemOneReconciler(
        base_url="http://omlx:4001", model="clef-oQ4e", api_key="secret", max_retries=0
    )
    with respx.mock() as m:
        route = m.post(URL).mock(return_value=Response(200, json=_answers({"object_present": 0.9})))
        recon.presence(_image(tmp_path))
    request = route.calls[0].request
    assert request.headers["Authorization"] == "Bearer secret"
    body = json.loads(request.content)
    assert body["images"][0].startswith("data:image/png;base64,")
    assert body["model"] == "clef-oQ4e"


class _Stub:
    def __init__(self, verdict, presence=None, error=None):
        self.verdict = verdict
        self.presence_verdict = presence
        self.error = error
        self.calls = 0

    def agree(self, image_path, label):
        self.calls += 1
        if self.error:
            raise self.error
        return self.verdict

    def presence(self, image_path):
        self.calls += 1
        if self.error:
            raise self.error
        return self.presence_verdict

    def close(self):
        return None


def _verdict(noul, agrees):
    return VlmResult(label_agrees=agrees, box_covers_object=True, raw={"label_noul": noul})


def test_fallback_cache_key_separates_readers():
    from frigate_learn.audit.vlm import build_reconciler as build_vlm

    vlm = build_vlm("http://omlx:4001/v1", "Ornith-1.5-9B")
    primary = SystemOneReconciler(base_url="http://omlx:4001", model="clef-oQ4e")
    band = FallbackReconciler(primary=primary, secondary=vlm, mode="band")
    never = FallbackReconciler(primary=primary, secondary=vlm, mode="never")
    assert "systemone:clef-oQ4e" in band.vlm_key
    assert band.vlm_key != vlm.vlm_key
    assert never.vlm_key == "systemone:clef-oQ4e"
    assert band.vlm_key != never.vlm_key


def test_fallback_band_skips_vlm_when_decisive(tmp_path):
    primary = _Stub(_verdict(0.98, True))
    secondary = _Stub(_verdict(0.0, False))
    recon = FallbackReconciler(primary=primary, secondary=secondary, mode="band")
    result = recon.agree("/tmp/x.jpg", "person")
    assert result.label_agrees is True
    assert secondary.calls == 0


def test_fallback_band_consults_vlm_when_undecided(tmp_path):
    primary = _Stub(_verdict(0.55, True))
    secondary = _Stub(VlmResult(label_agrees=False, box_covers_object=False, raw={"label_agrees": False}))
    recon = FallbackReconciler(primary=primary, secondary=secondary, mode="band")
    result = recon.agree("/tmp/x.jpg", "person")
    assert secondary.calls == 1
    assert result.label_agrees is False
    assert result.raw["fallback"] == "vlm"
    assert result.raw["primary"]["label_noul"] == 0.55


def test_fallback_always_consults_and_never_skips(tmp_path):
    primary = _Stub(_verdict(0.99, True))
    secondary = _Stub(_verdict(0.0, False))
    assert FallbackReconciler(primary=primary, secondary=secondary, mode="always").agree("/tmp/x.jpg", "car").label_agrees is False
    assert secondary.calls == 1
    assert FallbackReconciler(primary=primary, secondary=secondary, mode="never").agree("/tmp/x.jpg", "car").label_agrees is True
    assert secondary.calls == 1


def test_fallback_degrades_to_primary_on_secondary_error(tmp_path):
    primary = _Stub(_verdict(0.5, True))
    secondary = _Stub(None, error=VlmTransportError("down"))
    recon = FallbackReconciler(primary=primary, secondary=secondary, mode="band")
    result = recon.agree("/tmp/x.jpg", "person")
    assert result.label_agrees is True
    assert "fallback_error" in result.raw


def test_fallback_presence_consults_vlm_in_band(tmp_path):
    primary = _Stub(_verdict(0.9, True), presence=PresenceVerdict(object_present=False, raw={"presence_noul": 0.4}))
    secondary = _Stub(_verdict(0.9, True), presence=PresenceVerdict(object_present=True, raw={"object_present": True}))
    recon = FallbackReconciler(primary=primary, secondary=secondary, mode="band")
    verdict = recon.presence("/tmp/x.jpg")
    assert secondary.calls == 1
    assert verdict.object_present is True
    assert verdict.raw["fallback"] == "vlm"


def test_config_parses_systemone_section(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "audit:\n"
        "  models:\n"
        "    systemone:\n"
        "      enabled: true\n"
        "      base_url: http://host:4001\n"
        "      model: clef-oQ4e\n"
        "      api_key: k\n"
        "      fallback: always\n"
        "      band_low: 0.3\n"
        "      band_high: 0.7\n"
    )
    cfg = load_config(cfg_file)
    assert cfg.audit.systemone.enabled is True
    assert cfg.audit.systemone.base_url == "http://host:4001"
    assert cfg.audit.systemone.model == "clef-oQ4e"
    assert cfg.audit.systemone.api_key == "k"
    assert cfg.audit.systemone.fallback == "always"
    assert cfg.audit.systemone.band_low == 0.3
    assert cfg.audit.systemone.band_high == 0.7


def test_config_accepts_yaml_boolean_fallback_aliases(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("audit:\n  models:\n    systemone:\n      enabled: true\n      fallback: off\n")
    assert load_config(cfg_file).audit.systemone.fallback == "never"
    cfg_file.write_text("audit:\n  models:\n    systemone:\n      enabled: true\n      fallback: on\n")
    assert load_config(cfg_file).audit.systemone.fallback == "always"


def test_config_rejects_unknown_fallback(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("audit:\n  models:\n    systemone:\n      enabled: true\n      fallback: maybe\n")
    with pytest.raises(ValueError, match="unknown audit.models.systemone.fallback"):
        load_config(cfg_file)


def test_runner_builds_systemone_reader_from_config(tmp_path):
    from frigate_learn.audit.runner import build_reconciler
    from frigate_learn.config import load_config as _load

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "audit:\n"
        "  models:\n"
        "    systemone:\n"
        "      enabled: true\n"
        "      base_url: http://host:4001\n"
        "      model: clef-oQ4e\n"
        "      fallback: never\n"
        "    vlm:\n"
        "      base_url: http://host:4001/v1\n"
        "      model: Ornith-1.5-9B\n"
    )
    cfg = _load(cfg_file)
    recon = build_reconciler(cfg.audit)
    assert isinstance(recon, SystemOneReconciler)
    assert recon.model == "clef-oQ4e"

    cfg_file.write_text(
        "audit:\n"
        "  models:\n"
        "    systemone:\n"
        "      enabled: true\n"
        "      base_url: http://host:4001\n"
        "      fallback: band\n"
    )
    cfg = _load(cfg_file)
    recon = build_reconciler(cfg.audit)
    assert isinstance(recon, FallbackReconciler)
    assert recon.mode == "band"


def test_httpx_client_error_is_transport_error(tmp_path):
    recon = SystemOneReconciler(base_url="http://omlx:4001", model="clef-oQ4e", max_retries=1)
    with respx.mock() as m:
        m.post(URL).mock(side_effect=httpx.ConnectError("nope"))
        with pytest.raises(VlmTransportError, match="after 2 attempts"):
            recon.agree(_image(tmp_path), "person")
