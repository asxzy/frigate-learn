"""Degenerate-input gate tests (Phase 11b).

The detector-region cases are pinned to numbers measured on the live deployment,
because this geometry is the entire reason the gate exists: a square region sized
from the box can exceed the frame, and Frigate then feeds the model a canvas that
is mostly black padding.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from frigate_learn.config import DeploymentSettings
from frigate_learn.evaluation.benchmark import CandidateResult
from frigate_learn.evaluation.degenerate import (
    DegenerateMetrics,
    build_probe_set,
    current_probe_set_id,
    default_probes,
    evaluate_degenerate,
    padding_probes,
    probe_set_id,
    results_from_json,
    results_to_json,
)
from frigate_learn.evaluation.gate import evaluate_gate
from frigate_learn.evaluation.metrics import DetectionMetrics, Prediction
from frigate_learn.frigate.region import (
    detector_region,
    detector_region_min_size,
    materialize_detector_region,
    region_black_fraction,
)


def _result(name, map50=0.5, recall=0.6, latency=5.0, fpr=0.05) -> CandidateResult:
    return CandidateResult(
        name=name,
        metrics=DetectionMetrics(
            precision=0.5, recall=recall, f1=0.5, map50=map50, map50_95=0.3,
            small_object_recall=0.1, false_positive_rate=fpr, latency_ms=latency,
        ),
        version="golden-v001",
        kind="golden",
    )


def _limits(**kw) -> DeploymentSettings:
    base = DeploymentSettings()
    for k, v in kw.items():
        setattr(base, k, v)
    return base


# --- detector region geometry (measured on the live deployment) -------------


def test_region_min_size_caps_at_320():
    assert detector_region_min_size(320, 320) == 320
    assert detector_region_min_size(640, 480) == 320
    assert detector_region_min_size(256, 256) == 256


def test_full_width_box_gives_region_larger_than_the_frame():
    """camera2: 640x360 detect, box spanning the frame width -> 860x860 region.

    1.35 * 639 = 862.65 -> floored to a multiple of 4 -> 860, which is what the
    deployment's data.region reports for event 1790857794.518031-g6a6xz.
    """
    box = (0.0, 0.9611, 0.9984, 0.9972)
    region = detector_region(640, 360, box, 320, multiplier=1.35)
    assert region == (0, 0, 860, 860)
    assert region_black_fraction(region, 640, 360) == pytest.approx(0.6885, abs=1e-3)


def test_small_box_is_floored_to_the_min_region_and_never_pads():
    box = (0.40, 0.40, 0.50, 0.50)
    region = detector_region(640, 360, box, 320, multiplier=1.35)
    assert region is not None
    x1, y1, x2, y2 = region
    assert (x2 - x1, y2 - y1) == (320, 320)
    assert region_black_fraction(region, 640, 360) == 0.0


def test_snapshot_path_multiplier_pads_less_than_the_detector_path():
    box = (0.0, 0.9611, 0.9984, 0.9972)
    detector = detector_region(640, 360, box, 320, multiplier=1.35)
    snapshot = detector_region(640, 360, box, 300, multiplier=1.1)
    assert detector[2] - detector[0] > snapshot[2] - snapshot[0]


def test_materialize_pastes_frame_at_topleft_and_fills_black():
    from PIL import Image

    content = Image.new("RGB", (640, 360), (200, 100, 50))
    canvas = materialize_detector_region(content, (0, 0, 860, 860), fill=0)
    assert canvas.size == (860, 860)
    assert canvas.getpixel((10, 10)) == (200, 100, 50)
    assert canvas.getpixel((700, 500)) == (0, 0, 0)


# --- probe materialisation --------------------------------------------------


def test_default_probes_include_pure_black_and_the_padding_canvas(tmp_path):
    probes = default_probes(tmp_path, 320)
    names = {p.name for p in probes}
    assert {"black", "flat_dark", "grey_114", "white_255", "padding_canvas"} <= names
    pad = next(p for p in probes if p.name == "padding_canvas")
    assert 0.6 < pad.black_fraction < 0.75
    black = next(p for p in probes if p.name == "black")
    assert black.image_path.is_file()


def test_padding_probes_pad_object_free_tiles(tmp_path):
    from PIL import Image

    tile = tmp_path / "tile.jpg"
    Image.new("RGB", (320, 320), (128, 128, 128)).save(tile)
    probes = padding_probes(tmp_path / "out", [tile])
    assert len(probes) == 1
    assert probes[0].source == "background_tile"
    assert probes[0].black_fraction > 0.0


# --- scoring and serialization ----------------------------------------------


class _StubBackend:
    def __init__(self, name: str, fires_on: set[str] | None = None, label="cat", conf=0.8):
        self._name = name
        self._fires = fires_on or set()
        self._label = label
        self._conf = conf

    @property
    def name(self) -> str:
        return self._name

    def predict(self, image_path: Path, confidence: float = 0.25):
        if any(token in Path(image_path).name for token in self._fires):
            return [Prediction(label=self._label, box=(0.0, 0.9, 1.0, 0.99), confidence=self._conf)]
        return []


def test_evaluate_degenerate_records_offending_probes(tmp_path):
    probes = default_probes(tmp_path, 320)
    metrics = evaluate_degenerate(
        _StubBackend("yolov8s-v007", fires_on={"black"}), probes, conf_floor=0.05
    )
    assert metrics.images == len(probes)
    assert metrics.total_detections == 1
    assert metrics.per_class == {"cat": 1}
    assert metrics.detections_for("cat") == 1
    assert list(metrics.offending()) == ["black"]
    assert metrics.max_conf["cat"] == 0.8


def test_evaluate_degenerate_clean_model_has_no_detections(tmp_path):
    probes = default_probes(tmp_path, 320)
    metrics = evaluate_degenerate(_StubBackend("yolov8s-v008"), probes, conf_floor=0.05)
    assert metrics.total_detections == 0
    assert metrics.offending() == {}


def test_degenerate_results_round_trip(tmp_path):
    probes = default_probes(tmp_path, 320)
    metrics = evaluate_degenerate(
        _StubBackend("yolov8s-v007", fires_on={"black"}), probes, conf_floor=0.05
    )
    path = tmp_path / "degenerate-results.json"
    results_to_json([metrics], path)
    restored = results_from_json(path)
    assert len(restored) == 1
    assert restored[0].total_detections == 1
    assert restored[0].offending() == {"black": {"cat": 1}}


# --- probe-set identity -----------------------------------------------------


def test_probe_set_id_tracks_membership_not_order():
    assert probe_set_id(["a", "b"]) == probe_set_id(["b", "a"])
    assert probe_set_id(["a", "b"]) != probe_set_id(["a", "b", "c"])


def test_probe_set_id_ignores_duplicate_membership():
    assert probe_set_id(["a", "a", "b"]) == probe_set_id(["a", "b"])


def test_probe_set_id_is_stable_across_calls():
    assert probe_set_id(["tile-1", "tile-2"]) == probe_set_id(["tile-1", "tile-2"])


def test_evaluate_degenerate_records_the_probe_set_it_scored(tmp_path):
    probes = default_probes(tmp_path, 320)
    metrics = evaluate_degenerate(
        _StubBackend("yolov8s-v007"), probes, probe_set="abc123"
    )
    assert metrics.probe_set_id == "abc123"
    path = tmp_path / "degenerate-results.json"
    results_to_json([metrics], path)
    assert results_from_json(path)[0].probe_set_id == "abc123"


def test_padding_probes_name_probes_by_sample_id_not_file_order(tmp_path):
    from PIL import Image

    first = tmp_path / "a.jpg"
    second = tmp_path / "b.jpg"
    Image.new("RGB", (320, 320), (10, 10, 10)).save(first)
    Image.new("RGB", (320, 320), (200, 200, 200)).save(second)
    probes = padding_probes(
        tmp_path / "out", [first, second], sample_ids=["tile-a", "tile-b"]
    )
    assert [p.sample_id for p in probes] == ["tile-a", "tile-b"]
    assert [p.name for p in probes] == ["pad:tile-a", "pad:tile-b"]
    assert probe_set_id(p.sample_id for p in probes) == probe_set_id(["tile-a", "tile-b"])


def test_build_probe_set_reports_the_identity_of_what_it_built(tmp_path):
    from PIL import Image

    tile = tmp_path / "tile.jpg"
    Image.new("RGB", (320, 320), (128, 128, 128)).save(tile)
    probes, identity = build_probe_set(tmp_path / "root", 320, [("tile-x", tile)])
    assert identity == probe_set_id(["tile-x"])
    assert len(probes) == len(default_probes(tmp_path / "solo", 320)) + 1
    assert "pad:tile-x" in {p.name for p in probes}


def test_current_probe_set_id_moves_when_a_probe_tile_is_appended(tmp_path):
    from PIL import Image

    from frigate_learn.dataset.padding import PROBE_POOL, padding_pool

    def make_tile(name: str) -> None:
        Image.new("RGB", (320, 320), (90, 90, 90)).save(tmp_path / name)
        with (tmp_path / "manifest.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"sample_id": name.removesuffix(".jpg"), "image": name}) + "\n")

    probe_ids = [f"tile-{i}" for i in range(40) if padding_pool(f"tile-{i}") == PROBE_POOL]
    assert probe_ids, "expected at least one probe-pool tile id"
    make_tile(f"{probe_ids[0]}.jpg")
    before = current_probe_set_id(tmp_path)
    make_tile(f"{probe_ids[1]}.jpg")
    after = current_probe_set_id(tmp_path)
    assert before != after


# --- gate integration -------------------------------------------------------


def _metrics(total: int, per_probe=None, max_conf=None) -> DegenerateMetrics:
    return DegenerateMetrics(
        name="yolov8s-v007",
        version="golden-v001",
        images=5,
        conf_floor=0.05,
        total_detections=total,
        per_probe=per_probe or {},
        per_class={"cat": total} if total else {},
        max_conf=max_conf or ({"cat": 0.754} if total else {}),
    )


def test_gate_skips_degenerate_by_default():
    gate = evaluate_gate(_result("yolov8n"), _limits(), None)
    assert gate.passed is True
    assert not any("degenerate" in r for r in gate.reasons)


def test_gate_fails_a_model_that_fires_on_degenerate_input():
    gate = evaluate_gate(
        _result("yolov8s-v007"),
        _limits(max_degenerate_detections=0),
        None,
        degenerate=_metrics(1, per_probe={"black": {"cat": 1}}),
    )
    assert gate.passed is False
    assert any("degenerate inputs 1 detections" in r for r in gate.reasons)
    assert any("degenerate 'black': cat=1" in r for r in gate.reasons)


def test_gate_passes_a_clean_model_on_degenerate_input():
    gate = evaluate_gate(
        _result("yolov8s-v008"),
        _limits(max_degenerate_detections=0),
        None,
        degenerate=_metrics(0),
    )
    assert gate.passed is True
    assert any("degenerate inputs 0 detections" in r for r in gate.reasons)


def test_gate_scores_degenerate_input_at_the_deployed_floor():
    """A probe hit under its class's deployed floor never reaches the tracker.

    The probe pass runs at ``conf_floor`` so any firing is visible. Gating that
    raw count fails a candidate on a detection Frigate's ``min_confidence``
    drops before tracking, which is not what the camera does.
    """
    from frigate_learn.evaluation.background import BackgroundMetrics, ThresholdAdvice

    metrics = DegenerateMetrics(
        name="yolov8s-v008",
        version="golden-v001",
        images=5,
        conf_floor=0.05,
        total_detections=2,
        per_probe={"flat_dark": {"person": 1}, "pad:tile": {"toilet": 1}},
        per_class={"person": 1, "toilet": 1},
        max_conf={"person": 0.252, "toilet": 0.287},
        probe_confidences={
            "flat_dark": {"person": [0.252]},
            "pad:tile": {"toilet": [0.10]},
        },
    )
    background = BackgroundMetrics(
        name="yolov8s-v008",
        version="background",
        images=198,
        conf_floor=0.05,
        total_detections=155,
        per_class={"toilet": 13, "person": 142},
        confidences={
            "toilet": [0.06, 0.08, 0.09, 0.11, 0.13, 0.15, 0.22] * 2,
            "person": [0.07] * 100 + [0.19] * 42,
        },
        thresholds={
            "person": ThresholdAdvice("person", 0.65, 142, 0.94, 0.94, 0.0, True),
            "toilet": ThresholdAdvice("toilet", 0.15, 13, None, None, 0.0, True),
        },
    )
    gate = evaluate_gate(
        _result("yolov8s-v008"),
        _limits(max_degenerate_detections=0),
        None,
        background=background,
        degenerate=metrics,
    )
    assert gate.passed is True, gate.reasons
    assert any("below the deployed floor suppressed" in r for r in gate.reasons)


def test_gate_fails_degenerate_hits_above_the_deployed_floor():
    from frigate_learn.evaluation.background import BackgroundMetrics, ThresholdAdvice

    metrics = DegenerateMetrics(
        name="yolov8s-v008",
        version="golden-v001",
        images=5,
        conf_floor=0.05,
        total_detections=1,
        per_probe={"black": {"cat": 1}},
        per_class={"cat": 1},
        max_conf={"cat": 0.754},
        probe_confidences={"black": {"cat": [0.754]}},
    )
    background = BackgroundMetrics(
        name="yolov8s-v008",
        version="background",
        images=198,
        conf_floor=0.05,
        total_detections=0,
        thresholds={"cat": ThresholdAdvice("cat", 0.4, 0, 0.39, 0.37, 0.02, True)},
    )
    gate = evaluate_gate(
        _result("yolov8s-v008"),
        _limits(max_degenerate_detections=0),
        None,
        background=background,
        degenerate=metrics,
    )
    assert gate.passed is False
    assert any("degenerate inputs 1 detections" in r for r in gate.reasons)


def test_gate_keeps_degenerate_hits_for_a_class_without_a_deployed_floor():
    """No calibrated floor means nothing filters the class, so the hit stands."""
    from frigate_learn.evaluation.background import BackgroundMetrics

    metrics = DegenerateMetrics(
        name="yolov8s-v008",
        version="golden-v001",
        images=5,
        conf_floor=0.05,
        total_detections=1,
        per_probe={"pad:tile": {"toilet": 1}},
        per_class={"toilet": 1},
        max_conf={"toilet": 0.287},
        probe_confidences={"pad:tile": {"toilet": [0.287]}},
    )
    background = BackgroundMetrics(
        name="yolov8s-v008",
        version="background",
        images=198,
        conf_floor=0.05,
        total_detections=0,
    )
    gate = evaluate_gate(
        _result("yolov8s-v008"),
        _limits(max_degenerate_detections=0),
        None,
        background=background,
        degenerate=metrics,
    )
    assert gate.passed is False
    assert any("degenerate inputs 1 detections" in r for r in gate.reasons)


def test_gate_reports_a_missing_degenerate_measurement_as_a_failure():
    gate = evaluate_gate(
        _result("yolov8n"), _limits(max_degenerate_detections=0), None, degenerate=None
    )
    assert gate.passed is False
    assert any("degenerate inputs not measured" in r for r in gate.reasons)


def test_gate_fails_a_result_measured_on_a_stale_probe_set():
    stale = _metrics(0)
    stale.probe_set_id = "oldset"
    gate = evaluate_gate(
        _result("yolov8s-v008"),
        _limits(max_degenerate_detections=0),
        None,
        degenerate=stale,
        expected_probe_set="newset",
    )
    assert gate.passed is False
    assert any("degenerate probe set changed" in r for r in gate.reasons)


def test_gate_accepts_a_result_measured_on_the_current_probe_set():
    current = _metrics(0)
    current.probe_set_id = "newset"
    gate = evaluate_gate(
        _result("yolov8s-v008"),
        _limits(max_degenerate_detections=0),
        None,
        degenerate=current,
        expected_probe_set="newset",
    )
    assert gate.passed is True
    assert any("degenerate inputs 0 detections" in r for r in gate.reasons)


def test_gate_rejects_a_clean_result_that_recorded_no_probe_set():
    unrecorded = _metrics(0)
    gate = evaluate_gate(
        _result("yolov8s-v008"),
        _limits(max_degenerate_detections=0),
        None,
        degenerate=unrecorded,
        expected_probe_set="newset",
    )
    assert gate.passed is False
    assert any("result set=unrecorded" in r for r in gate.reasons)
