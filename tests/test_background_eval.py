"""Background-set scoring and per-class min_confidence calibration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from frigate_learn.evaluation.background import (
    DEFAULT_CONF_FLOOR,
    BackgroundMetrics,
    BackgroundSet,
    ThresholdAdvice,
    best_result,
    evaluate_background,
    results_from_json,
    results_to_json,
)
from frigate_learn.evaluation.metrics import Prediction


def _prediction(label: str, confidence: float, x1=0.1, y1=0.1, x2=0.6, y2=0.6):
    return Prediction(label=label, box=(x1, y1, x2, y2), confidence=confidence)


class ScriptedBackend:
    """Returns a fixed list of predictions per image, and records the floors.

    ``golden_conf`` keys let one backend serve both passes: the background pass
    asks by image path, the calibration pass by golden image.
    """

    def __init__(self, by_image: dict[str, list[Prediction]], name="m", golden_conf=None):
        self.by_image = {Path(k).name: v for k, v in (by_image or {}).items()}
        self.golden_conf = golden_conf or {}
        self.name = name
        self.floors: list[float] = []

    def predict(self, image_path, confidence=0.25):
        self.floors.append(confidence)
        stem = Path(image_path).stem
        if stem.startswith("tile"):
            return list(self.by_image.get(f"{stem}.jpg", []))
        return [_prediction(cat, conf) for cat, conf in self.golden_conf.items()]


GOLDEN_CLASSES = ["cat", "car"]


def _golden_backend(
    cat_conf: float, other_conf: float, background: dict | None = None
) -> ScriptedBackend:
    """Golden images at the given confidences; background tiles per ``background``."""
    return ScriptedBackend(
        background or {}, golden_conf={"cat": cat_conf, "car": other_conf}
    )


def _write_set(root: Path, rows: list[dict]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return root


def _set_of(tmp_path: Path, cameras=("cat_cam", "front"), count=4) -> BackgroundSet:
    root = tmp_path / "bgset"
    rows = []
    for index in range(count):
        name = f"tile{index}.jpg"
        (root / "images").mkdir(parents=True, exist_ok=True)
        (root / "images" / name).write_bytes(b"x")
        rows.append({
            "sample_id": f"b{index}",
            "image": f"images/{name}",
            "camera": cameras[index % len(cameras)],
        })
    return BackgroundSet.load(_write_set(root, rows))


def test_background_set_loads_manifest(tmp_path):
    bg = _set_of(tmp_path, count=3)
    assert len(bg) == 3
    assert bg.version == "bgset"
    assert sorted(bg.cameras()) == ["cat_cam", "front"]
    assert all(p.is_file() for p in bg.paths())


def test_background_set_accepts_absolute_paths(tmp_path):
    image = tmp_path / "elsewhere" / "tile.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"x")
    root = _write_set(
        tmp_path / "abs",
        [{"sample_id": "a", "image": str(image), "camera": "cat_cam"}],
    )
    bg = BackgroundSet.load(root)
    assert [i.image_path for i in bg.images] == [image]


def test_background_set_skips_missing_images(tmp_path):
    root = _write_set(
        tmp_path / "partial",
        [
            {"sample_id": "a", "image": "/nope/missing.jpg", "camera": "c"},
            {"sample_id": "b", "image": "images/tile.jpg", "camera": "c"},
        ],
    )
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "images" / "tile.jpg").write_bytes(b"x")
    bg = BackgroundSet.load(root)
    assert [i.sample_id for i in bg.images] == ["b"]


def test_background_set_requires_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        BackgroundSet.load(tmp_path / "absent")


def test_evaluate_counts_detections_per_class_and_camera(tmp_path):
    bg = _set_of(tmp_path, cameras=("cat_cam", "front"), count=4)
    backend = ScriptedBackend({
        "tile0.jpg": [_prediction("cat", 0.92), _prediction("person", 0.40)],
        "tile2.jpg": [_prediction("cat", 0.31)],
    })
    metrics = evaluate_background(backend, bg, conf_floor=0.05)

    assert metrics.name == "m"
    assert metrics.images == 4
    assert metrics.total_detections == 3
    assert metrics.per_class == {"cat": 2, "person": 1}
    assert metrics.fp_per_image == pytest.approx(0.75)
    assert metrics.per_camera["cat_cam"] == {"cat": 2, "person": 1}
    assert backend.floors and set(backend.floors) == {0.05}


def test_confidence_quantiles_are_reported(tmp_path):
    bg = _set_of(tmp_path, count=2)
    backend = ScriptedBackend({"tile0.jpg": [_prediction("cat", c) for c in (0.2, 0.9)]})
    metrics = evaluate_background(backend, bg)
    # [median, p90, p99, max] over the two background confidences
    assert metrics.conf_quantiles["cat"] == [0.2, 0.9, 0.9, 0.9]


def test_recommended_threshold_removes_background_hits(tmp_path):
    bg = _set_of(tmp_path, count=2)
    backend = ScriptedBackend({"tile0.jpg": [_prediction("cat", 0.35), _prediction("cat", 0.12)]})
    metrics = evaluate_background(backend, bg)
    advice = metrics.thresholds["cat"]
    assert advice.recommended_min_confidence == pytest.approx(0.4)
    assert advice.background_false_positives == 2
    assert metrics.recommended_min_confidence() == {"cat": 0.4}


def test_threshold_above_all_hits_is_one(tmp_path):
    bg = _set_of(tmp_path, count=1)
    backend = ScriptedBackend({"tile0.jpg": [_prediction("cat", 0.98)]})
    metrics = evaluate_background(backend, bg)
    assert metrics.thresholds["cat"].recommended_min_confidence == 1.0


def test_no_threshold_within_budget_when_golden_recall_collapses(tmp_path):
    bg = _set_of(tmp_path, count=2)
    backend = _golden_backend(
        cat_conf=0.30, other_conf=0.99,
        background={"tile0.jpg": [_prediction("cat", 0.30)]},
    )
    metrics = evaluate_background(
        backend, bg, golden=_golden(tmp_path), classes=GOLDEN_CLASSES, recall_budget=0.02
    )
    advice = metrics.thresholds["cat"]
    assert advice.within_budget is False
    assert advice.recall_cost > 0.02
    assert metrics.recommended_min_confidence() == {}


def test_calibration_keeps_cheap_threshold(tmp_path):
    bg = _set_of(tmp_path, count=2)
    backend = _golden_backend(
        cat_conf=0.80, other_conf=0.30,
        background={"tile0.jpg": [_prediction("cat", 0.35)]},
    )
    metrics = evaluate_background(
        backend, bg, golden=_golden(tmp_path), classes=GOLDEN_CLASSES, recall_budget=0.02
    )
    advice = metrics.thresholds["cat"]
    assert advice.within_budget is True
    assert advice.golden_recall_at_floor == pytest.approx(1.0)
    assert advice.golden_recall_at_threshold == pytest.approx(1.0)
    assert advice.recommended_min_confidence == pytest.approx(0.4)


def test_background_metrics_json_round_trip(tmp_path):
    bg = _set_of(tmp_path, count=2)
    backend = ScriptedBackend({"tile0.jpg": [_prediction("cat", 0.35)]})
    metrics = evaluate_background(backend, bg)
    out = tmp_path / "background-results.json"
    results_to_json([metrics], out)
    loaded = results_from_json(out)
    assert loaded[0].to_dict() == metrics.to_dict()
    assert loaded[0].thresholds["cat"].recommended_min_confidence == pytest.approx(0.4)
    assert loaded[0].fp_per_image == metrics.fp_per_image


def test_best_result_prefers_fewest_detections():
    low = BackgroundMetrics(name="a", version="v", images=10, conf_floor=0.05, total_detections=2)
    high = BackgroundMetrics(name="b", version="v", images=10, conf_floor=0.05, total_detections=20)
    assert best_result([high, low]) is low
    assert best_result([]) is None


def test_empty_set_reports_no_detections(tmp_path):
    root = _write_set(tmp_path / "empty", [])
    backend = ScriptedBackend({})
    metrics = evaluate_background(backend, BackgroundSet.load(root))
    assert metrics.images == 0
    assert metrics.fp_per_image == 0.0
    assert metrics.total_detections == 0
    assert metrics.recommended_min_confidence() == {}


def test_threshold_advice_round_trip():
    advice = ThresholdAdvice(
        label="cat", recommended_min_confidence=0.4, background_false_positives=3,
        golden_recall_at_floor=1.0, golden_recall_at_threshold=0.99,
        recall_cost=0.01, within_budget=True,
    )
    assert ThresholdAdvice.from_dict(advice.to_dict()) == advice


def test_default_constants():
    assert DEFAULT_CONF_FLOOR < 0.25  # below the benchmark floor on purpose


def _golden(tmp_path: Path):
    """A two-example golden set (cat, car) in the YOLO-label layout."""
    from frigate_learn.evaluation.golden import GoldenDataset

    root = tmp_path / "golden"
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / "dataset.yaml").write_text("names:\n  0: cat\n  1: car\n", encoding="utf-8")
    rows = []
    for name, class_id, box in (
        ("cat.jpg", 0, (0.1, 0.1, 0.6, 0.6)),
        ("car.jpg", 1, (0.2, 0.2, 0.7, 0.7)),
    ):
        (root / "images" / name).write_bytes(b"x")
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        (root / "labels" / f"{Path(name).stem}.txt").write_text(
            f"{class_id} {cx:.4f} {cy:.4f} {box[2] - box[0]:.4f} {box[3] - box[1]:.4f}\n",
            encoding="utf-8",
        )
        rows.append({"sample_id": Path(name).stem, "image": name})
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return GoldenDataset.load(root)


@pytest.mark.parametrize(
    "advice,verdict",
    [
        (ThresholdAdvice("cat", None, 0, 0.5, None, 0.0, True), "nothing"),
        (ThresholdAdvice("cat", 0.95, 18, 1.0, 0.4, 0.6, False), "retrain"),
        (ThresholdAdvice("cat", 0.10, 1, 1.0, 1.0, 0.0, True), "threshold"),
        (ThresholdAdvice("oven", 0.20, 8, None, None, 0.0, True), "threshold"),
    ],
)
def test_advice_verdict_covers_every_state(advice, verdict):
    """`within_budget` alone is not enough to render: a quiet class and a
    budget-rejected class both need their own line, and recall is optional."""
    assert advice.verdict == verdict
    line = advice.describe(0.02)
    assert line and "None" not in line
    assert {
        "nothing": "nothing to calibrate",
        "retrain": "retrain on mined background",
        "threshold": "min_confidence=",
    }[verdict] in line
