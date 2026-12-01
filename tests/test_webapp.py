"""Webapp tests (require the `web` extra: fastapi + uvicorn)."""

from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("fastapi")

from pathlib import Path

from fastapi.testclient import TestClient

from frigate_learn.config import build_config
from frigate_learn.webapp.app import create_app


def make_client(tmp_path) -> TestClient:
    cfg = build_config({}, tmp_path)
    return TestClient(create_app(cfg))


def test_health(tmp_path):
    c = make_client(tmp_path)
    r = c.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_serves_spa(tmp_path):
    c = make_client(tmp_path)
    r = c.get("/")
    assert r.status_code == 200
    assert "frigate-learn" in r.text


def test_app_uses_default_config_without_arg(tmp_path, monkeypatch):
    monkeypatch.setenv("FRIGATE_LEARN_CONFIG", str(tmp_path / "config.yaml"))
    (tmp_path / "config.yaml").write_text("data:\n  root: data\n", encoding="utf-8")
    client = TestClient(create_app())
    assert client.get("/api/health").status_code == 200


import json

import frigate_learn.webapp as webapp_pkg
from frigate_learn.db import Database
from frigate_learn.evaluation.benchmark import CandidateResult, results_to_json
from frigate_learn.evaluation.metrics import DetectionMetrics
from frigate_learn.models import Annotation, Deployment, Job, Sample, utcnow
from frigate_learn.run import PIPELINE
from frigate_learn.webapp import queries


# --- Static SPA file wiring ---

STATIC_DIR = Path(webapp_pkg.__file__).parent / "static"


def test_index_html_references_app_scripts():
    index = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "/app.js" in index
    assert "/styles.css" in index
    assert "uPlot" not in index


def test_spa_static_files_exist():
    assert (STATIC_DIR / "app.js").is_file()
    assert (STATIC_DIR / "styles.css").is_file()
    app = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "renderLineChart" in app
    assert "renderScatter" in app
    assert "uPlot" not in app
    assert "<svg" in app


REAL_CSV_HEADER = (
    "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,"
    "metrics/precision(B),metrics/recall(B),metrics/mAP50(B),"
    "metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,"
    "lr/pg0,lr/pg1,lr/pg2"
)
CSV_ROW_1 = "1,3.31269,1.83577,4.85717,1.82252,0.5,0.6,0.5,0.3,1.46899,4.50424,1.27657,0.0002,0.0002,0.0002"
CSV_ROW_2 = "2,6.23219,2.26697,5.01956,2.24914,0.6,0.7,0.7,0.4,1.56016,4.48987,1.33118,0.0004,0.0004,0.0004"


def _metrics(map50, recall, latency_ms):
    precision = 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return DetectionMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        map50=map50,
        map50_95=map50 * 0.8,
        small_object_recall=0.0,
        false_positive_rate=0.0,
        latency_ms=latency_ms,
        throughput_fps=1000.0 / latency_ms if latency_ms else None,
    )


def _seed_tree(tmp_path) -> None:
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    _make_jpeg(data / "images" / "a.jpg")

    golden = data / "golden" / "golden-v001"
    (golden / "images").mkdir(parents=True)
    (golden / "labels").mkdir(parents=True)
    (golden / "dataset.yaml").write_text("names:\n  0: person\n  1: car\n", encoding="utf-8")
    (golden / "images" / "a.jpg").write_bytes(b"fake-jpeg")
    (golden / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    ds = data / "datasets" / "v001"
    ds.mkdir(parents=True)
    (ds / "build.json").write_text(
        json.dumps({
            "version": "v001",
            "built_at": "2026-09-09T20:28:15.093812+00:00",
            "classes": ["person", "car", "bicycle"],
            "summary": {
                "images_written": 21,
                "total": 160,
                "verified": 5,
                "skipped_class": 139,
                "skipped_no_box": 0,
                "skipped_cap": 0,
                "split_counts": {"train": 20, "val": 1},
            },
        }, indent=2),
        encoding="utf-8",
    )
    (data / "datasets" / "v002").mkdir(parents=True)

    tr = data / "training" / "yolov8n-v001"
    (tr / "weights").mkdir(parents=True)
    (tr / "weights" / "best.pt").write_bytes(b"model")
    (tr / "results.csv").write_text(
        REAL_CSV_HEADER + "\n" + CSV_ROW_1 + "\n" + CSV_ROW_2 + "\n",
        encoding="utf-8",
    )

    results_to_json(
        [
            CandidateResult(name="yolov8n", metrics=_metrics(0.6, 0.7, 8.0), version="golden-v001"),
            CandidateResult(name="yolov8s", metrics=_metrics(0.75, 0.8, 5.0), version="golden-v001"),
        ],
        data / "benchmark-results.json",
    )


def _seed_db(db, image_path) -> None:
    with db.session() as session:
        session.add_all([
            Sample(
                id="s1",
                camera="front",
                timestamp=300.0,
                image_path=str(image_path),
                frigate_label="person",
                frigate_score=0.9,
                frigate_x1=0.05,
                frigate_y1=0.05,
                frigate_x2=0.6,
                frigate_y2=0.8,
                status="collected",
                verified=1,
                created_at="2026-09-09T00:00:00+00:00",
            ),
            Sample(
                id="s2",
                camera="front",
                timestamp=200.0,
                frigate_label="car",
                frigate_score=0.8,
                status="collected",
                verified=0,
                created_at="2026-09-09T00:00:01+00:00",
            ),
            Sample(
                id="s3",
                camera="back",
                timestamp=100.0,
                status="imported",
                verified=0,
                created_at="2026-09-09T00:00:02+00:00",
            ),
            Deployment(
                id="d1",
                model_name="yolov8n",
                version="golden-v001",
                metrics_json=json.dumps({"map50": 0.6}),
                verdict="PASS",
                reasons_json=json.dumps(["passes gate"]),
                deployed=1,
                deployed_at="2026-09-09T00:00:00+00:00",
                created_at="2026-09-09T00:01:00+00:00",
            ),
            Deployment(
                id="d2",
                model_name="yolov8s",
                version="golden-v001",
                metrics_json=json.dumps({"map50": 0.75}),
                verdict="FAIL",
                reasons_json=None,
                deployed=0,
                deployed_at=None,
                created_at="2026-09-09T00:00:00+00:00",
            ),
            Job(
                id="j1",
                type="build",
                status="finished",
                started_at="2026-09-09T00:00:00+00:00",
                finished_at="2026-09-09T00:01:00+00:00",
                error=None,
            ),
        ])
        session.commit()
    with db.session() as session:
        session.add_all([
            Annotation(
                id="a1",
                sample_id="s1",
                source="vlm",
                label="person",
                x1=0.1,
                y1=0.1,
                x2=0.5,
                y2=0.5,
                confidence=0.95,
                verified=1,
                created_at="2026-09-09T00:00:00+00:00",
            ),
            Annotation(
                id="a2",
                sample_id="s2",
                source="frigate",
                label="car",
                x1=0.2,
                y1=0.2,
                x2=0.6,
                y2=0.6,
                confidence=0.8,
                verified=0,
                created_at="2026-09-09T00:00:00+00:00",
            ),
        ])
        session.commit()


@pytest.fixture
def seeded(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    _seed_tree(tmp_path)
    db = Database(cfg.database_path())
    db.init()
    _seed_db(db, tmp_path / "data" / "images" / "a.jpg")
    yield cfg, db
    db.dispose()


def test_overview(seeded):
    cfg, db = seeded
    result = queries.overview(cfg, db)
    assert result["steps"] == PIPELINE
    assert result["auto_enable"] == ["collect", "build"]
    assert result["samples"] == {
        "total": 3,
        "verified": 1,
        "unverified": 2,
    }
    assert result["cameras"] == ["back", "front"]
    assert result["disk_free_bytes"] > 0
    assert result["next_build_version"] == "v003"
    assert result["pipeline"][0]["id"] == "j1"
    assert result["pipeline"][0]["status"] == "finished"


def test_benchmark(seeded):
    cfg, _ = seeded
    result = queries.benchmark(cfg)
    assert result["golden"] == "golden-v001"
    assert result["baseline"] == "yolov8l"
    assert result["max_latency_ms"] is None
    assert [r["name"] for r in result["results"]] == ["yolov8n", "yolov8s"]
    assert result["results"][0]["metrics"]["map50"] == 0.6
    assert result["pareto"] == ["yolov8s"]
    assert isinstance(result["results_updated_at"], str)


def test_benchmark_reports_a_configured_latency_limit(tmp_path):
    cfg = build_config({"data": {"root": "data"}, "deployment": {"max_latency_ms": 12.5}}, tmp_path)
    assert queries.benchmark(cfg)["max_latency_ms"] == 12.5


def test_benchmark_missing_file_returns_empty(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    result = queries.benchmark(cfg)
    assert result["results"] == []
    assert result["pareto"] == []
    assert result["results_updated_at"] is None


def test_deployments(seeded):
    _, db = seeded
    result = queries.deployments(db)
    assert [d["model_name"] for d in result["deployments"]] == ["yolov8n", "yolov8s"]
    top = result["deployments"][0]
    assert top["verdict"] == "PASS"
    assert top["metrics"] == {"map50": 0.6}
    assert top["reasons"] == ["passes gate"]
    assert top["deployed"] == 1
    assert top["deployed_at"] == "2026-09-09T00:00:00+00:00"
    bottom = result["deployments"][1]
    assert bottom["verdict"] == "FAIL"
    assert bottom["reasons"] is None
    assert bottom["deployed"] == 0
    assert bottom["deployed_at"] is None


def test_deployments_corrupt_metrics_returns_none(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    db = Database(cfg.database_path())
    db.init()
    with db.session() as session:
        session.add(Deployment(
            id="d-corrupt",
            model_name="yolov8n",
            version="golden-v001",
            metrics_json='{"precision":',
            reasons_json=json.dumps(["ok"]),
            verdict="PASS",
            deployed=1,
            deployed_at=None,
            created_at="2026-09-09T00:00:00+00:00",
        ))
        session.commit()
    result = queries.deployments(db)
    row = result["deployments"][0]
    assert row["metrics"] is None
    assert row["reasons"] == ["ok"]
    db.dispose()


def test_datasets(seeded):
    cfg, _ = seeded
    result = queries.datasets(cfg)
    versions = result["versions"]
    assert versions[0] == {"version": "v002", "error": "build.json missing"}
    v1 = versions[1]
    assert v1["version"] == "v001"
    assert v1["built_at"] == "2026-09-09T20:28:15.093812+00:00"
    assert v1["images_written"] == 21
    assert v1["total"] == 160
    assert v1["verified"] == 5
    assert v1["skipped_class"] == 139
    assert v1["split_counts"] == {"train": 20, "val": 1}
    assert v1["classes"] == ["person", "car", "bicycle"]
    assert result["golden"] == {
        "version": "golden-v001",
        "exists": True,
        "classes": ["person", "car"],
        "image_count": 1,
        "per_class": {"person": 1},
    }


def test_training_index(seeded):
    cfg, _ = seeded
    result = queries.training_index(cfg)
    assert len(result["runs"]) == 1
    run = result["runs"][0]
    assert run["run"] == "yolov8n-v001"
    assert run["model"] == "yolov8n"
    assert run["tag"] == "v001"
    assert run["dataset"] == "v001"
    assert isinstance(run["results_mtime"], str)
    assert run["latest_map50"] == 0.7
    assert run["best_map50"] == 0.7
    assert run["has_weights"] is True


def test_training_index_skips_dirs_without_csv(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    (tmp_path / "data" / "training" / "yolov8n-v001").mkdir(parents=True)
    assert queries.training_index(cfg)["runs"] == []


def test_training_run(seeded):
    cfg, _ = seeded
    result = queries.training_run(cfg, "yolov8n-v001")
    assert result["run"] == "yolov8n-v001"
    assert result["dataset"] == "v001"
    assert result["columns"][0] == "epoch"
    assert result["epochs"] == 2
    assert result["best_map50"] == 0.7
    assert result["latest_map50"] == 0.7
    assert result["weights_exists"] is True
    assert result["rows"][0]["epoch"] == 1.0
    assert result["rows"][0]["metrics/mAP50(B)"] == 0.5
    assert result["rows"][1]["metrics/recall(B)"] == 0.7


def test_training_run_unknown_returns_none(seeded):
    cfg, _ = seeded
    assert queries.training_run(cfg, "does-not-exist") is None


def test_training_run_missing_map50_column(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    run_dir = tmp_path / "data" / "training" / "yolov8n-v999"
    run_dir.mkdir(parents=True)
    (run_dir / "results.csv").write_text(
        "epoch,metrics/recall(B)\n1,0.5\n",
        encoding="utf-8",
    )
    result = queries.training_run(cfg, "yolov8n-v999")
    assert result["best_map50"] is None
    assert result["latest_map50"] is None
    assert result["epochs"] == 1


def test_training_run_nan_empty_inf_become_none(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    run_dir = tmp_path / "data" / "training" / "yolov8n-vnan"
    run_dir.mkdir(parents=True)
    (run_dir / "results.csv").write_text(
        "epoch,metrics/mAP50(B),metrics/recall(B)\n"
        "1,nan,nan\n"
        "2,,\n"
        "3,inf,0.7\n",
        encoding="utf-8",
    )
    result = queries.training_run(cfg, "yolov8n-vnan")
    assert result["epochs"] == 3
    assert result["rows"][0]["metrics/recall(B)"] is None
    assert result["rows"][1]["metrics/mAP50(B)"] is None
    assert result["rows"][2]["metrics/mAP50(B)"] is None
    assert result["best_map50"] is None
    assert result["latest_map50"] is None


def test_training_run_before_after(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    run_dir = tmp_path / "data" / "training" / "yolov8n-vba"
    run_dir.mkdir(parents=True)
    (run_dir / "results.csv").write_text(
        "epoch,metrics/mAP50(B)\n1,0.5\n", encoding="utf-8"
    )
    (run_dir / "before_after.json").write_text(
        json.dumps(
            {
                "before": {"map50": 0.333, "recall": 0.417, "latency_ms": 15.3},
                "after": {"map50": 0.333, "recall": 0.083, "latency_ms": 14.5},
            }
        ),
        encoding="utf-8",
    )
    result = queries.training_run(cfg, "yolov8n-vba")
    assert result["before_after"] == {
        "before": {"map50": 0.333, "recall": 0.417, "latency_ms": 15.3},
        "after": {"map50": 0.333, "recall": 0.083, "latency_ms": 14.5},
    }


def test_training_run_before_after_missing(seeded):
    cfg, _ = seeded
    result = queries.training_run(cfg, "yolov8n-v001")
    assert result["before_after"] is None


def test_training_run_before_after_corrupt(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    run_dir = tmp_path / "data" / "training" / "yolov8n-vbad"
    run_dir.mkdir(parents=True)
    (run_dir / "results.csv").write_text(
        "epoch,metrics/mAP50(B)\n1,0.5\n", encoding="utf-8"
    )
    (run_dir / "before_after.json").write_text("{not json", encoding="utf-8")
    result = queries.training_run(cfg, "yolov8n-vbad")
    assert result["before_after"] is None


def test_training_run_before_after_nonfinite_dropped(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    run_dir = tmp_path / "data" / "training" / "yolov8n-vnf"
    run_dir.mkdir(parents=True)
    (run_dir / "results.csv").write_text(
        "epoch,metrics/mAP50(B)\n1,0.5\n", encoding="utf-8"
    )
    (run_dir / "before_after.json").write_text(
        json.dumps(
            {
                "before": {"map50": float("nan"), "recall": 0.4},
                "after": {"map50": 0.3, "recall": float("inf")},
            }
        ),
        encoding="utf-8",
    )
    result = queries.training_run(cfg, "yolov8n-vnf")
    assert result["before_after"] == {
        "before": {"map50": None, "recall": 0.4, "latency_ms": None},
        "after": {"map50": 0.3, "recall": None, "latency_ms": None},
    }


def test_samples_all(seeded):
    _, db = seeded
    result = queries.samples(db)
    assert result["total"] == 3
    assert result["limit"] == 50
    assert result["offset"] == 0
    assert [s["id"] for s in result["samples"]] == ["s1", "s2", "s3"]
    s1 = result["samples"][0]
    assert s1["camera"] == "front"
    assert s1["timestamp"] == 300.0
    assert s1["label"] == "person"
    assert s1["score"] == 0.9
    assert s1["status"] == "collected"
    assert s1["verified"] == 1
    assert s1["has_image"] is True
    assert s1["has_annotations"] is True
    assert s1["image_url"] == "/images/s1"
    assert s1["thumb_url"] == "/images/s1/thumb"
    s2 = result["samples"][1]
    assert s2["has_annotations"] is True
    assert s2["verified"] == 0


def test_samples_filters(seeded):
    _, db = seeded
    assert [s["id"] for s in queries.samples(db, verified=1)["samples"]] == ["s1"]
    assert {s["id"] for s in queries.samples(db, camera="front")["samples"]} == {"s1", "s2"}
    assert [s["id"] for s in queries.samples(db, status="imported")["samples"]] == ["s3"]


def test_samples_verified_exact_match(seeded):
    _, db = seeded
    assert [s["id"] for s in queries.samples(db, verified=0)["samples"]] == ["s2", "s3"]
    assert [s["id"] for s in queries.samples(db, verified=1)["samples"]] == ["s1"]


def test_samples_label_filter_routes_through_annotations(seeded):
    from frigate_learn.models import Annotation, utcnow

    _, db = seeded
    # s1's primary label is person and its annotation is person (vlm)
    assert [s["id"] for s in queries.samples(db, label="person")["samples"]] == ["s1"]
    assert queries.samples(db, label="dog")["total"] == 0
    with db.session() as s:
        s.add(Annotation(
            id="car-ann", sample_id="s2", source="frigate", label="car",
            x1=0.1, y1=0.1, x2=0.5, y2=0.5, verified=0, created_at=utcnow(),
        ))
        s.commit()
    assert [s["id"] for s in queries.samples(db, label="car")["samples"]] == ["s2"]


def test_samples_limit_clamp(seeded):
    _, db = seeded
    result = queries.samples(db, limit=0)
    assert result["limit"] == 1
    assert len(result["samples"]) == 1
    result = queries.samples(db, limit=999)
    assert result["limit"] == 200
    assert result["total"] == 3
    assert len(result["samples"]) == 3


def test_sample_detail(seeded):
    _, db = seeded
    result = queries.sample_detail(db, "s1")
    assert result["sample"]["id"] == "s1"
    assert result["sample"]["timestamp"] == 300.0
    assert result["sample"]["created_at"] == "2026-09-09T00:00:00+00:00"
    assert result["sample"]["has_image"] is True
    assert result["sample"]["image_url"] == "/images/s1"
    assert result["image_url"] == "/images/s1"
    assert result["thumb_url"] == "/images/s1/thumb"
    assert result["annotations"] == [
        {
            "source": "vlm",
            "label": "person",
            "box": [0.1, 0.1, 0.5, 0.5],
            "confidence": 0.95,
            "verified": 1,
        }
    ]
    assert result["frigate"] == {
        "label": "person",
        "score": 0.9,
        "box": [0.05, 0.05, 0.6, 0.8],
    }


def test_sample_detail_missing_returns_none(seeded):
    _, db = seeded
    assert queries.sample_detail(db, "nope") is None


def test_sample_detail_no_frigate_no_image(seeded):
    _, db = seeded
    result = queries.sample_detail(db, "s3")
    assert result["sample"]["has_image"] is False
    assert result["sample"]["has_annotations"] is False
    assert "image_url" not in result
    assert "thumb_url" not in result
    assert result["frigate"] is None
    assert result["annotations"] == []


def test_empty_tree_returns_empty_shapes(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    db = Database(cfg.database_path())
    db.init()
    assert queries.benchmark(cfg)["results"] == []
    assert queries.training_index(cfg)["runs"] == []
    assert queries.datasets(cfg)["versions"] == []
    assert queries.datasets(cfg)["golden"]["exists"] is False
    assert queries.deployments(db)["deployments"] == []
    assert queries.samples(db) == {"total": 0, "limit": 50, "offset": 0, "samples": []}
    db.dispose()


# --- Image serving tests ---


from PIL import Image as PILImage

from frigate_learn.webapp.serving import resolve_image, resolve_thumb


def _make_jpeg(path: Path, *, w: int = 600, h: int = 400) -> None:
    img = PILImage.new("RGB", (w, h), color=(255, 0, 0))
    img.save(path, quality=90)


def _serving_cfg(tmp_path):
    return build_config({"data": {"root": "data"}}, tmp_path)


def _serve_db(cfg):
    db = Database(cfg.database_path())
    db.init()
    return db


def test_resolve_image_present(tmp_path):
    cfg = _serving_cfg(tmp_path)
    img_dir = cfg.images_dir() / "nested"
    img_dir.mkdir(parents=True)
    img_path = img_dir / "a.jpg"
    _make_jpeg(img_path)
    db = _serve_db(cfg)
    with db.session() as session:
        session.add(Sample(
            id="img1", camera="c", timestamp=1.0,
            image_path=str(img_path), status="collected", verified=0,
            created_at="2026-09-09T00:00:00+00:00",
        ))
        session.commit()
    result = resolve_image(cfg, db, "img1")
    assert result is not None
    assert result == img_path
    assert result.read_bytes() == img_path.read_bytes()
    db.dispose()


def test_resolve_image_missing_sample(tmp_path):
    cfg = _serving_cfg(tmp_path)
    db = _serve_db(cfg)
    assert resolve_image(cfg, db, "nonexistent") is None
    db.dispose()


def test_resolve_image_traversal(tmp_path):
    cfg = _serving_cfg(tmp_path)
    db = _serve_db(cfg)
    with db.session() as session:
        session.add(Sample(
            id="evil", camera="c", timestamp=1.0,
            image_path="/etc/passwd", status="collected", verified=0,
            created_at="2026-09-09T00:00:00+00:00",
        ))
        session.commit()
    assert resolve_image(cfg, db, "evil") is None
    db.dispose()


def test_resolve_thumb_builds(tmp_path):
    cfg = _serving_cfg(tmp_path)
    img_dir = cfg.images_dir()
    img_dir.mkdir(parents=True)
    img_path = img_dir / "big.jpg"
    _make_jpeg(img_path, w=800, h=600)
    db = _serve_db(cfg)
    with db.session() as session:
        session.add(Sample(
            id="t1", camera="c", timestamp=1.0,
            image_path=str(img_path), status="collected", verified=0,
            created_at="2026-09-09T00:00:00+00:00",
        ))
        session.commit()
    result = resolve_thumb(cfg, db, "t1")
    assert result is not None
    assert result.exists()
    assert result.suffix == ".jpg"
    magic = result.read_bytes()[:2]
    assert magic == b"\xff\xd8"
    with PILImage.open(result) as thumb:
        assert thumb.width <= 480
    thumbs_dir = cfg.previews_dir() / "thumbs"
    assert thumbs_dir.is_dir()
    db.dispose()


def test_resolve_thumb_cached(tmp_path):
    cfg = _serving_cfg(tmp_path)
    img_dir = cfg.images_dir()
    img_dir.mkdir(parents=True)
    img_path = img_dir / "cached.jpg"
    _make_jpeg(img_path)
    db = _serve_db(cfg)
    with db.session() as session:
        session.add(Sample(
            id="t2", camera="c", timestamp=1.0,
            image_path=str(img_path), status="collected", verified=0,
            created_at="2026-09-09T00:00:00+00:00",
        ))
        session.commit()
    first = resolve_thumb(cfg, db, "t2")
    assert first is not None
    mtime1 = first.stat().st_mtime_ns
    second = resolve_thumb(cfg, db, "t2")
    assert second == first
    mtime2 = second.stat().st_mtime_ns
    assert mtime1 == mtime2
    db.dispose()


def test_resolve_thumb_stale_returns_none(tmp_path):
    cfg = _serving_cfg(tmp_path)
    thumbs_dir = cfg.previews_dir() / "thumbs"
    thumbs_dir.mkdir(parents=True)
    stale = thumbs_dir / "gone.jpg"
    stale.write_bytes(b"\xff\xd8\xff\xe0")
    db = _serve_db(cfg)
    with db.session() as session:
        session.add(Sample(
            id="gone", camera="c", timestamp=1.0,
            image_path="/nonexistent/path.jpg", status="collected", verified=0,
            created_at="2026-09-09T00:00:00+00:00",
        ))
        session.commit()
    assert resolve_thumb(cfg, db, "gone") is None
    db.dispose()


def test_resolve_thumb_corrupt_image(tmp_path):
    cfg = _serving_cfg(tmp_path)
    img_dir = cfg.images_dir()
    img_dir.mkdir(parents=True)
    bad = img_dir / "bad.jpg"
    bad.write_text("not an image", encoding="utf-8")
    db = _serve_db(cfg)
    with db.session() as session:
        session.add(Sample(
            id="corrupt", camera="c", timestamp=1.0,
            image_path=str(bad), status="collected", verified=0,
            created_at="2026-09-09T00:00:00+00:00",
        ))
        session.commit()
    assert resolve_thumb(cfg, db, "corrupt") is None
    db.dispose()


# --- Background job manager tests ---


import threading

from frigate_learn import logutil
from frigate_learn.run import StepReport
from frigate_learn.webapp.jobs import JobManager, JobRunningError


def _job_db(tmp_path) -> Database:
    cfg = build_config({}, tmp_path)
    db = Database(cfg.database_path())
    db.init()
    return cfg, db


def _join_thread(manager, timeout=10):
    manager._thread.join(timeout=timeout)


def _finished_reports():
    return [StepReport(name="collect", status="executed", message="ok")]


def test_job_start_rejects_empty_or_unknown_steps(tmp_path):
    cfg, db = _job_db(tmp_path)
    manager = JobManager(cfg, db)
    with pytest.raises(ValueError):
        manager.start([])
    with pytest.raises(ValueError):
        manager.start(["bogus"])
    db.dispose()


def test_job_busy_raises_job_running_error(tmp_path, monkeypatch):
    cfg, db = _job_db(tmp_path)
    manager = JobManager(cfg, db)
    event = threading.Event()

    def _blocking_stub(config, db, **kwargs):
        event.wait(timeout=10)
        return _finished_reports()

    monkeypatch.setattr("frigate_learn.webapp.jobs.run_pipeline", _blocking_stub)
    first = manager.start(["collect"])
    assert isinstance(first, str)
    with pytest.raises(JobRunningError):
        manager.start(["collect"])
    event.set()
    _join_thread(manager)
    result = manager.get(first)
    assert result["status"] == "finished"
    assert result["error"] is None
    assert result["reports"] == [{"name": "collect", "status": "executed", "message": "ok"}]
    assert result["finished_at"] is not None
    db.dispose()


def test_job_failed_report_marks_job_failed(tmp_path, monkeypatch):
    cfg, db = _job_db(tmp_path)
    manager = JobManager(cfg, db)

    def _failed_stub(config, db, **kwargs):
        return [StepReport(name="collect", status="failed", message="boom")]

    monkeypatch.setattr("frigate_learn.webapp.jobs.run_pipeline", _failed_stub)
    job_id = manager.start(["collect"])
    _join_thread(manager)
    result = manager.get(job_id)
    assert result["status"] == "failed"
    assert result["error"] == "boom"
    assert result["reports"] == [{"name": "collect", "status": "failed", "message": "boom"}]
    db.dispose()


def test_job_constructor_marks_stale_running_failed(tmp_path):
    cfg, db = _job_db(tmp_path)
    with db.session() as session:
        session.add(Job(
            id="stale1", type="pipeline", status="running", started_at=utcnow(),
        ))
        session.commit()
    JobManager(cfg, db)
    with db.session() as session:
        stale = session.get(Job, "stale1")
        assert stale.status == "failed"
        assert stale.error == "terminated by server restart"
    db.dispose()


def test_job_log_tail_captures_logutil_lines(tmp_path, monkeypatch):
    cfg, db = _job_db(tmp_path)
    manager = JobManager(cfg, db)

    def _logging_stub(config, db, **kwargs):
        logutil.info("hello-job")
        return _finished_reports()

    monkeypatch.setattr("frigate_learn.webapp.jobs.run_pipeline", _logging_stub)
    job_id = manager.start(["collect"])
    _join_thread(manager)
    result = manager.get(job_id)
    assert any("hello-job" in line for line in result["log_tail"])
    db.dispose()


def test_job_start_forwards_collection_options(tmp_path, monkeypatch):
    cfg, db = _job_db(tmp_path)
    manager = JobManager(cfg, db)
    captured = {}

    def _recording_stub(config, db, **kwargs):
        captured.update(kwargs)
        return _finished_reports()

    monkeypatch.setattr("frigate_learn.webapp.jobs.run_pipeline", _recording_stub)
    job_id = manager.start(
        ["collect", "build"], dry_run=True, days=5, limit=40, keep_going=True,
    )
    _join_thread(manager)
    result = manager.get(job_id)
    assert captured["steps"] == ["collect", "build"]
    assert captured["dry_run"] is True
    assert captured["days"] == 5
    assert captured["limit"] == 40
    assert captured["keep_going"] is True
    assert result["days"] == 5
    assert result["limit"] == 40
    assert result["keep_going"] is True
    db.dispose()


def test_job_start_audit_records_kind_and_stats(tmp_path, monkeypatch):
    cfg, db = _job_db(tmp_path)
    manager = JobManager(cfg, db)
    captured = {}

    def _audit_stub(config, *, resume=False, limit=None, sam_only=False):
        captured.update(resume=resume, limit=limit, sam_only=sam_only)
        return {
            "total": 10, "processed": 8, "accepted": 6,
            "dropped": 1, "pending": 1, "sam_fail": 0, "vlm_fail": 1,
        }

    monkeypatch.setattr("frigate_learn.audit.runner.run_audit", _audit_stub)
    job_id = manager.start_audit(resume=True, limit=20, sam_only=False)
    _join_thread(manager)
    result = manager.get(job_id)
    assert result["type"] == "audit"
    assert result["status"] == "finished"
    assert result["resume"] is True
    assert result["limit"] == 20
    assert result["sam_only"] is False
    assert result["reports"][0]["name"] == "audit"
    assert result["reports"][0]["status"] == "executed"
    assert "accepted=6" in result["reports"][0]["message"]
    assert captured["resume"] is True
    assert captured["limit"] == 20
    db.dispose()


def test_job_start_audit_rejects_bad_limit(tmp_path):
    cfg, db = _job_db(tmp_path)
    manager = JobManager(cfg, db)
    with pytest.raises(ValueError):
        manager.start_audit(limit=0)
    db.dispose()


def test_job_start_audit_busy_raises(tmp_path, monkeypatch):
    cfg, db = _job_db(tmp_path)
    manager = JobManager(cfg, db)
    event = threading.Event()

    def _blocking_pipeline(config, db, **kwargs):
        event.wait(timeout=10)
        return _finished_reports()

    monkeypatch.setattr("frigate_learn.webapp.jobs.run_pipeline", _blocking_pipeline)
    manager.start(["collect"])
    with pytest.raises(JobRunningError):
        manager.start_audit()
    event.set()
    _join_thread(manager)
    db.dispose()


def test_job_constructor_marks_stale_audit_running_failed(tmp_path):
    cfg, db = _job_db(tmp_path)
    with db.session() as session:
        session.add_all([
            Job(id="stale1", type="pipeline", status="running", started_at=utcnow()),
            Job(id="stale2", type="audit", status="running", started_at=utcnow()),
        ])
        session.commit()
    JobManager(cfg, db)
    with db.session() as session:
        assert session.get(Job, "stale1").status == "failed"
        assert session.get(Job, "stale2").status == "failed"
        assert session.get(Job, "stale2").error == "terminated by server restart"
    db.dispose()


def test_job_recent_orders_by_started_at_desc_and_shapes(tmp_path):
    cfg, db = _job_db(tmp_path)
    long_tail = [f"line-{i}" for i in range(60)]
    with db.session() as session:
        session.add_all([
            Job(
                id="j_new", type="pipeline", status="failed",
                started_at="2026-09-03T00:00:00+00:00",
                finished_at="2026-09-03T00:01:00+00:00",
                error="boom",
                metadata_json=json.dumps({
                    "steps": ["collect"], "dry_run": False,
                    "reports": [{"name": "collect", "status": "failed", "message": "boom"}],
                    "log_tail": long_tail,
                }),
            ),
            Job(
                id="j_mid", type="pipeline", status="finished",
                started_at="2026-09-02T00:00:00+00:00",
            ),
            Job(
                id="j_old", type="pipeline", status="finished",
                started_at="2026-09-01T00:00:00+00:00",
            ),
        ])
        session.commit()
    manager = JobManager(cfg, db)
    items = manager.recent(limit=2)
    assert [i["id"] for i in items] == ["j_new", "j_mid"]
    new = items[0]
    assert new["type"] == "pipeline"
    assert new["status"] == "failed"
    assert new["error"] == "boom"
    assert new["reports"] == [{"name": "collect", "status": "failed", "message": "boom"}]
    assert new["log_tail"] == long_tail[-50:]
    mid = items[1]
    assert mid["reports"] == []
    assert mid["log_tail"] == []
    assert mid["error"] is None
    db.dispose()


def test_job_concurrent_start_one_winner(tmp_path, monkeypatch):
    cfg, db = _job_db(tmp_path)
    manager = JobManager(cfg, db)
    barrier = threading.Barrier(2)
    event = threading.Event()

    def _blocking_stub(config, db, **kwargs):
        event.wait(timeout=10)
        return _finished_reports()

    monkeypatch.setattr("frigate_learn.webapp.jobs.run_pipeline", _blocking_stub)

    results = [None, None]
    errors = [None, None]

    def _call_start(idx):
        barrier.wait(timeout=5)
        try:
            results[idx] = manager.start(["collect"])
        except Exception as exc:
            errors[idx] = exc

    t1 = threading.Thread(target=_call_start, args=(0,))
    t2 = threading.Thread(target=_call_start, args=(1,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    winners = [r for r in results if r is not None]
    losers = [e for e in errors if isinstance(e, JobRunningError)]
    assert len(winners) == 1
    assert len(losers) == 1

    with db.session() as session:
        running = (
            session.query(Job)
            .filter(Job.status == "running")
            .count()
        )
    assert running == 1

    event.set()
    manager._thread.join(timeout=10)
    result = manager.get(winners[0])
    assert result["status"] == "finished"
    assert result["error"] is None

    with db.session() as session:
        assert session.query(Job).filter(Job.status == "running").count() == 0
    db.dispose()


# --- HTTP API tests ---


import threading as _threading

from frigate_learn.webapp.jobs import JobRunningError as _JRE


def _api_client(tmp_path, monkeypatch=None):
    _seed_tree(tmp_path)
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    db = Database(cfg.database_path())
    db.init()
    _seed_db(db, tmp_path / "data" / "images" / "a.jpg")
    db.dispose()
    if monkeypatch is not None:
        def _noop_pipeline(config, db, *, steps=None, dry_run=False, **kwargs):
            return [StepReport(name=steps[0] if steps else "collect", status="executed", message="ok")]
        monkeypatch.setattr("frigate_learn.webapp.jobs.run_pipeline", _noop_pipeline)
    app = create_app(cfg)
    return TestClient(app, raise_server_exceptions=False), cfg


def _await_job(c, job_id, timeout=30.0) -> dict:
    """Poll until a background job leaves `running`, then return its detail.

    JobManager.start inserts the row as `running` and a daemon thread updates it,
    so asserting a terminal status straight after the POST races that thread.
    """
    deadline = time.monotonic() + timeout
    while True:
        detail = c.get(f"/api/jobs/{job_id}").json()
        if detail["status"] != "running":
            return detail
        if time.monotonic() >= deadline:
            raise AssertionError(f"job {job_id} still running after {timeout}s")
        time.sleep(0.01)


def test_api_overview(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/overview")
    assert r.status_code == 200
    body = r.json()
    assert body["steps"] == list(PIPELINE)
    assert body["samples"]["total"] == 3
    assert body["collection"]["default_days"] == 7
    assert body["collection"]["max_reviews"] is None


def test_api_benchmark(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/benchmark")
    assert r.status_code == 200
    body = r.json()
    assert body["golden"] == "golden-v001"
    assert len(body["results"]) == 2


def test_api_deployments(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/deployments")
    assert r.status_code == 200
    body = r.json()
    assert len(body["deployments"]) == 2
    assert body["deployments"][0]["model_name"] == "yolov8n"


def test_api_datasets(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/datasets")
    assert r.status_code == 200
    body = r.json()
    assert "versions" in body
    assert len(body["versions"]) == 2


def test_api_training_list(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/training/list")
    assert r.status_code == 200
    body = r.json()
    assert len(body["runs"]) == 1
    assert body["runs"][0]["run"] == "yolov8n-v001"


def test_api_training_run(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/training/yolov8n-v001")
    assert r.status_code == 200
    body = r.json()
    assert body["run"] == "yolov8n-v001"
    assert body["epochs"] == 2


def test_api_training_run_with_nan_returns_200(tmp_path):
    c, _ = _api_client(tmp_path)
    run_dir = tmp_path / "data" / "training" / "yolov8n-vnan"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "results.csv").write_text(
        "epoch,metrics/mAP50(B),metrics/recall(B)\n1,0.5,nan\n2,,\n",
        encoding="utf-8",
    )
    r = c.get("/api/training/yolov8n-vnan")
    assert r.status_code == 200
    body = r.json()
    assert body["rows"][0]["metrics/recall(B)"] is None
    assert body["rows"][1]["metrics/mAP50(B)"] is None


def test_api_training_run_unknown(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/training/does-not-exist")
    assert r.status_code == 404


def test_api_samples(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/samples")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 3
    assert len(body["samples"]) == 3
    assert body["samples"][0]["id"] == "s1"


def test_api_samples_filters(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/samples?verified=1")
    assert r.status_code == 200
    assert r.json()["total"] == 1
    r = c.get("/api/samples?camera=back")
    assert r.status_code == 200
    assert r.json()["total"] == 1
    r = c.get("/api/samples?status=imported")
    assert r.status_code == 200
    assert r.json()["total"] == 1


def test_api_samples_label_filter(tmp_path):
    c, _ = _api_client(tmp_path)
    person = c.get("/api/samples?label=person")
    assert person.status_code == 200
    assert [s["id"] for s in person.json()["samples"]] == ["s1"]
    dog = c.get("/api/samples?label=dog")
    assert dog.status_code == 200
    assert dog.json()["total"] == 0


def test_api_sample_detail(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/samples/s1")
    assert r.status_code == 200
    body = r.json()
    assert body["sample"]["id"] == "s1"
    assert body["sample"]["has_image"] is True
    assert body["sample"]["has_annotations"] is True


def test_api_sample_detail_unknown(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/samples/does-not-exist")
    assert r.status_code == 404


def test_api_jobs_recent(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/jobs")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list)
    assert len(body) >= 1
    assert body[0]["id"] == "j1"
    assert body[0]["status"] == "finished"


def test_api_jobs_get(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/jobs/j1")
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == "j1"
    assert body["status"] == "finished"


def test_api_jobs_get_unknown(tmp_path):
    c, _ = _api_client(tmp_path)
    r = c.get("/api/jobs/unknown-id")
    assert r.status_code == 404


def test_api_jobs_run_success(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.post("/api/jobs/run", json={"steps": ["build"], "dry_run": False})
    assert r.status_code == 202
    body = r.json()
    assert "job_id" in body
    job_id = body["job_id"]
    r2 = c.get(f"/api/jobs/{job_id}")
    assert r2.status_code == 200
    assert _await_job(c, job_id)["status"] == "finished"


def test_api_jobs_run_with_collection_options(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.post("/api/jobs/run", json={
        "steps": ["collect", "build"],
        "days": 5,
        "limit": 40,
        "keep_going": True,
    })
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    detail = c.get(f"/api/jobs/{job_id}").json()
    assert detail["days"] == 5
    assert detail["limit"] == 40
    assert detail["keep_going"] is True


def test_api_jobs_run_rejects_invalid_collection_options(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    for payload in (
        {"steps": ["collect"], "days": 0},
        {"steps": ["collect"], "days": -2},
        {"steps": ["collect"], "limit": 0},
        {"steps": ["collect"], "limit": "many"},
        {"steps": ["collect"], "keep_going": "yes"},
    ):
        r = c.post("/api/jobs/run", json=payload)
        assert r.status_code == 422, payload


def test_api_jobs_run_empty_steps(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.post("/api/jobs/run", json={"steps": []})
    assert r.status_code == 422


def test_api_jobs_run_unknown_step(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.post("/api/jobs/run", json={"steps": ["bogus"]})
    assert r.status_code == 422


def test_api_jobs_run_409(tmp_path, monkeypatch):
    event = _threading.Event()

    def _blocking_pipeline(config, db, *, steps=None, dry_run=False, **kwargs):
        event.wait(timeout=10)
        return [StepReport(name="collect", status="executed", message="ok")]

    monkeypatch.setattr("frigate_learn.webapp.jobs.run_pipeline", _blocking_pipeline)
    c, _ = _api_client(tmp_path)
    r1 = c.post("/api/jobs/run", json={"steps": ["collect"], "dry_run": False})
    assert r1.status_code == 202
    r2 = c.post("/api/jobs/run", json={"steps": ["collect"], "dry_run": False})
    assert r2.status_code == 409
    assert r2.json()["detail"] == "a pipeline job is already running"
    event.set()


def test_api_jobs_audit_run(tmp_path, monkeypatch):
    def _audit_stub(config, *, resume=False, limit=None, sam_only=False):
        return {"processed": 8, "accepted": 6, "dropped": 1, "pending": 1}

    monkeypatch.setattr("frigate_learn.audit.runner.run_audit", _audit_stub)
    c, _ = _api_client(tmp_path)
    r = c.post("/api/jobs/audit", json={
        "resume": True, "limit": 30, "sam_only": False,
    })
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    detail = _await_job(c, job_id)
    assert detail["type"] == "audit"
    assert detail["status"] == "finished"
    assert detail["resume"] is True
    assert detail["limit"] == 30
    assert detail["sam_only"] is False


def test_api_jobs_audit_rejects_bad_limit(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.post("/api/jobs/audit", json={"limit": 0})
    assert r.status_code == 422


def test_api_jobs_audit_409_while_pipeline_running(tmp_path, monkeypatch):
    event = _threading.Event()

    def _blocking_pipeline(config, db, *, steps=None, dry_run=False, **kwargs):
        event.wait(timeout=10)
        return [StepReport(name="collect", status="executed", message="ok")]

    monkeypatch.setattr("frigate_learn.webapp.jobs.run_pipeline", _blocking_pipeline)
    c, _ = _api_client(tmp_path)
    r1 = c.post("/api/jobs/run", json={"steps": ["collect"]})
    assert r1.status_code == 202
    r2 = c.post("/api/jobs/audit", json={"resume": True})
    assert r2.status_code == 409
    event.set()


def test_api_image(tmp_path, monkeypatch):
    c, cfg = _api_client(tmp_path, monkeypatch)
    r = c.get("/images/s1")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert int(r.headers["content-length"]) == len(r.content)
    expected = (tmp_path / "data" / "images" / "a.jpg").read_bytes()
    assert r.content == expected


def test_api_image_thumb(tmp_path, monkeypatch):
    c, cfg = _api_client(tmp_path, monkeypatch)
    r = c.get("/images/s1/thumb")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"


def test_api_image_unknown(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.get("/images/does-not-exist")
    assert r.status_code == 404
    assert r.json()["error"] == "not found"


def test_api_image_thumb_unknown(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.get("/images/does-not-exist/thumb")
    assert r.status_code == 404
    assert r.json()["error"] == "not found"


def test_api_image_no_file(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.get("/images/s2")
    assert r.status_code == 404
    assert r.json()["error"] == "not found"


def test_api_image_thumb_no_file(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.get("/images/does-not-exist/thumb")
    assert r.status_code == 404
    assert r.json()["error"] == "not found"


# --- Body validation 422 tests ---


def test_api_jobs_run_malformed_json(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.post(
        "/api/jobs/run",
        content="{invalid json",
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422


def test_api_jobs_run_steps_not_list(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.post("/api/jobs/run", json={"steps": 3})
    assert r.status_code == 422


def test_api_jobs_run_dry_run_string(tmp_path, monkeypatch):
    c, _ = _api_client(tmp_path, monkeypatch)
    r = c.post("/api/jobs/run", json={"steps": ["build"], "dry_run": "false"})
    assert r.status_code == 422


# --- Audit (SAM + VLM reconciliation) view ---


def _write_audit_decision(root, sample_id, status, *, reason=None, label="person", sam=True, vlm=None, failing=None):
    sample_dir = root / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    sam_block = (
        {"class_name": label, "bbox": [1.0, 1.0, 9.0, 9.0], "confidence": 0.9, "mask_area": 40}
        if sam
        else {"class_name": None, "bbox": None, "confidence": None}
    )
    if vlm is None:
        vlm_block = (
            {"agree": {"label_agrees": True, "box_covers_object": True}}
            if status == "KEEP"
            else {"error": "transport"}
        )
    else:
        vlm_block = vlm
    decision = {
        "status": status,
        "reason": reason,
        "frigate_label": label,
        "sam_class": label if sam else None,
        "training_label": label if status == "KEEP" else None,
        "bbox_source": "sam" if status == "KEEP" else None,
        "mask_source": "sam" if status == "KEEP" else None,
        "failing_conditions": failing or [],
    }
    payload = {
        "meta": {
            "hash": "h-" + sample_id,
            "sam_key": "sam1",
            "vlm_key": "vlm1",
            "pipeline_version": 1,
        },
        "decision": decision,
        "provenance": {
            "sample_id": sample_id,
            "sample_hash": "h-" + sample_id,
            "source": {
                "type": "frigate",
                "class_name": label,
                "class_id": 0,
                "bbox": [0.0, 0.0, 10.0, 10.0],
                "camera": "front",
                "timestamp": 1.0,
                "event_id": "e" + sample_id,
            },
            "sam": sam_block,
            "geometry": {
                "bbox_iou": 0.8,
                "edge_deltas": {"left_delta": 1.0, "top_delta": 1.0, "right_delta": -1.0, "bottom_delta": -1.0},
                "mask_area": 40,
                "mask_bbox_ratio": 0.5,
                "mask_frigate_containment": 0.9,
                "mask_sam_containment": 0.95,
                "frigate_bbox_area": 100.0,
                "sam_bbox_area": 64.0,
            },
            "vlm": vlm_block,
            "decision": decision,
        },
    }
    (sample_dir / "decision.json").write_text(json.dumps(payload), encoding="utf-8")


def _seed_audit_tree(tmp_path):
    root = tmp_path / "audit"
    _write_audit_decision(root, "s1", "KEEP", label="person")
    _write_audit_decision(
        root, "s2", "DROP", reason="verified_false_positive", label="car",
        vlm={
            "agree": {"label_agrees": False, "box_covers_object": True},
            "presence": {"object_present": False},
        },
        failing=["object_present"],
    )
    _write_audit_decision(root, "s3", "PENDING", reason="vlm_failure", label="person")
    _write_audit_decision(
        root, "s4", "DROP", reason="sam_failure", label="dog", sam=False,
        vlm={"error": "sam"},
    )
    (root / "s1" / "reconciliation.png").write_bytes(b"RECON")
    (root / "s1" / "mask.png").write_bytes(b"MASK")
    training = tmp_path / "training_audit"
    (training / "positive" / "images").mkdir(parents=True)
    (training / "hard_negative" / "images").mkdir(parents=True)
    (training / "positive" / "images" / "s1.jpg").write_bytes(b"POS")
    (training / "hard_negative" / "images" / "hn.jpg").write_bytes(b"HN")


def _audit_client(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    return TestClient(create_app(cfg)), cfg


def test_api_audit_empty(tmp_path):
    c, _ = _audit_client(tmp_path)
    r = c.get("/api/audit")
    assert r.status_code == 200
    body = r.json()
    assert body["exists"] is False
    assert body["stats"] == {
        "total": 0,
        "processed": 0,
        "cached_skipped": 0,
        "image_fail": 0,
        "sam_ok": 0,
        "sam_fail": 0,
        "vlm_calls": 0,
        "vlm_fail": 0,
        "vlm_transport": 0,
        "agreements": 0,
        "disagreements": 0,
        "accepted": 0,
        "dropped": 0,
        "pending": 0,
        "hard_negatives_written": 0,
        "positives_written": 0,
        "acceptance_rate": 0.0,
        "by_class": {},
    }
    assert body["samples"] == []
    assert body["labels"] == []
    assert body["total"] == 0
    assert body["updated_at"] is None
    assert c.get("/api/audit/nope").status_code == 404
    assert c.get("/audit-images/nope/reconciliation").status_code == 404
    assert c.get("/audit-images/nope/mask").status_code == 404
    assert c.get("/audit-images/nope/bogus").status_code == 404


def test_api_audit_index_stats_and_filters(tmp_path):
    _seed_audit_tree(tmp_path)
    bad = tmp_path / "audit" / "bad"
    bad.mkdir(parents=True)
    (bad / "decision.json").write_text("{oops", encoding="utf-8")
    c, _ = _audit_client(tmp_path)
    r = c.get("/api/audit")
    assert r.status_code == 200
    body = r.json()
    assert body["exists"] is True
    assert body["total"] == 4
    assert body["labels"] == ["car", "dog", "person"]
    stats = body["stats"]
    assert stats["total"] == 4
    assert stats["processed"] == 4
    assert stats["sam_ok"] == 3
    assert stats["sam_fail"] == 1
    assert stats["vlm_calls"] == 2
    assert stats["vlm_fail"] == 0
    assert stats["vlm_transport"] == 1
    assert stats["agreements"] == 1
    assert stats["disagreements"] == 2
    assert stats["accepted"] == 1
    assert stats["dropped"] == 2
    assert stats["pending"] == 1
    assert stats["acceptance_rate"] == round(1 / 4, 4)
    assert stats["positives_written"] == 1
    assert stats["hard_negatives_written"] == 1
    assert stats["by_class"]["person"] == {
        "processed": 2, "accepted": 1, "dropped": 0, "pending": 1, "sam_fail": 0, "vlm_fail": 0,
    }
    assert stats["by_class"]["car"] == {
        "processed": 1, "accepted": 0, "dropped": 1, "pending": 0, "sam_fail": 0, "vlm_fail": 0,
    }
    assert stats["by_class"]["dog"] == {
        "processed": 1, "accepted": 0, "dropped": 1, "pending": 0, "sam_fail": 1, "vlm_fail": 0,
    }
    assert [s["sample_id"] for s in body["samples"]] == ["s1", "s2", "s3", "s4"]
    s1 = body["samples"][0]
    assert s1["status"] == "KEEP"
    assert s1["frigate_label"] == "person"
    assert s1["sam_class"] == "person"
    assert s1["failing_conditions"] == []
    assert s1["has_reconciliation"] is True
    assert s1["has_mask"] is True
    assert s1["source_extra"] == {"camera": "front", "timestamp": 1.0, "event_id": "es1"}
    assert body["samples"][1]["has_reconciliation"] is False

    by_status = c.get("/api/audit?status=DROP").json()
    assert [s["sample_id"] for s in by_status["samples"]] == ["s2", "s4"]
    assert by_status["total"] == 2
    assert by_status["stats"]["total"] == 4
    by_pending = c.get("/api/audit?status=PENDING").json()
    assert [s["sample_id"] for s in by_pending["samples"]] == ["s3"]
    by_label = c.get("/api/audit?label=person").json()
    assert [s["sample_id"] for s in by_label["samples"]] == ["s1", "s3"]
    paged = c.get("/api/audit?limit=2&offset=2").json()
    assert [s["sample_id"] for s in paged["samples"]] == ["s3", "s4"]
    assert paged["total"] == 4
    no_match = c.get("/api/audit?label=bird").json()
    assert no_match["total"] == 0
    assert no_match["samples"] == []


def test_api_audit_detail_and_images(tmp_path):
    _seed_audit_tree(tmp_path)
    c, _ = _audit_client(tmp_path)
    r = c.get("/api/audit/s1")
    assert r.status_code == 200
    body = r.json()
    assert body["sample_id"] == "s1"
    assert body["has_sam"] is True
    assert body["has_vlm"] is True
    assert body["vlm_error"] is None
    assert body["decision"]["status"] == "KEEP"
    assert body["decision"]["failing_conditions"] == []
    assert body["decision"]["bbox_source"] == "sam"
    assert body["decision"]["mask_source"] == "sam"
    assert body["provenance"]["sam"]["mask_area"] == 40
    assert body["provenance"]["geometry"]["bbox_iou"] == 0.8
    assert body["provenance"]["source"]["camera"] == "front"
    assert body["decision"]["source_extra"] == {"camera": "front", "timestamp": 1.0, "event_id": "es1"}
    assert body["artifacts"] == {
        "reconciliation": "/audit-images/s1/reconciliation",
        "vlm": None,
        "mask": "/audit-images/s1/mask",
    }

    s2 = c.get("/api/audit/s2").json()
    assert s2["has_sam"] is True
    assert s2["has_vlm"] is True
    assert s2["vlm_error"] is None
    assert s2["decision"]["reason"] == "verified_false_positive"
    assert s2["decision"]["failing_conditions"] == ["object_present"]
    assert s2["artifacts"] == {"reconciliation": None, "vlm": None, "mask": None}

    s3 = c.get("/api/audit/s3").json()
    assert s3["decision"]["status"] == "PENDING"
    assert s3["vlm_error"] == "transport"

    s4 = c.get("/api/audit/s4").json()
    assert s4["has_sam"] is False
    assert s4["has_vlm"] is False
    assert s4["vlm_error"] is None
    assert s4["decision"]["reason"] == "sam_failure"
    assert s4["provenance"]["vlm"] == {"error": "sam"}

    assert c.get("/api/audit/missing").status_code == 404

    recon = c.get("/audit-images/s1/reconciliation")
    assert recon.status_code == 200
    assert recon.headers["content-type"] == "image/png"
    assert int(recon.headers["content-length"]) == 5
    assert recon.content == b"RECON"
    mask = c.get("/audit-images/s1/mask")
    assert mask.status_code == 200
    assert mask.content == b"MASK"
    assert c.get("/audit-images/s2/mask").status_code == 404
    assert c.get("/audit-images/s4/reconciliation").status_code == 404


def test_audit_image_path_traversal_guard(tmp_path):
    _seed_audit_tree(tmp_path)
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    assert queries.audit_image_path(cfg, "s1", "reconciliation") is not None
    assert queries.audit_image_path(cfg, "../s1", "reconciliation") is None
    assert queries.audit_image_path(cfg, "..", "reconciliation") is None
    assert queries.audit_image_path(cfg, "s1/../s1", "reconciliation") is None
    assert queries.audit_image_path(cfg, "s1", "bogus") is None
    assert queries.audit_sample(cfg, "s1")["sample_id"] == "s1"
    assert queries.audit_sample(cfg, "./..") is None


def test_audit_override_endpoints(tmp_path):
    c, _ = _audit_client(tmp_path)
    _seed_audit_tree(tmp_path)

    idx = c.get("/api/audit").json()
    assert idx["stats"]["accepted"] == 1
    s2 = next(s for s in idx["samples"] if s["sample_id"] == "s2")
    assert s2["status"] == "DROP" and s2.get("override") is None

    r = c.put("/api/audit/overrides/s2", json={"status": "KEEP", "note": "looks fine"})
    assert r.status_code == 200
    assert r.json()["override"]["status"] == "KEEP"

    idx = c.get("/api/audit").json()
    s2 = next(s for s in idx["samples"] if s["sample_id"] == "s2")
    assert s2["status"] == "KEEP"
    assert s2["pipeline_status"] == "DROP"
    assert s2["override"]["status"] == "KEEP"
    assert idx["stats"]["accepted"] == 2
    assert idx["stats"]["dropped"] == 1

    keeps = c.get("/api/audit", params={"status": "KEEP"}).json()
    assert any(s["sample_id"] == "s2" for s in keeps["samples"])

    det = c.get("/api/audit/s2").json()
    assert det["decision"]["status"] == "KEEP"
    assert det["override"]["status"] == "KEEP"
    assert det["pipeline_status"] == "DROP"

    r = c.delete("/api/audit/overrides/s2")
    assert r.json()["removed"] is True
    idx = c.get("/api/audit").json()
    s2 = next(s for s in idx["samples"] if s["sample_id"] == "s2")
    assert s2["status"] == "DROP" and s2.get("override") is None

    r = c.put("/api/audit/overrides/s2", json={"status": "bogus"})
    assert r.status_code == 400


def test_audit_override_invalid_sample_id(tmp_path):
    c, _ = _audit_client(tmp_path)
    _seed_audit_tree(tmp_path)
    r = c.put("/api/audit/overrides/zzz", json={"status": "KEEP"})
    assert r.status_code == 400


def test_audit_source_extra_handles_nested_and_merged(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    root = tmp_path / "audit"
    _write_audit_decision(root, "n1", "KEEP", label="person")
    decision_path = root / "n1" / "decision.json"
    payload = json.loads(decision_path.read_text(encoding="utf-8"))
    payload["provenance"]["source"]["mode"] = "merged"
    payload["provenance"]["source"]["extra"] = {"nested": True, "camera": "back"}
    decision_path.write_text(json.dumps(payload), encoding="utf-8")
    item = queries.audit_index(cfg)["samples"][0]
    assert item["source_extra"]["camera"] == "back"
    assert item["source_extra"]["nested"] is True
    assert item["source_extra"]["mode"] == "merged"
    assert item["source_extra"]["event_id"] == "en1"
    assert "extra" not in item["source_extra"]


def test_audit_index_thumb_urls_and_reason_filter(tmp_path):
    _seed_audit_tree(tmp_path)
    c, _ = _audit_client(tmp_path)
    idx = c.get("/api/audit").json()
    s1 = next(s for s in idx["samples"] if s["sample_id"] == "s1")
    assert s1["camera"] == "front"
    assert s1["timestamp"] == 1.0
    assert s1["thumb_url"] == "/audit-images/s1/reconciliation/thumb"
    assert s1["image_url"] == "/audit-images/s1/reconciliation"
    s2 = next(s for s in idx["samples"] if s["sample_id"] == "s2")
    assert "thumb_url" not in s2
    assert idx["reasons"] == ["sam_failure", "verified_false_positive", "vlm_failure"]

    sam_fail = c.get("/api/audit", params={"reason": "sam_failure"}).json()
    assert [s["sample_id"] for s in sam_fail["samples"]] == ["s4"]
    assert sam_fail["total"] == 1
    assert sam_fail["stats"]["total"] == 4

    no_override = c.get("/api/audit", params={"overridden": "no"}).json()
    assert no_override["total"] == 4
    assert c.get("/api/audit", params={"overridden": "yes"}).json()["total"] == 0


def test_audit_thumb_endpoint_serves_jpeg(tmp_path):
    _seed_audit_tree(tmp_path)
    thumb = tmp_path / "audit" / "s1" / "reconciliation.png"
    PILImage.new("RGB", (640, 480), color=(0, 200, 0)).save(thumb)
    c, cfg = _audit_client(tmp_path)
    r = c.get("/audit-images/s1/reconciliation/thumb")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"
    cached = cfg.previews_dir() / "audit_thumbs" / "reconciliation" / "s1.jpg"
    assert cached.is_file()
    assert c.get("/audit-images/nope/reconciliation/thumb").status_code == 404
    assert c.get("/audit-images/s4/reconciliation/thumb").status_code == 404
    assert c.get("/audit-images/s1/bogus/thumb").status_code == 404


def test_audit_thumb_is_cached_and_rebuilt_on_newer_source(tmp_path):
    _seed_audit_tree(tmp_path)
    source = tmp_path / "audit" / "s1" / "reconciliation.png"
    PILImage.new("RGB", (640, 480), color=(0, 200, 0)).save(source)
    c, cfg = _audit_client(tmp_path)
    cached = cfg.previews_dir() / "audit_thumbs" / "reconciliation" / "s1.jpg"

    assert c.get("/audit-images/s1/reconciliation/thumb").status_code == 200
    first = cached.read_bytes()
    first_mtime = cached.stat().st_mtime
    assert c.get("/audit-images/s1/reconciliation/thumb").content == first
    assert cached.stat().st_mtime == first_mtime

    PILImage.new("RGB", (320, 240), color=(0, 0, 200)).save(source)
    os.utime(source, (first_mtime + 60, first_mtime + 60))
    assert c.get("/audit-images/s1/reconciliation/thumb").status_code == 200
    assert cached.read_bytes() != first


def test_audit_ids_endpoint_covers_whole_filter(tmp_path):
    _seed_audit_tree(tmp_path)
    c, _ = _audit_client(tmp_path)
    all_ids = c.get("/api/audit/ids").json()
    assert all_ids["total"] == 4
    assert all_ids["ids"] == ["s1", "s2", "s3", "s4"]
    drops = c.get("/api/audit/ids", params={"status": "DROP"}).json()
    assert drops["ids"] == ["s2", "s4"]
    page = c.get("/api/audit", params={"limit": 1}).json()
    assert len(page["samples"]) == 1
    assert page["total"] == 4


def test_audit_bulk_override_apply_and_remove(tmp_path):
    _seed_audit_tree(tmp_path)
    c, _ = _audit_client(tmp_path)

    r = c.put("/api/audit/overrides", json={
        "sample_ids": ["s1", "s3"], "status": "drop", "note": "obvious FP",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["updated"] == ["s1", "s3"]
    assert body["overrides"]["s1"]["status"] == "DROP"

    idx = c.get("/api/audit").json()
    by_id = {s["sample_id"]: s for s in idx["samples"]}
    assert by_id["s1"]["status"] == "DROP"
    assert by_id["s1"]["pipeline_status"] == "KEEP"
    assert by_id["s3"]["status"] == "DROP"
    assert by_id["s3"]["pipeline_status"] == "PENDING"
    assert idx["stats"]["accepted"] == 0
    assert idx["stats"]["dropped"] == 4

    overridden = c.get("/api/audit", params={"overridden": "yes"}).json()
    assert [s["sample_id"] for s in overridden["samples"]] == ["s1", "s3"]

    r = c.post("/api/audit/overrides/remove", json={"sample_ids": ["s1", "s3", "s9"]})
    assert r.json()["removed"] == ["s1", "s3"]
    idx = c.get("/api/audit").json()
    by_id = {s["sample_id"]: s for s in idx["samples"]}
    assert by_id["s1"]["status"] == "KEEP"
    assert by_id["s3"]["status"] == "PENDING"


def test_audit_bulk_override_rejects_unknown_and_bad_status(tmp_path):
    _seed_audit_tree(tmp_path)
    c, _ = _audit_client(tmp_path)
    r = c.put("/api/audit/overrides", json={"sample_ids": ["s1", "ghost"], "status": "DROP"})
    assert r.status_code == 400
    assert "ghost" in r.json()["detail"]
    assert c.get("/api/audit/overrides").json()["overrides"] == {}

    r = c.put("/api/audit/overrides", json={"sample_ids": ["s1"], "status": "MAYBE"})
    assert r.status_code == 400

    r = c.put("/api/audit/overrides", json={"sample_ids": [], "status": "DROP"})
    assert r.status_code == 400


def test_sample_sources_lists_distinct_sources(seeded):
    from frigate_learn.models import Sample, utcnow

    _, db = seeded
    assert queries.sample_sources(db) == {"sources": [{"source": "frigate", "count": 3}]}
    with db.session() as s:
        s.add(
            Sample(
                id="bg1", camera="front", timestamp=400.0, event_id=None, frame_index=0,
                image_path="/tmp/bg1.jpg", image_hash="h", source="background",
                status="collected", created_at=utcnow(),
            )
        )
        s.commit()
    assert queries.sample_sources(db)["sources"] == [
        {"source": "background", "count": 1}, {"source": "frigate", "count": 3},
    ]


def test_samples_source_filter(seeded):
    from frigate_learn.models import Sample, utcnow

    _, db = seeded
    with db.session() as s:
        s.add(
            Sample(
                id="bg1", camera="front", timestamp=400.0, event_id=None, frame_index=0,
                image_path="/tmp/bg1.jpg", image_hash="h", source="background",
                status="collected", created_at=utcnow(),
            )
        )
        s.commit()
    assert [s["id"] for s in queries.samples(db, source="background")["samples"]] == ["bg1"]
    assert {s["id"] for s in queries.samples(db, source="frigate")["samples"]} == {
        "s1", "s2", "s3",
    }
    assert queries.samples(db, source="frigate_fp")["total"] == 0
    assert queries.samples(db, source="background")["samples"][0]["source"] == "background"


def test_background_endpoint_reports_missing_set(tmp_path):
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    result = queries.background(cfg)
    assert result["set"]["configured"] is False
    assert result["set"]["exists"] is False
    assert result["results"] == []
    assert result["limits"]["max_background_fp_per_image"] is None


def test_background_endpoint_counts_tiles_and_results(tmp_path):
    import json

    from frigate_learn.evaluation.background import (
        BackgroundMetrics,
        results_to_json as bg_to_json,
    )

    cfg = build_config(
        {"data": {"root": "data"}, "evaluation": {"background_set": "background"}}, tmp_path
    )
    root = cfg.background_dir()
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "images" / "t0.jpg").write_bytes(b"x")
    (root / "manifest.jsonl").write_text(
        json.dumps({"sample_id": "b0", "image": "images/t0.jpg", "camera": "cat_cam"})
        + "\n"
        + json.dumps({"sample_id": "b1", "image": "images/missing.jpg", "camera": "front"})
        + "\n",
        encoding="utf-8",
    )
    out = cfg.resolve(cfg.data.root, "background-results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    bg_to_json([BackgroundMetrics("yolov8n", "background", 10, 0.05, 4, {"cat": 4})], out)

    result = queries.background(cfg)
    assert result["set"]["configured"] is True
    assert result["set"]["exists"] is True
    assert result["set"]["images"] == 1  # the row whose image is gone does not count
    assert result["set"]["cameras"] == ["cat_cam"]
    assert result["results"][0]["name"] == "yolov8n"
    assert result["results"][0]["fp_per_image"] == pytest.approx(0.4)
    assert result["results"][0]["per_class"] == {"cat": 4}
    assert result["results_updated_at"] is not None


def test_background_api_routes(tmp_path):
    c = make_client(tmp_path)
    r = c.get("/api/background")
    assert r.status_code == 200
    assert r.json()["set"]["configured"] is False
    assert c.get("/api/samples/sources").status_code == 200
    assert c.get("/api/samples?source=background").json()["total"] == 0


def _write_run(root: Path, name: str, map50: float, mtime: float | None = None) -> Path:
    run = root / "data" / "training" / name
    run.mkdir(parents=True)
    (run / "results.csv").write_text(
        "epoch,time,metrics/mAP50(B)\n0,1.0,%.6f\n" % map50, encoding="utf-8"
    )
    if mtime is not None:
        import os

        os.utime(run / "results.csv", (mtime, mtime))
    return run


def test_training_index_orders_by_recency_not_by_name(tmp_path):
    """The newest run must be first; the UI selects ``runs[0]`` by default.

    The list was sorted by directory name descending, so the dashboard opened on
    whatever name sorted last. Measured on the real tree: 32 runs, and the
    default selection was ``yolov8s-v2s-kd`` (best mAP50 0.004) -- a dead early
    experiment -- while the run actually being watched,
    ``yolov8l-large-lr3-cos20`` (best 0.693), sat at the bottom of the list.
    Sorting by name cannot answer "which run is newest"; only mtime can.
    """
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    _write_run(tmp_path, "yolov8s-zzz-old", 0.10, mtime=1_700_000_000)
    _write_run(tmp_path, "yolov8l-aaa-new", 0.90, mtime=1_800_000_000)
    runs = queries.training_index(cfg)["runs"]
    assert [r["run"] for r in runs] == ["yolov8l-aaa-new", "yolov8s-zzz-old"], (
        "the most recently written run must come first so the dashboard "
        "defaults to it instead of to whichever name sorts last"
    )


def test_training_index_reports_a_run_that_is_still_training(tmp_path):
    """A run without ``run.json`` status, or with ``running``, must be marked live.

    The dashboard only knows about jobs it started itself (the ``jobs`` table),
    so a run launched from the CLI -- which is how every long training run here
    starts -- is invisible: the Training view shows its epochs but nothing says
    it is still in progress, and nothing re-renders it as epochs land.
    ``run.json`` already records ``status``; the index simply never read it.
    """
    cfg = build_config({"data": {"root": "data"}}, tmp_path)
    live = _write_run(tmp_path, "yolov8l-live", 0.50)
    (live / "run.json").write_text(
        json.dumps({"status": "running", "model": "yolov8l"}), encoding="utf-8"
    )
    done = _write_run(tmp_path, "yolov8s-done", 0.40)
    (done / "run.json").write_text(
        json.dumps({"status": "finished", "model": "yolov8s"}), encoding="utf-8"
    )
    by_name = {r["run"]: r for r in queries.training_index(cfg)["runs"]}
    assert by_name["yolov8l-live"]["active"] is True
    assert by_name["yolov8s-done"]["active"] is False


def test_audit_override_store_bulk_helpers(tmp_path):
    from frigate_learn.audit.overrides import (
        OverrideError,
        load_overrides,
        remove_overrides,
        save_overrides,
    )

    root = tmp_path / "audit"
    written = save_overrides(root, ["a", "b", "a"], "DROP", " batch note ")
    assert sorted(written) == ["a", "b"]
    assert written["a"]["status"] == "DROP"
    assert written["a"]["note"] == "batch note"
    stored = load_overrides(root)
    assert sorted(stored) == ["a", "b"]
    assert stored["a"]["updated_at"]

    assert remove_overrides(root, ["a", "ghost"]) == ["a"]
    assert sorted(load_overrides(root)) == ["b"]
    assert remove_overrides(root, ["ghost"]) == []

    with pytest.raises(OverrideError):
        save_overrides(root, [], "DROP")
    with pytest.raises(OverrideError):
        save_overrides(root, ["ok", "../escape"], "DROP")
    with pytest.raises(OverrideError):
        save_overrides(root, ["ok"], "MAYBE")
