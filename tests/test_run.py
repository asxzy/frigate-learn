"""Pipeline orchestrator tests (Phase 13, dry-run / stubbed ML)."""

from __future__ import annotations

import os
from datetime import UTC, datetime

from PIL import Image
from sqlalchemy import text

from frigate_learn.collection.collector import CollectSummary
from frigate_learn.models import Annotation, Sample, utcnow
from frigate_learn.run import PIPELINE, StepReport, next_build_version, run_pipeline

IMAGE_BYTES = b"\xff\xd8\xff\xe0fake-jpeg"


class FakeCollector:
    def __init__(self, *args, **kwargs):
        self.client = type("C", (), {"close": lambda self: None})()

    def collect(self, from_ts, to_ts=None, cameras=None, labels=None, severity=None,
                limit=None, concurrency=None, progress=None, record_job=False):
        if progress:
            progress("Reviews found: 1")
        return CollectSummary(
            reviews_found=1, reviews_selected=1, events_found=1, events_new=1,
            new_samples=1, duplicate_samples=0, failures=0, new_annotations=1,
            range_from=from_ts, range_to=to_ts, duration_seconds=0.1,
            job_id="job1",
        )


def _seed_sample(config, db, tmp_path, sample_id="s1"):
    img_dir = config.images_dir() / "20260901" / "front"
    img_dir.mkdir(parents=True, exist_ok=True)
    img = img_dir / "s1.jpg"
    Image.new("RGB", (32, 32), (60, 60, 60)).save(img)
    with db.session() as s:
        s.add(
            Sample(
                id=sample_id, camera="front", timestamp=100.0, event_id="e1",
                frame_index=0, image_path=str(img), source="frigate",
                frigate_label="person", status="collected",
                image_domain="detector_region", created_at=utcnow(),
            )
        )
        s.flush()  # persist the sample before its FK-dependent annotation
        s.add(
            Annotation(
                id=f"a{sample_id}", sample_id=sample_id, source="frigate",
                label="person", x1=0.1, y1=0.1, x2=0.6, y2=0.8,
                confidence=0.9, verified=1, created_at=utcnow(),
            )
        )
        s.commit()
    return img


def test_next_build_version_starts_at_v001(config):
    assert next_build_version(config) == "v001"


def test_next_build_version_increments(config, tmp_path):
    datasets = config.datasets_dir() / "v007"
    datasets.mkdir(parents=True)
    (datasets / "build.json").write_text("{}", encoding="utf-8")
    assert next_build_version(config) == "v008"


def test_run_collect_build_with_stubbed_collector(config, db, tmp_path, monkeypatch):
    _seed_sample(config, db, tmp_path)
    monkeypatch.setattr("frigate_learn.collection.collector.Collector", FakeCollector)

    reports = run_pipeline(config, db, steps=["collect", "build", "deploy"], dry_run=True)
    by_name = {r.name: r for r in reports}
    assert by_name["collect"].status == "executed"
    assert by_name["build"].status == "executed"
    assert by_name["build"].data["version"] == "v001"
    assert by_name["build"].data["written"] == 1
    assert by_name["deploy"].status == "skipped"   # nothing trained this run


def test_run_until_truncates_steps(config, db, monkeypatch):
    monkeypatch.setattr("frigate_learn.collection.collector.Collector", FakeCollector)
    reports = run_pipeline(
        config, db,
        steps=["collect", "build", "train", "gate"],
        until="build",
        dry_run=True,
    )
    names = [r.name for r in reports]
    assert names == ["collect", "build"]


def test_run_forwards_days_and_limit_to_collector(config, db, monkeypatch):
    captured = {}

    class RecordingCollector:
        def __init__(self, *args, **kwargs):
            self.client = type("C", (), {"close": lambda self: None})()

        def collect(self, from_ts, to_ts=None, cameras=None, labels=None,
                    severity=None, limit=None, concurrency=None, progress=None,
                    record_job=False):
            captured["from_ts"] = from_ts
            captured["limit"] = limit
            return CollectSummary(
                reviews_found=1, reviews_selected=1, events_found=1, events_new=1,
                new_samples=1, duplicate_samples=0, failures=0, new_annotations=1,
                range_from=from_ts, range_to=to_ts, duration_seconds=0.1,
                job_id="job1",
            )

    monkeypatch.setattr("frigate_learn.collection.collector.Collector", RecordingCollector)
    reports = run_pipeline(config, db, steps=["collect"], dry_run=True, days=3, limit=25)
    assert reports[0].status == "executed"
    assert captured["limit"] == 25
    span_days = (datetime.now(UTC).timestamp() - captured["from_ts"]) / 86400.0
    assert 2.9 <= span_days <= 3.1


def _make_existing_version(config, version="v007"):
    datasets = config.datasets_dir() / version
    datasets.mkdir(parents=True, exist_ok=True)
    (datasets / "build.json").write_text("{}", encoding="utf-8")
    return version


def test_run_failed_step_halts_without_keep_going(config, db, tmp_path, monkeypatch):
    _seed_sample(config, db, tmp_path)
    monkeypatch.setattr("frigate_learn.collection.collector.Collector", FakeCollector)
    version = _make_existing_version(config)
    monkeypatch.setattr("frigate_learn.run.next_build_version", lambda c: version)
    reports = run_pipeline(config, db, steps=["collect", "build", "gate"], dry_run=True)
    by_name = {r.name: r for r in reports}
    assert by_name["collect"].status == "executed"
    assert by_name["build"].status == "failed"   # version already exists
    assert len(reports) == 2  # halted after build, no gate


def test_run_keep_going_continues_past_failure(config, db, tmp_path, monkeypatch):
    _seed_sample(config, db, tmp_path)
    monkeypatch.setattr("frigate_learn.collection.collector.Collector", FakeCollector)
    version = _make_existing_version(config)
    monkeypatch.setattr("frigate_learn.run.next_build_version", lambda c: version)
    reports = run_pipeline(
        config, db, steps=["collect", "build", "gate"], dry_run=True, keep_going=True
    )
    by_name = {r.name: r for r in reports}
    assert by_name["build"].status == "failed"
    assert by_name["gate"].status == "skipped"
    assert len(reports) == 3


def test_pipeline_steps_registry_is_ordered():
    assert PIPELINE == [
        "collect", "collect-background", "build", "benchmark-before", "train",
        "benchmark", "gate", "deploy",
    ]


def test_pipeline_benchmark_before_writes_baseline_not_gate_input(config, db, monkeypatch):
    calls = {}

    def _fake_run_golden_benchmark(config, ctx, *, out_rel, ctx_key, name):
        calls[ctx_key] = out_rel
        return StepReport(name=name, status="executed", message="stubbed")

    monkeypatch.setattr("frigate_learn.run._run_golden_benchmark", _fake_run_golden_benchmark)
    reports = run_pipeline(
        config, db, steps=["benchmark-before", "benchmark"], dry_run=True
    )
    assert [r.name for r in reports] == ["benchmark-before", "benchmark"]
    assert calls == {
        "benchmark_before": "benchmark-baseline.json",
        "benchmark": "benchmark-results.json",
    }


def test_pipeline_run_records_no_per_stage_jobs(config, db, monkeypatch):
    monkeypatch.setattr("frigate_learn.collection.collector.Collector", FakeCollector)
    reports = run_pipeline(
        config, db, steps=["collect", "build"], dry_run=True
    )
    assert {r.name for r in reports} == {"collect", "build"}
    with db.session() as s:
        count = s.execute(text("SELECT COUNT(*) FROM jobs")).scalar()
    assert count == 0


def test_latest_trained_run_none_when_training_dir_missing(config, tmp_path):
    from frigate_learn.evaluation.benchmark import latest_trained_run
    assert latest_trained_run(config) is None


def test_latest_trained_run_picks_newest_with_weights(config, tmp_path):
    from frigate_learn.evaluation.benchmark import latest_trained_run
    root = config.resolve(config.data.root, "training")
    old = root / "yolov8s-v001"
    new = root / "yolov8n-v003"
    for d, mtime in ((old, 10), (new, 20)):
        (d / "weights").mkdir(parents=True)
        (d / "weights" / "best.pt").write_bytes(b"x")
        (d / "results.csv").write_text("epoch\n", encoding="utf-8")
        os.utime(d / "results.csv", (mtime, mtime))
    name, weights = latest_trained_run(config)
    assert name == "yolov8n-v003"
    assert weights == new / "weights" / "best.pt"


def test_latest_trained_run_skips_dir_without_weights(config, tmp_path):
    from frigate_learn.evaluation.benchmark import latest_trained_run
    root = config.resolve(config.data.root, "training")
    (root / "yolov8n-v001" / "weights").mkdir(parents=True)
    (root / "yolov8n-v001" / "results.csv").write_text("epoch\n", encoding="utf-8")
    assert latest_trained_run(config) is None

def test_collect_background_stage_skipped_when_disabled(config, db, monkeypatch):
    called = []
    monkeypatch.setattr(
        "frigate_learn.collection.background.BackgroundMiner",
        lambda *a, **k: called.append(a) or (_ for _ in ()).throw(AssertionError("mined")),
    )
    config.collection.background.enabled = False
    reports = run_pipeline(config, db, steps=["collect-background"], dry_run=True)
    assert reports[0].status == "skipped"
    assert "disabled" in reports[0].message
    assert called == []


def test_collect_background_stage_mines_and_reports(config, db, monkeypatch):
    from frigate_learn.collection.background import BackgroundSummary

    config.collection.background.enabled = True

    class _Miner:
        def __init__(self, *args, **kwargs):
            self.config = args[0]

        def mine(self, **kwargs):
            return BackgroundSummary(
                frames=4, tiles=12, stored=9, skipped_overlap=3, skipped_dup=1,
                per_camera={"cat_cam": 9}, duration_seconds=2.0,
            )

    monkeypatch.setattr("frigate_learn.collection.background.BackgroundMiner", _Miner)
    report = run_pipeline(config, db, steps=["collect-background"], dry_run=True)[0]
    assert report.status == "executed"
    assert "stored=9" in report.message
    assert report.data["per_camera"] == {"cat_cam": 9}


def test_collect_background_stage_skips_when_nothing_new(config, db, monkeypatch):
    from frigate_learn.collection.background import BackgroundSummary

    config.collection.background.enabled = True

    class _Miner:
        def __init__(self, *args, **kwargs):
            pass

        def mine(self, **kwargs):
            return BackgroundSummary(frames=4, tiles=12, stored=0, per_camera={})

    monkeypatch.setattr("frigate_learn.collection.background.BackgroundMiner", _Miner)
    report = run_pipeline(config, db, steps=["collect-background"], dry_run=True)[0]
    assert report.status == "skipped"
    assert "0" in report.message


def test_collect_background_not_enabled_globally(config, db, monkeypatch):
    config.automation.enable = ["build"]
    config.collection.background.enabled = True
    reports = run_pipeline(config, db, dry_run=True)
    assert [r.name for r in reports] == ["build"]


class _PassGate:
    passed = True
    reasons: list[str] = []


def test_gate_stage_passes_background_through(config, db, monkeypatch):
    seen = {}

    class _Results(list):
        def __init__(self, items):
            super().__init__(items)
            self.version = "golden-v001"

    monkeypatch.setattr(
        "frigate_learn.run._load_background",
        lambda config, ctx, name=None: f"BG:{name}",
    )
    monkeypatch.setattr(
        "frigate_learn.evaluation.gate.evaluate_gate",
        lambda *a, background=None, **kw: seen.update(gate_background=background)
        or _PassGate(),
    )
    monkeypatch.setattr(
        "frigate_learn.evaluation.gate.record_deployment",
        lambda *a, background=None, **kw: seen.update(deploy_background=background),
    )
    monkeypatch.setattr(
        "frigate_learn.evaluation.benchmark.results_from_json",
        lambda path: _Results([_result("yolov8n")]),
    )
    results_file = config.resolve(config.data.root, "benchmark-results.json")
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text("{}", encoding="utf-8")
    run_pipeline(config, db, steps=["gate"], dry_run=True)
    assert seen.get("gate_background") == "BG:yolov8n"
    assert seen.get("deploy_background") == "BG:yolov8n"


def _result(name="yolov8n"):
    from frigate_learn.evaluation.benchmark import CandidateResult
    from frigate_learn.evaluation.metrics import DetectionMetrics

    return CandidateResult(
        name=name,
        metrics=DetectionMetrics(
            precision=0.9, recall=0.8, f1=0.85, map50=0.7, map50_95=0.4,
            small_object_recall=0.5, false_positive_rate=0.05, latency_ms=3.0,
        ),
        version="golden-v001",
        kind="golden",
    )


def _write_background_set(config, count=2):
    import json

    root = config.background_set_dir()
    (root / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(count):
        name = f"tile{index}.jpg"
        (root / "images" / name).write_bytes(IMAGE_BYTES)
        rows.append({
            "sample_id": f"b{index}", "image": f"images/{name}", "camera": "cat_cam",
        })
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return root


def test_background_benchmark_writes_results(config, monkeypatch):
    from frigate_learn.evaluation.background import BackgroundMetrics
    from frigate_learn.run import BACKGROUND_RESULTS, _run_background_benchmark

    config.evaluation.background_set = "background"
    _write_background_set(config)
    metrics = BackgroundMetrics("yolov8n", "background", 2, 0.05, 1, {"cat": 1})
    monkeypatch.setattr(
        "frigate_learn.evaluation.backends.UltralyticsBackend",
        lambda *a, **k: type(
            "B",
            (),
            {"name": "yolov8n", "predict": lambda self, path, confidence=0.25: []},
        )(),
    )
    seen = {}

    def _eval(backend, bg_set, **kwargs):
        seen.update(images=len(bg_set), **kwargs)
        return metrics

    monkeypatch.setattr("frigate_learn.evaluation.background.evaluate_background", _eval)
    ctx = {}
    report = _run_background_benchmark(config, ctx, backends=[("yolov8n", "w.pt")])
    out = config.resolve(config.data.root, BACKGROUND_RESULTS)
    assert out.is_file()
    assert report.status == "executed"
    assert "fp/image=0.5" in report.message
    assert ctx["background"] == [metrics]
    assert seen["conf_floor"] == config.evaluation.background_conf_floor
    assert seen["recall_budget"] == config.evaluation.background_recall_budget


def test_background_benchmark_skips_when_unconfigured(config, monkeypatch):
    from frigate_learn.run import _run_background_benchmark

    report = _run_background_benchmark(config, {}, backends=[])
    assert report.status == "skipped"
    assert "background_set" in report.message


def test_background_benchmark_skips_when_set_missing(config):
    from frigate_learn.run import _run_background_benchmark

    config.evaluation.background_set = "background"
    report = _run_background_benchmark(config, {}, backends=[])
    assert report.status == "skipped"
    assert "missing" in report.message


def test_background_is_matched_per_candidate(config, db, monkeypatch):
    """A verdict must be judged against the numbers measured for that model:
    handing every candidate the best model's result would pass a model that
    hallucinates on its own background."""
    from frigate_learn.evaluation.background import BackgroundMetrics
    from frigate_learn.run import _load_background

    def _metrics(name, fp):
        return BackgroundMetrics(
            name=name, version="v005", images=10, conf_floor=0.1,
            total_detections=int(fp * 10), per_class={"cat": int(fp * 10)},
        )

    results = [_metrics("yolov8n", 1.0), _metrics("yolov8s-v005", 0.04)]
    ctx = {"background": results}
    assert _load_background(config, ctx, "yolov8n").name == "yolov8n"
    assert _load_background(config, ctx, "yolov8s-v005").name == "yolov8s-v005"
    assert _load_background(config, ctx, "never-scored") is None
    assert _load_background(config, ctx).name == "yolov8s-v005"


def test_background_is_never_reused_from_a_lone_result(config):
    """A one-entry file must not become every candidate's measurement.

    A lone ``yolov8s-v023`` entry was handed to unrelated candidates, so the gate
    judged them on another model's background numbers instead of reporting "not
    measured".
    """
    from frigate_learn.evaluation.background import BackgroundMetrics
    from frigate_learn.run import _load_background

    only = BackgroundMetrics(
        name="yolov8s-v023", version="v023", images=10, conf_floor=0.05,
        total_detections=15, per_class={"cat": 4},
    )
    ctx = {"background": [only]}
    assert _load_background(config, ctx, "yolov8s-v023").name == "yolov8s-v023"
    assert _load_background(config, ctx, "yolov8n") is None
    assert _load_background(config, ctx, "yolov8s-v021") is None


def test_degenerate_is_never_reused_from_a_lone_result(config):
    """Same contract as the background loader: identity by name, never by count."""
    from frigate_learn.evaluation.degenerate import DegenerateMetrics
    from frigate_learn.run import _load_degenerate

    only = DegenerateMetrics(
        name="yolov8s-v023", version="", images=100, conf_floor=0.05,
        total_detections=17, probe_set_id="abc123",
    )
    ctx = {"degenerate": [only]}
    assert _load_degenerate(config, ctx, "yolov8s-v023").name == "yolov8s-v023"
    assert _load_degenerate(config, ctx, "yolov8n") is None
    assert _load_degenerate(config, ctx, "yolov8s-v021") is None


def test_gate_stage_reports_unscored_candidate_as_not_measured(config, db, monkeypatch):
    """A candidate missing from the results must fail loudly, not inherit numbers."""
    from frigate_learn.evaluation.background import BackgroundMetrics
    from frigate_learn.run import _step_gate

    config.deployment.max_background_fp_per_image = 0.02
    config.deployment.max_degenerate_detections = 0
    ctx = {
        "benchmark": [_result("yolov8n")],
        "background": [
            BackgroundMetrics(
                name="yolov8s-v023", version="v023", images=10, conf_floor=0.05,
                total_detections=15, per_class={"cat": 4},
            )
        ],
        "degenerate": [],
    }
    monkeypatch.setattr(
        "frigate_learn.evaluation.gate.record_deployment", lambda *a, **k: None
    )
    report = _step_gate(config, db, ctx)
    assert report.status == "executed"
    assert "yolov8n=FAIL" in report.message
