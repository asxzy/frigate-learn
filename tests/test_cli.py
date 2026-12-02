"""CLI tests (offline; Collector is stubbed)."""

from __future__ import annotations


import pytest
from click.testing import CliRunner

from frigate_learn.cli import cli
from frigate_learn.collection.collector import CollectSummary
from conftest import make_config_file

CONFIG_BODY = """\
frigate:
  base_url: "http://frigate:8971"
  token: "${TEST_FRIGATE_TOKEN:-none}"
data:
  root: "data"
"""


@pytest.fixture
def dbenv(tmp_path):
    cfg = tmp_path / "config.yaml"
    make_config_file(cfg, CONFIG_BODY)
    return {"FRIGATE_LEARN_CONFIG": str(cfg)}


def test_version(dbenv):
    result = CliRunner().invoke(cli, ["--version"], env=dbenv)
    assert result.exit_code == 0
    assert "0.2.0" in result.output


def test_db_migrate_and_status(dbenv):
    runner = CliRunner()
    migrate = runner.invoke(cli, ["db", "migrate"], env=dbenv)
    assert migrate.exit_code == 0
    assert "0001_initial.sql" in migrate.output
    assert "0002_multiframe_phash.sql" in migrate.output
    assert "0003_review_sync.sql" in migrate.output

    status = runner.invoke(cli, ["status"], env=dbenv)
    assert status.exit_code == 0
    assert "Database:" in status.output
    assert "Schema:" in status.output
    assert "Samples:" in status.output


def test_db_stats_after_second_migrate_is_noop(dbenv):
    runner = CliRunner()
    runner.invoke(cli, ["db", "migrate"], env=dbenv)
    again = runner.invoke(cli, ["db", "migrate"], env=dbenv)
    assert "No pending migrations." in again.output


def test_collect_output(dbenv, monkeypatch):
    class FakeCollector:
        def __init__(self, config, database):
            self.client = type("C", (), {"close": lambda self: None})()

        def collect(self, from_ts, to_ts=None, cameras=None, labels=None, severity=None,
                    limit=None, concurrency=None, progress=None, refresh=False, job_id=None):
            if progress:
                progress("Reviews found: 2")
            return CollectSummary(
                reviews_found=2,
                reviews_selected=2,
                events_found=2,
                events_new=2,
                new_samples=2,
                duplicate_samples=0,
                failures=0,
                new_annotations=2,
                range_from=from_ts,
                range_to=to_ts,
                duration_seconds=0.1,
            )

    monkeypatch.setattr("frigate_learn.cli.Collector", FakeCollector)
    result = CliRunner().invoke(cli, ["collect", "--from", "1 day ago"], env=dbenv)
    assert result.exit_code == 0
    assert "Reviews found: 2" in result.output
    assert "New samples: 2" in result.output
    assert "Done in 0.1s." in result.output


def test_collect_no_region_crop_flag(dbenv, monkeypatch):
    captured = {}

    class RecordingCollector:
        def __init__(self, config, database):
            captured["region_crop"] = config.collection.region_crop
            self.client = type("C", (), {"close": lambda self: None})()

        def collect(self, from_ts, to_ts=None, cameras=None, labels=None, severity=None,
                    limit=None, concurrency=None, progress=None, refresh=False, job_id=None):
            return CollectSummary(new_samples=0)

    monkeypatch.setattr("frigate_learn.cli.Collector", RecordingCollector)
    result = CliRunner().invoke(cli, ["collect", "--no-region-crop"], env=dbenv)
    assert result.exit_code == 0
    assert captured["region_crop"] is False


def test_collect_bad_severity(dbenv, monkeypatch):
    monkeypatch.setattr("frigate_learn.cli.Collector", lambda config, db: None)
    result = CliRunner().invoke(cli, ["collect", "--severity", "bogus"], env=dbenv)
    assert result.exit_code != 0
    assert "bogus" in result.output.lower() or "invalid" in result.output.lower()


def test_run_pipeline_smoke(dbenv):
    result = CliRunner().invoke(
        cli, ["run", "--steps", "build", "--steps", "benchmark", "--until", "gate"],
        env=dbenv,
    )
    assert result.exit_code == 0
    assert "[ok ] build" in result.output or "[-- ] benchmark" in result.output


def test_run_rejects_unknown_stage(dbenv):
    result = CliRunner().invoke(cli, ["run", "--steps", "nope"], env=dbenv)
    assert result.exit_code != 0
    assert "unknown stage" in result.output.lower()


class _StubTrainResult:
    model_name = "yolov8n"
    dataset_version = "v001"
    output_dir = "out"
    weights_path = None


def _capture_train_device(dbenv, monkeypatch, args):
    from frigate_learn.training.trainer import Trainer

    seen = {}

    def _fake_train(self, model, version, **kw):
        seen.update(kw)
        return _StubTrainResult()

    monkeypatch.setattr(Trainer, "train", _fake_train)
    result = CliRunner().invoke(cli, ["train", "yolov8n", "v001", *args], env=dbenv)
    return result, seen


def test_train_mps_flag_sets_device(dbenv, monkeypatch):
    result, seen = _capture_train_device(dbenv, monkeypatch, ["--mps"])
    assert result.exit_code == 0, result.output
    assert seen["device"] == "mps"


def test_train_device_option_passes_through(dbenv, monkeypatch):
    result, seen = _capture_train_device(dbenv, monkeypatch, ["--device", "cpu"])
    assert result.exit_code == 0, result.output
    assert seen["device"] == "cpu"


def test_train_rejects_mps_with_device(dbenv, monkeypatch):
    result, _ = _capture_train_device(dbenv, monkeypatch, ["--mps", "--device", "cpu"])
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output.lower()


def test_run_forwards_device_to_the_train_stage(dbenv, monkeypatch):
    from frigate_learn import run as run_mod

    seen = {}
    original = run_mod._step_train

    def _spy(config, db, ctx):
        seen["device"] = ctx.get("train_device")
        return original(config, db, ctx)

    monkeypatch.setattr(run_mod, "_step_train", _spy)
    result = CliRunner().invoke(cli, ["run", "--steps", "train", "--device", "mps"], env=dbenv)
    assert result.exit_code == 0, result.output
    assert seen["device"] == "mps"

def test_benchmark_background_echoes_every_calibration_state(dbenv, monkeypatch, tmp_path, capsys):
    """A class with no background hit has nothing to recommend; the echo must say
    so instead of formatting a missing recommendation as a float."""
    import json

    from frigate_learn import cli as cli_mod
    from frigate_learn.evaluation.background import BackgroundMetrics, ThresholdAdvice

    root = tmp_path / "bgset"
    (root / "images").mkdir(parents=True)
    (root / "images" / "tile0.jpg").write_bytes(b"x")
    (root / "manifest.jsonl").write_text(
        json.dumps({"sample_id": "b0", "image": "images/tile0.jpg", "camera": "cat_cam"})
        + "\n"
    )

    metrics = BackgroundMetrics(
        name="yolov8s",
        version="v005",
        images=3,
        conf_floor=0.10,
        total_detections=2,
        per_class={"cat": 2, "dog": 0, "umbrella": 1, "oven": 8},
        thresholds={
            "cat": ThresholdAdvice(
                label="cat",
                background_false_positives=2,
                recommended_min_confidence=0.95,
                golden_recall_at_floor=1.0,
                golden_recall_at_threshold=0.4,
                recall_cost=0.6,
                within_budget=False,
            ),
            "dog": ThresholdAdvice(
                label="dog",
                background_false_positives=0,
                recommended_min_confidence=None,
                golden_recall_at_floor=0.5,
                golden_recall_at_threshold=None,
                recall_cost=0.0,
                within_budget=True,
            ),
            "umbrella": ThresholdAdvice(
                label="umbrella",
                background_false_positives=1,
                recommended_min_confidence=0.10,
                golden_recall_at_floor=1.0,
                golden_recall_at_threshold=1.0,
                recall_cost=0.0,
                within_budget=True,
            ),
            "oven": ThresholdAdvice(
                label="oven",
                background_false_positives=8,
                recommended_min_confidence=0.20,
                golden_recall_at_floor=None,
                golden_recall_at_threshold=None,
                recall_cost=0.0,
                within_budget=True,
            ),
        },
    )
    monkeypatch.setattr(
        "frigate_learn.evaluation.backends.UltralyticsBackend", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "frigate_learn.training.candidates.resolve", lambda name: type("C", (), {"weights": "w.pt"})()
    )
    monkeypatch.setattr(
        "frigate_learn.evaluation.background.evaluate_background",
        lambda *a, **k: metrics,
    )
    monkeypatch.setattr(cli_mod, "_require_ml", lambda: None)

    config = cli_mod.load_config(dbenv["FRIGATE_LEARN_CONFIG"])
    config.resolve(config.data.root, ".").mkdir(parents=True, exist_ok=True)
    cli_mod._background_benchmark(
        config, set_name=str(root), names=["yolov8s"], conf_floor=0.10,
        recall_budget=0.02, golden=None,
    )
    out = config.resolve(config.data.root, "background-results.json")
    assert out.is_file()
    printed = capsys.readouterr().out
    assert "no threshold within recall budget" in printed
    assert "nothing to calibrate" in printed
    assert "min_confidence=0.10" in printed
    assert "min_confidence=0.20" in printed
    assert "recall n/a (no golden images)" in printed


def test_benchmark_background_scores_the_newly_trained_run(dbenv, monkeypatch, tmp_path):
    """The model you just trained is the one whose background hits matter; the
    background pass must not be limited to the configured candidate names."""
    import json
    from pathlib import Path as _Path

    from frigate_learn import cli as cli_mod

    golden = tmp_path / "data" / "golden" / "golden-v001"
    (golden / "images").mkdir(parents=True)
    (golden / "labels").mkdir(parents=True)
    (golden / "dataset.yaml").write_text("path: .\ntrain: images\n")
    from PIL import Image

    Image.new("RGB", (320, 320), (10, 20, 30)).save(golden / "images" / "g0.jpg")
    (golden / "labels" / "g0.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (golden / "manifest.jsonl").write_text(
        json.dumps({"sample_id": "g0", "image": "g0.jpg", "camera": "front"}) + "\n"
    )

    seen = {}

    def _fake_background(config, *, names, **kwargs):
        seen["names"] = list(names)

    monkeypatch.setattr(cli_mod, "_background_benchmark", _fake_background)
    monkeypatch.setattr(
        "frigate_learn.evaluation.benchmark.latest_trained_run",
        lambda config: (
            "yolov8s-v005",
            _Path("data/training/yolov8s-v005/weights/best.pt"),
        ),
    )
    monkeypatch.setattr(cli_mod, "_require_ml", lambda: None)
    monkeypatch.setattr(
        "frigate_learn.training.candidates.resolve",
        lambda name: type("C", (), {"weights": "w.pt", "name": name})(),
    )

    def _backend(weights, *, name=None, **kwargs):
        return type(
            "B",
            (),
            {"name": name or "yolov8s", "predict": lambda self, path, confidence=0.25: []},
        )()

    monkeypatch.setattr(
        "frigate_learn.evaluation.backends.UltralyticsBackend", _backend
    )

    def _bench(backend, examples, **kwargs):
        return type(
            "R",
            (),
            {
                "name": backend.name,
                "map50": 0.9,
                "recall": 0.8,
                "latency_ms": 1.0,
                "metrics": None,
                "to_dict": lambda self: {"name": self.name},
            },
        )()

    monkeypatch.setattr(
        "frigate_learn.evaluation.benchmark.benchmark_candidate", _bench
    )

    cfg = tmp_path / "cfg.yaml"
    make_config_file(cfg, CONFIG_BODY + 'evaluation:\n  candidates: ["yolov8s"]\n')
    result = CliRunner().invoke(
        cli, ["--config", str(cfg), "benchmark", "--background", "background"],
        env={**dbenv, "FRIGATE_LEARN_CONFIG": str(cfg)},
    )
    assert result.exit_code == 0, result.output
    assert seen["names"] == ["yolov8s", "yolov8s-v005"]


def test_benchmark_candidate_trained_run_keeps_its_name(dbenv, monkeypatch, tmp_path):
    """A trained run passed through --candidate is evaluated once under its run
    name. Falling back to the weights stem ('best.pt' => 'best') runs the whole
    golden pass twice and hands the background pass a name nothing resolves."""
    import json
    from pathlib import Path as _Path

    from frigate_learn import cli as cli_mod

    golden = tmp_path / "data" / "golden" / "golden-v001"
    (golden / "images").mkdir(parents=True)
    (golden / "labels").mkdir(parents=True)
    (golden / "dataset.yaml").write_text("path: .\ntrain: images\n")
    from PIL import Image

    Image.new("RGB", (320, 320), (10, 20, 30)).save(golden / "images" / "g0.jpg")
    (golden / "labels" / "g0.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (golden / "manifest.jsonl").write_text(
        json.dumps({"sample_id": "g0", "image": "g0.jpg", "camera": "front"}) + "\n"
    )

    seen = {}
    evaluated = []

    def _fake_background(config, *, names, **kwargs):
        seen["names"] = list(names)

    monkeypatch.setattr(cli_mod, "_background_benchmark", _fake_background)
    monkeypatch.setattr(
        "frigate_learn.evaluation.benchmark.latest_trained_run",
        lambda config: (
            "yolov8s-v006",
            _Path("data/training/yolov8s-v006/weights/best.pt"),
        ),
    )
    monkeypatch.setattr(cli_mod, "_require_ml", lambda: None)
    def _unknown(name):
        raise KeyError(name)

    monkeypatch.setattr("frigate_learn.training.candidates.resolve", _unknown)

    def _backend(weights, *, name=None, **kwargs):
        return type(
            "B",
            (),
            {
                "name": name or _Path(weights).stem,
                "predict": lambda self, path, confidence=0.25: [],
            },
        )()

    monkeypatch.setattr(
        "frigate_learn.evaluation.backends.UltralyticsBackend", _backend
    )

    def _bench(backend, examples, **kwargs):
        evaluated.append(backend.name)
        return type(
            "R",
            (),
            {
                "name": backend.name,
                "map50": 0.9,
                "recall": 0.8,
                "latency_ms": 1.0,
                "metrics": None,
                "to_dict": lambda self: {"name": self.name},
            },
        )()

    monkeypatch.setattr(
        "frigate_learn.evaluation.benchmark.benchmark_candidate", _bench
    )

    cfg = tmp_path / "cfg.yaml"
    make_config_file(cfg, CONFIG_BODY + 'evaluation:\n  candidates: ["yolov8s"]\n')
    result = CliRunner().invoke(
        cli,
        [
            "--config", str(cfg), "benchmark", "--candidate", "yolov8s-v006",
            "--background", "background",
        ],
        env={**dbenv, "FRIGATE_LEARN_CONFIG": str(cfg)},
    )
    assert result.exit_code == 0, result.output
    assert evaluated == ["yolov8s-v006"]
    assert seen["names"] == ["yolov8s-v006"]


def test_gate_uses_the_configured_baseline(dbenv, monkeypatch, tmp_path):
    """`gate` must compare against `deployment.baseline`, not a hardcoded name.

    The command's `--baseline` default was the literal `yolov8l`, so a config
    that pins `deployment.baseline` to the model actually being replaced was
    silently ignored: the baseline was never found among the results, and every
    candidate passed with "no baseline: metric deltas skipped". A regression
    (mAP50 -0.014, below the -0.010 floor) then read as a PASS.
    """
    from frigate_learn.evaluation.benchmark import CandidateResult, results_to_json
    from frigate_learn.evaluation.metrics import DetectionMetrics

    def _res(name, map50):
        return CandidateResult(
            name=name,
            metrics=DetectionMetrics(
                precision=0.7, recall=0.9, f1=0.7, map50=map50, map50_95=0.45,
                small_object_recall=0.1, false_positive_rate=0.33, latency_ms=10.0,
            ),
            version="golden-v002",
            kind="golden",
        )

    results_path = tmp_path / "benchmark-results.json"
    results_to_json([_res("incumbent", 0.6492), _res("challenger", 0.6347)], results_path)

    cfg = tmp_path / "cfg.yaml"
    make_config_file(
        cfg,
        CONFIG_BODY
        + "deployment:\n"
        + "  baseline: incumbent\n"
        + "  min_map50_delta: -0.01\n"
        + "  min_recall_delta: -0.01\n"
        + "  deltas_are_the_only_criterion: true\n",
    )
    result = CliRunner().invoke(
        cli,
        ["--config", str(cfg), "gate", "--results", str(results_path)],
        env={**dbenv, "FRIGATE_LEARN_CONFIG": str(cfg)},
    )
    assert result.exit_code == 0, result.output
    assert "[FAIL] challenger" in result.output
    assert "mAP50 regressed" in result.output


def test_gate_fails_when_the_configured_baseline_is_missing(dbenv, monkeypatch, tmp_path):
    """A configured baseline that is absent from the results must fail, not pass.

    `gate` reads `deployment.baseline` and looks it up in benchmark-results.json.
    When the incumbent had been dropped from that file -- a re-benchmark of only
    the new candidates rewrites it -- every candidate compared against nothing
    and passed with "no baseline: metric deltas skipped". Observed for real: the
    gate called `yolo11l-v023ss-lr3-cos20` a PASS after it had failed the same
    comparison minutes earlier.

    The absolute background and degenerate criteria still run, so this is not an
    "unmeasured means fail everything" rule: it is that a verdict which skipped
    the regression test cannot be reported as a pass.
    """
    from frigate_learn.evaluation.benchmark import CandidateResult, results_to_json
    from frigate_learn.evaluation.metrics import DetectionMetrics

    def _res(name, map50):
        return CandidateResult(
            name=name,
            metrics=DetectionMetrics(
                precision=0.7, recall=0.9, f1=0.7, map50=map50, map50_95=0.45,
                small_object_recall=0.1, false_positive_rate=0.33, latency_ms=10.0,
            ),
            version="golden-v002",
            kind="golden",
        )

    results_path = tmp_path / "benchmark-results.json"
    results_to_json([_res("challenger", 0.6347)], results_path)

    cfg = tmp_path / "cfg.yaml"
    make_config_file(
        cfg,
        CONFIG_BODY
        + "deployment:\n"
        + "  baseline: incumbent\n"
        + "  min_map50_delta: -0.01\n"
        + "  min_recall_delta: -0.01\n"
        + "  deltas_are_the_only_criterion: true\n",
    )
    result = CliRunner().invoke(
        cli,
        ["--config", str(cfg), "gate", "--results", str(results_path)],
        env={**dbenv, "FRIGATE_LEARN_CONFIG": str(cfg)},
    )
    assert result.exit_code == 0, result.output
    assert "[FAIL] challenger" in result.output
    assert "configured baseline 'incumbent' is missing" in result.output
