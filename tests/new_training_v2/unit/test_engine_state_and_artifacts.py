"""Unit tests: training state, fitness semantics, results.csv, run artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from new_training.engine import checkpoint as ckpt
from new_training.engine import state as state_mod
from new_training.engine.checkpoint import RESULTS_HEADER, RESULTS_COLUMNS
from new_training.engine.state import FitnessTracker, StateError, TrainingState
from new_training.interfaces import EpochRecord, RunPaths, RunStatus
from new_training.logging import artifacts
from new_training.logging.experiment_logger import ExperimentLogger
from new_training.logging.manifest import (
    REQUIRED_MANIFEST_KEYS,
    build_manifest,
    git_info,
    write_manifest,
)


class StubConfig:
    model = "yolov8n"
    dataset_version = "v001"
    epochs = 3
    imgsz = 320
    batch = 2
    device = None
    label_space = "coco80"
    freeze = None
    tag = None
    seed = 1234

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "dataset_version": self.dataset_version,
            "epochs": self.epochs,
            "imgsz": self.imgsz,
            "batch": self.batch,
        }

    def config_hash(self) -> str:
        return "deadbeef"


def test_training_state_roundtrip_is_lossless():
    state = TrainingState(
        epoch=4,
        global_step=812,
        best_fitness=0.4123,
        best_epoch=2,
        epochs_without_improvement=2,
        stopped=False,
        rng={"python": (3, (1, 2, 3), None)},
        sampler={"epoch": 4, "offset": 17},
        scaler={"scale": 1.0},
        history=[{"epoch": 0, "fitness": 0.1}],
    )
    restored = TrainingState.from_dict(state.to_dict())
    assert restored == state
    assert restored.sampler == {"epoch": 4, "offset": 17}
    assert restored.to_json_dict()["rng"] == ["python"]


def test_training_state_rejects_garbage():
    with pytest.raises(StateError):
        TrainingState.from_dict({"epoch": "not-a-number"})
    with pytest.raises(StateError):
        TrainingState.from_dict({"history": "nope"})
    with pytest.raises(StateError):
        TrainingState.from_dict({"history": [1, 2]})


def test_state_helpers_track_epoch_step_and_patience():
    state = TrainingState()
    assert state.begin_epoch(0) == 0
    state.advance_batch(4)
    state.advance_step(2)
    assert state.sampler["offset"] == 4
    assert state.global_step == 2
    assert state.end_epoch(fitness=0.30, record={"fitness": 0.30}) is True
    assert state.epoch == 1
    assert state.best_epoch == 0
    assert state.sampler == {"epoch": 1, "offset": 0}
    assert state.end_epoch(fitness=0.20, record={"fitness": 0.20}) is False
    assert state.epochs_without_improvement == 1
    assert len(state.history) == 2


def test_fitness_matches_ultralytics_detection_semantics():
    from ultralytics.utils.metrics import Metric

    import numpy as np

    reference = Metric()
    reference.p = np.array([0.8, 0.6])
    reference.r = np.array([0.7, 0.5])
    reference.all_ap = np.array([[0.7] * 10, [0.4] * 10])
    expected = float(reference.fitness())
    assert [float(x) for x in reference.mean_results()[:2]] == [0.7, 0.6]
    assert expected == pytest.approx(0.55)
    assert FitnessTracker.compute(
        {"metrics/mAP50(B)": 0.65, "metrics/mAP50-95(B)": 0.55}
    ) == pytest.approx(expected)


def test_fitness_ignores_map50_and_nan():
    assert FitnessTracker.compute({"map50": 0.9, "map50_95": 0.4}) == pytest.approx(0.4)
    assert FitnessTracker.compute({"map50": float("nan"), "map50_95": None}) == 0.0
    assert state_mod.fitness_from_map(0.9, float("inf")) == 0.0


def test_fitness_tracker_early_stopping_semantics():
    tracker = FitnessTracker(patience=2)
    assert tracker.update(0, 0.5) is True
    assert tracker.update(1, 0.4) is False
    assert tracker.epochs_without_improvement == 1
    assert tracker.should_stop is False
    assert tracker.update(2, 0.4) is False
    assert tracker.should_stop is True
    assert FitnessTracker(patience=0).should_stop is False


def test_results_header_is_byte_identical_to_legacy():
    expected = (
        "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,"
        "metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),"
        "val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2"
    )
    assert RESULTS_HEADER == expected
    assert RESULTS_HEADER.split(",") == list(RESULTS_COLUMNS)
    assert len(RESULTS_COLUMNS) == 15


def test_results_csv_appends_rows_without_reheader(tmp_path: Path):
    path = tmp_path / "results.csv"
    for epoch in (1, 2, 3):
        ckpt.append_results_row(
            path,
            {
                "epoch": epoch,
                "time": 1.5 * epoch,
                "train/box_loss": 1.0 / epoch,
                "metrics/mAP50(B)": 0.1 * epoch,
            },
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert lines[0] == RESULTS_HEADER
    assert lines[1].startswith("1,")
    assert lines[3].startswith("3,")

    ckpt.append_results_row(path, {"epoch": 4})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    assert lines.count(RESULTS_HEADER) == 1
    rows = ckpt.read_results_rows(path)
    assert [row["epoch"] for row in rows] == ["1", "2", "3", "4"]
    assert rows[0]["metrics/mAP50(B)"] == "0.1"


def test_results_csv_existing_header_only_file_is_appended(tmp_path: Path):
    path = tmp_path / "results.csv"
    path.write_text(RESULTS_HEADER + "\n", encoding="utf-8")
    ckpt.append_results_row(path, {"epoch": 1, "time": 0.5})
    text = path.read_text(encoding="utf-8")
    assert text.count(RESULTS_HEADER) == 1
    assert text.splitlines()[1].startswith("1,")


def test_prune_periodic_keeps_newest_by_epoch(tmp_path: Path):
    for epoch in (1, 2, 3, 5, 10):
        (tmp_path / f"epoch{epoch}.pt").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    removed = ckpt.prune_periodic(tmp_path, 2)
    assert {path.name for path in removed} == {"epoch1.pt", "epoch2.pt", "epoch3.pt"}
    assert {path.name for path in tmp_path.glob("*.pt")} == {"epoch5.pt", "epoch10.pt"}
    assert (tmp_path / "notes.txt").is_file()
    assert ckpt.prune_periodic(tmp_path / "missing", 2) == []


def test_prepare_run_creates_full_tree(tmp_path: Path):
    config = StubConfig(tmp_path / "run")
    paths = artifacts.prepare_run(
        tmp_path / "run", config=config, resolved_config=config, manifest=None
    )
    expected = [
        paths.weights,
        paths.checkpoints,
        paths.periodic,
        paths.logs,
        paths.evaluation / "baseline",
        paths.evaluation / "validation",
        paths.evaluation / "final",
        paths.evaluation / "reports",
        paths.diagnostics / "dataset",
        paths.diagnostics / "sampling",
        paths.diagnostics / "false_negatives",
        paths.diagnostics / "confidence",
        paths.documentation,
    ]
    for directory in expected:
        assert directory.is_dir(), directory
    run = json.loads((paths.root / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == RunStatus.RUNNING.value
    assert run["run_id"]
    assert run["created_at"]
    assert (paths.root / "config.yaml").is_file()
    assert (paths.root / "config_resolved.yaml").is_file()


def test_prepare_run_twice_appends_and_preserves_identity(tmp_path: Path):
    config = StubConfig(tmp_path / "run")
    first = artifacts.prepare_run(tmp_path / "run", config=config)
    created = json.loads((first.root / "run.json").read_text(encoding="utf-8"))
    (first.logs / "training.log").write_text("existing line\n", encoding="utf-8")

    second = artifacts.prepare_run(tmp_path / "run", config=config)
    assert second.root == first.root
    resumed = json.loads((second.root / "run.json").read_text(encoding="utf-8"))
    assert resumed["run_id"] == created["run_id"]
    assert resumed["created_at"] == created["created_at"]
    assert resumed["resume_count"] == 1
    assert resumed["previous_status"] == RunStatus.RUNNING.value
    assert (second.logs / "training.log").read_text(encoding="utf-8") == "existing line\n"


def test_run_status_transitions_running_completed_failed(tmp_path: Path):
    paths = artifacts.prepare_run(tmp_path / "run", config=StubConfig(tmp_path / "run"))
    artifacts.update_run_status(paths, RunStatus.COMPLETED)
    run = json.loads((paths.root / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["error"] is None
    assert run["completed_at"]

    artifacts.update_run_status(paths, RunStatus.FAILED, error="boom")
    run = json.loads((paths.root / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "failed"
    assert run["error"] == "boom"
    assert run["run_id"] == json.loads(
        (paths.root / "run.json").read_text(encoding="utf-8")
    )["run_id"]


def test_before_after_schema_matches_legacy_consumers(tmp_path: Path):
    paths = artifacts.prepare_run(tmp_path / "run", config=StubConfig(tmp_path / "run"))
    before = {"name": "yolov8n", "map50": 0.5, "recall": 0.4, "latency_ms": 12.5}
    after = {"name": "yolov8n-v2", "map50": 0.6, "recall": 0.55, "latency_ms": 13.5}
    path = artifacts.write_before_after(paths, before, after)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {"before", "after", "delta"}
    assert set(payload["before"]) == {"name", "map50", "recall", "latency_ms"}
    assert set(payload["after"]) == {"name", "map50", "recall", "latency_ms"}
    assert set(payload["delta"]) == {"map50", "recall"}
    assert payload["delta"]["map50"] == pytest.approx(0.1)
    assert payload["delta"]["recall"] == pytest.approx(0.15)


def test_before_after_rejects_incomplete_segment(tmp_path: Path):
    paths = RunPaths.under(tmp_path / "run").create()
    with pytest.raises(ValueError):
        artifacts.write_before_after(
            paths, {"name": "a", "map50": 0.1}, {"name": "b", "map50": 0.2}
        )


def test_write_args_yaml_and_manifest(tmp_path: Path):
    paths = artifacts.prepare_run(tmp_path / "run", config=StubConfig(tmp_path / "run"))
    artifacts.write_args_yaml(paths, {"epochs": 3, "imgsz": 320, "device": None})
    import yaml

    assert yaml.safe_load((paths.root / "args.yaml").read_text(encoding="utf-8")) == {
        "epochs": 3,
        "imgsz": 320,
        "device": None,
    }

    manifest = build_manifest(
        config=StubConfig(paths.root),
        dataset_signature="sig",
        arch_hash="arch",
        versions={"torch": "test"},
        code_revision={"available": False, "reason": "stub"},
        seed_info={"seed": 1234},
    )
    write_manifest(paths, manifest)
    written = json.loads((paths.root / "manifest.json").read_text(encoding="utf-8"))
    for key in REQUIRED_MANIFEST_KEYS:
        assert key in written, key
    assert written["dataset_signature"] == "sig"
    assert written["arch_hash"] == "arch"
    assert written["versions"]["torch"] == "test"
    assert written["shared_dependencies"]
    assert "sampling_and_loss" in written["reproducibility"]


def test_manifest_requires_keys(tmp_path: Path):
    paths = RunPaths.under(tmp_path / "run").create()
    with pytest.raises(ValueError):
        write_manifest(paths, {"run_id": "x"})


def test_git_info_falls_back_when_git_unavailable(monkeypatch):
    import subprocess

    from new_training.logging import manifest as manifest_mod

    def boom(*args, **kwargs):
        raise FileNotFoundError("git missing")

    monkeypatch.setattr(manifest_mod.subprocess, "run", boom)
    info = git_info()
    assert info["available"] is False
    assert "reason" in info

    def nonzero(*args, **kwargs):
        return subprocess.CompletedProcess(args, 128, "", "fatal: not a repo")

    monkeypatch.setattr(manifest_mod.subprocess, "run", nonzero)
    assert git_info()["available"] is False


def test_git_info_reports_clean_repository(monkeypatch):
    import subprocess

    from new_training.logging import manifest as manifest_mod

    def fake(args, **kwargs):
        args = args[1:]
        if args[:2] == ["rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args, 0, "abc123\n", "")
        if args[:2] == ["rev-parse", "--abbrev-ref"]:
            return subprocess.CompletedProcess(args, 0, "main\n", "")
        if args[:1] == ["status"]:
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(manifest_mod.subprocess, "run", fake)
    info = git_info()
    assert info["available"] is True
    assert info["commit"] == "abc123"
    assert info["short"] == "abc123"
    assert info["branch"] == "main"
    assert info["dirty"] is False
    assert info["dirty_files"] == 0
    assert info["origin"] == ""
    assert Path(info["root"]).is_dir()


def test_experiment_logger_streams_and_resume(tmp_path: Path):
    paths = RunPaths.under(tmp_path / "run").create()
    logger = ExperimentLogger(paths, run_id="run-1")
    logger.log_run_start(model="yolov8n")
    logger.log_epoch_start(0)
    record = EpochRecord(
        epoch=0,
        global_step=10,
        lr=0.01,
        losses={"box": 1.2},
        metrics={"metrics/mAP50(B)": 0.3},
        fitness=0.25,
        elapsed_s=4.0,
        is_best=True,
    )
    logger.log_epoch_end(record)
    logger.log_checkpoint("weights/best.pt", epoch=0)
    logger.log_run_end("completed")

    events = logger.read_events()
    kinds = [event["kind"] for event in events]
    assert kinds == [
        "run_start",
        "epoch_start",
        "epoch_end",
        "checkpoint_saved",
        "run_end",
    ]
    metrics = logger.read_metrics()
    assert metrics[0]["epoch"] == 0
    assert metrics[0]["fitness"] == 0.25
    assert (paths.logs / "training.log").read_text(encoding="utf-8").strip()

    resumed = ExperimentLogger(paths, run_id="run-1")
    resumed_events = resumed.read_events()
    assert resumed_events[-1]["kind"] == "resume"
    assert len(resumed_events) == len(events) + 1
    assert len(resumed.read_metrics()) == 1


def test_experiment_logger_survives_truncated_line(tmp_path: Path):
    paths = RunPaths.under(tmp_path / "run").create()
    logger = ExperimentLogger(paths)
    logger.log_event("run_start")
    with open(paths.logs / "events.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"kind": "epoch_st')
    events = logger.read_events()
    assert [event["kind"] for event in events] == ["run_start"]
    logger.log_event("epoch_start", epoch=0)
    assert [event["kind"] for event in logger.read_events()] == ["run_start", "epoch_start"]


def test_early_stopping_fires_during_a_zero_fitness_plateau():
    """Patience must expire when the run never learns, not just when it regresses.

    The original rule was ``value > best_fitness or best_fitness == 0``, copied
    from ultralytics. It reads like a first-epoch allowance but is not: while
    fitness stays at zero the second clause is *permanently* true, so every epoch
    counts as an improvement, ``best_epoch`` follows the current epoch, and
    ``epoch - best_epoch`` is always 0. Patience can never expire.

    Measured on the original rule with ``patience=3``: 12 epochs at fitness 0.0
    produced ``best_epoch=11`` and ``should_stop=False`` at every step. A run that
    genuinely cannot learn — mislabelled data, a frozen backbone, an unlearnable
    class space — would then burn its full epoch budget, and the "early stopping"
    the config promises would silently be off (EXP-022).
    """
    tracker = FitnessTracker(patience=3)
    for epoch in range(4):
        tracker.update(epoch, 0.0)
    assert tracker.should_stop is True, (
        "patience never expired during a zero-fitness plateau: "
        f"best_epoch={tracker.best_epoch}, "
        f"epochs_without_improvement={tracker.epochs_without_improvement}"
    )


def test_the_first_epoch_is_still_always_an_improvement():
    """The leniency that remains, asserted so it is not removed by accident.

    A run whose first validation scores zero still needs a `best.pt` and a
    `best_epoch` that names a real epoch, or checkpoint bookkeeping has nothing to
    point at.
    """
    tracker = FitnessTracker(patience=5)
    assert tracker.update(0, 0.0) is True
    assert tracker.best_epoch == 0
    assert tracker.epochs_without_improvement == 0


def test_a_zero_plateau_after_a_real_score_also_stops():
    """Zero is not special once the run has produced a non-zero score."""
    tracker = FitnessTracker(patience=2)
    assert tracker.update(0, 0.4) is True
    assert tracker.update(1, 0.0) is False
    assert tracker.update(2, 0.0) is False
    assert tracker.should_stop is True
    assert tracker.best_fitness == pytest.approx(0.4)
