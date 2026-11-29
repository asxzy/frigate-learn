"""Gate 5: a real, tiny, end-to-end training run.

This is the only test that proves the assembled pipeline actually trains: a real
``DetectionModel``, the real native criterion, the real validator, the real
checkpoint writer, on a dataset small enough to finish on CPU in seconds.

What is asserted, and why exactly this
--------------------------------------
Accuracy is **not** asserted. Eight images cannot demonstrate learning, and a
test that claims "mAP improved" on them would either be flaky or rigged. What is
asserted instead is the set of properties that must hold for *any* run, trained
or not:

* the artifacts exist at the paths downstream consumers read;
* ``results.csv`` has the byte-exact ultralytics header and one row per epoch;
* ``best.pt`` loads through ``ultralytics.YOLO`` and predicts;
* the recorded metrics are real numbers in ``[0, 1]``, not NaN;
* losses are finite and positive;
* the run is reproducible: the same seed produces the same first-epoch loss.

The last one is the strongest signal available at this size. If the loop, the
sampler, the augmentation RNG and the optimizer were wired inconsistently, two
runs with the same seed would diverge; nothing else in this test would notice.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from new_training.engine.checkpoint import RESULTS_HEADER

pytestmark = pytest.mark.slow

TIMEOUT_S = 900


def _config(root: Path, dataset_version: str, **training):
    from frigate_learn.config import build_config

    settings = {
        "model": "yolov8n",
        "epochs": 1,
        "image_size": 160,
        "batch": 2,
        "label_space": "subset",
        "device": "cpu",
    }
    settings.update(training)
    return build_config(
        {
            "classes": ["person", "cat"],
            "data": {"root": str(root)},
            "training": settings,
        },
        root,
    )


def _run(tmp_path: Path, dataset: Path, **training):
    from new_training.config import resolve_training_config
    from new_training.engine.pipeline import train_run

    app = _config(dataset.parents[1], dataset.name, **training)
    config = resolve_training_config(
        app,
        model="yolov8n",
        dataset_version=dataset.name,
        epochs=int(training.get("epochs", 1)),
        imgsz=int(training.get("image_size", 160)),
        batch=int(training.get("batch", 2)),
        device="cpu",
    )
    config.run_dir = tmp_path / "runs" / "run"
    config.project = tmp_path / "runs"
    import yaml

    dataset_yaml = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))
    return train_run(config, dataset_yaml=dataset_yaml)


@pytest.fixture(scope="module")
def trained(tmp_path_factory, request):
    """One real run, shared by the assertions below (training is the slow part)."""
    base = tmp_path_factory.mktemp("gate5")
    dataset = _build_dataset(base)
    result = _run(base, dataset)
    return _Trained(
        result=result,
        run_dir=Path(result.output_dir),
        history=_read_history(Path(result.output_dir)),
    )


class _Trained:
    """What the assertions need, read back from the artifacts on disk.

    Reading ``results.csv`` back instead of inspecting trainer internals is
    deliberate: the artifact is the contract, and a test that asserted against
    live objects would pass even if the file were written wrongly.
    """

    def __init__(self, *, result, run_dir: Path, history: list[dict]) -> None:
        self.result = result
        self.run_dir = run_dir
        self.history = history

    @property
    def paths(self):
        from new_training.interfaces import RunPaths

        return RunPaths.under(self.run_dir)


def _read_history(run_dir: Path) -> list[dict]:
    import csv

    path = run_dir / "results.csv"
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    return [
        {
            "epoch": int(row["epoch"]),
            "losses": {
                key: float(row[column])
                for key, column in (
                    ("box_loss", "train/box_loss"),
                    ("cls_loss", "train/cls_loss"),
                    ("dfl_loss", "train/dfl_loss"),
                )
                if row.get(column) not in (None, "")
            },
            "metrics": {
                "precision": float(row["metrics/precision(B)"]),
                "recall": float(row["metrics/recall(B)"]),
                "map50": float(row["metrics/mAP50(B)"]),
                "map50_95": float(row["metrics/mAP50-95(B)"]),
            },
        }
        for row in rows
    ]


def _build_dataset(base: Path) -> Path:
    """A minimal 2-class dataset with train/val, built without the pytest fixture.

    Module scope cannot use the function-scoped ``synthetic_dataset`` fixture, and
    reusing one tmp dir keeps the module to a single training run.
    """
    from PIL import Image

    root = base / "datasets" / "v001"
    names = {0: "person", 1: "cat"}
    for split_index, (split, count) in enumerate((("train", 8), ("val", 4))):
        for index in range(count):
            image = root / "images" / split / f"{split}{index}.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            colour = (32 + index * 4, 64 + split_index * 40, 96 + index * 2)
            Image.new("RGB", (320, 240), colour).save(image)
            label = root / "labels" / split / f"{split}{index}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            class_id = index % 2
            cx = 0.3 + 0.04 * index
            label.write_text(f"{class_id} {cx:.4f} 0.5 0.2 0.2\n", encoding="utf-8")
    import yaml

    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "names": names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return root


def test_run_writes_the_consumer_contract(trained):
    run_dir = trained.run_dir
    assert (run_dir / "weights" / "best.pt").is_file()
    assert (run_dir / "weights" / "last.pt").is_file()
    assert (run_dir / "results.csv").is_file()
    assert (run_dir / "args.yaml").is_file()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "run.json").is_file()
    assert (run_dir / "checkpoints" / "resume_state.pt").is_file()
    assert (run_dir / "logs" / "metrics.jsonl").is_file()
    assert (run_dir / "logs" / "events.jsonl").is_file()


def test_results_csv_has_the_ultralytics_header_and_one_row_per_epoch(trained):
    path = trained.run_dir / "results.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == RESULTS_HEADER
    rows = list(csv.DictReader(lines))
    assert len(rows) == len(trained.history) == 1
    assert int(rows[0]["epoch"]) == 0


def test_recorded_metrics_are_real_numbers(trained):
    path = trained.run_dir / "results.csv"
    row = next(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    for column in (
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ):
        value = float(row[column])
        assert math.isfinite(value), column
        assert 0.0 <= value <= 1.0, (column, value)


def test_losses_are_finite_and_positive(trained):
    for row in trained.history:
        losses = row["losses"]
        assert losses, "an epoch recorded no loss terms at all"
        for name, value in losses.items():
            assert math.isfinite(value), (name, value)
        detection = sum(losses.get(key, 0.0) for key in ("box_loss", "cls_loss", "dfl_loss"))
        assert detection > 0.0, f"detection loss is not positive: {losses}"


def test_every_loss_term_is_logged_separately(trained):
    """Every active term must be logged on its own, in metrics.jsonl.

    ``results.csv`` is the ultralytics-shaped consumer contract and only has room
    for the three native terms, so the full decomposition is asserted against
    ``metrics.jsonl``, which is where the pipeline's own logging lives.
    """
    import json

    path = trained.run_dir / "logs" / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows, "metrics.jsonl is empty"
    losses = rows[0]["losses"]
    for name in ("box_loss", "cls_loss", "dfl_loss"):
        assert name in losses, f"{name} missing; the native terms must be logged apart"
    for name in ("kd_cls", "kd_obj", "kd_box"):
        assert name in losses, f"{name} missing; distillation logs its three terms separately"
    assert losses["kd_cls"] >= 0.0
    assert losses["kd_obj"] >= 0.0


def test_best_checkpoint_loads_through_ultralytics(trained):
    from ultralytics import YOLO

    path = trained.run_dir / "weights" / "best.pt"
    model = YOLO(str(path))
    assert model.model.nc == 2
    assert model.names == {0: "person", 1: "cat"}
    import numpy as np

    image = np.zeros((240, 320, 3), dtype=np.uint8)
    results = model.predict(image, imgsz=160, verbose=False, device="cpu")
    assert len(results) == 1


def test_best_checkpoint_is_stripped_like_a_real_artifact(trained):
    payload = torch.load(
        trained.run_dir / "weights" / "best.pt", map_location="cpu", weights_only=False
    )
    assert payload["optimizer"] is None
    assert payload["ema"] is None
    assert payload["best_fitness"] is None
    assert payload["epoch"] == -1
    assert "train_metrics" in payload
    assert payload["train_metrics"]["fitness"] >= 0.0


def test_manifest_records_identity_and_provenance(trained):
    payload = json.loads(
        (trained.run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert payload["dataset_signature"]
    assert payload["run"]["model"] == "yolov8n"
    assert payload["versions"], "the manifest must record library versions"
    assert payload["reproducibility"]["seed"]["seed"] >= 0


def test_run_json_reaches_completed(trained):
    payload = json.loads((trained.run_dir / "run.json").read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert payload["error"] is None


def test_resume_state_is_written_and_reloadable(trained):
    from new_training.engine.resume import read_resume_state

    payload = read_resume_state(trained.run_dir / "checkpoints" / "resume_state.pt")
    for key in ("model", "optimizer", "scheduler", "rng", "state", "meta"):
        assert key in payload, key
    assert payload["state"]["epoch"] >= 1


def test_same_seed_reproduces_the_first_epoch_loss(tmp_path, trained):
    """The reproducibility claim, tested in the only way that means anything."""
    first = trained.history[0]["losses"]["box_loss"]

    dataset = _build_dataset(tmp_path)
    result = _run(tmp_path, dataset)
    again = _read_history(Path(result.output_dir))[0]["losses"]["box_loss"]
    assert again == pytest.approx(first, rel=1e-6), (
        "two runs with the same seed produced different first-epoch losses; "
        "something in the sampler, augmentation RNG or optimizer wiring is not "
        f"deterministic ({first!r} vs {again!r})"
    )


def test_metrics_jsonl_has_exactly_one_row_per_epoch(tmp_path):
    """Every epoch must appear once in `metrics.jsonl`.

    `ExperimentLogger.log_epoch_end` writes the metrics row, and the trainer also
    called `log_epoch(record)` for the same epoch, so every row was written twice —
    measured on a real 6-epoch run as 12 lines with 6 distinct epochs.

    A duplicated row is invisible in a log tail and corrupts anything that reads
    the file as a sequence: the webapp's loss chart draws each epoch twice, and any
    mean or `len(rows)` computed over it is wrong by a factor of two.
    """
    base = tmp_path / "one-row"
    dataset = _build_dataset(base)
    result = _run(base, dataset, epochs=3)

    metrics_path = Path(result.output_dir) / "logs" / "metrics.jsonl"
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    epochs = [int(row["epoch"]) for row in rows]
    assert epochs == [0, 1, 2], (
        f"metrics.jsonl should hold one row per epoch in order, got {epochs} "
        f"({len(rows)} rows for 3 epochs)"
    )


def test_the_mosaic_schedule_is_recorded_in_the_run_events(trained):
    """KI-031: the config claimed a mosaic schedule the run never executed.

    Reading the event back from disk, rather than inspecting the trainer, is the
    point: the value must survive the whole path from config to artifact.
    """
    events = [
        json.loads(line)
        for line in (trained.run_dir / "logs" / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    mosaic = [event for event in events if event.get("kind") == "mosaic"]
    assert mosaic, "the run recorded no mosaic event; the schedule is not wired"
    record = mosaic[0]
    assert set(record) >= {"mosaic", "close_mosaic", "total_epochs", "closes_at"}
    assert record["mosaic"] == 0.0
    assert record["total_epochs"] == 1
