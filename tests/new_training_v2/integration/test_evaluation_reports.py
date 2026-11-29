"""Gate 9: a run must actually produce the evaluation reports.

Why this file exists
--------------------
The report modules (``camera_metrics``, ``false_negatives``, ``comparison``,
``holdout``) were correct and unit-tested against hand-built fixtures, and the
run directories ``evaluation/reports`` and ``diagnostics/false_negatives`` were
created by ``RunPaths.create()``. The suite was green and a finished run
contained **no** per-camera table, no worst-camera line and no FN breakdown,
because nothing in a run ever called those modules.

That survived precisely because the existing tests asserted the directories
existed. Directory existence is not a report. Every test here therefore runs a
real (tiny) training job and reads the files back off disk, asserting content
that could only come from a real measurement: a populated camera table whose
rows carry GT counts, a worst camera that is one of the cameras in the data, and
a comparison whose deltas match the two payloads it was built from.

The other half of D-027: where a guard protects against a silent lie, the test
also asserts the *unprotected* case produces the lie. ``test_comparison_is_not_a
_comparison_of_zeros`` does that by constructing the mis-nested payload the
producer used to emit and showing the naive comparison reads it as zeros.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

pytestmark = pytest.mark.slow

TIMEOUT_S = 1800


def _write_dataset(root: Path) -> Path:
    """Two cameras, two classes, train/val splits, a manifest carrying cameras.

    Real images (not ``b"jpeg-bytes"``): the producer opens them with PIL and
    letterboxes them, so the file has to decode. Camera identity lives in
    ``manifest.jsonl``, which is the only place ``build_sample_index`` reads it
    from — a dataset without that file reports every sample as ``unknown`` and
    the per-camera table would be a single meaningless row.
    """
    import yaml
    from PIL import Image

    names = {0: "person", 1: "cat"}
    manifest: list[dict] = []
    layout = (("train", 8), ("val", 4))
    for split_index, (split, count) in enumerate(layout):
        for index in range(count):
            camera = "camA" if index % 2 == 0 else "camB"
            sample_id = f"{split}{index}"
            image = root / "images" / split / f"{sample_id}.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            colour = (32 + index * 6, 64 + split_index * 40, 96 + index * 3)
            Image.new("RGB", (320, 240), colour).save(image)
            label = root / "labels" / split / f"{sample_id}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            cx = 0.30 + 0.03 * index
            label.write_text(
                f"{index % 2} {cx:.4f} 0.50 0.18 0.22\n", encoding="utf-8"
            )
            manifest.append(
                {
                    "sample_id": sample_id,
                    "image": image.name,
                    "camera": camera,
                    "timestamp": 1_700_000_000.0 + index * 86_400 + split_index * 1_000_000,
                    "split": split,
                    "source": "frigate",
                }
            )
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in manifest) + "\n",
        encoding="utf-8",
    )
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


def _config(root: Path, dataset_version: str):
    from frigate_learn.config import build_config

    return build_config(
        {
            "classes": ["person", "cat"],
            "data": {"root": str(root)},
            "training": {
                "model": "yolov8n",
                "epochs": 1,
                "image_size": 160,
                "batch": 2,
                "label_space": "subset",
                "device": "cpu",
            },
            "new_training": {
                "sampling": {"mode": "camera_balanced", "max_camera_share": 0.6}
            },
        },
        root,
    )


def _run(tmp_path: Path, dataset: Path, *, evaluate: bool, holdout: str | None = None):
    import yaml

    from new_training.config import resolve_training_config
    from new_training.engine.pipeline import train_run

    app = _config(dataset.parents[1], dataset.name)
    config = resolve_training_config(
        app,
        model="yolov8n",
        dataset_version=dataset.name,
        epochs=1,
        imgsz=160,
        batch=2,
        device="cpu",
        new_training_raw={"sampling": {"mode": "camera_balanced", "max_camera_share": 0.6}},
    )
    config.run_dir = tmp_path / "runs" / "run"
    config.project = tmp_path / "runs"
    dataset_yaml = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))
    cameras = [holdout] if holdout else None
    return train_run(
        config,
        dataset_yaml=dataset_yaml,
        evaluate=evaluate,
        holdout_cameras=cameras,
    )


@pytest.fixture(scope="module")
def reported(tmp_path_factory):
    base = tmp_path_factory.mktemp("gate9")
    dataset = _write_dataset(base / "datasets" / "v001")
    result = _run(base, dataset, evaluate=True)
    return Path(result.output_dir)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_run_writes_the_evaluation_report_files(reported: Path) -> None:
    """The files a finished run is supposed to contain must exist."""
    reports = reported / "evaluation" / "reports"
    for name in ("evaluation.json", "evaluation.md", "comparison.json", "comparison.md"):
        assert (reports / name).is_file(), f"{name} missing from {reports}"
    assert (reported / "diagnostics" / "false_negatives" / "false_negatives.json").is_file()
    assert (reported / "diagnostics" / "confidence" / "confidence.json").is_file()
    assert (reported / "diagnostics" / "dataset" / "population.json").is_file()


def test_evaluation_report_carries_per_class_and_per_camera_rows(reported: Path) -> None:
    payload = _read(reported / "evaluation" / "reports" / "evaluation.json")
    assert payload["stage"] == "post_nms"
    assert payload["settings"]["confidence"] == pytest.approx(0.25)
    assert payload["counts"]["images"] > 0
    assert payload["counts"]["ground_truth"] > 0
    assert payload["per_class"], "a report with no per-class rows is not a per-class report"
    assert payload["per_camera"], "camera metadata was present, so cameras must be grouped"
    for row in payload["per_camera"].values():
        assert row["total_gt"] >= 0
        assert 0.0 <= row["recall"] <= 1.0
    assert payload["worst_camera"]["camera"] in payload["per_camera"]


def test_worst_camera_is_one_of_the_cameras_that_were_measured(reported: Path) -> None:
    payload = _read(reported / "evaluation" / "reports" / "evaluation.json")
    cameras = set(payload["per_camera"])
    assert cameras == {"camA", "camB"}, f"expected the two real cameras, got {cameras}"
    assert payload["worst_camera"]["camera"] in cameras
    worst = payload["worst_camera"]
    assert "delta_vs_overall" in worst


def test_false_negative_taxonomy_is_populated(reported: Path) -> None:
    payload = _read(reported / "diagnostics" / "false_negatives" / "false_negatives.json")
    assert payload["total_gt"] > 0
    categories = payload["categories"]
    assert set(categories) == {
        "detected",
        "no_candidate",
        "low_confidence",
        "poor_localization",
        "wrong_class",
    }
    assert sum(categories.values()) == payload["total_gt"]
    assert payload["stage"] == "post_nms"


def test_comparison_has_real_deltas_and_names_its_inputs(reported: Path) -> None:
    payload = _read(reported / "evaluation" / "reports" / "comparison.json")
    assert payload["baseline"] == "original"
    assert payload["candidate"] == "student"
    assert payload["verdict"] in {"accept", "reject", "tradeoff", "incomparable"}
    deltas = {row["name"]: row for row in payload["overall"]}
    assert set(deltas) >= {"precision", "recall", "map50", "map50_95"}
    for row in deltas.values():
        assert math.isfinite(row["baseline"])
        assert math.isfinite(row["candidate"])
        assert row["delta"] == pytest.approx(row["candidate"] - row["baseline"])


def test_a_candidate_that_detects_nothing_is_never_accepted(reported: Path) -> None:
    """The absolute floor: a null detector must not pass on a null baseline.

    A one-epoch model on four validation images can legitimately score zero, and
    this run's own report does. Before the absolute floor existed, that
    comparison read ``0.0000 -> 0.0000`` for every metric, found no *delta*
    below any floor, and returned ``accept`` with the reason "all floors met".
    The delta floors cannot catch it: nothing regressed because nothing was
    ever detected. The floor must fire on the candidate's own value.
    """
    from new_training.evaluation.comparison import (
        ACCEPT,
        REJECT,
        ComparisonPolicy,
        compare_evaluations,
    )

    zero = {
        "name": "null",
        "stage": "post_nms",
        "settings": {"confidence": 0.25, "iou": 0.7, "imgsz": 160},
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "map50": 0.0,
        "map50_95": 0.0,
    }
    report = compare_evaluations(zero, dict(zero), policy=ComparisonPolicy())
    assert report.verdict == REJECT
    assert any("absolute floor" in reason for reason in report.reasons)

    healthy = {**zero, "name": "ok", "recall": 0.5, "map50": 0.4, "f1": 0.45}
    assert compare_evaluations(healthy, healthy, policy=ComparisonPolicy()).verdict == ACCEPT

    payload = _read(reported / "evaluation" / "reports" / "comparison.json")
    student_recall = next(
        row for row in payload["overall"] if row["name"] == "recall"
    )["candidate"]
    if student_recall < ComparisonPolicy().min_candidate_recall:
        assert payload["verdict"] == REJECT, (
            "a run whose student detected nothing was reported as accepted"
        )


def test_comparison_is_not_a_comparison_of_zeros(reported: Path) -> None:
    """The unprotected case: a payload nested under ``overall`` reads as zeros.

    ``CameraReport.to_dict`` nests its scalars under ``overall`` while
    ``build_payload`` looks for them at the top level. Passing the report alone
    produced ``0.0000 -> 0.0000`` for all five metrics and *accepted*. This
    test pins the mechanism so a future refactor cannot reintroduce it: the
    nested payload must be shown to lose its numbers, and the flattened one to
    keep them.
    """
    from new_training.evaluation.comparison import build_payload

    nested = {"stage": "post_nms", "overall": {"recall": 0.5, "map50": 0.4}}
    flat = {"stage": "post_nms", "recall": 0.5, "map50": 0.4}
    assert build_payload(name="x", cameras=nested)["recall"] == 0.0
    assert build_payload(name="x", cameras=flat)["recall"] == pytest.approx(0.5)

    payload = _read(reported / "evaluation" / "reports" / "comparison.json")
    recalls = [row for row in payload["overall"] if row["name"] == "recall"]
    assert recalls, "recall delta missing"
    assert recalls[0]["delta"] == pytest.approx(
        recalls[0]["candidate"] - recalls[0]["baseline"]
    )
    evaluation = _read(reported / "evaluation" / "reports" / "evaluation.json")
    assert recalls[0]["candidate"] == pytest.approx(evaluation["overall"]["recall"]), (
        "the comparison's candidate recall must be the measured one, not a "
        "flattened-away zero"
    )


def test_holdout_excludes_the_camera_from_training(tmp_path: Path) -> None:
    """A holdout that still trains on the camera is not a holdout.

    The first wiring evaluated the held-out camera while the model had been
    trained on it, and the materialised copy of the selection carries no camera
    metadata, so the report's only measured row was ``unknown``. Both defects
    are asserted against here: the manifest must record the exclusion, and the
    camera table must actually attribute numbers to the held-out camera.
    """
    base = tmp_path / "holdout"
    dataset = _write_dataset(base / "datasets" / "v001")
    result = _run(base, dataset, evaluate=False, holdout="camB")
    run_dir = Path(result.output_dir)

    manifest = _read(run_dir / "manifest.json")
    holdout = (manifest.get("extra") or {}).get("holdout")
    assert holdout is not None, "the manifest must record what was held out"
    assert holdout["held_out_cameras"] == ["camB"]
    assert holdout["training_cameras"] == ["camA"]
    assert holdout["eval_samples"] > 0
    assert holdout["train_samples"] > 0

    report = _read(run_dir / "evaluation" / "reports" / "holdout.json")
    rows = {row["camera"]: row for row in report["per_camera"]}
    assert "camB" in rows, f"held-out camera missing from the table: {sorted(rows)}"
    assert rows["camB"]["held_out"] is True
    assert rows["camB"]["measured_on"] == "holdout_eval"
    assert rows["camB"].get("recall") is not None, (
        "the held-out camera has no measurement: the evaluator scored a copy "
        "that lost its camera metadata"
    )
    assert rows["camA"]["trained_on"] is True


def test_validate_only_writes_the_report_set(tmp_path: Path) -> None:
    """``--validate-only`` must produce the same evidence, not just four numbers."""
    base = tmp_path / "validate"
    dataset = _write_dataset(base / "datasets" / "v001")
    trained = _run(base, dataset, evaluate=False)
    weights = Path(trained.output_dir) / "weights" / "best.pt"

    from new_training.config import resolve_training_config
    from new_training.engine.pipeline import validate_run

    app = _config(dataset.parents[1], dataset.name)
    config = resolve_training_config(
        app,
        model="yolov8n",
        dataset_version=dataset.name,
        epochs=1,
        imgsz=160,
        batch=2,
        device="cpu",
        new_training_raw={"sampling": {"mode": "camera_balanced", "max_camera_share": 0.6}},
    )
    config.run_dir = base / "runs" / "validate"
    config.project = base / "runs"
    validate_run(config, weights=str(weights))

    reports = Path(config.run_dir) / "evaluation" / "reports"
    assert (reports / "evaluation.json").is_file()
    payload = _read(reports / "evaluation.json")
    assert payload["per_camera"]
    assert payload["worst_camera"]["camera"] in payload["per_camera"]
