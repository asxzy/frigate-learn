"""``--validate-only`` and ``--evaluate`` must not be swallowed by the dry-run default.

``--dry-run`` is the CLI's *default*, not an instruction. An operator who types
``train-v2 model version --validate-only`` has asked for a specific action, and a
dry-run payload instead is a silent lie: the command exits 0, prints a plausible
summary, and measures nothing.

The other half of the same bug class: ``--validate-only`` with no ``--weights``
must score *this run's* checkpoint. Falling back to the config's pretrained
starting weights produces a real, valid-looking report about the wrong network —
the worst kind of wrong answer, because nothing about it looks like a failure.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("ultralytics")


def _dataset(root: Path) -> Path:
    from PIL import Image

    version = root / "datasets" / "v001"
    for split_index, (split, count) in enumerate((("train", 4), ("val", 2))):
        for index in range(count):
            image = version / "images" / split / f"{split}{index}.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (320, 240), (20 + index * 5, 50 + split_index * 60, 90)).save(
                image
            )
            label = version / "labels" / split / f"{split}{index}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(f"{index % 2} 0.4 0.5 0.2 0.2\n", encoding="utf-8")
    (version / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(version),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "person", 1: "cat"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return version


def _app(root: Path):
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
        },
        root,
    )


def test_validate_only_is_not_downgraded_to_a_dry_run(tmp_path):
    from new_training.pipeline import run

    _dataset(tmp_path)
    result = run(
        _app(tmp_path),
        model="yolov8n",
        dataset_version="v001",
        dry_run=True,
        validate_only=True,
    )
    assert not result.dry_run, (
        "validate-only returned a dry-run payload; the command measured nothing "
        "while reporting success"
    )
    assert not result.metrics.get("dry_run"), result.metrics


def test_validate_only_falls_back_to_the_starting_weights_when_no_run_exists(
    tmp_path, monkeypatch
):
    """With no run checkpoint, score the config's start point and say so.

    That is a legitimate question ("how good is the model I am about to
    fine-tune?"), and the CLI prints ``weights=<path>`` so the operator can see
    which network the numbers describe. The failure mode this guards is silence:
    a report that does not reveal which checkpoint produced it.
    """
    from new_training.engine.pipeline import validate_run
    from new_training.config import resolve_training_config
    from new_training.interfaces import RunPaths

    _dataset(tmp_path)
    app = _app(tmp_path)
    config = resolve_training_config(
        app,
        model="yolov8n",
        dataset_version="v001",
        epochs=1,
        imgsz=160,
        batch=2,
        device="cpu",
    )
    config.run_dir = tmp_path / "runs" / "run"
    config.project = tmp_path / "runs"

    paths = RunPaths.under(config.run_dir).create()
    assert not (paths.weights / "best.pt").is_file()

    seen: list[str] = []

    def _fake_validate(target, **kwargs):
        seen.append(str(target))
        return {"map50": 0.0, "recall": 0.0}

    import new_training.evaluation.validator as validator_module

    monkeypatch.setattr(validator_module, "validate", _fake_validate)

    result = validate_run(config)
    assert seen == [str(config.weights)], (
        "with no run checkpoint, validate-only must fall back to the config's "
        f"starting weights; it scored {seen}"
    )
    assert str(config.weights) in str(result.metrics.get("checkpoint")), (
        "the result must record which checkpoint was scored, otherwise the "
        f"numbers cannot be attributed: {result.metrics}"
    )


def test_validate_only_uses_best_pt_when_it_exists(tmp_path, monkeypatch):
    from new_training.engine.pipeline import validate_run
    from new_training.config import resolve_training_config
    from new_training.interfaces import RunPaths

    dataset = _dataset(tmp_path)
    app = _app(tmp_path)
    config = resolve_training_config(
        app,
        model="yolov8n",
        dataset_version="v001",
        epochs=1,
        imgsz=160,
        batch=2,
        device="cpu",
    )
    config.run_dir = tmp_path / "runs" / "run"
    config.project = tmp_path / "runs"

    paths = RunPaths.under(config.run_dir).create()
    best = paths.weights / "best.pt"
    best.write_bytes(b"stub-checkpoint")

    seen: list[str] = []

    def _fake_validate(target, **kwargs):
        seen.append(str(target))
        return {"map50": 0.5, "recall": 0.4}

    import new_training.evaluation.validator as validator_module

    monkeypatch.setattr(validator_module, "validate", _fake_validate)

    import new_training.evaluation.reports as reports_module

    monkeypatch.setattr(
        reports_module,
        "evaluate_checkpoint",
        lambda *args, **kwargs: {"written": {}},
    )

    validate_run(config)
    assert seen == [str(best)], (
        "validate-only must score the run's own weights/best.pt when it exists; "
        f"it scored {seen}"
    )
