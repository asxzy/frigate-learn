"""A run with nothing to validate must refuse, not complete with zero metrics.

`best.pt` is whichever epoch scored highest, early stopping reads the fitness, and
the deployment gate compares the run's metrics against the baseline. All three
read validation. An empty validation split makes the validator return
``{"skipped": True}``, which the trainer projects onto zeros — so the run
completes, writes a ``best.pt`` chosen arbitrarily among epochs that all scored
``0.0``, and reports ``status: completed`` with no metrics.

That is the silent pass the repository forbids ("a missing measurement fails
loudly, never passes silently"), and it was reachable: probed with a train-only
dataset before the guard existed, the run completed and produced a deployable-
looking checkpoint.

These tests assert the refusal, and that the refusal is specific — a run with a
populated validation split must still proceed, or the guard would be a
prohibition on training rather than on training blindly.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

pytestmark = pytest.mark.slow

TIMEOUT_S = 1800


def _build_dataset(base: Path, *, val_count: int) -> Path:
    from PIL import Image

    root = base / "datasets" / "v001"
    plan = {"train": 6, "val": val_count}
    for split_index, (split, count) in enumerate(plan.items()):
        directory = root / "images" / split
        directory.mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for index in range(count):
            colour = (32 + index * 4, 64 + split_index * 40, 96 + index * 2)
            Image.new("RGB", (320, 240), colour).save(directory / f"{split}{index}.jpg")
            (root / "labels" / split / f"{split}{index}.txt").write_text(
                f"{index % 2} {0.3 + 0.04 * index:.4f} 0.5 0.2 0.2\n", encoding="utf-8"
            )
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "person", 1: "cat"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return root


def _run(base: Path, dataset: Path):
    from frigate_learn.config import build_config
    from new_training.config import resolve_training_config
    from new_training.engine.pipeline import train_run

    app = build_config(
        {
            "classes": ["person", "cat"],
            "data": {"root": str(dataset.parents[1])},
            "training": {
                "model": "yolov8n",
                "epochs": 1,
                "image_size": 160,
                "batch": 2,
                "label_space": "subset",
                "device": "cpu",
            },
        },
        dataset.parents[1],
    )
    config = resolve_training_config(
        app,
        model="yolov8n",
        dataset_version=dataset.name,
        epochs=1,
        imgsz=160,
        batch=2,
        device="cpu",
    )
    config.run_dir = base / "runs" / "run"
    config.project = base / "runs"
    return train_run(
        config,
        dataset_yaml=yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8")),
    )


def test_an_empty_validation_split_is_refused(tmp_path):
    from new_training.engine.trainer import TrainerError

    dataset = _build_dataset(tmp_path, val_count=0)
    with pytest.raises(TrainerError) as caught:
        _run(tmp_path, dataset)
    message = str(caught.value)
    assert "validation split is empty" in message, (
        f"the refusal did not name the cause: {message!r}"
    )
    assert "best.pt" in message, (
        "the refusal should say what becomes meaningless, otherwise the operator "
        f"cannot tell why it matters: {message!r}"
    )


def test_a_populated_validation_split_still_runs(tmp_path):
    """The guard must reject blindness, not training."""
    dataset = _build_dataset(tmp_path, val_count=4)
    result = _run(tmp_path, dataset)
    assert Path(result.weights_path).is_file(), (
        "a normal run with a populated val split was refused; the guard is too broad"
    )
