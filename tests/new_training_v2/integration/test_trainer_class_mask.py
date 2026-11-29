"""The trainer must actually apply the ``coco80`` class mask, not just build one.

`compatibility/test_mask_parity.py` proves the masked loss is bit-identical to
the legacy implementation. That is necessary but not sufficient, and the
distinction is exactly the failure this pipeline already shipped once (EXP-015):
a correct masking routine that nothing invokes protects nothing. A test at the
loss level passes whether or not the trainer ever passes a mask to it.

So these tests assert at the trainer boundary:

* a ``coco80`` run builds a mask and records it in the event log;
* a ``subset`` run builds none, because its head was already built at the
  dataset's own ``nc`` and a mask there would be a no-op;
* the deployed ``coco80`` checkpoint keeps its 80-class head, which is the
  property the mask exists to protect.

The observable is the run log rather than trainer internals on purpose. The log
is what an operator reads three weeks later when a model has stopped detecting
something, and asserting on it means the recorded fact is the tested fact.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

pytestmark = pytest.mark.slow

TIMEOUT_S = 1800


def _class_space_events(run_dir: Path) -> list[dict]:
    path = run_dir / "logs" / "events.jsonl"
    assert path.exists(), f"no event log at {path}; the run recorded nothing"
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload.get("kind") == "class_space":
            events.append(payload)
    return events


def _run(tmp_path: Path, dataset: Path, label_space: str, names: dict):
    import yaml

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
                "label_space": label_space,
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
    config.run_dir = tmp_path / "runs" / label_space
    config.project = tmp_path / "runs"
    dataset_yaml = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))
    dataset_yaml["names"] = names
    result = train_run(config, dataset_yaml=dataset_yaml)
    return result, Path(result.output_dir)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """A leakage-clean 2-class dataset, reusing the Gate 5 builder.

    The shared ``synthetic_dataset`` fixture deliberately contains cross-split
    duplicate images and same-session leaks (it exists to test the validator), so
    it cannot be fed to a real run.
    """
    from tests.new_training_v2.integration.test_train_run import _build_dataset

    return _build_dataset(tmp_path)


def test_coco80_run_applies_and_records_a_mask(tmp_path, dataset):
    from frigate_learn.classes import COCO_80, coco_index

    names = {index: name for index, name in enumerate(COCO_80)}
    result, run_dir = _run(tmp_path, dataset, "coco80", names)

    events = _class_space_events(run_dir)
    assert len(events) == 1, f"expected exactly one class_space event, got {events}"
    payload = events[0]
    assert payload["enabled"] is True, (
        "a coco80 run recorded no mask; the head is 80 wide and the configured "
        "classes are 2, so an unmasked run trains the model that a bus is not a bus"
    )
    expected = sorted({coco_index("person"), coco_index("cat")})
    assert payload["indices"] == expected, (
        f"masked the wrong columns: {payload['indices']} != {expected}"
    )
    assert payload["trainable"] == 2
    assert payload["frozen_classes"] == 78

    checkpoint = torch.load(result.weights_path, map_location="cpu", weights_only=False)
    assert int(checkpoint["model"].nc) == 80, (
        "the deployed coco80 checkpoint lost its 80-class head; masking exists "
        "precisely so the head can stay wide while only 2 columns learn"
    )


def test_subset_run_applies_no_mask(tmp_path, dataset):
    result, run_dir = _run(tmp_path, dataset, "subset", {0: "person", 1: "cat"})

    events = _class_space_events(run_dir)
    assert len(events) == 1, f"expected exactly one class_space event, got {events}"
    assert events[0]["enabled"] is False, (
        "a subset run recorded an enabled mask; the head was built at nc=2 so "
        "every column is trainable and a mask would be a no-op that falsely "
        "suggests the coco80 path was exercised"
    )

    checkpoint = torch.load(result.weights_path, map_location="cpu", weights_only=False)
    assert int(checkpoint["model"].nc) == 2, (
        "a subset run must build a head at the dataset's own nc"
    )
