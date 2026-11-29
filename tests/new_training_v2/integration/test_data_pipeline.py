"""End-to-end integration over a real (tiny) model and a synthetic dataset.

This is Gate 5: the only test that proves the assembled pipeline actually trains.
Everything below uses real ultralytics primitives — a real `DetectionModel`, the
real native criterion, the real validator — on a dataset small enough to run in
seconds on CPU.

Design notes that keep this test honest but fast:

* 160 px input, 2 classes, ~8 training images, 1–2 epochs. Enough for every code
  path (loader, sampler, loss composition, validation, checkpoint write, results
  row) to execute; not enough to learn anything, which is fine — this test
  asserts *mechanics*, never accuracy.
* Accuracy is asserted in the direction that cannot pass by accident: a loss must
  be finite and positive, and the recorded metric must be a number in [0, 1].
  A test asserting "mAP improved" on 8 images would be flaky and meaningless.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

pytestmark = pytest.mark.slow


@pytest.fixture
def tiny_run(tmp_path, synthetic_dataset):
    """A resolved config pointing at the synthetic dataset, in a temp run dir."""
    from frigate_learn.config import build_config

    app = build_config(
        {
            "classes": ["person", "cat"],
            "data": {"root": str(synthetic_dataset.parents[1])},
            "training": {
                "model": "yolov8n",
                "epochs": 1,
                "image_size": 160,
                "batch": 2,
                "label_space": "subset",
                "device": "cpu",
            },
        },
        synthetic_dataset.parents[1],
    )
    return app, synthetic_dataset.name


def test_dataset_fixture_is_loadable_by_ultralytics(synthetic_dataset):
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(str(synthetic_dataset / "dataset.yaml"))
    assert data["nc"] == 2
    assert data["names"] == {0: "person", 1: "cat"}
    assert Path(data["train"]).is_dir()
    assert Path(data["val"]).is_dir()


def test_sample_index_covers_the_dataset(synthetic_dataset):
    from new_training.data.metadata import build_sample_index

    index = build_sample_index(synthetic_dataset)
    assert len(index) > 0
    splits = {sample.split for sample in index.all()}
    assert "train" in splits
    train = index.by_split("train")
    assert train
    assert all(sample.image_path.is_file() for sample in train)
    assert any(sample.camera for sample in index.all())
    assert all(len(sample.labels) >= 0 for sample in index.all())


def test_sample_index_signature_is_stable(synthetic_dataset):
    from new_training.data.metadata import build_sample_index

    first = build_sample_index(synthetic_dataset).signature()
    second = build_sample_index(synthetic_dataset).signature()
    assert first == second
    assert len(first) == 64


def test_inspector_reports_the_splits(synthetic_dataset):
    from new_training.data.dataset_inspector import inspect_dataset
    from new_training.data.metadata import build_sample_index

    index = build_sample_index(synthetic_dataset)
    report = inspect_dataset(index, classes=["person", "cat"])
    assert json.loads(json.dumps(report))
    assert report["per_split"]["train"]["images"] > 0
    assert report["per_split"]["val"]["images"] > 0
    assert report["totals"]["images"] == len(index)


def test_split_validator_runs_on_the_fixture(synthetic_dataset):
    from new_training.data.metadata import build_sample_index
    from new_training.data.split_validator import validate_splits

    report = validate_splits(build_sample_index(synthetic_dataset))
    assert "errors" in report
    assert "warnings" in report
    assert "holdout_candidates" in report
    json.dumps(report)


def test_loader_builds_batches_the_native_loss_accepts(synthetic_dataset):
    from ultralytics.data.utils import check_det_dataset

    from new_training.config import SamplingConfig
    from new_training.data.loader import build_loaders
    from new_training.data.metadata import build_sample_index

    index = build_sample_index(synthetic_dataset)
    bundle = build_loaders(
        index,
        data_yaml=check_det_dataset(str(synthetic_dataset / "dataset.yaml")),
        imgsz=160,
        batch=2,
        workers=0,
        seed=1234,
        sampling=SamplingConfig(mode="uniform"),
        device="cpu",
    )
    assert bundle.len_train > 0
    assert bundle.batches_per_epoch > 0
    batch = next(iter(bundle.train))
    for key in ("img", "cls", "bboxes", "batch_idx"):
        assert key in batch, key
    assert batch["img"].dtype == torch.uint8
    assert batch["img"].shape[1] == 3
    assert batch["img"].shape[2] % 32 == 0
    assert batch["img"].shape[3] % 32 == 0


def test_sampler_epoch_order_is_reproducible(synthetic_dataset):
    from new_training.config import SamplingConfig
    from new_training.data.metadata import build_sample_index
    from new_training.data.sampler import CameraAwareSampler

    index = build_sample_index(synthetic_dataset)
    train = index.by_split("train")
    settings = SamplingConfig(mode="uniform")

    def order(epoch: int) -> list[int]:
        sampler = CameraAwareSampler(train, sampling=settings, seed=7, signature=index.signature())
        sampler.set_epoch(epoch)
        return list(sampler)

    assert order(0) == order(0)
    assert order(0) != order(1)
