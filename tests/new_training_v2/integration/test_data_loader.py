"""Integration tests: loader construction over a real YOLODataset.

These need torch/ultralytics (the ``ml`` extra) and are skipped cleanly without
them, matching the repo convention. They verify the two things that cannot be
argued on paper: that ``YOLODataset`` accepts our explicit path list with labels
found beside the images, and that our sampler's indices address the same samples
the dataset serves.
"""

from __future__ import annotations

import json

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from pathlib import Path

from new_training.config import SamplingConfig
from new_training.data.loader import build_loaders
from new_training.data.metadata import build_sample_index
from tests.new_training_v2 import synthetic_dataset, synthetic_dataset_no_manifest  # noqa: F401


def _write_real_dataset(root: Path, *, cameras=("cam-a", "cam-b"), per_split=4) -> Path:
    """A tiny but *real* dataset: decodable JPEGs with distinct content."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(7)
    records = []
    for camera in cameras:
        for split in ("train", "val"):
            for offset in range(per_split):
                sample_id = f"{camera}-{split}-{offset}"
                image = root / "images" / split / f"{sample_id}.jpg"
                image.parent.mkdir(parents=True, exist_ok=True)
                pixels = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(image)
                label = root / "labels" / split / f"{sample_id}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text(
                    f"{offset % 2} 0.5 0.5 {0.2 + 0.05 * offset:.3f} 0.2\n", encoding="utf-8"
                )
                records.append(
                    {
                        "sample_id": sample_id,
                        "image": image.name,
                        "camera": camera,
                        "timestamp": 1_700_000_000.0 + len(records) * 86_400,
                        "split": split,
                        "source": "frigate",
                    }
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
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n", encoding="utf-8"
    )
    return root


def _data_yaml(root: Path) -> dict:
    return yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))


def _sampling(**kwargs) -> SamplingConfig:
    base = {"mode": "camera_balanced", "max_camera_share": 0.75, "class_power": 0.5}
    base.update(kwargs)
    config = SamplingConfig(**base)
    config.validate()
    return config


def test_build_loaders_yields_batches_from_explicit_paths(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    index = build_sample_index(root)

    bundle = build_loaders(
        index,
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=4,
        workers=0,
        seed=11,
        sampling=_sampling(),
    )

    assert bundle.len_train == len(index.by_split("train"))
    assert bundle.len_val == len(index.by_split("val"))
    assert bundle.batches_per_epoch == (bundle.len_train + 3) // 4
    assert bundle.sampling_report["mode_used"] == "camera_balanced"
    assert bundle.sampling_report["effective_epoch_length"] == bundle.len_train

    batch = next(iter(bundle.train))
    assert set(batch) >= {"img", "cls", "bboxes", "batch_idx"}
    assert batch["img"].shape == (4, 3, 64, 64)
    assert batch["img"].dtype == torch.uint8
    assert batch["cls"].shape[1] == 1
    assert batch["bboxes"].shape[1] == 4
    assert batch["batch_idx"].max() <= 3


def test_dataset_order_matches_sampler_indices(tmp_path: Path) -> None:
    """The sampler's indices must address the dataset's own (sorted) order."""
    root = _write_real_dataset(tmp_path / "ds")
    index = build_sample_index(root)
    bundle = build_loaders(
        index,
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=2,
        workers=0,
        seed=3,
        sampling=_sampling(),
    )

    dataset = bundle.train_dataset
    assert [Path(p).name for p in dataset.im_files] == [
        Path(p).name for p in bundle.report.train_paths
    ]

    sampler = bundle.train.sampler
    sampler.set_epoch(0)
    order = list(sampler)
    first_item = dataset[order[0]]
    expected = Path(bundle.report.train_paths[order[0]]).name
    assert Path(first_item["im_file"]).name == expected


def test_labels_found_next_to_images(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    index = build_sample_index(root)
    bundle = build_loaders(
        index,
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=1,
        workers=0,
        seed=1,
        sampling=_sampling(),
    )
    dataset = bundle.train_dataset
    for label in dataset.labels:
        assert Path(label["im_file"]).parent.parent.name == "images"
        assert len(label["bboxes"]) >= 1
        assert Path(label["im_file"]).stem in {
            Path(p).stem for p in bundle.report.train_paths
        }


def test_val_loader_has_no_augmentation_and_is_sequential(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    index = build_sample_index(root)
    bundle = build_loaders(
        index,
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=2,
        workers=0,
        seed=1,
        sampling=_sampling(),
    )

    assert bundle.val is not None
    val_dataset = bundle.val.dataset
    assert val_dataset.augment is False
    assert type(bundle.val.sampler).__name__ == "SequentialSampler"
    assert len(bundle.val.sampler) == bundle.len_val

    val_batch = next(iter(bundle.val))
    assert val_batch["img"].shape[1:] == (3, 64, 64)

    train_dataset = bundle.train_dataset
    assert train_dataset.augment is True


def test_epoch_order_is_reproducible_across_builds(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    index = build_sample_index(root)
    kwargs = dict(
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=2,
        workers=0,
        seed=21,
        sampling=_sampling(),
    )
    first = build_loaders(index, **kwargs)
    second = build_loaders(index, **kwargs)

    first.set_epoch(3)
    second.set_epoch(3)
    assert list(first.train.sampler) == list(second.train.sampler)

    names_first = [Path(batch["im_file"][0]).name for batch in first.train]
    names_second = [Path(batch["im_file"][0]).name for batch in second.train]
    assert names_first == names_second


def test_set_epoch_changes_the_order(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    index = build_sample_index(root)
    bundle = build_loaders(
        index,
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=2,
        workers=0,
        seed=5,
        sampling=_sampling(),
    )
    bundle.set_epoch(0)
    first = list(bundle.train.sampler)
    bundle.set_epoch(1)
    second = list(bundle.train.sampler)
    assert first != second


def test_empty_val_split_returns_none_loader(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    for path in (root / "images" / "val").iterdir():
        path.unlink()
    for path in (root / "labels" / "val").iterdir():
        path.unlink()
    index = build_sample_index(root)
    assert index.by_split("val") == []

    bundle = build_loaders(
        index,
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=2,
        workers=0,
        seed=1,
        sampling=_sampling(mode="class_balanced"),
    )
    assert bundle.val is None
    assert bundle.len_val == 0
    assert bundle.len_train == 8
    bundle.set_epoch(2)


def test_empty_train_split_raises(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    for path in (root / "images" / "train").iterdir():
        path.unlink()
    index = build_sample_index(root)
    with pytest.raises(ValueError, match="train split is empty"):
        build_loaders(
            index,
            data_yaml=_data_yaml(root),
            imgsz=64,
            batch=2,
            workers=0,
            seed=1,
            sampling=_sampling(),
        )


def test_augment_hyp_dict_is_applied(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    index = build_sample_index(root)
    bundle = build_loaders(
        index,
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=2,
        workers=0,
        seed=1,
        sampling=_sampling(),
        augment_hyp={"mosaic": 0.0, "fliplr": 0.0, "hsv_v": 0.0},
    )
    hyp = bundle.train_dataset.transforms
    assert hyp is not None
    assert bundle.train_dataset.augment is True


def test_workers_gt_zero_produces_equivalent_batches(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    index = build_sample_index(root)
    base_kwargs = dict(
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=2,
        seed=31,
        sampling=_sampling(),
    )
    in_process = build_loaders(index, workers=0, **base_kwargs)
    with_workers = build_loaders(index, workers=2, **base_kwargs)

    in_process.set_epoch(1)
    with_workers.set_epoch(1)
    assert list(in_process.train.sampler) == list(with_workers.train.sampler)

    names_in_process = [Path(b["im_file"][0]).name for b in in_process.train]
    names_with_workers = [Path(b["im_file"][0]).name for b in with_workers.train]
    assert names_in_process == names_with_workers


def test_sampling_report_is_json_serialisable(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    index = build_sample_index(root)
    bundle = build_loaders(
        index,
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=2,
        workers=0,
        seed=1,
        sampling=_sampling(),
    )
    assert json.loads(json.dumps(bundle.sampling_report)) == bundle.sampling_report
    assert json.loads(json.dumps(bundle.report.sampling)) == bundle.report.sampling


def test_replay_samples_reach_the_loader(tmp_path: Path) -> None:
    root = _write_real_dataset(tmp_path / "ds")
    replay_root = _write_real_dataset(tmp_path / "replay", cameras=("replay-cam",), per_split=2)
    for path in (replay_root / "images" / "val").iterdir():
        path.unlink()
    index = build_sample_index(root, replay_dir=replay_root, replay_ratio=0.3)

    bundle = build_loaders(
        index,
        data_yaml=_data_yaml(root),
        imgsz=64,
        batch=2,
        workers=0,
        seed=1,
        sampling=_sampling(),
    )
    replay_paths = {
        Path(sample.image_path).name
        for sample in index.all()
        if sample.source == "replay"
    }
    assert replay_paths
    assert replay_paths <= {Path(p).name for p in bundle.report.train_paths}
    assert bundle.len_train == len(index.by_split("train"))

    names = {Path(name).name for batch in bundle.train for name in batch["im_file"]}
    assert names & replay_paths
