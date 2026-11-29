"""Unit tests: dataset metadata index.

Everything here is pure Python; no torch/ultralytics import happens in the
module under test, which these tests assert implicitly by importing it directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from new_training.data.metadata import (
    SESSION_BUCKET_SECONDS,
    build_sample_index,
    dataset_dir_for,
    label_path_for,
    read_dataset_yaml,
    sample_size_bucket,
    session_for,
    size_bucket,
)


def _write_dataset(
    root: Path,
    *,
    manifest: list[dict] | None,
    labels: dict[tuple[str, str], str],
    names: dict[int, str] | None = None,
) -> Path:
    names = names or {0: "person", 1: "cat"}
    for (split, sample_id), body in labels.items():
        image = root / "images" / split / f"{sample_id}.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"jpeg-bytes-" + sample_id.encode())
        label = root / "labels" / split / f"{sample_id}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(body, encoding="utf-8")
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    if manifest is not None:
        (root / "manifest.jsonl").write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in manifest) + "\n",
            encoding="utf-8",
        )
    return root


def test_builds_labels_areas_session_and_split(tmp_path: Path) -> None:
    manifest = [
        {
            "sample_id": "a0",
            "image": "a0.jpg",
            "camera": "cam-a",
            "timestamp": 1_700_000_100.0,
            "split": "train",
            "source": "frigate",
        },
        {
            "sample_id": "b0",
            "image": "b0.jpg",
            "camera": "cam-b",
            "timestamp": 1_700_100_000.0,
            "split": "val",
            "source": "frigate",
        },
    ]
    labels = {
        ("train", "a0"): "0 0.5 0.5 0.2 0.4\n1 0.5 0.5 0.1 0.1\n",
        ("val", "b0"): "1 0.5 0.5 0.5 0.5\n",
    }
    root = _write_dataset(tmp_path / "v1", manifest=manifest, labels=labels)

    index = build_sample_index(root)
    by_id = {sample.sample_id: sample for sample in index.all()}

    assert set(by_id) == {"a0", "b0"}
    assert by_id["a0"].labels == ("person", "cat")
    assert by_id["a0"].box_areas == pytest.approx((0.2 * 0.4, 0.1 * 0.1))
    assert by_id["a0"].camera == "cam-a"
    assert by_id["a0"].timestamp == pytest.approx(1_700_000_100.0)
    assert by_id["a0"].session == f"cam-a@{int(1_700_000_100.0 // SESSION_BUCKET_SECONDS)}"
    assert by_id["a0"].split == "train"
    assert by_id["b0"].split == "val"
    assert by_id["b0"].labels == ("cat",)
    assert index.signature() == build_sample_index(root).signature()


def test_manifest_absent_falls_back_to_walking_split_dirs(tmp_path: Path) -> None:
    root = _write_dataset(
        tmp_path / "v2",
        manifest=None,
        labels={("train", "s0"): "0 0.5 0.5 0.2 0.2\n", ("train", "s1"): ""},
    )
    index = build_sample_index(root)
    samples = index.all()
    assert [s.sample_id for s in samples] == ["s0", "s1"]
    assert all(s.camera is None for s in samples)
    assert all(s.timestamp is None for s in samples)
    assert all(s.session is None for s in samples)
    assert all(s.split == "train" for s in samples)
    assert len(index.by_split("val")) == 0


def test_background_sample_has_no_objects(tmp_path: Path) -> None:
    root = _write_dataset(
        tmp_path / "v3",
        manifest=[
            {
                "sample_id": "bg",
                "image": "bg.jpg",
                "camera": "cam-a",
                "timestamp": 1_700_000_000.0,
                "split": "train",
                "source": "background",
            }
        ],
        labels={("train", "bg"): ""},
    )
    index = build_sample_index(root)
    (sample,) = index.all()
    assert sample.has_objects is False
    assert sample.labels == ()
    assert sample.box_areas == ()
    assert sample.source == "background"


def test_missing_label_file_is_a_negative_not_an_error(tmp_path: Path) -> None:
    root = _write_dataset(tmp_path / "v4", manifest=None, labels={("train", "s0"): ""})
    (root / "labels" / "train" / "s0.txt").unlink()
    index = build_sample_index(root)
    (sample,) = index.all()
    assert sample.has_objects is False


def test_manifest_split_wins_over_directory(tmp_path: Path) -> None:
    root = _write_dataset(
        tmp_path / "v5",
        manifest=[
            {
                "sample_id": "s0",
                "image": "s0.jpg",
                "camera": "cam-a",
                "timestamp": 1.0,
                "split": "val",
                "source": "frigate",
            }
        ],
        labels={("train", "s0"): "0 0.5 0.5 0.2 0.2\n"},
    )
    index = build_sample_index(root)
    (sample,) = index.all()
    assert sample.split == "val"


def test_malformed_label_lines_are_skipped(tmp_path: Path) -> None:
    root = _write_dataset(
        tmp_path / "v6",
        manifest=None,
        labels={("train", "s0"): "0 0.5 0.5 0.2 0.2\nnot a label\n9 0.5 0.5 0.1 0.1\n"},
    )
    index = build_sample_index(root)
    (sample,) = index.all()
    assert sample.labels == ("person",)


def test_split_txt_file_lists_are_followed(tmp_path: Path) -> None:
    root = _write_dataset(
        tmp_path / "v7", manifest=None, labels={("train", "s0"): "0 0.5 0.5 0.2 0.2\n"}
    )
    (root / "images" / "train" / "extra.jpg").write_bytes(b"extra")
    (root / "train.txt").write_text("images/train/s0.jpg\n", encoding="utf-8")
    spec = read_dataset_yaml(root / "dataset.yaml")
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "train.txt",
                "val": "images/val",
                "names": {0: "person", 1: "cat"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    index = build_sample_index(root)
    assert [s.sample_id for s in index.all()] == ["s0"]
    assert spec.names == ("person", "cat")


def test_dataset_yaml_names_accepts_list(tmp_path: Path) -> None:
    root = tmp_path / "v8"
    root.mkdir()
    path = root / "dataset.yaml"
    path.write_text(
        yaml.safe_dump({"path": str(root), "train": "images/train", "names": ["cat", "dog"]}),
        encoding="utf-8",
    )
    spec = read_dataset_yaml(path)
    assert spec.names == ("cat", "dog")
    assert spec.num_classes == 2


def test_missing_dataset_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_sample_index(tmp_path / "nope")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        build_sample_index(empty)


def test_dataset_dir_for_resolves_known_layouts(tmp_path: Path) -> None:
    canonical = tmp_path / "data" / "datasets" / "v9"
    canonical.mkdir(parents=True)
    assert dataset_dir_for(tmp_path, "v9") == canonical
    assert dataset_dir_for(tmp_path, str(canonical)) == canonical
    assert dataset_dir_for(tmp_path, "absent") == tmp_path / "data" / "datasets" / "absent"


def test_label_path_for_mirrors_ultralytics_layout() -> None:
    image = Path("/d/v/images/train/abc.jpg")
    assert label_path_for(image) == Path("/d/v/labels/train/abc.txt")


def test_size_buckets_and_session_helpers() -> None:
    assert size_bucket(0.001) == "small"
    assert size_bucket(0.0025) == "medium"
    assert size_bucket(0.02) == "medium"
    assert size_bucket(0.0201) == "large"
    assert session_for(None, 1.0) is None
    assert session_for("cam-a", None) is None
    assert session_for("cam-a", 0.0) == "cam-a@0"
    assert session_for("cam-a", SESSION_BUCKET_SECONDS) == "cam-a@1"


def test_sample_size_bucket_uses_mean_area(tmp_path: Path) -> None:
    root = _write_dataset(
        tmp_path / "v10",
        manifest=None,
        labels={("train", "s0"): "0 0.5 0.5 0.05 0.05\n1 0.5 0.5 0.6 0.6\n"},
    )
    (sample,) = build_sample_index(root).all()
    assert sample_size_bucket(sample) == "large"


def test_replay_ratio_without_dir_raises(tmp_path: Path) -> None:
    root = _write_dataset(
        tmp_path / "v11", manifest=None, labels={("train", "s0"): "0 0.5 0.5 0.2 0.2\n"}
    )
    with pytest.raises(ValueError, match="replay_ratio > 0 requires replay_dir"):
        build_sample_index(root, replay_ratio=0.3)


def test_duplicate_ids_within_a_split_are_dropped(tmp_path: Path) -> None:
    root = _write_dataset(
        tmp_path / "v12",
        manifest=[
            {
                "sample_id": "s0",
                "image": "s0.jpg",
                "camera": "cam-a",
                "timestamp": 1.0,
                "split": "train",
                "source": "frigate",
            },
            {
                "sample_id": "s0",
                "image": "s0.jpg",
                "camera": "cam-a",
                "timestamp": 2.0,
                "split": "train",
                "source": "frigate",
            },
        ],
        labels={("train", "s0"): "0 0.5 0.5 0.2 0.2\n"},
    )
    index = build_sample_index(root)
    assert len(index.all()) == 1
