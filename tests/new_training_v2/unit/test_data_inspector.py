"""Unit tests: dataset inspector statistics."""

from __future__ import annotations

import json

import pytest

from new_training.data.dataset_inspector import inspect_dataset, summarize_for_log
from new_training.data.metadata import build_sample_index
from tests.new_training_v2 import synthetic_dataset, synthetic_dataset_no_manifest  # noqa: F401


def test_reports_all_sections_and_is_json_serialisable(synthetic_dataset) -> None:
    report = inspect_dataset(build_sample_index(synthetic_dataset), classes=("person", "cat"))

    assert json.loads(json.dumps(report)) == report
    assert report["totals"]["images"] == 12
    assert report["totals"]["objects"] == 12
    assert report["totals"]["background"] == 0
    assert report["totals"]["cameras"] == 3
    assert set(report["per_split"]) == {"train", "val", "test"}
    assert report["per_split"]["train"]["images"] == 7
    assert report["per_split"]["val"]["images"] == 3
    assert report["per_split"]["test"]["images"] == 2
    assert report["splits"]["empty"] == []
    assert report["splits"]["has_val"] is True
    assert report["camera_metadata"]["present"] is True
    assert report["camera_metadata"]["unknown_images"] == 0


def test_per_camera_and_per_class_counts_agree(synthetic_dataset) -> None:
    report = inspect_dataset(build_sample_index(synthetic_dataset), classes=("person", "cat"))

    per_camera = report["per_camera"]
    assert set(per_camera) == {"cam-a", "cam-b", "cam-c"}
    assert per_camera["cam-a"]["images"] == 6
    assert per_camera["cam-c"]["images"] == 2
    assert sum(camera["images"] for camera in per_camera.values()) == 12

    per_class = report["per_class"]
    assert per_class["person"]["objects"] + per_class["cat"]["objects"] == 12
    assert sum(per_class[name]["objects"] for name in ("person", "cat")) == 12

    for camera, counts in report["per_camera_class"].items():
        assert sum(counts.values()) == per_camera[camera]["objects"]


def test_object_size_histogram_uses_normalized_area_thresholds(synthetic_dataset) -> None:
    report = inspect_dataset(build_sample_index(synthetic_dataset), classes=("person", "cat"))
    histogram = report["size_histogram"]
    assert set(histogram) == {"small", "medium", "large"}
    assert sum(histogram.values()) == report["totals"]["objects"]
    assert histogram["large"] == 12


def test_background_counts_by_split_and_source(tmp_path) -> None:
    from tests.new_training_v2.plugin import _write_image
    import yaml

    root = tmp_path / "ds"
    rows = (
        ("p0", "train", "0 0.5 0.5 0.2 0.2\n", "frigate"),
        ("bg0", "train", "", "background"),
        ("bg1", "train", "", "frigate_fp"),
    )
    import json

    records = []
    for index, (sample_id, split, body, source) in enumerate(rows):
        image = root / "images" / split / f"{sample_id}.jpg"
        _write_image(image)
        image.write_bytes(f"unique-{sample_id}-{index}".encode() * 8)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split / f"{sample_id}.txt").write_text(body, encoding="utf-8")
        records.append(
            {
                "sample_id": sample_id,
                "image": f"{sample_id}.jpg",
                "camera": "cam-a",
                "timestamp": 1_700_000_000.0 + index,
                "split": split,
                "source": source,
            }
        )
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {"path": str(root), "train": "images/train", "names": {0: "person"}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n", encoding="utf-8"
    )
    report = inspect_dataset(build_sample_index(root), classes=("person",))
    assert report["background"]["total"] == 2
    assert report["background"]["by_split"] == {"train": 2, "val": 0, "test": 0}
    assert report["background"]["by_source"] == {"background": 1, "frigate_fp": 1}
    assert report["totals"]["background"] == 2
    assert report["splits"]["empty"] == ["val", "test"]
    assert report["splits"]["has_val"] is False


def test_empty_splits_detected_without_manifest(synthetic_dataset_no_manifest) -> None:
    report = inspect_dataset(build_sample_index(synthetic_dataset_no_manifest))
    assert report["splits"]["empty"] == ["test"]
    assert report["splits"]["present"] == ["train", "val"]
    assert report["camera_metadata"]["present"] is False
    assert report["per_camera"] == {"__unknown__": {"images": 6, "objects": 6, "background": 0, "splits": {"train": 3, "val": 3}, "classes": {"person": 6}}}


def test_classes_argument_extends_to_unexpected_labels(synthetic_dataset) -> None:
    report = inspect_dataset(build_sample_index(synthetic_dataset), classes=("person",))
    assert report["classes"] == ["person", "cat"]
    assert report["per_class"]["cat"]["objects"] > 0


def test_summarize_for_log_is_compact(synthetic_dataset) -> None:
    summary = summarize_for_log(
        inspect_dataset(build_sample_index(synthetic_dataset), classes=("person", "cat"))
    )
    assert summary == {
        "images": 12,
        "objects": 12,
        "background": 0,
        "cameras": 3,
        "split_images": {"train": 7, "val": 3, "test": 2},
        "empty_splits": [],
    }
