"""Unit tests: split leakage and coverage diagnostics.

The two required scenarios are the important ones: a shared *session* across
train/val must be an error, and a shared *camera* with distinct sessions must be
a warning whose message explains why camera sharing is legitimate here.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import yaml

from new_training.data.metadata import SESSION_BUCKET_SECONDS, build_sample_index
from new_training.data.split_validator import assert_no_leakage, validate_splits
from tests.new_training_v2 import synthetic_dataset, synthetic_dataset_no_manifest  # noqa: F401


def _make_dataset(root, rows, *, distinct_images: bool = True) -> "object":
    """rows: (sample_id, split, camera, timestamp, label_body).

    ``distinct_images`` writes per-sample image bytes. The shared
    ``synthetic_dataset`` fixture writes one solid colour for every image, which
    is byte-identical content — correct input for the leakage checks, useless for
    asserting a clean split.
    """
    from tests.new_training_v2.plugin import _write_image

    for index, (sample_id, split, _camera, _timestamp, body) in enumerate(rows):
        image = root / "images" / split / f"{sample_id}.jpg"
        if distinct_images:
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(f"jpeg-{sample_id}-{index}".encode() * 8)
        else:
            _write_image(image)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split / f"{sample_id}.txt").write_text(body, encoding="utf-8")
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "person", 1: "cat"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (root / "manifest.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_id": sample_id,
                    "image": f"{sample_id}.jpg",
                    "camera": camera,
                    "timestamp": timestamp,
                    "split": split,
                    "source": "frigate",
                },
                sort_keys=True,
            )
            for sample_id, split, camera, timestamp, _ in rows
        )
        + "\n",
        encoding="utf-8",
    )
    return build_sample_index(root)


def test_same_session_in_train_and_val_is_an_error(tmp_path) -> None:
    base = 1_700_000_000.0
    sample_set = _make_dataset(
        tmp_path / "ds",
        [
            ("a0", "train", "cam-a", base, "0 0.5 0.5 0.2 0.2\n"),
            ("a1", "train", "cam-a", base + 60, "0 0.5 0.5 0.2 0.2\n"),
            ("a2", "val", "cam-a", base + 120, "0 0.5 0.5 0.2 0.2\n"),
            ("a3", "train", "cam-b", base + 6 * 3600, "0 0.5 0.5 0.2 0.2\n"),
            ("b0", "val", "cam-b", base + 2 * 6 * 3600, "0 0.5 0.5 0.2 0.2\n"),
        ],
    )
    report = validate_splits(sample_set)
    codes = [finding["code"] for finding in report["errors"]]
    assert "session_leak" in codes
    assert report["ok"] is False

    leak = next(f for f in report["errors"] if f["code"] == "session_leak")
    assert leak["details"]["session"] == f"cam-a@{int(base // SESSION_BUCKET_SECONDS)}"
    assert "near-duplicates" in leak["message"]
    with pytest.raises(ValueError, match="session_leak"):
        assert_no_leakage(sample_set)


def test_same_camera_with_different_sessions_is_only_a_warning(tmp_path) -> None:
    base = 1_700_000_000.0
    sample_set = _make_dataset(
        tmp_path / "ds",
        [
            ("a0", "train", "cam-a", base, "0 0.5 0.5 0.2 0.2\n"),
            ("a1", "val", "cam-a", base + 3 * 6 * 3600, "0 0.5 0.5 0.2 0.2\n"),
            ("a2", "train", "cam-b", base, "0 0.5 0.5 0.2 0.2\n"),
            ("b0", "val", "cam-b", base + 3 * 6 * 3600, "0 0.5 0.5 0.2 0.2\n"),
        ],
    )
    report = validate_splits(sample_set)
    assert report["ok"] is True
    assert report["errors"] == []
    assert [f["code"] for f in report["warnings"]].count("camera_in_all_splits") == 1

    warning = next(f for f in report["warnings"] if f["code"] == "camera_in_all_splits")
    assert warning["severity"] == "warning"
    assert warning["details"]["cameras"] == ["cam-a", "cam-b"]
    assert "region crop" in warning["message"]
    assert "not leakage" in warning["message"]
    assert "Session-level overlap" in warning["message"]
    assert assert_no_leakage(sample_set)["ok"] is True


def test_duplicate_sample_id_across_splits_is_an_error(synthetic_dataset) -> None:
    sample_set = build_sample_index(synthetic_dataset)
    samples = sample_set.all()
    val_sample = next(s for s in samples if s.split == "val")
    train_sample = next(s for s in samples if s.split == "train")
    duplicated = replace(val_sample, sample_id=train_sample.sample_id)
    patched = type(sample_set)(samples=[*samples, duplicated])
    report = validate_splits(patched)
    codes = [finding["code"] for finding in report["errors"]]
    assert "duplicate_sample_id" in codes


def test_identical_content_across_splits_is_an_error(tmp_path) -> None:
    sample_set = _make_dataset(
        tmp_path / "ds",
        [
            ("a0", "train", "cam-a", 1_700_000_000.0, "0 0.5 0.5 0.2 0.2\n"),
            ("a1", "val", "cam-a", 1_700_000_000.0 + 3 * 6 * 3600, "0 0.5 0.5 0.2 0.2\n"),
        ],
        distinct_images=False,
    )
    report = validate_splits(sample_set)
    assert "duplicate_content" in [f["code"] for f in report["errors"]]
    finding = next(f for f in report["errors"] if f["code"] == "duplicate_content")
    assert finding["details"]["method"] == "image size + prefix sha256"
    assert finding["details"]["groups"][0]["sample_ids"] == ["a0", "a1"]
    assert finding["details"]["groups"][0]["labels_match"] is True


def test_deep_identity_uses_image_bytes(tmp_path) -> None:
    sample_set = _make_dataset(
        tmp_path / "ds",
        [
            ("a0", "train", "cam-a", 1_700_000_000.0, "0 0.5 0.5 0.2 0.2\n"),
            ("a1", "val", "cam-a", 1_700_000_000.0 + 3 * 6 * 3600, "0 0.5 0.5 0.2 0.2\n"),
        ],
        distinct_images=False,
    )
    report = validate_splits(sample_set, deep=True)
    finding = next(f for f in report["errors"] if f["code"] == "duplicate_content")
    assert finding["details"]["method"] == "sha256(image bytes)"
    assert report["summary"]["deep_identity"] is True


def test_distinct_images_with_same_labels_are_not_duplicates(tmp_path) -> None:
    sample_set = _make_dataset(
        tmp_path / "ds",
        [
            ("a0", "train", "cam-a", 1_700_000_000.0, "0 0.5 0.5 0.2 0.2\n"),
            ("a1", "val", "cam-a", 1_700_000_000.0 + 3 * 6 * 3600, "0 0.5 0.5 0.2 0.2\n"),
        ],
    )
    report = validate_splits(sample_set)
    assert "duplicate_content" not in [f["code"] for f in report["errors"]]


def test_negative_outside_train_is_an_error(tmp_path) -> None:
    sample_set = _make_dataset(
        tmp_path / "ds",
        [
            ("a0", "train", "cam-a", 1_700_000_000.0, "0 0.5 0.5 0.2 0.2\n"),
            ("a1", "val", "cam-a", 1_700_000_000.0 + 3 * 6 * 3600, ""),
        ],
    )
    report = validate_splits(sample_set)
    codes = [f["code"] for f in report["errors"]]
    assert "negative_outside_train" in codes


def test_class_missing_in_train_and_holdout_cameras(tmp_path) -> None:
    sample_set = _make_dataset(
        tmp_path / "ds",
        [
            ("a0", "train", "cam-a", 1_700_000_000.0, "0 0.5 0.5 0.2 0.2\n"),
            ("b0", "val", "cam-z", 1_700_000_000.0, "1 0.5 0.5 0.2 0.2\n"),
        ],
    )
    report = validate_splits(sample_set)
    assert report["ok"] is True
    codes = {f["code"] for f in report["warnings"]}
    assert "class_missing_in_train" in codes
    assert report["holdout_candidates"] == ["cam-z"]
    holdout = next(f for f in report["warnings"] if f["code"] == "camera_holdout")
    assert holdout["details"]["samples"] == {"cam-z": 1}


def test_empty_split_warning_and_report_shape(synthetic_dataset_no_manifest) -> None:
    report = validate_splits(build_sample_index(synthetic_dataset_no_manifest))
    assert "empty_split" in {f["code"] for f in report["warnings"]}
    assert report["summary"]["per_split"]["test"] == 0
    assert report["summary"]["cameras"] == []
    assert json.loads(json.dumps(report)) == report


def test_shared_fixture_is_flagged_for_solid_images_and_clustered_sessions(
    synthetic_dataset,
) -> None:
    """The shared fixture writes one solid colour for every image and 1h-apart
    timestamps, so it *is* leaky: this asserts the detector fires on real input
    rather than only on hand-built cases."""
    report = validate_splits(build_sample_index(synthetic_dataset))
    codes = {finding["code"] for finding in report["errors"]}
    assert "duplicate_content" in codes
    assert "session_leak" in codes
    assert report["ok"] is False
    assert "camera_in_all_splits" in {f["code"] for f in report["warnings"]}


def test_clean_dataset_with_distinct_images_and_spaced_sessions_has_no_errors(
    tmp_path,
) -> None:
    day = 24 * 3600
    sample_set = _make_dataset(
        tmp_path / "ds",
        [
            ("a0", "train", "cam-a", 1_700_000_000.0, "0 0.5 0.5 0.2 0.2\n"),
            ("a1", "train", "cam-a", 1_700_000_000.0 + day, "1 0.5 0.5 0.2 0.2\n"),
            ("a2", "train", "cam-b", 1_700_000_000.0, "0 0.5 0.5 0.2 0.2\n"),
            ("v0", "val", "cam-a", 1_700_000_000.0 + 2 * day, "0 0.5 0.5 0.2 0.2\n"),
            ("v1", "val", "cam-b", 1_700_000_000.0 + 2 * day, "1 0.5 0.5 0.2 0.2\n"),
        ],
    )
    report = validate_splits(sample_set)
    assert report["errors"] == []
    assert report["ok"] is True
    assert report["holdout_candidates"] == []
    assert "camera_in_all_splits" in {f["code"] for f in report["warnings"]}
    assert assert_no_leakage(sample_set)["ok"] is True
