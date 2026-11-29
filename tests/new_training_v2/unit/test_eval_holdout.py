"""Unit tests for ``evaluation/holdout`` (leave-one-camera-out)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from new_training.evaluation.holdout import (
    FULL_DATA,
    LEAVE_ONE_CAMERA_OUT,
    MODE_DESCRIPTIONS,
    SPLIT_EVALUATION,
    evaluate_holdout,
    materialize_holdout,
    mode_summary,
    select_holdout,
    to_markdown,
)
from new_training.interfaces import SampleMeta, SampleSet

SPLITS = ("train", "val", "test")


def sample(sample_id, camera, split="train", label="person"):
    return SampleMeta(
        sample_id=sample_id,
        image_path=Path(f"/tmp/{sample_id}.jpg"),
        label_path=Path(f"/tmp/{sample_id}.txt"),
        split=split,
        camera=camera,
        labels=(label,),
    )


def sample_set():
    return SampleSet(
        samples=[
            sample("a-1", "cam-a", "train"),
            sample("a-2", "cam-a", "val"),
            sample("b-1", "cam-b", "train"),
            sample("b-2", "cam-b", "val"),
            sample("c-1", "cam-c", "train"),
            sample("c-2", "cam-c", "test"),
        ]
    )


def materialized_set(root: Path, plan) -> SampleSet:
    """Create a real on-disk dataset and return the matching ``SampleSet``."""
    for split in SPLITS:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    items = []
    for camera, split in plan:
        sample_id = f"{camera}-{split}"
        image = root / "images" / split / f"{sample_id}.jpg"
        image.write_bytes(b"jpeg")
        label = root / "labels" / split / f"{sample_id}.txt"
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        items.append(
            SampleMeta(
                sample_id=sample_id,
                image_path=image,
                label_path=label,
                split=split,
                camera=camera,
                labels=("person",),
            )
        )
    return SampleSet(samples=items)


def stub_evaluator(dataset_yaml, split):
    assert Path(dataset_yaml).is_file()
    if split == "test":
        return {
            "stage": "post_nms",
            "precision": 0.5,
            "recall": 0.4,
            "f1": 0.44,
            "map50": 0.45,
            "map50_95": 0.3,
            "per_camera": {
                "cam-a": {"precision": 0.5, "recall": 0.4, "map50": 0.45}
            },
        }
    return {
        "stage": "post_nms",
        "precision": 0.9,
        "recall": 0.85,
        "f1": 0.87,
        "map50": 0.88,
        "map50_95": 0.7,
        "per_camera": {"cam-b": {"precision": 0.9, "recall": 0.85, "map50": 0.88}},
    }


class TestSelection:
    def test_held_out_camera_is_absent_from_train(self):
        selection = select_holdout(sample_set(), ["cam-a"])
        assert selection.held_out_cameras == ("cam-a",)
        assert all(s.camera != "cam-a" for s in selection.train)
        assert all(s.camera == "cam-a" for s in selection.evaluation)

    def test_all_splits_of_the_camera_are_held_out(self):
        selection = select_holdout(sample_set(), ["cam-a"])
        assert {s.sample_id for s in selection.evaluation} == {"a-1", "a-2"}
        assert "val" in {s.split for s in selection.evaluation}

    def test_remaining_cameras_keep_their_splits(self):
        selection = select_holdout(sample_set(), ["cam-a"])
        splits = {s.sample_id: s.split for s in selection.train}
        assert splits["b-2"] == "val"
        assert splits["c-2"] == "test"
        assert selection.split_counts() == {"train": 2, "val": 1, "test": 1}

    def test_multiple_cameras(self):
        selection = select_holdout(sample_set(), ["cam-a", "cam-b"])
        assert selection.held_out_cameras == ("cam-a", "cam-b")
        assert {s.camera for s in selection.train} == {"cam-c"}
        assert len(selection.evaluation) == 4

    def test_training_cameras_property(self):
        selection = select_holdout(sample_set(), ["cam-b"])
        assert selection.training_cameras == ("cam-a", "cam-c")

    def test_samples_without_camera_always_train(self):
        items = [sample("x", None), sample("a", "cam-a")]
        selection = select_holdout(items, ["cam-a"])
        assert {s.sample_id for s in selection.train} == {"x"}

    def test_unknown_camera_is_recorded_not_silently_ignored(self):
        selection = select_holdout(sample_set(), ["cam-a", "cam-zzz"])
        assert selection.missing_cameras == ("cam-zzz",)

    def test_empty_holdout_is_refused(self):
        with pytest.raises(ValueError, match="held_out_cameras is empty"):
            select_holdout(sample_set(), [])

    def test_unknown_only_holdout_is_refused(self):
        with pytest.raises(ValueError, match="none of the held-out cameras"):
            select_holdout(sample_set(), ["cam-zzz"])

    def test_holding_out_everything_is_refused(self):
        with pytest.raises(ValueError, match="no training samples"):
            select_holdout(sample_set(), ["cam-a", "cam-b", "cam-c"])

    def test_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match="unknown evaluation mode"):
            select_holdout(sample_set(), ["cam-a"], mode="loco")

    def test_selection_payload_is_json_safe(self):
        payload = select_holdout(sample_set(), ["cam-a"]).to_dict()
        assert payload["train_samples"] == 4
        assert payload["eval_samples"] == 2
        assert payload["per_camera_counts"]["cam-a"] == {"train": 0, "eval": 2}
        assert json.loads(json.dumps(payload))["held_out_cameras"] == ["cam-a"]

    def test_accepts_a_plain_sequence(self):
        selection = select_holdout(sample_set().all(), ["cam-a"])
        assert selection.held_out_cameras == ("cam-a",)


class TestModes:
    def test_three_modes_are_distinct_and_described(self):
        summary = mode_summary()
        assert set(summary) == {SPLIT_EVALUATION, LEAVE_ONE_CAMERA_OUT, FULL_DATA}
        assert "NOT generalization" in MODE_DESCRIPTIONS[SPLIT_EVALUATION]
        assert "unseen camera" in MODE_DESCRIPTIONS[LEAVE_ONE_CAMERA_OUT]
        assert "must not be quoted as generalization" in MODE_DESCRIPTIONS[FULL_DATA]


class TestMaterialize:
    def test_writes_yolo_layout_and_holds_the_camera_out(self, tmp_path):
        source = materialized_set(
            tmp_path / "src",
            [
                ("cam-a", "train"),
                ("cam-a", "val"),
                ("cam-a", "test"),
                ("cam-b", "train"),
                ("cam-b", "val"),
                ("cam-b", "test"),
            ],
        )
        selection = select_holdout(source, ["cam-a"])
        dataset_yaml = materialize_holdout(
            selection, tmp_path / "out", classes=["person"]
        )
        payload = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
        assert payload["names"] == {0: "person"}
        assert payload["test"] == "images/test"

        out = tmp_path / "out"
        test_ids = {p.stem for p in (out / "images" / "test").glob("*.jpg")}
        assert test_ids == {"cam-a-train", "cam-a-val", "cam-a-test"}
        train_ids = {p.stem for p in (out / "images" / "train").glob("*.jpg")}
        assert train_ids == {"cam-b-train"}
        assert not any("cam-a" in name for name in train_ids)
        val_ids = {p.stem for p in (out / "images" / "val").glob("*.jpg")}
        assert val_ids == {"cam-b-val", "cam-b-test"}
        assert (out / "labels" / "test" / "cam-a-train.txt").is_file()

    def test_source_dataset_is_untouched(self, tmp_path):
        source = materialized_set(tmp_path / "src", [("cam-a", "train"), ("cam-b", "train")])
        before = sorted(p.name for p in (tmp_path / "src" / "images" / "train").iterdir())
        materialize_holdout(select_holdout(source, ["cam-a"]), tmp_path / "out")
        after = sorted(p.name for p in (tmp_path / "src" / "images" / "train").iterdir())
        assert before == after

    def test_symlink_mode(self, tmp_path):
        source = materialized_set(tmp_path / "src", [("cam-a", "train"), ("cam-b", "train")])
        materialize_holdout(select_holdout(source, ["cam-a"]), tmp_path / "out", link=True)
        assert (tmp_path / "out" / "images" / "test" / "cam-a-train.jpg").is_symlink()


class TestEvaluateHoldout:
    def test_camera_table_distinguishes_trained_on_from_held_out(self, tmp_path):
        source = materialized_set(
            tmp_path / "src",
            [("cam-a", "train"), ("cam-a", "val"), ("cam-b", "train"), ("cam-b", "val")],
        )
        selection = select_holdout(source, ["cam-a"])
        report = evaluate_holdout(selection, stub_evaluator, destination=tmp_path / "out")
        rows = {row["camera"]: row for row in report.camera_table}
        assert rows["cam-a"]["held_out"] is True
        assert rows["cam-a"]["trained_on"] is False
        assert rows["cam-a"]["measured_on"] == "holdout_eval"
        assert rows["cam-a"]["recall"] == pytest.approx(0.4)
        assert rows["cam-b"]["held_out"] is False
        assert rows["cam-b"]["trained_on"] is True
        assert rows["cam-b"]["recall"] == pytest.approx(0.85)

    def test_generalization_gap_is_reported(self, tmp_path):
        source = materialized_set(
            tmp_path / "src", [("cam-a", "train"), ("cam-b", "train")]
        )
        report = evaluate_holdout(
            select_holdout(source, ["cam-a"]), stub_evaluator, destination=tmp_path / "out"
        )
        assert any("generalization gap" in note for note in report.notes)
        assert any("gap +0.45" in note for note in report.notes)

    def test_report_records_the_mode_and_its_claim(self, tmp_path):
        source = materialized_set(
            tmp_path / "src", [("cam-a", "train"), ("cam-b", "train")]
        )
        report = evaluate_holdout(
            select_holdout(source, ["cam-a"]), stub_evaluator, destination=tmp_path / "out"
        )
        payload = report.to_dict()
        assert payload["mode"] == LEAVE_ONE_CAMERA_OUT
        assert payload["mode_description"] == MODE_DESCRIPTIONS[LEAVE_ONE_CAMERA_OUT]

    def test_markdown_shows_roles(self, tmp_path):
        source = materialized_set(
            tmp_path / "src", [("cam-a", "train"), ("cam-b", "train")]
        )
        report = evaluate_holdout(
            select_holdout(source, ["cam-a"]), stub_evaluator, destination=tmp_path / "out"
        )
        markdown = to_markdown(report)
        assert "Holdout evaluation" in markdown
        assert "held out" in markdown
        assert "trained on" in markdown
        assert "cam-a" in markdown
