"""Integration tests for ``evaluation/validator`` on a real tiny model.

Kept deliberately cheap: ``imgsz=128``, 3 images, a freshly built
``yolov8n.yaml`` (no download) or the repo's ``yolov8n.pt`` when present. The
point is that the wrapper returns the documented payload shape and a float
``map50`` in ``[0, 1]`` — not that an untrained model scores well (it will not).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from PIL import Image, ImageDraw  # noqa: E402

from new_training.evaluation.validator import (  # noqa: E402
    count_split_images,
    dataset_names,
    per_class_table,
    validate,
)
from new_training.interfaces import EvaluationSettings  # noqa: E402

IMGSZ = 128
REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_dataset(root: Path, *, val_images: int = 3, names=None) -> Path:
    names = names or {0: "person", 1: "cat"}
    for split, count in (("train", 2), ("val", val_images)):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image = Image.new("RGB", (160, 160), (30, 60, 90))
            draw = ImageDraw.Draw(image)
            draw.rectangle([40, 40, 110, 110], fill=(200, 180, 40))
            image.save(image_dir / f"{split}-{index}.jpg")
            class_id = index % len(names)
            (label_dir / f"{split}-{index}.txt").write_text(
                f"{class_id} 0.5 0.5 0.4 0.4\n", encoding="utf-8"
            )
    dataset_yaml = root / "dataset.yaml"
    dataset_yaml.write_text(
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
    return dataset_yaml


def _tiny_model(nc: int = 2):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    base = YOLO("yolov8n.yaml")
    cfg = dict(base.model.yaml)
    cfg["nc"] = nc
    cfg["names"] = {i: f"c{i}" for i in range(nc)}
    model = DetectionModel(cfg=cfg, nc=nc, verbose=False)
    model.names = {i: f"c{i}" for i in range(nc)}
    return model


@pytest.fixture(scope="module")
def tiny_model():
    model = _tiny_model(2)
    model.names = {0: "person", 1: "cat"}
    return model


class TestPayload:
    def test_validate_returns_the_documented_keys(self, tmp_path, tiny_model):
        dataset_yaml = _write_dataset(tmp_path / "ds")
        settings = EvaluationSettings(confidence=0.05, iou=0.7, imgsz=IMGSZ, max_det=100)
        payload = validate(tiny_model, dataset_yaml=dataset_yaml, settings=settings)

        assert payload["skipped"] is False
        for key in (
            "precision",
            "recall",
            "map50",
            "map50_95",
            "fitness",
            "per_class",
            "settings",
            "stage",
        ):
            assert key in payload, key
        assert payload["stage"] == "post_nms"
        assert payload["settings"] == settings.to_dict()
        assert isinstance(payload["map50"], float)
        assert 0.0 <= payload["map50"] <= 1.0
        assert 0.0 <= payload["recall"] <= 1.0
        assert payload["imgsz"] == IMGSZ
        assert payload["images"] == 3

    def test_per_class_covers_every_dataset_class(self, tmp_path, tiny_model):
        dataset_yaml = _write_dataset(tmp_path / "ds")
        payload = validate(
            tiny_model,
            dataset_yaml=dataset_yaml,
            settings=EvaluationSettings(confidence=0.05, imgsz=IMGSZ),
        )
        assert set(payload["per_class"]) == {"person", "cat"}
        for row in payload["per_class"].values():
            assert 0.0 <= row["map50"] <= 1.0
        table = per_class_table(payload)
        assert [row["recall"] for row in table] == sorted(
            row["recall"] for row in table
        )

    def test_accepts_a_weights_path(self, tmp_path):
        weights = REPO_ROOT / "yolov8n.pt"
        if not weights.is_file():
            pytest.skip("no yolov8n.pt checkpoint in the repo root")
        dataset_yaml = _write_dataset(tmp_path / "ds", names={0: "person"})
        payload = validate(
            weights,
            dataset_yaml=dataset_yaml,
            settings=EvaluationSettings(confidence=0.25, imgsz=IMGSZ),
        )
        assert payload["skipped"] is False
        assert 0.0 <= payload["map50"] <= 1.0

    def test_accepts_a_yolo_wrapper(self, tmp_path):
        from ultralytics import YOLO

        wrapper = YOLO("yolov8n.yaml")
        dataset_yaml = _write_dataset(tmp_path / "ds")
        payload = validate(
            wrapper,
            dataset_yaml=dataset_yaml,
            settings=EvaluationSettings(confidence=0.05, imgsz=IMGSZ),
        )
        assert payload["skipped"] is False
        assert payload["images"] == 3


class TestModelModeIsRestored:
    def test_eval_model_stays_in_eval(self, tmp_path):
        model = _tiny_model(1)
        model.names = {0: "person"}
        model.eval()
        dataset_yaml = _write_dataset(tmp_path / "ds", names={0: "person"})
        validate(
            model,
            dataset_yaml=dataset_yaml,
            settings=EvaluationSettings(confidence=0.05, imgsz=IMGSZ),
        )
        assert model.training is False

    def test_training_model_is_restored_to_training(self, tmp_path):
        model = _tiny_model(1)
        model.names = {0: "person"}
        model.train()
        dataset_yaml = _write_dataset(tmp_path / "ds", names={0: "person"})
        validate(
            model,
            dataset_yaml=dataset_yaml,
            settings=EvaluationSettings(confidence=0.05, imgsz=IMGSZ),
        )
        assert model.training is True


class TestEmptySplit:
    def test_empty_val_split_is_skipped_not_raised(self, tmp_path, tiny_model):
        dataset_yaml = _write_dataset(tmp_path / "ds", val_images=0)
        payload = validate(
            tiny_model,
            dataset_yaml=dataset_yaml,
            settings=EvaluationSettings(imgsz=IMGSZ),
        )
        assert payload["skipped"] is True
        assert "no images" in payload["reason"] or "does not exist" in payload["reason"]
        assert payload["stage"] == "post_nms"

    def test_missing_split_key_is_skipped(self, tmp_path, tiny_model):
        dataset_yaml = _write_dataset(tmp_path / "ds")
        payload = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
        payload.pop("val")
        dataset_yaml.write_text(yaml.safe_dump(payload), encoding="utf-8")
        result = validate(
            tiny_model, dataset_yaml=dataset_yaml, settings=EvaluationSettings()
        )
        assert result["skipped"] is True
        assert "val" in result["reason"]

    def test_missing_dataset_yaml_is_skipped(self, tmp_path, tiny_model):
        result = validate(
            tiny_model,
            dataset_yaml=tmp_path / "nope.yaml",
            settings=EvaluationSettings(),
        )
        assert result["skipped"] is True
        assert "not found" in result["reason"]


class TestSplitIntrospection:
    def test_count_split_images(self, tmp_path):
        dataset_yaml = _write_dataset(tmp_path / "ds", val_images=3)
        assert count_split_images(dataset_yaml, "val")[0] == 3
        assert count_split_images(dataset_yaml, "train")[0] == 2
        count, problem = count_split_images(dataset_yaml, "test")
        assert count == 0
        assert problem and "test" in problem

    def test_dataset_names(self, tmp_path):
        dataset_yaml = _write_dataset(tmp_path / "ds", names={0: "person", 1: "cat"})
        assert dataset_names(dataset_yaml) == {0: "person", 1: "cat"}
