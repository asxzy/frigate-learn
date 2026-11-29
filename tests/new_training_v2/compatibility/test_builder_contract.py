"""Compatibility with the repository's *real* dataset builder output.

The synthetic fixtures are hand-written to the documented layout. This test goes
one step further and produces the layout with the actual
``frigate_learn.dataset.builder.DatasetBuilder``, then reads it with the new
pipeline's metadata layer. That is the only way to catch a layout drift that the
fixtures themselves would reproduce (fixtures built from the same wrong
assumption as the reader always agree with each other).

Covered here: the ``coco80`` label space (80-name ``names`` mapping, sparse
class indices), the compact ``subset`` space, the manifest record shape, and the
train-only background-negative convention.
"""

from __future__ import annotations

import json

import pytest
import yaml
from PIL import Image

pytest.importorskip("PIL")

builder_mod = pytest.importorskip("frigate_learn.dataset.builder")
models = pytest.importorskip("frigate_learn.models")


def _seed(config, db, sample_id: str, camera: str, timestamp: float, labels: list[str]):
    img_dir = config.images_dir() / "20260901" / camera
    img_dir.mkdir(parents=True, exist_ok=True)
    image = img_dir / f"{sample_id}.jpg"
    Image.new("RGB", (320, 240), (20, 40, 60)).save(image)
    with db.session() as session:
        session.add(
            models.Sample(
                id=sample_id,
                camera=camera,
                timestamp=timestamp,
                event_id=f"e{sample_id}",
                frame_index=0,
                image_path=str(image),
                status="collected",
                frigate_label=labels[0] if labels else "person",
                image_domain="detector_region",
                created_at=models.utcnow(),
            )
        )
        session.flush()
        for index, label in enumerate(labels):
            session.add(
                models.Annotation(
                    id=f"a{sample_id}{index}",
                    sample_id=sample_id,
                    source="vlm",
                    label=label,
                    x1=0.1,
                    y1=0.1,
                    x2=0.6,
                    y2=0.8,
                    confidence=0.9,
                    verified=1,
                    created_at=models.utcnow(),
                )
            )
        session.commit()


@pytest.fixture
def built_dataset(config, db):
    for index in range(8):
        camera = "front" if index % 2 else "gate"
        _seed(
            config,
            db,
            f"s{index}",
            camera,
            100.0 + index * 10,
            ["person"] if index % 3 else ["cat"],
        )
    summary = builder_mod.DatasetBuilder(config, db).build("v-real")
    return config.datasets_dir() / "v-real", summary


def test_builder_output_is_readable_by_the_metadata_layer(built_dataset):
    from new_training.data.metadata import build_sample_index

    root, summary = built_dataset
    index = build_sample_index(root)
    assert len(index) == summary.images_written
    assert index.by_split("train"), "builder must emit a train split"
    for sample in index.all():
        assert sample.image_path.is_file(), sample.image_path
        assert sample.label_path.exists(), sample.label_path
        assert sample.split in {"train", "val", "test"}


def test_builder_manifest_fields_survive_the_metadata_layer(built_dataset):
    from new_training.data.metadata import build_sample_index

    root, _ = built_dataset
    raw = [
        json.loads(line)
        for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {record["sample_id"]: record for record in raw}
    index = build_sample_index(root)
    for sample in index.all():
        record = by_id[sample.sample_id]
        assert sample.camera == record["camera"]
        assert sample.timestamp == pytest.approx(record["timestamp"])
        assert sample.split == record["split"]
        assert sample.source == record["source"]


def test_coco80_label_space_resolves_names_not_indices(built_dataset):
    from new_training.data.metadata import build_sample_index

    root, _ = built_dataset
    data = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    names = {int(key): value for key, value in data["names"].items()}
    assert len(names) == 80, "coco80 label space keeps the full 80-class head"
    index = build_sample_index(root)
    seen = {label for sample in index.all() for label in sample.labels}
    assert seen, "the fixture must produce at least one label"
    assert seen <= set(names.values())
    assert all(isinstance(label, str) for label in seen)


def test_subset_label_space_uses_configured_classes(config, db):
    from new_training.data.metadata import build_sample_index

    config.training.label_space = "subset"
    for index in range(4):
        _seed(config, db, f"t{index}", "front", 100.0 + index, ["person"])
    summary = builder_mod.DatasetBuilder(config, db).build("v-subset")
    root = config.datasets_dir() / "v-subset"
    data = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    names = {int(key): value for key, value in data["names"].items()}
    assert len(names) == len(config.classes)
    index = build_sample_index(root)
    assert len(index) == summary.images_written
    seen = {label for sample in index.all() for label in sample.labels}
    assert seen <= set(config.classes)


def test_background_negatives_are_train_only_and_object_free(config, db):
    from new_training.data.metadata import build_sample_index

    config.dataset.background_negatives = True
    config.dataset.background_ratio = 0.5
    for index in range(6):
        _seed(config, db, f"p{index}", "front", 100.0 + index, ["person"])
    for index in range(3):
        img_dir = config.images_dir() / "20260901" / "front"
        img_dir.mkdir(parents=True, exist_ok=True)
        image = img_dir / f"neg{index}.jpg"
        Image.new("RGB", (320, 240), (10, 10, 10)).save(image)
        with db.session() as session:
            session.add(
                models.Sample(
                    id=f"neg{index}",
                    camera="front",
                    timestamp=500.0 + index,
                    event_id=f"en{index}",
                    frame_index=0,
                    image_path=str(image),
                    status="collected",
                    frigate_label="person",
                    source="background",
                    image_domain="detector_region",
                    created_at=models.utcnow(),
                )
            )
            session.commit()

    builder_mod.DatasetBuilder(config, db).build("v-neg")
    root = config.datasets_dir() / "v-neg"
    index = build_sample_index(root)
    negatives = [sample for sample in index.all() if not sample.has_objects]
    assert negatives, (
        "the builder emitted no background negatives; this test would be vacuous. "
        f"manifest sources: {sorted({s.source for s in index.all()})}"
    )
    assert all(sample.split == "train" for sample in negatives), (
        "negatives must stay out of val/test so those splits keep measuring detection"
    )
    assert all(sample.box_areas == () for sample in negatives)
