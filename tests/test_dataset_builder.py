"""Dataset builder: verified-only default, split-directory layout, label space."""

from __future__ import annotations

import json
import random

import pytest
import yaml
from PIL import Image

from frigate_learn.dataset.builder import DatasetBuilder
from frigate_learn.dataset.manifest import iter_manifest
from frigate_learn.models import Annotation, Sample, utcnow


def _seed_annotations(config, db, sample_id, labels):
    with db.session() as s:
        for i, label in enumerate(labels):
            s.add(
                Annotation(
                    id=f"a{sample_id}{i}", sample_id=sample_id,
                    source="vlm", label=label, x1=0.1, y1=0.1, x2=0.6, y2=0.8,
                    confidence=0.9, verified=1, created_at=utcnow(),
                )
            )
        s.commit()


def _seed_bare_sample(config, db, sample_id="s2"):
    img_dir = config.images_dir() / "20260901" / "front"
    img_dir.mkdir(parents=True, exist_ok=True)
    img = img_dir / f"{sample_id}.jpg"
    Image.new("RGB", (320, 320), (40, 40, 40)).save(img)
    with db.session() as s:
        s.add(
            Sample(
                id=sample_id, camera="front", timestamp=200.0, event_id="e2",
                frame_index=0, image_path=str(img), status="collected",
                image_domain="detector_region",
                frigate_label="person", created_at=utcnow(),
            )
        )
        s.commit()


def _seed_sample(config, db, sample_id="s1", verified=True):
    img_dir = config.images_dir() / "20260901" / "front"
    img_dir.mkdir(parents=True, exist_ok=True)
    img = img_dir / f"{sample_id}.jpg"
    Image.new("RGB", (320, 320), (30, 30, 30)).save(img)
    with db.session() as s:
        s.add(
            Sample(
                id=sample_id, camera="front", timestamp=100.0, event_id="e1",
                frame_index=0, image_path=str(img), status="collected",
                image_domain="detector_region",
                frigate_label="person", created_at=utcnow(),
            )
        )
        s.flush()
        s.add(
            Annotation(
                id=f"a{sample_id}", sample_id=sample_id,
                source="vlm" if verified else "frigate",
                label="person", x1=0.1, y1=0.1, x2=0.6, y2=0.8,
                confidence=0.9, verified=int(verified), created_at=utcnow(),
            )
        )
        s.commit()


def test_builder_default_is_verified_only(config, db, tmp_path):
    _seed_sample(config, db, verified=False)
    summary = DatasetBuilder(config, db).build("v001")
    assert summary.images_written == 0
    assert summary.skipped_no_box == 1


def test_builder_include_unverified_opt_in(config, db, tmp_path):
    _seed_sample(config, db, verified=False)
    summary = DatasetBuilder(config, db).build("v001", verified_only=False)
    assert summary.images_written == 1


def test_builder_writes_split_directories(config, db, tmp_path):
    _seed_sample(config, db)
    summary = DatasetBuilder(config, db).build("v001")
    assert summary.images_written == 1
    target = config.datasets_dir() / "v001"
    records = list(iter_manifest(target / "manifest.jsonl"))
    assert len(records) == 1
    split = records[0]["split"]
    assert (target / "images" / split / "s1.jpg").is_file()
    assert (target / "labels" / split / "s1.txt").is_file()
    assert not (target / "images" / "s1.jpg").exists()
    yaml_text = (target / "dataset.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml_text
    assert "val: images/val" in yaml_text
    assert "test: images/test" in yaml_text
    assert f"images/{split}/s1.jpg" in (target / f"{split}.txt").read_text(encoding="utf-8")


def test_builder_overwrite_recreates_version(config, db, tmp_path):
    _seed_sample(config, db)
    target = config.datasets_dir() / "v001"
    DatasetBuilder(config, db).build("v001")
    stale = target / "stale.txt"
    stale.write_text("x", encoding="utf-8")
    summary = DatasetBuilder(config, db).build("v001", overwrite=True)
    assert summary.images_written == 1
    records = list(iter_manifest(target / "manifest.jsonl"))
    assert len(records) == 1
    assert not stale.exists()


def test_builder_coco80_label_ids_and_yaml(config, db, tmp_path):
    _seed_sample(config, db)
    _seed_annotations(config, db, "s1", ["cat"])
    DatasetBuilder(config, db).build("v001")
    target = config.datasets_dir() / "v001"
    records = list(iter_manifest(target / "manifest.jsonl"))
    split = records[0]["split"]
    label_path = target / "labels" / split / "s1.txt"
    rows = label_path.read_text(encoding="utf-8").splitlines()
    assert {line.split()[0] for line in rows} == {"0", "15"}
    payload = yaml.safe_load((target / "dataset.yaml").read_text(encoding="utf-8"))
    names = {str(k): v for k, v in payload["names"].items()}
    assert len(names) == 80
    assert names["15"] == "cat"
    assert names["16"] == "dog"
    build = json.loads((target / "build.json").read_text(encoding="utf-8"))
    assert build["label_space"] == "coco80"
    assert len(build["trainable"]) == 80
    assert build["trainable"][0] is True
    assert build["trainable"][15] is True


def test_builder_subset_still_compact(config, db, tmp_path):
    config.training.label_space = "subset"
    _seed_sample(config, db)
    DatasetBuilder(config, db).build("v001")
    target = config.datasets_dir() / "v001"
    records = list(iter_manifest(target / "manifest.jsonl"))
    split = records[0]["split"]
    label_path = target / "labels" / split / "s1.txt"
    rows = label_path.read_text(encoding="utf-8").splitlines()
    assert rows[0].split()[0] == "0"
    payload = yaml.safe_load((target / "dataset.yaml").read_text(encoding="utf-8"))
    names = {str(k): v for k, v in payload["names"].items()}
    assert len(names) == len(config.classes)
    assert names["0"] == "person"
    build = json.loads((target / "build.json").read_text(encoding="utf-8"))
    assert build.get("label_space") == "subset"
    assert "trainable" not in build


def test_builder_filters_non_coco_and_non_configured_labels(config, db, tmp_path):
    _seed_sample(config, db)
    _seed_bare_sample(config, db)
    _seed_annotations(config, db, "s2", ["bird", "bike"])
    summary = DatasetBuilder(config, db).build("v001")
    assert summary.skipped_class == 1
    target = config.datasets_dir() / "v001"
    records = list(iter_manifest(target / "manifest.jsonl"))
    split = records[0]["split"]
    label_path = target / "labels" / split / "s1.txt"
    rows = label_path.read_text(encoding="utf-8").splitlines()
    assert {line.split()[0] for line in rows} == {"0"}


def _seed_multi_box(config, db, sample_id="s1", verified=True, boxes=None, event_ids=None):
    img_dir = config.images_dir() / "20260901" / "front"
    img_dir.mkdir(parents=True, exist_ok=True)
    img = img_dir / f"{sample_id}.jpg"
    Image.new("RGB", (320, 320), (50, 50, 50)).save(img)
    boxes = boxes or [
        ("person", 0.1, 0.1, 0.5, 0.8),
        ("car", 0.5, 0.2, 0.9, 0.6),
    ]
    event_ids = event_ids or [f"e{sample_id}-{i}" for i in range(len(boxes))]
    with db.session() as s:
        s.add(
            Sample(
                id=sample_id, camera="front", timestamp=sample_id_hash(sample_id),
                event_id=f"e{sample_id}", frame_index=0, image_path=str(img),
                status="collected", image_domain="detector_region",
                frigate_label=boxes[0][0], created_at=utcnow(),
            )
        )
        s.flush()
        for i, (label, x1, y1, x2, y2) in enumerate(boxes):
            s.add(
                Annotation(
                    id=f"a{sample_id}-{i}", sample_id=sample_id,
                    source="frigate", event_id=event_ids[i], label=label,
                    x1=x1, y1=y1, x2=x2, y2=y2, confidence=0.8,
                    verified=int(verified), created_at=utcnow(),
                )
            )
        s.commit()


def sample_id_hash(sample_id: str) -> float:
    total = sum(ord(c) for c in sample_id)
    return 100.0 + total


def _read_emitted_labels(config, version="v001"):
    target = config.datasets_dir() / version
    records = list(iter_manifest(target / "manifest.jsonl"))
    split = records[0]["split"]
    label_path = target / "labels" / split / f"{records[0]['sample_id']}.txt"
    return label_path.read_text(encoding="utf-8").splitlines()


def test_builder_emits_all_unverified_boxes_when_opted_in(config, db, tmp_path):
    _seed_multi_box(config, db, verified=False)
    summary = DatasetBuilder(config, db).build("v001", verified_only=False)
    assert summary.images_written == 1
    rows = _read_emitted_labels(config)
    assert len(rows) == 2
    assert {line.split()[0] for line in rows} == {"0", "2"}  # person, car (coco80)


def test_builder_verified_only_still_skips_unverified_frames(config, db, tmp_path):
    _seed_multi_box(config, db, verified=False)
    summary = DatasetBuilder(config, db).build("v001")
    assert summary.images_written == 0
    assert summary.skipped_no_box == 1


def test_builder_dedupes_verified_vs_overlapping_frigate_box(config, db, tmp_path):
    _seed_multi_box(
        config, db,
        boxes=[
            ("person", 0.1, 0.1, 0.6, 0.8),
            ("person", 0.15, 0.15, 0.7, 0.9),
        ],
    )
    with db.session() as s:
        box = s.query(Annotation).filter(Annotation.id == "as1-1").one()
        box.source = "frigate"
        box.verified = 0
        box.event_id = "e-other"
        first = s.query(Annotation).filter(Annotation.id == "as1-0").one()
        first.source = "vlm"
        s.commit()
    summary = DatasetBuilder(config, db).build("v001", verified_only=False)
    assert summary.images_written == 1
    rows = _read_emitted_labels(config)
    assert len(rows) == 1  # the overlapping frigate person box is suppressed


def test_builder_keeps_overlapping_different_labels(config, db, tmp_path):
    _seed_multi_box(
        config, db,
        boxes=[
            ("person", 0.1, 0.1, 0.6, 0.8),
            ("car", 0.15, 0.15, 0.7, 0.9),
        ],
    )
    summary = DatasetBuilder(config, db).build("v001", verified_only=False)
    assert summary.images_written == 1
    rows = _read_emitted_labels(config)
    assert len(rows) == 2
    assert {line.split()[0] for line in rows} == {"0", "2"}


def test_builder_emits_two_same_label_boxes(config, db, tmp_path):
    _seed_multi_box(
        config, db,
        boxes=[
            ("person", 0.1, 0.1, 0.4, 0.8),
            ("person", 0.55, 0.1, 0.9, 0.8),
        ],
    )
    summary = DatasetBuilder(config, db).build("v001")
    assert summary.images_written == 1
    rows = _read_emitted_labels(config)
    assert len(rows) == 2
    assert {line.split()[0] for line in rows} == {"0"}
    target = config.datasets_dir() / "v001"
    records = list(iter_manifest(target / "manifest.jsonl"))
    assert records[0]["labels"] == ["person", "person"]


def test_builder_unverified_two_same_label_boxes(config, db, tmp_path):
    _seed_multi_box(
        config, db,
        boxes=[
            ("person", 0.1, 0.1, 0.4, 0.8),
            ("person", 0.55, 0.1, 0.9, 0.8),
        ],
    )
    summary = DatasetBuilder(config, db).build("v001", verified_only=False)
    assert summary.images_written == 1
    rows = _read_emitted_labels(config)
    assert len(rows) == 2
    assert {line.split()[0] for line in rows} == {"0"}


def test_builder_cap_counts_boxes_not_samples(config, db, tmp_path):
    _seed_multi_box(config, db, sample_id="s1", boxes=[
        ("person", 0.1, 0.1, 0.5, 0.8),
        ("person", 0.55, 0.1, 0.9, 0.8),
    ])
    _seed_multi_box(config, db, sample_id="s2", boxes=[
        ("person", 0.1, 0.1, 0.5, 0.8),
        ("car", 0.5, 0.2, 0.9, 0.6),
    ])
    _seed_multi_box(config, db, sample_id="s3", boxes=[
        ("person", 0.1, 0.1, 0.9, 0.9),
    ])
    summary = DatasetBuilder(config, db).build("v001", max_per_class=2)
    assert summary.images_written == 2  # s1 (2 person) + s2 (car only)
    assert summary.skipped_cap == 1     # s3 had only a capped person box
    target = config.datasets_dir() / "v001"
    written = {r["sample_id"]: r for r in iter_manifest(target / "manifest.jsonl")}
    assert set(written) == {"s1", "s2"}
    split = next(iter(written.values()))["split"]
    s2_lines = (target / "labels" / split / "s2.txt").read_text().splitlines()
    assert len(s2_lines) == 1
    assert s2_lines[0].split()[0] == "2"  # only the car box survived the cap
    assert "labels" in written["s2"]
    assert written["s2"]["labels"] == ["car"]


def test_builder_label_filter_routes_through_annotations(config, db, tmp_path):
    _seed_multi_box(config, db, sample_id="s1")
    by_car = DatasetBuilder(config, db).build("v001", labels=["car"])
    assert by_car.images_written == 1
    records = list(iter_manifest(config.datasets_dir() / "v001" / "manifest.jsonl"))
    assert records[0]["sample_id"] == "s1"
    by_person = DatasetBuilder(config, db).build("v002", labels=["person"])
    assert by_person.images_written == 1
    by_truck = DatasetBuilder(config, db).build("v003", labels=["truck"])
    assert by_truck.images_written == 0


def _seed_crop_metadata_sample(config, db, sample_id="s9", label="person", box=True, noise_seed=None):
    img_dir = config.images_dir() / "20260901" / "front"
    img_dir.mkdir(parents=True, exist_ok=True)
    img = img_dir / f"{sample_id}.jpg"
    if noise_seed is None:
        Image.new("RGB", (320, 320), (60, 60, 60)).save(img)
    else:
        rng = random.Random(noise_seed)
        Image.frombytes("RGB", (64, 64), bytes(rng.randrange(256) for _ in range(64 * 64 * 3))).save(img)
    with db.session() as s:
        s.add(
            Sample(
                id=sample_id, camera="front", timestamp=300.0, event_id=f"e{sample_id}",
                frame_index=0, image_path=str(img), status="collected",
                image_domain="detector_region",
                frigate_label=label,
                frigate_x1=0.1 if box else None,
                frigate_y1=0.1 if box else None,
                frigate_x2=0.6 if box else None,
                frigate_y2=0.8 if box else None,
                created_at=utcnow(),
            )
        )
        s.commit()


def test_builder_recovers_frigate_metadata_rows(config, db, tmp_path):
    _seed_crop_metadata_sample(config, db)
    summary = DatasetBuilder(config, db).build("v001", verified_only=False)
    assert summary.images_written == 1
    rows = _read_emitted_labels(config)
    assert len(rows) == 1
    assert rows[0].split()[0] == "0"  # person (coco80)


def test_builder_recovery_respects_verified_only(config, db, tmp_path):
    _seed_crop_metadata_sample(config, db)
    summary = DatasetBuilder(config, db).build("v001")
    assert summary.images_written == 0
    assert summary.skipped_no_box == 1


def test_builder_recovery_requires_box_metadata(config, db, tmp_path):
    _seed_crop_metadata_sample(config, db, box=False)
    summary = DatasetBuilder(config, db).build("v001", verified_only=False)
    assert summary.images_written == 0
    assert summary.skipped_no_box == 1


def test_builder_recovery_yields_to_existing_annotations(config, db, tmp_path):
    _seed_crop_metadata_sample(config, db)
    with db.session() as s:
        sample = s.query(Sample).filter(Sample.id == "s9").one()
        s.add(
            Annotation(
                id="as9", sample_id="s9", source="vlm", label="cat",
                x1=0.2, y1=0.2, x2=0.5, y2=0.6, confidence=0.9,
                verified=1, created_at=utcnow(),
            )
        )
        assert sample.image_path is not None
        s.commit()
    summary = DatasetBuilder(config, db).build("v001", verified_only=False)
    assert summary.images_written == 1
    rows = _read_emitted_labels(config)
    assert len(rows) == 1
    assert rows[0].split()[0] == "15"  # cat only; the frigate person box is not re-added


def _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat", sam_box=None, failing_conditions=None, noise_seed=None):
    _seed_crop_metadata_sample(config, db, sample_id=sample_id, label=label, noise_seed=noise_seed)
    decision_dir = config.resolve(config.audit.output) / sample_id
    decision_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "decision": {
            "status": status,
            "training_label": label if status == "KEEP" else None,
            "frigate_label": label,
        },
        "meta": {},
    }
    if failing_conditions is not None:
        payload["decision"]["failing_conditions"] = failing_conditions
        payload["decision"]["reason"] = "vlm_conditions"
    (decision_dir / "decision.json").write_text(json.dumps(payload), encoding="utf-8")
    if sam_box is not None:
        (decision_dir / "sam.json").write_text(json.dumps({
            "result": {
                "bbox": list(sam_box),
                "mask_shape": [320, 320],
            }
        }), encoding="utf-8")


def test_builder_audited_only_writes_keep_decisions(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    summary = DatasetBuilder(config, db).build("v001", audited_only=True)
    assert summary.images_written == 1
    rows = _read_emitted_labels(config)
    assert len(rows) == 1
    class_id, cx, cy, w, h = (float(x) for x in rows[0].split())
    assert class_id == 15.0  # cat (coco80)
    assert abs(cx - 0.275) < 1e-4   # (0.05 + 0.5) / 2
    assert abs(w - 0.45) < 1e-4     # 0.5 - 0.05
    assert abs(cy - 0.425) < 1e-4
    assert abs(h - 0.65) < 1e-4


def test_builder_audited_only_skips_drop_and_unaudited(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="DROP", label="cat")
    _seed_audit_decision(config, db, sample_id="s8", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_crop_metadata_sample(config, db, sample_id="s7", label="person")
    (config.images_dir() / "20260901" / "front" / "s8.jpg").unlink()
    summary = DatasetBuilder(config, db).build("v001", audited_only=True)
    assert summary.images_written == 0  # DROP, image-less KEEP, and un-audited all excluded
    assert summary.skipped_no_box == 3


def test_builder_audited_only_falls_back_to_frigate_box(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="person")
    summary = DatasetBuilder(config, db).build("v001", audited_only=True)
    assert summary.images_written == 1
    rows = _read_emitted_labels(config)
    class_id, cx, cy, w, h = (float(x) for x in rows[0].split())
    assert class_id == 0.0   # person (coco80)
    assert abs(cx - 0.35) < 1e-4   # frigate box (0.1, 0.1, 0.6, 0.8)
    assert abs(w - 0.5) < 1e-4
    assert abs(cy - 0.45) < 1e-4
    assert abs(h - 0.7) < 1e-4


def test_builder_audited_only_honors_labels_filter(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="car")
    summary = DatasetBuilder(config, db).build("v001", audited_only=True, labels=["person"])
    assert summary.images_written == 0
    query = DatasetBuilder(config, db).build("v002", audited_only=True, labels=["car"])
    assert query.images_written == 1


def test_builder_audited_only_dedupes_identical_keep_crops(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s7", status="KEEP", label="person")
    _seed_audit_decision(config, db, sample_id="s8", status="KEEP", label="person")
    summary = DatasetBuilder(config, db).build("v001", audited_only=True)
    assert summary.images_written == 1
    assert summary.skipped_dup == 1
    assert len(_read_emitted_labels(config)) == 1


def test_builder_audited_only_keeps_same_crop_different_labels(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s7", status="KEEP", label="person")
    _seed_audit_decision(config, db, sample_id="s8", status="KEEP", label="car")
    summary = DatasetBuilder(config, db).build("v001", audited_only=True)
    assert summary.images_written == 2
    assert summary.skipped_dup == 0


def test_builder_hard_negatives_written_train_only(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_audit_decision(config, db, sample_id="s8", status="DROP", label="person",
                         failing_conditions=["object_present", "bbox_covers"])
    summary = DatasetBuilder(config, db).build("v001", audited_only=True)
    assert summary.images_written == 2
    assert summary.hard_negatives == 1
    target = config.datasets_dir() / "v001"
    records = {r["sample_id"]: r for r in iter_manifest(target / "manifest.jsonl")}
    hn = records["s8"]
    assert hn["split"] == "train"
    assert hn["labels"] == []
    assert hn["source"] == "hard_negative"
    assert (target / "images" / "train" / "s8.jpg").is_file()
    assert (target / "labels" / "train" / "s8.txt").read_text(encoding="utf-8") == ""
    keep = records["s9"]
    label_path = target / "labels" / keep["split"] / "s9.txt"
    assert label_path.is_file()
    assert label_path.read_text(encoding="utf-8").splitlines()[0].split()[0] == "15"
    build = json.loads((target / "build.json").read_text(encoding="utf-8"))
    assert build["summary"]["hard_negatives"] == 1


def test_builder_hard_negatives_requires_object_present(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="DROP", label="person",
                         failing_conditions=["class_mismatch"])
    _seed_audit_decision(config, db, sample_id="s8", status="DROP", label="car",
                         failing_conditions=["vlm_failure"])
    summary = DatasetBuilder(config, db).build("v001", audited_only=True)
    assert summary.images_written == 0
    assert summary.hard_negatives == 0
    assert summary.skipped_no_box == 2


def test_builder_hard_negatives_opt_out(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="DROP", label="person",
                         failing_conditions=["object_present"])
    summary = DatasetBuilder(config, db).build("v001", audited_only=True, hard_negatives=False)
    assert summary.images_written == 0
    assert summary.hard_negatives == 0
    assert summary.skipped_no_box == 1


def test_builder_hard_negatives_work_on_frigate_label_path(config, db, tmp_path):
    """A verified false positive is negative evidence even when positives come
    from the Frigate detector rows (the path used to extend a full dataset)."""
    _seed_audit_decision(config, db, sample_id="s9", status="DROP", label="person",
                         failing_conditions=["object_present"])
    summary = DatasetBuilder(config, db).build("v001", audited_only=False, hard_negatives=True)
    assert summary.images_written == 1
    assert summary.hard_negatives == 1


def test_builder_keeps_unconfirmed_drop_on_frigate_label_path(config, db, tmp_path):
    """A DROP without confirmed no-object evidence is uncertainty, not a
    negative verdict: the extended Frigate-label path keeps it as a positive."""
    _seed_audit_decision(config, db, sample_id="s9", status="DROP", label="person",
                         failing_conditions=["presence_confirmed"])
    summary = DatasetBuilder(config, db).build(
        "v001", audited_only=False, verified_only=False, hard_negatives=True
    )
    assert summary.images_written == 1
    assert summary.hard_negatives == 0


def test_builder_hard_negatives_ignore_labels_filter(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_audit_decision(config, db, sample_id="s8", status="DROP", label="person",
                         failing_conditions=["object_present"])
    summary = DatasetBuilder(config, db).build("v001", audited_only=True, labels=["car"])
    assert summary.images_written == 1
    assert summary.hard_negatives == 1
    records = list(iter_manifest(config.datasets_dir() / "v001" / "manifest.jsonl"))
    assert [r["sample_id"] for r in records] == ["s8"]


def _seed_background_sample(config, db, sample_id, source="background", camera="cat_cam", ts=400.0, color=(30, 30, 30), noise_seed=None):
    img_dir = config.images_dir() / "20260901" / camera
    img_dir.mkdir(parents=True, exist_ok=True)
    img = img_dir / f"{sample_id}.jpg"
    if noise_seed is None:
        Image.new("RGB", (320, 320), color).save(img)
    else:
        rng = random.Random(noise_seed)
        Image.frombytes("RGB", (64, 64), bytes(rng.randrange(256) for _ in range(64 * 64 * 3))).save(img)
    with db.session() as s:
        s.add(
            Sample(
                id=sample_id, camera=camera, timestamp=ts, event_id=None,
                frame_index=0, image_path=str(img), status="collected",
                image_domain="detector_region",
                source=source, created_at=utcnow(),
            )
        )
        s.commit()


def test_builder_background_negatives_written_train_only(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_background_sample(config, db, "b1")
    summary = DatasetBuilder(config, db).build(
        "v001", audited_only=True, background_ratio=1.0, padding_negatives=False
    )
    assert summary.images_written == 2
    assert summary.background_negatives == 1
    assert summary.hard_negatives == 0
    target = config.datasets_dir() / "v001"
    records = {r["sample_id"]: r for r in iter_manifest(target / "manifest.jsonl")}
    assert records["b1"]["split"] == "train"
    assert records["b1"]["labels"] == []
    assert records["b1"]["source"] == "background_negative"
    assert (target / "labels" / "train" / "b1.txt").read_text(encoding="utf-8") == ""
    build = json.loads((target / "build.json").read_text(encoding="utf-8"))
    assert build["summary"]["background_negatives"] == 1
    assert build["background_ratio"] == 1.0


def test_builder_background_negatives_cap(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    for i in range(5):
        _seed_background_sample(config, db, f"b{i}", ts=400.0 + i)
    summary = DatasetBuilder(config, db).build("v001", audited_only=True, background_ratio=0.5)
    assert summary.background_negatives == 0  # 0.5 * 1 positive = 0
    summary = DatasetBuilder(config, db).build("v002", audited_only=True, background_ratio=1.0)
    assert summary.background_negatives == 1
    assert summary.skipped_cap == 4


def test_builder_background_negatives_drop_near_duplicates(config, db, tmp_path):
    for i in range(4):
        _seed_audit_decision(config, db, sample_id=f"s{i}", status="KEEP", label="cat",
                             sam_box=(16.0, 32.0, 160.0, 240.0), noise_seed=100 + i)
    for i in range(4):
        _seed_background_sample(config, db, f"b{i}", ts=400.0 + i)
    summary = DatasetBuilder(config, db).build("v001", audited_only=True, background_ratio=1.0)
    assert summary.background_negatives == 1
    assert summary.skipped_dup == 3


def test_builder_background_negatives_keep_distinct_tiles(config, db, tmp_path):
    for i in range(4):
        _seed_audit_decision(config, db, sample_id=f"s{i}", status="KEEP", label="cat",
                             sam_box=(16.0, 32.0, 160.0, 240.0), noise_seed=100 + i)
    for i in range(4):
        _seed_background_sample(config, db, f"b{i}", ts=400.0 + i, noise_seed=i)
    summary = DatasetBuilder(config, db).build("v001", audited_only=True, background_ratio=1.0)
    assert summary.background_negatives == 4
    assert summary.skipped_dup == 0


def test_builder_background_negatives_dedup_is_per_camera(config, db, tmp_path):
    for i in range(2):
        _seed_audit_decision(config, db, sample_id=f"s{i}", status="KEEP", label="cat",
                             sam_box=(16.0, 32.0, 160.0, 240.0), noise_seed=100 + i)
    _seed_background_sample(config, db, "b0", ts=400.0, camera="cam_a")
    _seed_background_sample(config, db, "b1", ts=401.0, camera="cam_b")
    summary = DatasetBuilder(config, db).build("v001", audited_only=True, background_ratio=1.0)
    assert summary.background_negatives == 2
    assert summary.skipped_dup == 0


def test_builder_background_negatives_opt_out(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_background_sample(config, db, "b1")
    summary = DatasetBuilder(config, db).build(
        "v001", audited_only=True, background_negatives=False
    )
    assert summary.background_negatives == 0
    assert summary.images_written == 1


def test_builder_false_positive_events_become_negatives(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_background_sample(config, db, "b1", source="frigate_fp", ts=410.0)
    summary = DatasetBuilder(config, db).build("v001", audited_only=True, background_ratio=1.0)
    assert summary.background_negatives == 1
    records = {r["sample_id"]: r for r in iter_manifest(
        config.datasets_dir() / "v001" / "manifest.jsonl")}
    assert records["b1"]["source"] == "false_positive_event"


def test_builder_background_negatives_ignore_labels_filter(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_audit_decision(config, db, sample_id="s8", status="KEEP", label="car",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_background_sample(config, db, "b1")
    summary = DatasetBuilder(config, db).build(
        "v001", audited_only=True, labels=["car"], background_ratio=1.0,
        padding_negatives=False,
    )
    assert summary.images_written == 2  # the car KEEP, plus the class-agnostic negative
    assert summary.background_negatives == 1


def test_builder_padding_negatives_written_train_only(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    for i in range(4):
        _seed_background_sample(config, db, f"b{i}", ts=400.0 + i)
    summary = DatasetBuilder(config, db).build(
        "v001", audited_only=True, background_ratio=1.0,
        padding_negatives=True, padding_ratio=10.0
    )
    assert summary.padding_negatives >= 1
    assert summary.background_negatives == 1
    assert summary.images_written == 2 + summary.padding_negatives
    target = config.datasets_dir() / "v001"
    records = list(iter_manifest(target / "manifest.jsonl"))
    padding = [r for r in records if r["source"] in ("padding_negative", "degenerate_negative")]
    assert len(padding) == summary.padding_negatives
    assert all(r["split"] == "train" for r in padding)
    assert all(r["labels"] == [] for r in padding)
    for r in padding:
        label = target / "labels" / "train" / f"{r['sample_id']}.txt"
        assert label.read_text(encoding="utf-8") == ""
    build = json.loads((target / "build.json").read_text(encoding="utf-8"))
    assert build["padding_ratio"] == 10.0
    assert build["summary"]["padding_negatives"] == summary.padding_negatives


def test_builder_padding_negatives_opt_out(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_background_sample(config, db, "b1")
    summary = DatasetBuilder(config, db).build(
        "v001", audited_only=True, background_ratio=1.0, padding_negatives=False
    )
    assert summary.padding_negatives == 0
    assert summary.images_written == 2
    records = list(iter_manifest(config.datasets_dir() / "v001" / "manifest.jsonl"))
    assert {r["source"] for r in records} == {"frigate", "background_negative"}


def test_builder_padding_negatives_respect_their_own_cap(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    for i in range(4):
        _seed_background_sample(config, db, f"b{i}", ts=400.0 + i)
    summary = DatasetBuilder(config, db).build(
        "v001", audited_only=True, background_ratio=1.0,
        padding_negatives=True, padding_ratio=2.0
    )
    assert summary.background_negatives == 1
    assert summary.padding_negatives == 2
    assert summary.images_written == 4


def test_builder_padding_canvases_never_come_from_probe_pool(config, db, tmp_path):
    """A padded probe must never be an input the candidate trained on."""
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    from frigate_learn.dataset.padding import PROBE_POOL, padding_pool

    probe_ids, train_ids = [], []
    for i in range(12):
        sample_id = f"tile{i:04d}zzzz"
        _seed_background_sample(config, db, sample_id, ts=400.0 + i)
        (probe_ids if padding_pool(sample_id) == PROBE_POOL else train_ids).append(sample_id)
    assert probe_ids and train_ids

    summary = DatasetBuilder(config, db).build(
        "v001", audited_only=True, background_ratio=1.0,
        padding_negatives=True, padding_ratio=100.0
    )
    assert summary.padding_negatives > 0
    target = config.datasets_dir() / "v001"
    records = list(iter_manifest(target / "manifest.jsonl"))
    canvas_names = [r["sample_id"] for r in records
                    if r["source"] == "padding_negative"]
    assert canvas_names
    for probe in probe_ids:
        assert not any(name.startswith(f"pad_{probe[:8]}_") for name in canvas_names)
    train_prefixes = {f"pad_{t[:8]}_" for t in train_ids}
    assert any(name.startswith(p) for p in train_prefixes for name in canvas_names)


def test_builder_padding_negatives_emit_solids_without_tiles(config, db, tmp_path):
    """Solids and blanks need no mined tile, so an empty pool still gets them."""
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    summary = DatasetBuilder(config, db).build(
        "v001", audited_only=True, padding_negatives=True, padding_ratio=10.0
    )
    assert summary.background_negatives == 0
    assert summary.padding_negatives > 0
    assert summary.images_written == 1 + summary.padding_negatives
    records = list(iter_manifest(config.datasets_dir() / "v001" / "manifest.jsonl"))
    sources = {r["source"] for r in records}
    assert "degenerate_negative" in sources
    assert "padding_negative" not in sources


def test_builder_max_images_caps_written(config, db, tmp_path):
    _seed_audit_decision(config, db, sample_id="s7", status="KEEP", label="person",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_audit_decision(config, db, sample_id="s8", status="KEEP", label="car",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    _seed_audit_decision(config, db, sample_id="s9", status="KEEP", label="cat",
                         sam_box=(16.0, 32.0, 160.0, 240.0))
    summary = DatasetBuilder(config, db).build("v001", audited_only=True, max_images=2)
    assert summary.images_written == 2
    records = list(iter_manifest(config.datasets_dir() / "v001" / "manifest.jsonl"))
    assert len(records) == 2
    build = json.loads((config.datasets_dir() / "v001" / "build.json").read_text(encoding="utf-8"))
    assert build["max_images"] == 2


def _set_domain(config, db, sample_id, domain):
    with db.session() as s:
        row = s.get(Sample, sample_id)
        row.image_domain = domain
        s.commit()


def test_builder_refuses_samples_without_a_recorded_domain(config, db):
    """Rows collected before the alignment cannot be placed; do not guess."""
    _seed_sample(config, db, sample_id="s1")
    _set_domain(config, db, "s1", None)
    with db.session() as s:
        assert s.get(Sample, "s1").image_domain is None

    with pytest.raises(ValueError, match="image_domain"):
        DatasetBuilder(config, db).build("v001", verified_only=False)


def test_builder_refuses_a_mixed_domain_version(config, db):
    _seed_sample(config, db, sample_id="s1")
    _seed_bare_sample(config, db, sample_id="s2")
    _set_domain(config, db, "s1", "detector_region")
    _set_domain(config, db, "s2", "snapshot_crop")

    with pytest.raises(ValueError, match="mixes image domains"):
        DatasetBuilder(config, db).build("v001", verified_only=False)


def test_builder_records_the_domain_in_manifest_and_build_json(config, db):
    _seed_sample(config, db, sample_id="s1")
    _seed_bare_sample(config, db, sample_id="s2")
    DatasetBuilder(config, db).build("v001", verified_only=True)
    records = list(iter_manifest(config.datasets_dir() / "v001" / "manifest.jsonl"))
    assert records
    assert {r["image_domain"] for r in records} == {"detector_region"}
    build = json.loads(
        (config.datasets_dir() / "v001" / "build.json").read_text(encoding="utf-8")
    )
    assert build["image_domain"] == "detector_region"
    assert build["summary"]["image_domain"] == "detector_region"


def test_builder_mixed_domain_override_is_explicit(config, db):
    _seed_sample(config, db, sample_id="s1")
    _seed_bare_sample(config, db, sample_id="s2")
    _set_domain(config, db, "s1", "detector_region")
    _set_domain(config, db, "s2", "snapshot_crop")
    summary = DatasetBuilder(config, db).build(
        "v001", verified_only=False, allow_mixed_domain=True
    )
    assert summary.images_written >= 1
    assert summary.image_domain is None  # an override cannot claim one domain

class TestFullCropLabelsAreNotTrainingTruth:
    """A box covering the whole crop cannot tell the model where the object is.

    On 2026-11-30 the deployed yolo11l answered `cat` at 0.988 on camera2's
    empty food bowl. The cause was in the data, not the optimiser: 12 of 148
    `cat` labels in v022s covered 92-100% of the crop (vs 0.3% of `person`,
    0% of `car`/`dog`), and two of those images -- a snowy yard (`back_west`)
    and a porch at sunset (`back`) -- contain no cat at all. Frigate's event
    box is the whole region when its own detector box filled the region, so
    the builder turned a detector hallucination into a full-frame annotation.

    A tight but overflowing box is fine: Frigate clips to the region and a
    close-up cat legitimately fills its crop. A box at >=98% of the crop is
    the signature of "the detector saw the region, not an object", and it
    teaches "large uniform texture = this class". Those rows are dropped and
    counted, never silently learned from.
    """

    def _seed_full_crop(self, config, db, sample_id, label="cat"):
        img_dir = config.images_dir() / "20260901" / "front"
        img_dir.mkdir(parents=True, exist_ok=True)
        img = img_dir / f"{sample_id}.jpg"
        Image.new("RGB", (320, 320), (30, 30, 30)).save(img)
        with db.session() as s:
            s.add(
                Sample(
                    id=sample_id, camera="front", timestamp=100.0, event_id=f"e{sample_id}",
                    frame_index=0, image_path=str(img), status="collected",
                    image_domain="detector_region",
                    frigate_label=label, created_at=utcnow(),
                )
            )
            s.flush()
            s.add(
                Annotation(
                    id=f"a{sample_id}", sample_id=sample_id, source="frigate",
                    label=label, x1=0.0, y1=0.0, x2=1.0, y2=1.0,
                    confidence=0.9, verified=0, created_at=utcnow(),
                )
            )
            s.commit()

    def test_full_crop_frigate_label_is_dropped_and_counted(self, config, db, tmp_path):
        from frigate_learn.dataset.builder import DatasetBuilder

        self._seed_full_crop(config, db, "full1")
        _seed_sample(config, db, "tight1")
        summary = DatasetBuilder(config, db).build("vfullcrop", verified_only=False)
        assert summary.skipped_full_crop == 1, summary
        emitted = list(iter_manifest(summary.root / "manifest.jsonl"))
        ids = {r["sample_id"] for r in emitted}
        assert "full1" not in ids
        assert "tight1" in ids

    def test_a_near_full_crop_is_still_dropped(self, config, db, tmp_path):
        from frigate_learn.dataset.builder import DatasetBuilder

        img_dir = config.images_dir() / "20260901" / "front"
        img_dir.mkdir(parents=True, exist_ok=True)
        img = img_dir / "near.jpg"
        Image.new("RGB", (320, 320), (30, 30, 30)).save(img)
        with db.session() as s:
            s.add(
                Sample(
                    id="near1", camera="front", timestamp=100.0, event_id="en",
                    frame_index=0, image_path=str(img), status="collected",
                    image_domain="detector_region", frigate_label="cat", created_at=utcnow(),
                )
            )
            s.flush()
            s.add(
                Annotation(
                    id="anear", sample_id="near1", source="frigate", label="cat",
                    x1=0.0, y1=0.0, x2=0.995, y2=0.995,
                    confidence=0.9, verified=0, created_at=utcnow(),
                )
            )
            s.commit()
        summary = DatasetBuilder(config, db).build("vneartop", verified_only=False)
        assert summary.skipped_full_crop == 1

    def test_a_moderately_large_box_survives(self, config, db, tmp_path):
        from frigate_learn.dataset.builder import DatasetBuilder

        _seed_sample(config, db, "mid1")
        with db.session() as s:
            ann = s.query(Annotation).filter_by(sample_id="mid1").one()
            ann.x1, ann.y1, ann.x2, ann.y2 = 0.02, 0.02, 0.90, 0.90
            s.commit()
        summary = DatasetBuilder(config, db).build("vmidbox", verified_only=False)
        assert summary.skipped_full_crop == 0
        assert summary.images_written >= 1


class TestTeacherVetoesUnsupportedLabels:
    """A full-crop box is necessary but not sufficient evidence of an object.

    The area guard drops a box that fills its crop, but area alone cannot decide
    the label: on 2026-11-30 v022s held eight `cat` boxes above 90% of the crop
    and they split cleanly in two. `b2c2b65c` and `ecef8cd7` are genuine
    close-up cats, while `0ff7e81e` is a food bowl and `9d0c3f7c` is a porch at
    sunset -- both labelled `cat` at 0.97/0.94 with no cat in frame.

    The pretrained teacher separates them without ambiguity on the same crops:

        crop        teacher cat          truth
        ---------   ------------------   -----------------
        9d0c3f7c    none (person .25)    porch, no cat
        0ff7e81e    none (bowl .79)      bowl, no cat
        b2c2b65c    0.367                real cat
        6f435d1f    0.702                real cat
        ecef8cd7    0.869                real cat

    So a large box whose label the teacher cannot reproduce is a detector
    hallucination recorded as geometry, and it is dropped. That is also what
    "retain the original model's knowledge" means in practice: the teacher is
    the reference for what a class looks like, not just a distillation target.
    """

    def _seed(self, config, db, sample_id, label="cat", box=(0.02, 0.02, 0.94, 0.94)):
        img_dir = config.images_dir() / "20260901" / "front"
        img_dir.mkdir(parents=True, exist_ok=True)
        img = img_dir / f"{sample_id}.jpg"
        Image.new("RGB", (320, 320), (30, 30, 30)).save(img)
        with db.session() as s:
            s.add(
                Sample(
                    id=sample_id, camera="front", timestamp=100.0, event_id=f"e{sample_id}",
                    frame_index=0, image_path=str(img), status="collected",
                    image_domain="detector_region", frigate_label=label, created_at=utcnow(),
                )
            )
            s.flush()
            s.add(
                Annotation(
                    id=f"a{sample_id}", sample_id=sample_id, source="frigate", label=label,
                    x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                    confidence=0.9, verified=0, created_at=utcnow(),
                )
            )
            s.commit()

    def test_teacher_veto_is_reported(self, config, db, monkeypatch):
        from frigate_learn.dataset import builder as builder_mod

        self._seed(config, db, "veto1")
        monkeypatch.setattr(
            builder_mod, "_teacher_supports_label", lambda path, label: False
        )
        summary = DatasetBuilder(config, db).build("vteacherveto", verified_only=False)
        assert summary.skipped_teacher_veto == 1, summary
        emitted = list(iter_manifest(summary.root / "manifest.jsonl"))
        assert not any(r["sample_id"] == "veto1" for r in emitted)

    def test_teacher_agreement_keeps_the_sample(self, config, db, monkeypatch):
        from frigate_learn.dataset import builder as builder_mod

        self._seed(config, db, "keep1")
        monkeypatch.setattr(
            builder_mod, "_teacher_supports_label", lambda path, label: True
        )
        summary = DatasetBuilder(config, db).build("vteacherkeep", verified_only=False)
        assert summary.skipped_teacher_veto == 0
        assert summary.images_written >= 1


class TestFalsePositiveNegativesOutrankMinedTiles:
    """An operator-confirmed false positive must never lose the cap to a tile.

    `frigate_fp` and mined `background` tiles share one ratio cap, and the
    emitter sorts by `(camera, timestamp, id)` before spending it. On 2026-11-30
    that ordering silently dropped the most valuable negative in the pool:
    camera2's empty food bowl, which the deployed model scored `cat: 0.995` on,
    was confirmed empty by the label-aware reader and stored as `frigate_fp` --
    and then never reached a dataset version because 481 mined tiles had already
    exhausted the cap.

    The two sources are not equivalent evidence. A mined tile says "this frame
    had no *event*", which is why the miner must verify it. A marked false
    positive says "this exact input produced this exact wrong answer", which is
    the thing training has to correct. When the cap binds, the confirmed
    failure wins.
    """

    def _seed_positive(self, config, db, sample_id, camera="front", ts=100.0):
        img_dir = config.images_dir() / "20260901" / camera
        img_dir.mkdir(parents=True, exist_ok=True)
        img = img_dir / f"{sample_id}.jpg"
        Image.new("RGB", (320, 320), (30, 30, 30)).save(img)
        with db.session() as s:
            s.add(
                Sample(
                    id=sample_id, camera=camera, timestamp=ts, event_id=f"e{sample_id}",
                    frame_index=0, image_path=str(img), status="collected",
                    image_domain="detector_region", frigate_label="person",
                    created_at=utcnow(),
                )
            )
            s.flush()
            s.add(
                Annotation(
                    id=f"a{sample_id}", sample_id=sample_id, source="vlm", label="person",
                    x1=0.1, y1=0.1, x2=0.6, y2=0.8, confidence=0.9, verified=1,
                    created_at=utcnow(),
                )
            )
            s.commit()

    def _seed(self, config, db, sample_id, source, camera="camera2", ts=100.0):
        img_dir = config.images_dir() / "20260901" / camera
        img_dir.mkdir(parents=True, exist_ok=True)
        img = img_dir / f"{sample_id}.jpg"
        Image.new("RGB", (320, 320), (30, 30, 30)).save(img)
        with db.session() as s:
            s.add(
                Sample(
                    id=sample_id, camera=camera, timestamp=ts, event_id=None,
                    frame_index=0, image_path=str(img), source=source,
                    status="collected", image_domain="detector_region",
                    created_at=utcnow(),
                )
            )
            s.commit()

    def test_a_marked_false_positive_survives_a_tight_cap(self, config, db):
        for i, sid in enumerate(("pos1", "pos2", "pos3")):
            self._seed_positive(config, db, sid, ts=float(i))
        self._seed(config, db, "mined1", "background", ts=100.0)
        self._seed(config, db, "marked1", "frigate_fp", ts=999.0)
        summary = DatasetBuilder(config, db).build(
            "vfpoutranks", verified_only=False, background_ratio=0.5
        )
        emitted = {r["sample_id"] for r in iter_manifest(summary.root / "manifest.jsonl")}
        assert "marked1" in emitted, summary


class TestSplitsNeverLeakASession:
    """A dataset version must be trainable by the pipeline that consumes it.

    `dataset build` assigned each sample to a split from a hash of its own
    sample_id, so two crops of one event -- or two events six minutes apart on
    the same camera -- could land on opposite sides of the split. `v022` had 259
    of 512 sessions spanning more than one split, and `v023s` built that way had
    257 session leaks and one duplicate image across splits. The new pipeline's
    split validator refuses such a dataset outright, so the build succeeded and
    `train-v2` then failed at `_prepare` -- the version was produced but never
    usable, and the failure surfaced far from its cause.

    Validation on leaked data measures memorisation, so whole sessions must be
    assigned together. That is what `tools/session_resplit.py` had to repair by
    hand; the builder should not emit the leak in the first place.
    """

    def _seed(self, config, db, sample_id, camera, timestamp):
        img_dir = config.images_dir() / "20260901" / camera
        img_dir.mkdir(parents=True, exist_ok=True)
        img = img_dir / f"{sample_id}.jpg"
        Image.new("RGB", (320, 320), (30, 30, 30)).save(img)
        with db.session() as s:
            s.add(
                Sample(
                    id=sample_id, camera=camera, timestamp=timestamp,
                    event_id=f"e{sample_id}", frame_index=0, image_path=str(img),
                    status="collected", image_domain="detector_region",
                    frigate_label="person", created_at=utcnow(),
                )
            )
            s.flush()
            s.add(
                Annotation(
                    id=f"a{sample_id}", sample_id=sample_id, source="vlm",
                    label="person", x1=0.1, y1=0.1, x2=0.6, y2=0.8,
                    confidence=0.9, verified=1, created_at=utcnow(),
                )
            )
            s.commit()

    def test_crops_of_one_session_land_in_one_split(self, config, db):
        base = 1_790_000_000.0
        ids = [f"sess{i}" for i in range(30)]
        for i, sid in enumerate(ids):
            self._seed(config, db, sid, "front", base + i * 5.0)
        summary = DatasetBuilder(config, db).build("vsessions", verified_only=False)

        splits: dict[str, set[str]] = {}
        for record in iter_manifest(summary.root / "manifest.jsonl"):
            session = (record["camera"], int(record["timestamp"] // 21600))
            splits.setdefault(str(session), set()).add(record["split"])
        leaking = {s: v for s, v in splits.items() if len(v) > 1}
        assert not leaking, leaking


def _seed_false_positive(config, db, sample_id="fp1"):
    img_dir = config.images_dir() / "20260901" / "camera2"
    img_dir.mkdir(parents=True, exist_ok=True)
    img = img_dir / f"{sample_id}.jpg"
    Image.new("RGB", (320, 320), (10, 10, 10)).save(img)
    with db.session() as s:
        s.add(
            Sample(
                id=sample_id, camera="camera2", timestamp=300.0, event_id="e3",
                frame_index=0, image_path=str(img), status="collected",
                image_domain="detector_region", source="frigate_fp",
                frigate_label="cat", created_at=utcnow(),
            )
        )
        s.commit()


def _write_decision(config, sample_id, status, conditions=()):
    import json as _json

    root = config.resolve(config.audit.output) / sample_id
    root.mkdir(parents=True, exist_ok=True)
    (root / "decision.json").write_text(
        _json.dumps({"decision": {"status": status, "failing_conditions": list(conditions)}}),
        encoding="utf-8",
    )


def test_operator_marked_false_positive_the_audit_keeps_is_not_a_negative(config, db, tmp_path):
    """A reviewed KEEP outranks the operator's earlier false-positive mark.

    The background pass emits `frigate_fp` rows without consulting the audit,
    so a mark the audit later overturned (the crop did hold a cat) was emitted
    as an empty-label image -- teaching the detector that a real object is
    background. The mark records what someone believed at the time; the audit
    records what the reader saw.
    """
    _seed_sample(config, db, "s1")
    _seed_false_positive(config, db, "fp1")
    _write_decision(config, "fp1", "KEEP")

    summary = DatasetBuilder(config, db).build("v001", background_ratio=1.0)

    assert summary.background_negatives == 0
    root = config.datasets_dir() / "v001"
    assert not (root / "images" / "train" / "fp1.jpg").exists()


def test_operator_mark_the_audit_confirms_still_becomes_a_negative(config, db, tmp_path):
    """The suppression must be targeted: a confirmed DROP still trains as background."""
    _seed_sample(config, db, "s1")
    _seed_false_positive(config, db, "fp2")
    _write_decision(config, "fp2", "DROP", conditions=["object_present"])

    summary = DatasetBuilder(config, db).build("v001", background_ratio=1.0)

    assert summary.background_negatives == 1
    root = config.datasets_dir() / "v001"
    assert (root / "images" / "train" / "fp2.jpg").is_file()
    assert (root / "labels" / "train" / "fp2.txt").read_text().strip() == ""
