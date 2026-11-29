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