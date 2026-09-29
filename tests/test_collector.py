"""Collector integration tests (Frigate HTTP replaced by a fake client)."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pytest
from sqlalchemy import text

from frigate_learn.collection.collector import Collector
from frigate_learn.config import AppConfig
from frigate_learn.db import Database
from frigate_learn.frigate.client import FrigateAPIError
from frigate_learn.frigate.events import parse_event
from frigate_learn.frigate.region import region_crop_geometry
from frigate_learn.frigate.reviews import parse_review
from frigate_learn.models import Annotation, Sample


class FakeFrigate:
    """Duck-typed stand-in for FrigateClient."""

    def __init__(
        self,
        reviews_raw: list[dict],
        events_raw: dict[str, dict],
        fail_ids: set[str] | None = None,
        frame_sizes: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self.reviews = [parse_review(r) for r in reviews_raw]
        self.events = {eid: parse_event(raw) for eid, raw in events_raw.items()}
        self.fail_ids = fail_ids or set()
        self.closed = False
        self.downloads: list[tuple[str, str, Path, object]] = []
        self.frame_sizes = frame_sizes or {"front": (1280, 720)}

    def get_camera_frame_sizes(self) -> dict[str, tuple[int, int]]:
        return dict(self.frame_sizes)

    def list_reviews(self, after, before=None, cameras=None, labels=None,
                     severity=None, limit=None, **kw):
        return self.reviews

    def get_event(self, event_id: str) -> object:
        if event_id in self.fail_ids:
            raise FrigateAPIError("boom", status_code=404, url=f"/api/events/{event_id}")
        return self.events[event_id]

    def download_clean_snapshot(self, event_id: str, output_path, timestamp=None) -> str:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\xff\xd8\xff\xe0fakejpeg-" + event_id.encode())
        self.downloads.append(("clean", event_id, dest, timestamp))
        return str(dest)

    def download_event_snapshot(self, event_id: str, output_path) -> str:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"annotated-" + event_id.encode())
        self.downloads.append(("debug", event_id, dest))
        return str(dest)

    def download_region_crop(self, event_id, output_path, height, timestamp=None) -> str:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\xff\xd8\xff\xe0fakecrop-" + event_id.encode())
        self.downloads.append(("crop", event_id, dest, {"height": height, "timestamp": timestamp}))
        return str(dest)

    def download_annotated_crop(self, event_id, output_path) -> str:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"annotated-crop-" + event_id.encode())
        self.downloads.append(("debug-crop", event_id, dest))
        return str(dest)

    def close(self) -> None:
        self.closed = True


def _review(r_id: str, camera: str, start: float, detections: list[str]) -> dict:
    return {
        "id": r_id,
        "camera": camera,
        "severity": "detection",
        "start_time": start,
        "end_time": start + 60,
        "thumb_path": "/x",
        "data": {"detections": detections},
    }


_MISSING = object()


def _event(e_id: str, camera: str, label: str, start: float,
           end_time: object = _MISSING, box=None, score: float = 0.9) -> dict:
    resolved_end = start + 60 if end_time is _MISSING else end_time
    return {
        "id": e_id,
        "camera": camera,
        "label": label,
        "start_time": start,
        "end_time": resolved_end,
        "top_score": 0.8,
        "false_positive": False,
        "zones": [],
        "has_clip": True,
        "has_snapshot": True,
        "box": box or [0.1, 0.2, 0.3, 0.6],
        "data": {"score": score},
    }


class SharedFrameFake(FakeFrigate):
    """Downloads a constant blob so distinct events share one exact frame."""

    def download_clean_snapshot(self, event_id: str, output_path, timestamp=None) -> str:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\xff\xd8\xff\xe0fakejpeg-same-frame")
        self.downloads.append(("clean", event_id, dest, timestamp))
        return str(dest)


def test_happy_path(config, db, tmp_path):
    config.collection.region_crop = False
    fake = FakeFrigate(
        reviews_raw=[
            _review("r1", "front", 200, ["e1"]),
            _review("r2", "front", 100, ["e2", "e3"]),
        ],
        events_raw={
            "e1": _event("e1", "front", "person", 200),
            "e2": _event("e2", "front", "car", 100),
            "e3": _event("e3", "front", "dog", 90),
        },
    )
    collector = Collector(config, db, client=fake)
    summary = collector.collect(from_ts=0)

    assert summary.new_samples == 3
    assert summary.new_annotations == 3
    assert summary.events_found == 3
    assert summary.events_new == 3
    assert summary.duplicate_samples == 0
    assert summary.failures == 0
    assert summary.job_id is not None
    assert fake.closed is True

    with db.session() as s:
        rows = s.query(Sample).all()
    assert len(rows) == 3
    row = {r.event_id: r for r in rows}["e1"]
    assert row.camera == "front"
    assert row.frigate_label == "person"
    assert row.frigate_score == 0.9
    assert (row.frigate_x1, row.frigate_y1, row.frigate_x2, row.frigate_y2) == (0.1, 0.2, 0.4, 0.8)
    image = Path(row.image_path)
    assert image.is_file()
    assert row.image_hash == hashlib.sha256(image.read_bytes()).hexdigest()
    assert row.status == "collected"

    # day folder scheme: events are >0 unix so they fall under a fixed day
    assert image.parent.name == "front"


def test_idempotent_second_run(config, db):
    config.collection.region_crop = False
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1", "e2"])],
        events_raw={
            "e1": _event("e1", "front", "person", 200),
            "e2": _event("e2", "front", "car", 150),
        },
    )
    collector = Collector(config, db, client=fake)
    first = collector.collect(from_ts=0)
    assert first.new_samples == 2

    fake2 = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1", "e2"])],
        events_raw={
            "e1": _event("e1", "front", "person", 200),
            "e2": _event("e2", "front", "car", 150),
        },
    )
    second = Collector(config, db, client=fake2).collect(from_ts=0)
    assert second.new_samples == 0
    assert second.duplicate_samples == 2
    assert second.events_new == 0

    with db.session() as s:
        count = s.execute(text("SELECT COUNT(*) FROM samples")).scalar()
    assert count == 2


def test_shared_event_deduped_across_reviews(config, db):
    config.collection.region_crop = False
    fake = FakeFrigate(
        reviews_raw=[
            _review("r1", "front", 200, ["e1"]),
            _review("r2", "front", 195, ["e1"]),
        ],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.events_found == 1
    assert summary.new_samples == 1


def test_failures_recorded(config, db):
    config.collection.region_crop = False
    fake = FakeFrigate(
        reviews_raw=[
            _review("r1", "front", 200, ["e_ok", "e_fail"]),
        ],
        events_raw={"e_ok": _event("e_ok", "front", "person", 200)},
        fail_ids={"e_fail"},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 1
    assert summary.failures == 1

    with db.session() as s:
        failures = s.execute(
            text("SELECT event_id, error FROM collection_failures")
        ).all()
        jobs = s.execute(text("SELECT status FROM jobs")).all()
    assert [(f.event_id) for f in failures] == ["e_fail"]
    assert "boom" in failures[0].error
    assert jobs[0].status == "finished"


def test_incomplete_event_skipped_when_completed_only(config, db):
    config.collection.region_crop = False
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e_pending"])],
        events_raw={
            "e_pending": _event("e_pending", "front", "person", 200, end_time=None),
        },
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 0
    assert summary.failures == 1
    with db.session() as s:
        error = s.execute(
            text("SELECT error FROM collection_failures")
        ).scalar()
    assert "not completed" in error


def test_keep_annotated_snapshots(config, db):
    config.collection.region_crop = False
    config.collection.keep_annotated_snapshots = True
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 1
    with db.session() as s:
        row = s.query(Sample).one()
    assert row.debug_image_path is not None
    assert Path(row.debug_image_path).is_file()


def test_labels_cameras_filters_passthrough(config, db):
    config.collection.region_crop = False

    class RecordingFake(FakeFrigate):
        def __init__(self):
            super().__init__([], {})
            self.last_kwargs = None

        def list_reviews(self, *args, **kwargs):
            self.last_kwargs = kwargs
            return []

    fake = RecordingFake()
    collector = Collector(config, db, client=fake)
    summary = collector.collect(
        from_ts=100,
        to_ts=200,
        cameras=["front"],
        labels=["person"],
        severity=["alert"],
    )
    assert summary.range_from == 100
    assert summary.range_to == 200
    assert fake.last_kwargs is not None
    assert fake.last_kwargs["after"] == 100
    assert fake.last_kwargs["before"] == 200
    assert fake.last_kwargs["cameras"] == ["front"]
    assert fake.last_kwargs["labels"] == ["person"]
    assert fake.last_kwargs["severity"] == ["alert"]


def test_default_collects_region_crops_not_frames(config, db):
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 1
    assert summary.new_annotations == 0
    assert [d[0] for d in fake.downloads] == ["crop"]
    with db.session() as s:
        row = s.query(Sample).one()
        attrs = s.query(Annotation).all()
    assert attrs == []  # crop mode keeps one sample per event; boxes live on the sample
    assert _crop_box(row) == _expected_crop_box()
    image = Path(row.image_path)
    assert image.is_file()
    assert image.read_bytes().startswith(b"\xff\xd8\xff\xe0fakecrop-")


def _crop_box(row) -> tuple[float, float, float, float]:
    return (row.frigate_x1, row.frigate_y1, row.frigate_x2, row.frigate_y2)


def _expected_crop_box() -> tuple[float, float, float, float]:
    box = region_crop_geometry(1280, 720, (0.1, 0.2, 0.4, 0.8), 320)
    assert box is not None
    return box[2]


def test_refresh_images_replaces_prior_samples(config, db):
    config.collection.region_crop = True  # first pass: crop era
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    collector = Collector(config, db, client=fake)
    first = collector.collect(from_ts=0)
    assert first.new_samples == 1
    with db.session() as s:
        old = s.query(Sample).one()
    old_id = old.id
    old_path = Path(old.image_path)
    assert old_path.is_file()

    # second pass with full-frame default + refresh: prior row replaced
    config.collection.region_crop = False
    fake2 = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    second = Collector(config, db, client=fake2).collect(from_ts=0, refresh=True)
    assert second.events_new == 1
    assert [d[0] for d in fake2.downloads] == ["clean"]
    with db.session() as s:
        rows = s.query(Sample).all()
        anns = s.query(Annotation).all()
    assert len(rows) == 1  # replaced, not appended
    assert rows[0].id != old_id
    assert not old_path.exists()  # old crop image file removed
    assert rows[0].image_path != str(old_path)
    assert Path(rows[0].image_path).is_file()
    assert len(anns) == 1  # full-frame pass writes the Frigate box annotation


def test_region_crop_opt_in_collects_crops(config, db):
    config.collection.region_crop = True
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 1
    assert summary.new_annotations == 0
    assert [d[0] for d in fake.downloads] == ["crop"]
    with db.session() as s:
        row = s.query(Sample).one()
        attrs = s.query(Annotation).all()
    assert attrs == []
    assert _crop_box(row) == _expected_crop_box()
    image = Path(row.image_path)
    assert image.is_file()
    assert image.read_bytes().startswith(b"\xff\xd8\xff\xe0fakecrop-")


def test_region_crop_converts_box_to_crop_space(config, db):
    config.collection.region_crop = True
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200, box=[0.1, 0.2, 0.3, 0.6])},
    )
    Collector(config, db, client=fake).collect(from_ts=0)
    with db.session() as s:
        row = s.query(Sample).one()
    assert _crop_box(row) == _expected_crop_box()


def test_region_crop_missing_frame_size_fails_event(config, db):
    config.collection.region_crop = True
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "other_cam", 200, ["e1"])],
        events_raw={"e1": _event("e1", "other_cam", "person", 200)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 0
    assert summary.failures == 1


def test_region_crop_opt_in_height_from_training(config, db):
    config.collection.region_crop = True
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    Collector(config, db, client=fake).collect(from_ts=0)
    calls = [d for d in fake.downloads if d[0] == "crop"]
    assert calls[0][3]["height"] == config.training.image_size


def test_region_crop_configured_height(config, db):
    config.collection.region_crop = True
    config.collection.region_crop_height = 512
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    Collector(config, db, client=fake).collect(from_ts=0)
    calls = [d for d in fake.downloads if d[0] == "crop"]
    assert calls[0][3]["height"] == 512


def test_region_crop_skips_degenerate_box(config, db):
    config.collection.region_crop = True
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e_bad"])],
        events_raw={
            "e_bad": _event("e_bad", "front", "person", 200, box=[0.0, 0.0, 0.0, 0.0]),
        },
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 0
    assert summary.skipped_no_box == 1
    assert fake.downloads == []
    with db.session() as s:
        assert s.query(Sample).count() == 0


def test_region_crop_forces_single_frame(config, db):
    config.collection.region_crop = True
    config.sampling.enabled = True
    config.sampling.max_samples_per_event = 3
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 1
    crops = [d for d in fake.downloads if d[0] == "crop"]
    assert len(crops) == 1
    assert crops[0][3]["timestamp"] is None


def test_region_crop_debug_uses_annotated_crop(config, db):
    config.collection.region_crop = True
    config.collection.keep_annotated_snapshots = True
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 1
    kinds = [d[0] for d in fake.downloads]
    assert "debug-crop" in kinds
    assert "clean" not in kinds
    assert "debug" not in kinds


def test_same_frame_events_merged_into_one_sample(config, db):
    config.collection.region_crop = False
    config.collection.concurrency = 1
    fake = SharedFrameFake(
        reviews_raw=[_review("r1", "front", 200, ["e1", "e2"])],
        events_raw={
            "e1": _event("e1", "front", "person", 200),
            "e2": _event("e2", "front", "car", 200, box=[0.5, 0.1, 0.4, 0.6]),
        },
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.events_new == 2
    assert summary.new_samples == 1
    assert summary.merged_events == 1
    assert summary.failures == 0

    with db.session() as s:
        samples = s.query(Sample).all()
        anns = s.query(Annotation).all()
    assert len(samples) == 1
    sample = samples[0]
    assert sample.event_id == "e1"
    assert len(anns) == 2
    assert {a.event_id for a in anns} == {"e1", "e2"}
    assert all(a.source == "frigate" for a in anns)
    by_event = {a.event_id: a for a in anns}
    assert by_event["e1"].label == "person"
    assert by_event["e2"].label == "car"
    assert (by_event["e2"].x1, by_event["e2"].y1, by_event["e2"].x2, by_event["e2"].y2) == (0.5, 0.1, 0.9, 0.7)
    image = Path(sample.image_path)
    assert image.is_file()
    remaining = list(config.images_dir().rglob("*.jpg"))
    assert len(remaining) == 1  # the second download was deleted

    # the merged event's downloaded image was removed, only e1's file lives on
    assert len(fake.downloads) == 2


def test_same_frame_merge_idempotent_rerun(config, db):
    config.collection.region_crop = False
    config.collection.concurrency = 1
    fake = SharedFrameFake(
        reviews_raw=[_review("r1", "front", 200, ["e1", "e2"])],
        events_raw={
            "e1": _event("e1", "front", "person", 200),
            "e2": _event("e2", "front", "car", 200),
        },
    )
    first = Collector(config, db, client=fake).collect(from_ts=0)
    assert first.merged_events == 1
    with db.session() as s:
        assert s.query(Annotation).count() == 2

    second = Collector(config, db, client=SharedFrameFake(
        reviews_raw=[_review("r1", "front", 200, ["e1", "e2"])],
        events_raw={
            "e1": _event("e1", "front", "person", 200),
            "e2": _event("e2", "front", "car", 200),
        },
    )).collect(from_ts=0)
    assert second.events_new == 0
    assert second.merged_events == 0
    assert second.new_samples == 0
    with db.session() as s:
        assert s.query(Sample).count() == 1
        assert s.query(Annotation).count() == 2  # no duplicate annotation


def test_same_event_temporal_duplicate_frame_not_reannotated(config, db):
    config.collection.region_crop = False
    config.collection.concurrency = 1
    config.sampling.enabled = True
    config.sampling.max_samples_per_event = 2
    fake = SharedFrameFake(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 1
    assert summary.merged_events == 0
    with db.session() as s:
        assert s.query(Sample).count() == 1
        assert s.query(Annotation).count() == 1


def test_delete_event_merged_removes_only_that_annotation(config, db):
    config.collection.region_crop = False
    img_dir = config.images_dir() / "20260901" / "front"
    img_dir.mkdir(parents=True, exist_ok=True)
    image = img_dir / "s1.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0fake")
    with db.session() as s:
        s.add(Sample(id="s1", camera="front", timestamp=200.0, event_id="e1",
                     image_path=str(image), source="frigate", status="collected"))
        s.flush()
        s.add(Annotation(id="a1", sample_id="s1", source="frigate", event_id="e1",
                         label="person", x1=0.1, y1=0.1, x2=0.4, y2=0.6, verified=0))
        s.add(Annotation(id="a2", sample_id="s1", source="frigate", event_id="e2",
                         label="car", x1=0.5, y1=0.1, x2=0.9, y2=0.7, verified=0))
        s.commit()

    collector = Collector(config, db, client=SharedFrameFake([], {}))
    assert collector._delete_event("e2") == 0  # only e2's annotation removed
    with db.session() as s:
        anns = s.query(Annotation).all()
        samples = s.query(Sample).all()
    assert [a.event_id for a in anns] == ["e1"]
    assert len(samples) == 1
    assert image.is_file()

    assert collector._delete_event("e1") == 1  # last annotation gone -> sample deleted
    with db.session() as s:
        assert s.query(Sample).count() == 0
        assert s.query(Annotation).count() == 0
    assert not image.exists()


def test_false_positive_events_become_negative_samples(config, db, tmp_path):
    config.collection.region_crop = False
    fp_event = _event("e1", "front", "cat", 200)
    fp_event["false_positive"] = True
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1", "e2"])],
        events_raw={"e1": fp_event, "e2": _event("e2", "front", "person", 150)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 2
    assert summary.false_positive_samples == 1

    with db.session() as s:
        rows = {r.event_id: r for r in s.query(Sample).all()}
        anns = {a.sample_id for a in s.query(Annotation).all()}
    assert rows["e1"].source == "frigate_fp"
    assert rows["e1"].frigate_label == "cat"          # metadata kept for the audit
    assert rows["e2"].source == "frigate"
    assert rows["e1"].id not in anns                  # no training label from an FP


def test_false_positive_event_crop_keeps_domain(config, db, tmp_path):
    config.collection.region_crop = True
    fp_event = _event("e1", "cat_cam", "cat", 200)
    fp_event["false_positive"] = True
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "cat_cam", 200, ["e1"])],
        events_raw={"e1": fp_event},
        frame_sizes={"cat_cam": (1280, 720)},
    )
    Collector(config, db, client=fake).collect(from_ts=0)
    with db.session() as s:
        row = s.query(Sample).one()
    assert row.source == "frigate_fp"
    assert row.event_id == "e1"
    assert Path(row.image_path).is_file()


def test_collect_record_job_false_records_no_job(config, db):
    config.collection.region_crop = False
    collector = Collector(config, db, client=FakeFrigate(reviews_raw=[], events_raw={}))
    collector.collect(from_ts=0, record_job=False)
    with db.session() as s:
        count = s.execute(text("SELECT COUNT(*) FROM jobs")).scalar()
    assert count == 0