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


def _frame_bytes(width=None, height=None, tag: str = "") -> bytes:
    """A real, decodable frame — the detector domain opens and re-crops it.

    ``tag`` varies the whole frame so distinct events are distinct to both the
    SHA-256 and the perceptual hash; without it every frame is identical (which
    is what the shared-frame merge test wants).
    """
    import io

    from PIL import Image

    size = (int(width or 64), int(height or 36))
    colour = (30, 60, 90)
    image = Image.new("RGB", size, colour)
    if tag:
        digest = hashlib.sha256(tag.encode()).digest()
        colour = (digest[0], digest[1], digest[2])
        image = Image.new("RGB", size, colour)
        # a solid frame hashes the same for every colour under dhash (no
        # luminance gradient), so add an edge at a tag-dependent position
        edge = 1 + digest[1] % max(1, size[0] - 2)
        for x in range(edge):
            for y in range(size[1]):
                image.putpixel((x, y), (255 - colour[0], 255 - colour[1], 255 - colour[2]))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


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

    def download_clean_snapshot(
        self, event_id: str, output_path, timestamp=None, width=None, height=None
    ) -> str:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_frame_bytes(width, height, tag=event_id))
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
           end_time: object = _MISSING, box=None, score: float = 0.9,
           region=None) -> dict:
    resolved_end = start + 60 if end_time is _MISSING else end_time
    data: dict = {"score": score}
    if region is not None:
        data["region"] = region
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
        "data": data,
    }


class SharedFrameFake(FakeFrigate):
    """Downloads a constant blob so distinct events share one exact frame."""

    def download_clean_snapshot(
        self, event_id: str, output_path, timestamp=None, width=None, height=None
    ) -> str:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_frame_bytes(width, height))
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


def test_default_collects_the_detector_region(config, db):
    """The default is what the detector is fed: the padded region canvas.

    front is 1280x720 and the fixture box is xywh [0.1, 0.2, 0.3, 0.6], so the
    region is 1.35 x 432 = 580 px centred on the box: (30, 70, 610, 650). That
    fits inside the frame, so this canvas has no padding -- but it is still not
    the snapshot crop (300/1.1, 320 px tall).
    """
    assert config.collection.image_domain == "detector_region"
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "person", 200)},
    )
    summary = Collector(config, db, client=fake).collect(from_ts=0)
    assert summary.new_samples == 1
    assert summary.new_annotations == 0
    # the frame is fetched whole (no server-side crop), at the detect resolution
    assert [d[0] for d in fake.downloads] == ["clean"]
    with db.session() as s:
        row = s.query(Sample).one()
        attrs = s.query(Annotation).all()
    assert attrs == []  # the box lives on the sample, as in crop mode

    assert row.image_domain == "detector_region"
    assert row.region_source == "derived"  # the fixture carries no data.region
    assert (row.frame_width, row.frame_height) == (1280, 720)
    assert (
        row.region_x1,
        row.region_y1,
        row.region_x2,
        row.region_y2,
    ) == (0.0234375, 0.09722222222222222, 0.4765625, 0.9027777777777778)
    assert _crop_box(row) == pytest.approx(
        (0.16896551724137931, 0.1275862068965517, 0.8310344827586207, 0.8724137931034483)
    )

    image = Path(row.image_path)
    assert image.is_file()
    assert image.suffix == ".png"  # lossless: no second encode after the fetch
    from PIL import Image as _Image

    with _Image.open(image) as handle:
        assert handle.size == (580, 580)


def test_default_pads_the_region_black_when_it_overflows_the_frame(config, db):
    """A frame-wide box yields a region bigger than the frame: black remainder.

    1728x1728 on 1280x720 is 69.1% black -- the input the snapshot crop never
    contained, and the reason the deployed model called black "cat".
    """
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={"e1": _event("e1", "front", "cat", 200, box=[0.0, 0.9, 1.0, 0.05])},
    )
    Collector(config, db, client=fake).collect(from_ts=0)
    with db.session() as s:
        row = s.query(Sample).one()
    assert (row.region_x1, row.region_y1, row.region_x2, row.region_y2) == (
        0.0,
        0.0,
        1.35,
        2.4,
    )
    from PIL import Image as _Image

    with _Image.open(Path(row.image_path)) as handle:
        image = handle.convert("RGB")
    assert image.size == (1728, 1728)
    assert image.getpixel((10, 10)) != (0, 0, 0)  # frame pasted top-left
    assert image.getpixel((1700, 1700)) == (0, 0, 0)  # remainder is black


def test_data_region_from_the_api_is_used_verbatim(config, db):
    """data.region is authoritative -- never recomputed from the box."""
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "front", 200, ["e1"])],
        events_raw={
            "e1": _event(
                "e1", "front", "cat", 200, box=[0.0, 0.9, 1.0, 0.05],
                region=[0.0, 0.0, 0.5, 0.8888888888888888],
            )
        },
    )
    Collector(config, db, client=fake).collect(from_ts=0)
    with db.session() as s:
        row = s.query(Sample).one()
    assert row.region_source == "api"
    assert (
        row.region_x1,
        row.region_y1,
        row.region_x2,
        row.region_y2,
    ) == (0.0, 0.0, 0.5, 0.8888888888888888)
    from PIL import Image as _Image

    with _Image.open(Path(row.image_path)) as handle:
        assert handle.size == (640, 640)  # 0.5 * 1280


class _GreyFrameFake(FakeFrigate):
    """Serves a neutral-chroma frame so a conformance comparison can be exact.

    The decoded frame is kept because the collector deletes its intermediate
    JPEG; comparing against the bytes it actually received is what makes the
    comparison exact rather than merely close.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.served_rgb = None

    def download_clean_snapshot(
        self, event_id: str, output_path, timestamp=None, width=None, height=None
    ) -> str:
        import io

        from PIL import Image

        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (int(width), int(height)), (128, 128, 128))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95)
        dest.write_bytes(buffer.getvalue())
        with Image.open(dest) as handle:
            self.served_rgb = handle.convert("RGB").copy()
        self.downloads.append(("clean", event_id, dest, timestamp))
        return str(dest)


def test_stored_sample_is_the_tensor_frigate_would_feed_the_model(config, db):
    """Acceptance test for docs/frigate-detector-preprocessing.md.

    Replaying the recorded camera2 cat event through the collector must produce
    the image Frigate's own ``yuv_crop_and_resize`` + ``yuv_region_2_rgb`` build
    for the same frame and region. The served frame is neutral grey, so the two
    are compared bit for bit and the only thing under test is the region
    geometry: side, paste offset, and the black remainder.
    """
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from frigate_reference import region_2_rgb, to_yuv

    frame_w, frame_h = 640, 360
    region_px = (0, 0, 860, 860)
    normalized = (
        region_px[0] / frame_w,
        region_px[1] / frame_h,
        region_px[2] / frame_w,
        region_px[3] / frame_h,
    )
    fake = _GreyFrameFake(
        reviews_raw=[_review("r1", "deck", 200, ["e1"])],
        events_raw={
            "e1": _event(
                "e1", "deck", "cat", 200,
                box=[0.0, 0.90, 1.0, 0.05], region=list(normalized),
            )
        },
        frame_sizes={"deck": (frame_w, frame_h)},
    )
    Collector(config, db, client=fake).collect(from_ts=0)

    with db.session() as s:
        row = s.query(Sample).one()
    assert row.image_domain == "detector_region"
    assert row.region_source == "api"
    assert (row.frame_width, row.frame_height) == (frame_w, frame_h)

    from PIL import Image

    reference = region_2_rgb(to_yuv(np.asarray(fake.served_rgb)), region_px)
    with Image.open(Path(row.image_path)) as handle:
        stored = np.asarray(handle.convert("RGB"))

    assert stored.shape == (860, 860, 3)
    assert np.array_equal(reference, stored)


def test_stored_label_is_region_normalized_not_frame_normalized(config, db):
    """A frame-normalized label would train on the wrong pixels.

    The recorded cat box spans almost the whole frame width, but the region is
    860px tall on a 360px frame, so in region coordinates the box collapses into
    the top 42% and the rest is the padding the object was detected next to. The
    events API reports the box as xywh; the stored label is region xyxy.
    """
    frame_w, frame_h = 640, 360
    normalized = (0.0, 0.0, 860 / frame_w, 860 / frame_h)
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "deck", 200, ["e1"])],
        events_raw={
            "e1": _event(
                "e1", "deck", "cat", 200,
                box=[0.0, 0.90, 1.0, 0.05], region=list(normalized),
            )
        },
        frame_sizes={"deck": (frame_w, frame_h)},
    )
    Collector(config, db, client=fake).collect(from_ts=0)
    with db.session() as s:
        row = s.query(Sample).one()

    assert _crop_box(row) == pytest.approx(
        (0.0, 0.90 * frame_h / 860, frame_w / 860, 0.95 * frame_h / 860), abs=1e-6
    )
    assert _crop_box(row) != pytest.approx((0.0, 0.90, 1.0, 0.95), abs=1e-3)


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

def test_local_false_positive_marks_an_event_as_a_negative(config, db):
    """Frigate's own false-positive endpoint requires a Frigate+ key.

    On 2026-11-30 `PUT /api/events/{id}/false_positive` answered
    `{"success": false, "message": "PLUS_API_KEY environment variable is not
    set"}` for every body shape, so an operator on the free build has no way to
    tell the collector that an event was wrong. The model's worst failure of
    that night -- `cat: 0.988` on camera2's empty food bowl, a stationary
    detection lasting 130s -- therefore could not enter training as a negative,
    even though the region canvas that produced it is exactly the image the
    next run needs to see labelled empty.

    Marking is local: it records the operator's verdict in this database and
    never calls Frigate. The next `collect` for that event stores it with
    ``source="frigate_fp"`` and the builder emits it as an empty-label train
    image.
    """
    from frigate_learn.collection.collector import Collector

    collector = Collector(config, db, client=FakeFrigate(reviews_raw=[], events_raw={}))
    assert collector.mark_false_positive("evt-1", camera="camera2", label="cat") is True
    assert collector.is_false_positive("evt-1") is True
    assert collector.is_false_positive("evt-2") is False
    assert collector.mark_false_positive("evt-1", camera="camera2", label="cat") is False


def test_a_locally_marked_event_collects_as_a_negative(config, db):
    """The mark must survive the whole path: collect -> source -> no label."""
    from frigate_learn.collection.collector import Collector

    config.collection.region_crop = True
    event = _event("e1", "cat_cam", "cat", 200)
    fake = FakeFrigate(
        reviews_raw=[_review("r1", "cat_cam", 200, ["e1"])],
        events_raw={"e1": event},
        frame_sizes={"cat_cam": (1280, 720)},
    )
    collector = Collector(config, db, client=fake)
    collector.mark_false_positive("e1", camera="cat_cam", label="cat")
    collector.collect(from_ts=0)
    with db.session() as s:
        row = s.query(Sample).one()
    assert row.source == "frigate_fp"
    assert row.frigate_label == "cat"
