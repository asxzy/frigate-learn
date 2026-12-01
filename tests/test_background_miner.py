"""Background miner: object-free tiles cut from existing event frames."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from frigate_learn.collection.background import (
    BOX_WINDOW_SECONDS,
    BackgroundMiner,
    _overlaps,
    _round_side,
)
from frigate_learn.models import Sample

W, H = 1280, 720


def _event(
    event_id="e1",
    camera="cat_cam",
    label="cat",
    start_time=1000.0,
    box=(0.05, 0.05, 0.15, 0.20),
    false_positive=False,
):
    from frigate_learn.frigate.events import Event

    return Event(
        id=event_id, camera=camera, label=label, start_time=start_time,
        end_time=start_time + 10.0, top_score=0.6, score=0.6,
        false_positive=false_positive, zones=[], has_clip=None, has_snapshot=True,
        box=box,
    )


def _frame(width=W, height=H, seed=0):
    image = Image.new("RGB", (width, height), (24 + seed, 28, 32))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 180, 140], fill=(190, 40, 40))
    draw.rectangle(
        [width - 40 - seed * 7, height - 30, width - 10, height - 10], fill=(60, 200, 90)
    )
    return image


class FakeClient:
    """Duck-typed stand-in for FrigateClient."""

    def __init__(self, events=None, frame_sizes=None, fail_ids=()):
        self.events = list(events if events is not None else [_event()])
        self.frame_sizes = frame_sizes or {"cat_cam": (W, H)}
        self.fail_ids = set(fail_ids)
        self.downloads: list[tuple[str, int | None, int | None]] = []
        self.closed = False

    def get_camera_frame_sizes(self) -> dict[str, tuple[int, int]]:
        return dict(self.frame_sizes)

    def list_events(self, after=None, before=None, cameras=None, labels=None, limit=None):
        events = list(self.events)
        if cameras:
            events = [e for e in events if e.camera in cameras]
        if labels:
            events = [e for e in events if e.label in labels]
        return events[:limit] if limit else events

    def download_clean_snapshot(self, event_id, output_path, timestamp=None, width=None, height=None):
        if event_id in self.fail_ids:
            raise RuntimeError(f"boom {event_id}")
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _frame(width or W, height or H, seed=int(event_id[1:]) if event_id[1:].isdigit() else 0).save(dest)
        self.downloads.append((event_id, width, height))
        return str(dest)

    def close(self) -> None:
        self.closed = True


def _miner(config, db, client=None, **settings) -> BackgroundMiner:
    config.collection.background.enabled = settings.pop("enabled", True)
    for key, value in settings.items():
        setattr(config.collection.background, key, value)
    return BackgroundMiner(config, db, client=client or FakeClient())


def _manifest(config) -> list[dict]:
    path = config.background_dir() / "mined.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _samples(db) -> list[Sample]:
    with db.session() as session:
        return session.query(Sample).all()


def test_round_side_snaps_to_multiple_of_four_min_300():
    assert _round_side(0) == 300
    assert _round_side(120) == 300
    assert _round_side(301) == 300
    assert _round_side(305) == 304
    assert _round_side(321) == 320


def test_overlaps_uses_half_open_intervals():
    tile = (0.0, 0.0, 10.0, 10.0)
    assert _overlaps(tile, (9.0, 0.0, 20.0, 10.0))
    assert not _overlaps(tile, (10.0, 0.0, 20.0, 10.0))
    assert not _overlaps(tile, (11.0, 11.0, 20.0, 20.0))
    assert _overlaps(tile, (0.0, 0.0, 10.0, 10.0))


def test_mine_requires_a_cropped_image_domain(config, db):
    config.collection.region_crop = False  # -> full_frame
    with pytest.raises(ValueError, match="cropped image domain"):
        _miner(config, db).mine(from_ts=0)


def test_mine_disabled_returns_without_work(config, db):
    client = FakeClient()
    summary = _miner(config, db, client=client, enabled=False).mine(from_ts=0)
    assert summary.error == "background mining disabled"
    assert client.downloads == []


def test_mine_stores_tiles_with_detector_shape(config, db):
    config.collection.region_crop = True
    config.collection.region_crop_height = 320
    client = FakeClient()
    summary = _miner(config, db, client=client, max_per_frame=4).mine(from_ts=0, to_ts=5000)

    assert summary.error is None
    assert summary.frames == 1
    assert summary.stored >= 1
    assert client.downloads == [("e1", W, H)]
    rows = _samples(db)
    assert rows and {r.source for r in rows} == {"background"}
    assert {r.event_id for r in rows} == {None}
    assert {r.camera for r in rows} == {"cat_cam"}
    assert {r.image_domain for r in rows} == {config.collection.image_domain}
    with Image.open(rows[0].image_path) as img:
        assert img.size == (320, 320)


def test_mine_never_tiles_over_an_event_box(config, db):
    """The core invariant: a tile overlapping a recorded object is not a
    background image, and Frigate boxes are frame-relative normalized."""
    config.collection.region_crop = True
    config.collection.region_crop_height = 320
    events = [
        _event(event_id="e1", box=(0.05, 0.05, 0.15, 0.20)),
        _event(event_id="e2", start_time=2000.0, box=(0.70, 0.60, 0.90, 0.90)),
    ]
    summary = _miner(
        config, db, client=FakeClient(events=events), max_per_frame=25, stride_ratio=0.5
    ).mine(from_ts=0, to_ts=5000)

    assert summary.skipped_overlap > 0
    pixel_boxes = [
        (0.05 * W, 0.05 * H, 0.15 * W, 0.20 * H),
        (0.70 * W, 0.60 * H, 0.90 * W, 0.90 * H),
    ]
    for record in _manifest(config):
        tile = tuple(record["tile_box"])
        for box in pixel_boxes:
            assert not _overlaps(tile, box), f"tile {tile} overlaps {box}"


def test_mine_excludes_nearby_events_in_the_time_window(config, db):
    config.collection.region_crop = True
    events = [
        _event(event_id="e1", start_time=1000.0, box=(0.05, 0.05, 0.15, 0.20)),
        _event(event_id="e2", start_time=1000.0 + BOX_WINDOW_SECONDS / 2, box=(0.6, 0.05, 0.7, 0.2)),
    ]
    summary = _miner(
        config, db, client=FakeClient(events=events), max_per_frame=25
    ).mine(from_ts=0, to_ts=5000)
    assert summary.stored >= 1
    blocked = (0.6 * W, 0.05 * H, 0.7 * W, 0.2 * H)
    for record in _manifest(config):
        assert not _overlaps(tuple(record["tile_box"]), blocked)


def test_mine_ignores_tiny_events(config, db):
    config.collection.region_crop = True
    events = [_event(box=(0.4, 0.4, 0.405, 0.405))]
    client = FakeClient(events=events)
    summary = _miner(
        config, db, client=client, max_per_frame=25, stride_ratio=0.5
    ).mine(from_ts=0, to_ts=5000)
    assert summary.stored >= 1


def test_mine_shrinks_tiles_to_fit_a_small_frame(config, db):
    """A served frame smaller than the camera's usual crop still yields tiles:
    dropping the camera would lose exactly the background that needs evidence."""
    config.collection.region_crop = True
    client = FakeClient(
        events=[_event(camera="tiny")], frame_sizes={"tiny": (320, 200)}
    )
    summary = _miner(config, db, client=client).mine(from_ts=0, to_ts=5000)
    assert summary.stored >= 1
    assert summary.skipped_small_frame == 0
    record = _manifest(config)[0]
    assert record["side"] == 100  # half the 200px short side: two positions fit
    assert record["stored_size"] == [320, 320]


def test_mine_skips_frames_too_small_to_tile(config, db):
    config.collection.region_crop = True
    client = FakeClient(events=[_event(camera="stub")], frame_sizes={"stub": (16, 16)})
    summary = _miner(config, db, client=client).mine(from_ts=0, to_ts=5000)
    assert summary.stored == 0
    assert summary.skipped_small_frame == 1
    assert summary.failures == 0
    assert summary.error is None


def test_tile_side_caps_the_stored_crop_median(config, db):
    """camera2-style cameras: a cat fills the frame, so the median crop side is
    the full frame width and an uncapped square tile would never fit."""
    config.collection.region_crop = True
    _seed_wide_sample(config, db, box=(0.0, 0.0, 1.0, 0.5))
    miner = _miner(config, db)
    assert miner._tile_side("front", (W, H)) == 360  # half the 720px short side
    assert miner._tile_side("front", (W, H), (W, H)) == 360
    assert miner._tile_side("unknown_cam", (W, H)) == 300
    assert miner._tile_side("front", (W, H), (320, 200)) == 100


def _seed_wide_sample(config, db, box):
    with db.session() as s:
        s.add(
            Sample(
                id="wide1", camera="front", timestamp=1.0, event_id="e1", frame_index=0,
                image_path=str(config.images_dir() / "wide1.jpg"), image_hash="h",
                source="frigate", status="collected",
                frigate_label="cat",
                frigate_x1=box[0], frigate_y1=box[1], frigate_x2=box[2], frigate_y2=box[3],
                created_at=datetime.now(timezone.utc),
            )
        )
        s.commit()


def test_mine_records_unknown_camera_as_failure(config, db):
    config.collection.region_crop = True
    client = FakeClient(events=[_event(camera="gone")])
    summary = _miner(config, db, client=client).mine(from_ts=0, to_ts=5000)
    assert summary.stored == 0
    assert summary.failures == 1
    assert summary.per_camera == {}


def test_mine_manifest_records_provenance(config, db):
    config.collection.region_crop = True
    _miner(config, db, max_per_frame=1).mine(from_ts=0, to_ts=5000)
    record = _manifest(config)[0]
    assert set(record) >= {
        "sample_id", "camera", "image", "created_at", "detect_size", "served_size",
        "side", "source_event_id", "source_event_start", "tile_box", "timestamp",
    }
    assert record["camera"] == "cat_cam"
    assert record["source_event_id"] == "e1"
    assert record["side"] >= 300
    assert Path(record["image"]).is_absolute() or (config.background_dir() / record["image"]).is_file()


def test_mine_dedups_identical_tiles_across_runs(config, db):
    config.collection.region_crop = True
    first = _miner(config, db, max_per_frame=4).mine(from_ts=0, to_ts=5000)
    assert first.stored >= 1
    second = _miner(config, db, max_per_frame=4).mine(from_ts=0, to_ts=5000)
    assert second.stored == 0
    assert second.skipped_dup == first.tiles
    assert len(_samples(db)) == first.stored


def test_mine_honours_max_per_camera(config, db):
    config.collection.region_crop = True
    events = [_event(event_id=f"e{i}", start_time=1000.0 + i * 60) for i in range(5)]
    summary = _miner(
        config, db, client=FakeClient(events=events), max_per_camera=2
    ).mine(from_ts=0, to_ts=5000)
    assert summary.stored == 2
    assert summary.skipped_cap >= 1


def test_mine_filters_by_camera_and_label(config, db):
    config.collection.region_crop = True
    events = [
        _event(event_id="e1", camera="cat_cam", label="cat"),
        _event(event_id="e2", camera="front", label="person", start_time=3000.0),
    ]
    client = FakeClient(events=events, frame_sizes={"cat_cam": (W, H), "front": (640, 480)})
    _miner(config, db, client=client, cameras=["cat_cam"], classes=["cat"]).mine(
        from_ts=0, to_ts=5000
    )
    assert {e for e, _, _ in client.downloads} == {"e1"}


def test_mine_leaves_no_frame_files_behind(config, db):
    config.collection.region_crop = True
    _miner(config, db).mine(from_ts=0, to_ts=5000)
    leftovers = list(config.images_dir().rglob("bgframe-*"))
    assert leftovers == []


def test_mine_uses_configured_side(config, db):
    config.collection.region_crop = True
    config.collection.region_crop_height = 320
    _miner(config, db, side=200, max_per_frame=2).mine(from_ts=0, to_ts=5000)
    record = _manifest(config)[0]
    assert record["side"] == 300  # _round_side floors at Frigate's 300px minimum
    assert record["stored_size"] == [320, 320]
    with Image.open(_samples(db)[0].image_path) as img:
        assert img.size == (320, 320)


class LiveClient(FakeClient):
    """Adds the recording snapshot and a controllable event log."""

    def __init__(self, cameras=("cat_cam",), quiet=True, vary=True, **kw):
        super().__init__(events=[], frame_sizes={c: (W, H) for c in cameras}, **kw)
        self.cameras = list(cameras)
        self.quiet = quiet
        self.vary = vary
        self.recordings: list[tuple[str, float]] = []

    def list_events(self, after=None, before=None, cameras=None, labels=None, limit=None):
        if before is not None:
            return list(self.events)
        if self.quiet:
            return []
        return [_event(camera=(cameras or self.cameras)[0])]

    def download_recording_snapshot(self, camera, frame_time, output_path, height=None):
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _frame(W, H, seed=len(self.recordings) if self.vary else 0).save(dest)
        self.recordings.append((camera, frame_time))
        return str(dest)


def _live_miner(config, db, client, **settings):
    config.collection.background.enabled = True
    config.collection.background.snapshot_seconds = 4.0
    config.collection.background.snapshot_interval = 2.0
    config.collection.background.snapshot_lag = 10.0
    config.collection.background.max_per_frame = 1
    for key, value in settings.items():
        setattr(config.collection.background, key, value)
    return BackgroundMiner(config, db, client=client)


def test_mine_live_stores_tiles_from_a_quiet_camera(config, db):
    config.collection.region_crop = True
    client = LiveClient()
    summary = _live_miner(config, db, client).mine_live(cameras=["cat_cam"])
    assert summary.error is None
    assert summary.frames == 2  # 4s / 2s interval
    assert summary.stored == 2
    assert summary.skipped_busy == 0
    assert summary.skipped_present == 0
    assert summary.per_camera == {"cat_cam": 2}
    assert {r.camera for r in _samples(db)} == {"cat_cam"}
    rows = _manifest(config)
    assert len(rows) == 2
    assert rows[0]["source_event_id"] == ""  # no event stands behind a live frame
    assert rows[0]["side"] == 300  # no stored samples for this camera yet


def test_mine_live_asks_the_recording_for_a_past_frame(config, db):
    """The recording is written in segments; 'now' is not on disk yet."""
    import time as _time

    config.collection.region_crop = True
    client = LiveClient()
    _live_miner(config, db, client, snapshot_seconds=2.0, snapshot_interval=2.0).mine_live(
        cameras=["cat_cam"]
    )
    assert len(client.recordings) == 1
    camera, frame_time = client.recordings[0]
    assert camera == "cat_cam"
    assert frame_time < _time.time() - 5


def test_mine_live_skips_a_busy_camera(config, db):
    config.collection.region_crop = True
    client = LiveClient(quiet=False)
    summary = _live_miner(config, db, client).mine_live(cameras=["cat_cam"])
    assert summary.frames == 0
    assert summary.stored == 0
    assert summary.skipped_busy == 2
    assert client.recordings == []


def test_mine_live_verifies_presence_even_when_the_flag_is_off(config, db, monkeypatch):
    """A live frame has no boxes to test, so an object in it is only findable
    by asking; a wrong empty label teaches a false negative."""
    config.collection.region_crop = True
    config.collection.background.verify_presence = False
    seen = []

    class _Verdict:
        object_present = True

    class _Reconciler:
        def presence(self, path):
            seen.append(path)
            return _Verdict()

    monkeypatch.setattr(
        "frigate_learn.audit.runner.build_reconciler", lambda audit: _Reconciler()
    )
    summary = _live_miner(config, db, LiveClient()).mine_live(cameras=["cat_cam"])
    assert seen
    assert summary.stored == 0
    assert summary.skipped_present == summary.tiles
    assert _samples(db) == []


def test_mine_live_keeps_verified_empty_tiles(config, db, monkeypatch):
    config.collection.region_crop = True

    class _Verdict:
        object_present = False

    monkeypatch.setattr(
        "frigate_learn.audit.runner.build_reconciler",
        lambda audit: type("R", (), {"presence": lambda self, path: _Verdict()})(),
    )
    summary = _live_miner(config, db, LiveClient()).mine_live(cameras=["cat_cam"])
    assert summary.stored == summary.frames == 2


def test_mine_live_keeps_tiles_when_the_reader_is_unavailable(config, db, monkeypatch):
    config.collection.region_crop = True
    monkeypatch.setattr(
        "frigate_learn.audit.runner.build_reconciler",
        lambda audit: (_ for _ in ()).throw(RuntimeError("no vlm")),
    )
    summary = _live_miner(config, db, LiveClient()).mine_live(cameras=["cat_cam"])
    assert summary.stored == 2  # transport failure must not delete evidence


def test_mine_runs_both_passes(config, db, monkeypatch):
    config.collection.region_crop = True
    client = LiveClient()
    client.events = [_event()]
    _live_miner(config, db, client, snapshot=True).mine(from_ts=0, to_ts=5000)
    assert client.downloads == [("e1", W, H)]
    assert client.recordings  # the live pass ran too


def test_mine_live_respects_the_per_camera_cap(config, db):
    config.collection.region_crop = True
    _live_miner(config, db, LiveClient(), max_per_camera=1).mine_live(cameras=["cat_cam"])
    assert len(_samples(db)) == 1


def test_mine_live_dedups_an_unchanging_scene(config, db):
    config.collection.region_crop = True
    client = LiveClient(vary=False)
    first = _live_miner(config, db, client, max_per_camera=1).mine_live(cameras=["cat_cam"])
    assert first.stored == 1
    second = _live_miner(config, db, client, max_per_camera=1).mine_live(cameras=["cat_cam"])
    assert second.stored == 0
    assert second.skipped_dup >= 1


def test_mining_never_touches_the_frozen_eval_manifest(config, db):
    config.collection.region_crop = True
    eval_manifest = config.background_dir() / "manifest.jsonl"
    eval_manifest.parent.mkdir(parents=True, exist_ok=True)
    eval_manifest.write_text('{"sample_id": "frozen", "camera": "deck"}\n', encoding="utf-8")
    client = LiveClient()
    _live_miner(config, db, client, max_per_camera=1).mine_live(cameras=["cat_cam"])
    assert eval_manifest.read_text(encoding="utf-8") == '{"sample_id": "frozen", "camera": "deck"}\n'
    assert (config.background_dir() / "mined.jsonl").is_file()
    assert len(_manifest(config)) == 1


class TestClassAwareEmptiness:
    """A background tile is empty *of the classes being trained*, not of matter.

    On 2026-11-30 camera2's empty food bowl produced `cat: 0.988` for 130s at a
    time. The bowl is a real object, so the miner's label-free presence question
    ("is any object present?") answered yes for every frame of that camera, and
    camera2 ended the day with 1 background tile against deck's 179 -- the
    camera whose false positive mattered most was the one camera that could not
    contribute a negative.

    Asked the label-aware question instead, the same reader scores
    `cat 0.016 / dog 0.020 / person 0.001 / car 0.001` on that bowl frame: it
    knows none of the tracked classes are there. Emptiness must therefore be
    judged against the classes the model is trained to find.
    """

    def test_a_bowl_is_empty_when_only_tracked_classes_matter(
        self, config, db, monkeypatch
    ):
        config.collection.region_crop = True
        config.classes = ["cat", "person"]

        class _Verdict:
            object_present = True

        class _LabelVerdict:
            def __init__(self, agrees):
                self.label_agrees = agrees
                self.box_covers_object = agrees

        class _Reconciler:
            def presence(self, path):
                return _Verdict()

            def agree(self, path, label):
                return _LabelVerdict(False)

        monkeypatch.setattr(
            "frigate_learn.audit.runner.build_reconciler", lambda audit: _Reconciler()
        )
        summary = _live_miner(config, db, LiveClient()).mine_live(cameras=["cat_cam"])
        assert summary.stored == summary.frames > 0

    def test_a_real_cat_still_blocks_the_tile(self, config, db, monkeypatch):
        config.collection.region_crop = True
        config.classes = ["cat"]

        class _LabelVerdict:
            def __init__(self, agrees):
                self.label_agrees = agrees
                self.box_covers_object = agrees

        class _Reconciler:
            def presence(self, path):
                class _V:
                    object_present = True

                return _V()

            def agree(self, path, label):
                return _LabelVerdict(label == "cat")

        monkeypatch.setattr(
            "frigate_learn.audit.runner.build_reconciler", lambda audit: _Reconciler()
        )
        summary = _live_miner(config, db, LiveClient()).mine_live(cameras=["cat_cam"])
        assert summary.stored == 0
        assert summary.skipped_present == summary.tiles
