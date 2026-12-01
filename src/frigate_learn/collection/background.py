"""Background-only crop mining (``collection.background``).

Hard negatives normally reach training through the audit: Frigate fires, the
event crop is collected, the reader confirms there is no object there, and the
crop becomes an empty-label image. That loop can only ever see regions the
detector *already* fires on, and only one crop per event — so a camera whose
plain background triggers a confident ``cat`` produces at most a couple of
training samples for it, and the collector's near-duplicate suppression
(``collection.phash_threshold``) drops the repeats before they are stored.

This module closes that gap from the other side. For every event in the window
it downloads the clean **full frame** (``?bbox=0``), tiles it with the same
square geometry the server region crop produces for that camera
(``frigate.region.region_crop_geometry``), and keeps the tiles that no
detection touches. Those tiles are stored as samples with
``source="background"`` and become train-only empty-label images in the
dataset build, so the detector finally sees "this background, no object" from
its own camera.

Invariants this module keeps:

* **Training domain** — a tile is cut in the camera's *detect* frame and
  resized to ``collection.region_crop_height``, exactly what the detector
  receives for a region crop. ``region_crop: false`` is refused outright.
* **Never relabel an object** — a tile that intersects any box of an event
  within ±2 s of the frame is rejected. The check over-rejects rather than
  guessing, because a wrong negative teaches the model to miss real objects.
  ``background.verify_presence`` adds the audit's own presence question as a
  second line of defence.
* **Never block collection** — mined rows keep ``event_id`` NULL. The
  collector treats a sample with a matching ``event_id`` as "already
  collected" and would skip that event forever (``Collector._prune_existing``).
* **Exact dedup only** — a fixed camera's background is near-identical across
  frames; a perceptual-hash threshold would collapse the whole camera into one
  tile, so the miner dedups on SHA-256 (configurable to ``none``).

Provenance is appended to ``data/background/mined.jsonl`` (one row per tile)
instead of a new ``samples`` column, so no migration is needed. It is kept
apart from ``data/background/manifest.jsonl`` on purpose: that file is the
frozen background *eval* set the deployment gate scores, and mining training
tiles into it would silently move the gate's measurement.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image, UnidentifiedImageError

from ..config import AppConfig
from ..db import Database
from ..frigate.client import FrigateAPIError, FrigateClient
from ..frigate.region import region_crop_geometry
from ..logutil import info, warning
from ..models import Sample, utcnow

ProgressFn = Callable[[str], None]

BACKGROUND_SOURCE = "background"
# a mined frame is treated as busy when an event box falls within this window
BOX_WINDOW_SECONDS = 2.0
# Frigate's own region-crop floor (frigate/util/image.py model_size)
MODEL_SIDE = 300

MIN_TILE_SIDE = 32
# A label counts as present above this probability. The label-aware reader
# separates cleanly on this deployment: on camera2's empty bowl frame (the
# 0.988 `cat` false positive) every tracked class scored <=0.045, while a real
# cat crop scores >0.9. 0.5 keeps a genuine object from being labelled empty
# without rejecting a bowl, planter, or railing that merely looks like matter.
PRESENCE_THRESHOLD = 0.5
# upper bound on the tile stride in pixels, so a large side cannot coarsen it
MAX_STRIDE = 160

Tile = tuple[Image.Image, tuple[float, float, float, float]]


@dataclass(frozen=True)
class _LiveFrame:
    """Stand-in event for a frame that has no event behind it."""

    camera: str
    start_time: float
    id: str = ""
    false_positive: bool = False


@dataclass
class BackgroundSummary:
    frames: int = 0
    tiles: int = 0
    stored: int = 0
    skipped_overlap: int = 0
    skipped_dup: int = 0
    skipped_cap: int = 0
    skipped_small_frame: int = 0
    skipped_present: int = 0
    skipped_busy: int = 0
    failures: int = 0
    per_camera: dict[str, int] = field(default_factory=dict)
    duration_seconds: float = 0.0
    error: str | None = None


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _round_side(value: int) -> int:
    """Frigate region-crop sizing: divisible by 4, never below the model size."""
    return max(MODEL_SIDE, int(value // 4 * 4))


def _overlaps(
    tile: tuple[float, float, float, float], box: tuple[float, float, float, float]
) -> bool:
    """Half-open interval overlap: a box that only touches a tile edge does not."""
    tx1, ty1, tx2, ty2 = tile
    bx1, by1, bx2, by2 = box
    return tx1 < bx2 and bx1 < tx2 and ty1 < by2 and by1 < ty2


def _noop(message: str) -> None:
    return None


class BackgroundMiner:
    """Cut object-free, detector-shaped tiles out of Frigate frames.

    Two frame sources, because neither alone covers every camera:

    * event frames (``mine``) — every camera that has events, free to re-run for
      any past window;
    * recording snapshots (``mine_live``) — the camera's feed at quiet moments,
      which is the *only* source for a close-up camera whose detections fill the
      frame, since every frame of such an event is, by definition, an object.

    Both run the same tile rules: the same detector-shaped side, the same
    half-open overlap rejection against every box Frigate recorded near that
    frame, the same dedup, and the same optional presence check.
    """

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        client: FrigateClient | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.settings = config.collection.background
        self.client = client or FrigateClient(
            base_url=config.frigate.base_url,
            token=config.frigate.token,
            timeout_seconds=config.frigate.timeout_seconds,
            max_retries=config.frigate.max_retries,
            retry_backoff=config.frigate.retry_backoff,
        )
        self._detect_sizes: dict[str, tuple[int, int]] | None = None
        self._known_hashes: set[str] | None = None
        self._reconciler = None

    # --- public -----------------------------------------------------------

    def mine(
        self,
        *,
        from_ts: float,
        to_ts: float | None = None,
        cameras: Sequence[str] | None = None,
        labels: Sequence[str] | None = None,
        limit: int | None = None,
        progress: ProgressFn | None = None,
    ) -> BackgroundSummary:
        """Mine background tiles for the window; per-event failures are counted."""
        if self.config.collection.image_domain == "full_frame":
            raise ValueError(
                "collection.background requires a cropped image domain — background "
                "tiles must be cut in the detector's region geometry, not full frames"
            )
        started = datetime.now(timezone.utc)
        summary = BackgroundSummary()
        if not self.settings.enabled:
            summary.error = "background mining disabled"
            return summary
        to_ts = to_ts if to_ts is not None else started.timestamp()
        progress = progress or _noop
        wanted = (
            list(cameras)
            if cameras
            else (self.settings.cameras or self.config.collection.cameras or None)
        )
        try:
            self.db.migrate()
            detect_sizes = self._detect_size_map()
            if not detect_sizes:
                summary.error = "no camera detect resolution available from Frigate"
                return summary
            events = list(
                self.client.list_events(
                    after=from_ts,
                    before=to_ts,
                    cameras=list(wanted) if wanted else None,
                    labels=list(labels) if labels else None,
                    limit=limit,
                )
            )
            info("background events listed", count=len(events))
            boxes_by_camera = self._index_boxes(events, detect_sizes)
            self._known_hashes = self._stored_hashes() if self.settings.dedup == "exact" else set()
            for index, event in enumerate(events, start=1):
                if self._camera_full(summary, event.camera):
                    summary.skipped_cap += 1
                    continue
                size = detect_sizes.get(event.camera)
                if size is None:
                    summary.failures += 1
                    warning(
                        "background skipped: unknown detect size",
                        camera=event.camera,
                        event_id=event.id,
                    )
                    continue
                self._mine_event(event, size, boxes_by_camera.get(event.camera, []), summary)
                if index % 10 == 0 or index == len(events):
                    progress(
                        f"Mined {index}/{len(events)} events "
                        f"(frames={summary.frames} stored={summary.stored})"
                    )
        except FrigateAPIError as exc:
            summary.error = str(exc)
        except Exception as exc:  # a mining round never aborts the nightly run
            summary.error = f"{type(exc).__name__}: {exc}"
        summary.duration_seconds = (datetime.now(timezone.utc) - started).total_seconds()
        info(
            "background mining finished",
            frames=summary.frames,
            tiles=summary.tiles,
            stored=summary.stored,
            skipped_overlap=summary.skipped_overlap,
            skipped_dup=summary.skipped_dup,
            skipped_cap=summary.skipped_cap,
            skipped_present=summary.skipped_present,
            failures=summary.failures,
        )
        if self.settings.snapshot:
            live = self.mine_live(summary=summary, progress=progress)
            info(
                "background live pass finished",
                frames=live.frames,
                stored=live.stored,
                skipped_busy=live.skipped_busy,
                failures=live.failures,
            )
        return summary

    # --- live recording snapshots -----------------------------------------

    def mine_live(
        self,
        *,
        cameras: Sequence[str] | None = None,
        summary: BackgroundSummary | None = None,
        progress: ProgressFn | None = None,
    ) -> BackgroundSummary:
        """Sample quiet moments from the cameras' recordings.

        Every frame here is checked twice before a tile is kept: the camera's
        event log must be empty for ``quiet_seconds`` (``skipped_busy``
        otherwise), and the tile must clear every box recorded in the same
        window. A frame can hold an object Frigate never evented — below its
        thresholds, or a few seconds into a new arrival — which is what
        ``verify_presence`` is for.

        Reuses ``summary`` so one report covers both sources.
        """
        started = datetime.now(timezone.utc)
        own = summary is None
        summary = summary if summary is not None else BackgroundSummary()
        progress = progress or _noop
        try:
            self.db.migrate()
            detect_sizes = self._detect_size_map()
            wanted = list(cameras) if cameras else (
                self.settings.cameras or self.config.collection.cameras
            ) or sorted(detect_sizes)
            if not wanted:
                summary.error = summary.error or "no cameras to sample"
                return summary
            self._known_hashes = (
                self._known_hashes if self._known_hashes is not None
                else (self._stored_hashes() if self.settings.dedup == "exact" else set())
            )
            info(
                "background live sampling",
                cameras=len(wanted),
                seconds=self.settings.snapshot_seconds,
                interval=self.settings.snapshot_interval,
            )
            shots = max(1, int(self.settings.snapshot_seconds / max(0.5, self.settings.snapshot_interval)))
            for shot in range(shots):
                for camera in wanted:
                    if self._camera_full(summary, camera):
                        continue
                    self._mine_live_frame(camera, detect_sizes, summary)
                if shot + 1 < shots:
                    time.sleep(max(0.5, self.settings.snapshot_interval))
                progress(
                    f"Live pass {shot + 1}/{shots} (frames={summary.frames} "
                    f"stored={summary.stored} busy={summary.skipped_busy})"
                )
        except FrigateAPIError as exc:
            summary.error = summary.error or str(exc)
        except Exception as exc:  # a mining round never aborts the nightly run
            summary.error = summary.error or f"{type(exc).__name__}: {exc}"
        if own:
            summary.duration_seconds = (datetime.now(timezone.utc) - started).total_seconds()
        return summary

    def _mine_live_frame(
        self,
        camera: str,
        detect_sizes: dict[str, tuple[int, int]],
        summary: BackgroundSummary,
    ) -> None:
        now = datetime.now(timezone.utc).timestamp()
        quiet = self.settings.quiet_seconds
        try:
            recent = list(
                self.client.list_events(after=now - quiet, cameras=[camera], limit=1)
            )
        except FrigateAPIError as exc:
            summary.failures += 1
            warning("background quiet check failed", camera=camera, error=str(exc))
            return
        if recent:
            summary.skipped_busy += 1
            return
        size = detect_sizes.get(camera)
        if size is None:
            summary.failures += 1
            warning("background live skipped: unknown detect size", camera=camera)
            return
        frame_path = self._frame_path(camera, now)
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        lag = max(0.0, self.settings.snapshot_lag)
        try:
            for attempt, extra in enumerate((0.0, lag * 4 + 10.0)):
                try:
                    self.client.download_recording_snapshot(
                        camera, now - lag - extra, frame_path,
                        height=detect_sizes[camera][1],
                    )
                    break
                except FrigateAPIError as exc:
                    if attempt or not getattr(exc, "status_code", None) == 404:
                        raise
        except (FrigateAPIError, OSError) as exc:
            summary.failures += 1
            warning("background live frame failed", camera=camera, error=str(exc))
            frame_path.unlink(missing_ok=True)
            return
        try:
            tiles = self._tiles_from_frame(frame_path, camera, size, [], summary)
        finally:
            frame_path.unlink(missing_ok=True)
        summary.frames += 1
        for image, tile_box in tiles:
            if self._camera_full(summary, camera):
                summary.skipped_cap += 1
                continue
            if not self._confirm_empty(image, summary, force=True):
                summary.skipped_present += 1
                continue
            self._store_tile(
                image, tile_box, _LiveFrame(camera, now), size, summary
            )

    # --- per event --------------------------------------------------------

    def _mine_event(
        self,
        event,
        detect_size: tuple[int, int],
        boxes: list[tuple[float, float, float, float]],
        summary: BackgroundSummary,
    ) -> None:
        frame_path = self._frame_path(event.camera, event.start_time)
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.client.download_clean_snapshot(
                event.id, frame_path, width=detect_size[0], height=detect_size[1]
            )
        except (FrigateAPIError, OSError) as exc:
            summary.failures += 1
            warning("background frame failed", event_id=event.id, error=str(exc))
            return

        try:
            tiles = self._tiles_from_frame(frame_path, event.camera, detect_size, boxes, summary)
        finally:
            frame_path.unlink(missing_ok=True)

        summary.frames += 1
        for image, tile_box in tiles:
            if self._camera_full(summary, event.camera):
                summary.skipped_cap += len(tiles)
                return
            if not self._confirm_empty(image, summary):
                summary.skipped_present += 1
                continue
            self._store_tile(image, tile_box, event, detect_size, summary)

    def _tiles_from_frame(
        self,
        frame_path: Path,
        camera: str,
        detect_size: tuple[int, int],
        boxes: list[tuple[float, float, float, float]],
        summary: BackgroundSummary,
    ) -> list[Tile]:
        try:
            with Image.open(frame_path) as handle:
                frame = handle.convert("RGB")
        except (OSError, UnidentifiedImageError) as exc:
            summary.failures += 1
            warning("background frame unreadable", path=str(frame_path), error=str(exc))
            return []
        width, height = frame.size
        side = self._tile_side(camera, detect_size, (width, height))
        if min(width, height) < MIN_TILE_SIDE:
            summary.skipped_small_frame += 1
            warning(
                "background frame too small to tile",
                camera=camera,
                frame=width,
                x=height,
                side=side,
            )
            return []
        step = self._step(side)
        limit = max(0, self.settings.max_per_frame)
        tiles: list[Tile] = []
        for top in range(0, height - side + 1, step):
            for left in range(0, width - side + 1, step):
                if len(tiles) >= limit:
                    return tiles
                candidate = (float(left), float(top), float(left + side), float(top + side))
                if any(_overlaps(candidate, box) for box in boxes):
                    summary.skipped_overlap += 1
                    continue
                crop = frame.crop((left, top, left + side, top + side))
                tiles.append((self._resize(crop), candidate))
                summary.tiles += 1
        return tiles

    def _step(self, side: int) -> int:
        """Tile stride: a ratio of the side, hard-capped in pixels.

        The cap matters for wide-median cameras. A 720px tile at a 50% stride
        has two positions across a 1280px frame, and when the scene's subject
        covers the middle of the frame both are rejected for overlapping it —
        the camera then contributes no background at all, which is the opposite
        of what it is mined for. A bounded stride keeps the candidate grid fine
        enough that something survives.
        """
        ratio = max(0.05, self.settings.stride_ratio)
        return max(4, min(int(side * ratio), MAX_STRIDE))

    def _resize(self, tile: Image.Image) -> Image.Image:
        height = self.config.collection.region_crop_height or self.config.training.image_size
        return tile.resize((height, height), Image.BILINEAR)

    def _tile_side(
        self,
        camera: str,
        detect_size: tuple[int, int],
        frame_size: tuple[int, int] | None = None,
    ) -> int:
        """Tile side: this camera's own detection-crop size, bounded so the frame
        can actually yield background.

        The stored median keeps a tile inside the training domain — when the
        detector fires on this background it is handed a region crop of roughly
        that size — and an explicit ``collection.background.side`` wins outright.

        Two bounds follow from geometry rather than taste, because a camera that
        yields *zero* tiles contributes no background evidence at all, which is
        the one outcome that defeats the purpose:

        * the side never exceeds the frame's short side, or no square fits;
        * the side never exceeds half of it, or there is a single tile position
          per axis and a subject anywhere near the middle rejects all of them.
          A close-up camera (a cat filling a 1280x720 frame) has a median crop
          side of the full frame width, and without this bound the camera whose
          background matters most is the one that is silently skipped.
        """
        if self.settings.side:
            side = _round_side(self.settings.side)
        else:
            sides = self._stored_crop_sides(camera, detect_size)
            side = _round_side(sorted(sides)[len(sides) // 2]) if sides else MODEL_SIDE
        short = min(frame_size) if frame_size else min(detect_size)
        return max(1, min(side, max(short // 2, MIN_TILE_SIDE)))

    def _stored_crop_sides(self, camera: str, detect_size: tuple[int, int]) -> list[int]:
        with self.db.session() as session:
            rows = session.query(
                Sample.frigate_x1,
                Sample.frigate_y1,
                Sample.frigate_x2,
                Sample.frigate_y2,
                Sample.frigate_label,
            ).filter(Sample.camera == camera, Sample.status == "collected").all()
        labels = set(self.settings.classes)
        frame_w, frame_h = detect_size
        crop_height = self.config.collection.region_crop_height or self.config.training.image_size
        sides: list[int] = []
        for x1, y1, x2, y2, label in rows:
            if any(c is None for c in (x1, y1, x2, y2)):
                continue
            if labels and label not in labels:
                continue
            geometry = region_crop_geometry(frame_w, frame_h, (x1, y1, x2, y2), crop_height)
            if geometry is None:
                continue
            crop_w, crop_h, _ = geometry
            if crop_w and crop_h:
                sides.append(max(crop_w, crop_h))
        return sides

    def _confirm_empty(
        self, image: Image.Image, summary: BackgroundSummary, *, force: bool = False
    ) -> bool:
        """Second opinion: the audit presence question on the tile.

        A wrongly emptied tile teaches a *false negative*, which is worse than
        having no negative at all, so this is the safety net for a detector box
        that was pruned, expired, or never reported — the box test cannot see an
        object the tracker never evented, and a live frame has no boxes to test
        at all. The live pass therefore always asks (``force``) when a reader is
        available; the event pass asks when ``verify_presence`` is set, since it
        costs a model call per candidate and runs over many more frames.

        Transport failures keep the tile (the box check already ran, and for the
        live pass the camera's event log was empty).
        """
        if not (force or self.settings.verify_presence):
            return True
        reconciler = self._presence_reader()
        if reconciler is None:
            return True
        probe = self.config.background_dir() / "presence" / f"probe-{uuid.uuid4().hex}.jpg"
        probe.parent.mkdir(parents=True, exist_ok=True)
        try:
            image.save(probe, quality=92)
            verdict = self._read_emptiness(reconciler, str(probe))
            return not bool(verdict)
        except Exception as exc:
            warning("background presence check failed", error=str(exc))
            return True
        finally:
            probe.unlink(missing_ok=True)

    def _read_emptiness(self, reconciler, path: str) -> bool:
        """True when the tile holds no object the detector is trained to find.

        A tile is a negative for *the classes in the label space*, not for
        matter in general. The label-free question ("is any object present?")
        answers yes for a food bowl, a planter, or a railing, and on 2026-11-30
        that kept camera2 -- the camera whose empty bowl was the deployed
        model's worst false positive -- at 1 background tile against deck's 179.

        So when the mined classes are known, ask each of them directly; a tile is
        empty only if the reader rejects every one. The label-free question stays
        as the fallback for a reader without ``agree`` and for a run with no
        configured classes, where "empty" can only mean "nothing at all".
        """
        classes = [c for c in (self.config.classes or []) if c]
        batch = getattr(reconciler, "labels_present", None)
        if classes and batch is not None:
            return any(p >= PRESENCE_THRESHOLD for p in batch(path, classes).values())
        ask = getattr(reconciler, "agree", None)
        if not classes or ask is None:
            return bool(getattr(reconciler.presence(path), "object_present", False))
        for label in classes:
            verdict = ask(path, label)
            if bool(getattr(verdict, "label_agrees", False)):
                return True
        return False

    def _presence_reader(self):
        if self._reconciler is None:
            from ..audit.runner import build_reconciler

            try:
                self._reconciler = build_reconciler(self.config.audit)
            except Exception as exc:
                warning("background presence reader unavailable", error=str(exc))
                self._reconciler = False
        return self._reconciler or None

    def _store_tile(
        self,
        image: Image.Image,
        tile_box: tuple[float, float, float, float],
        event,
        detect_size: tuple[int, int],
        summary: BackgroundSummary,
    ) -> None:
        camera = event.camera
        sample_id = str(uuid.uuid4())
        path = self._tile_path(camera, event.start_time, sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="PNG")
        digest = _sha256(path)
        if self.settings.dedup == "exact" and digest in (self._known_hashes or set()):
            path.unlink(missing_ok=True)
            summary.skipped_dup += 1
            return
        self._known_hashes = (self._known_hashes or set()) | {digest}
        with self.db.session() as session:
            session.add(
                Sample(
                    id=sample_id,
                    camera=camera,
                    timestamp=float(event.start_time),
                    event_id=None,
                    frame_index=0,
                    image_path=str(path),
                    image_hash=digest,
                    source=BACKGROUND_SOURCE,
                    status="collected",
                    created_at=utcnow(),
                    image_domain=self.config.collection.image_domain,
                )
            )
            session.commit()
        summary.stored += 1
        summary.per_camera[camera] = summary.per_camera.get(camera, 0) + 1
        self._append_manifest(
            {
                "sample_id": sample_id,
                "camera": camera,
                "timestamp": float(event.start_time),
                "image": self._manifest_image_path(path),
                "side": round(tile_box[2] - tile_box[0], 2),
                "stored_size": [image.size[0], image.size[1]],
                "tile_box": [round(v, 2) for v in tile_box],
                "detect_size": [detect_size[0], detect_size[1]],
                "served_size": [detect_size[0], detect_size[1]],
                "source_event_id": event.id,
                "source_event_start": float(event.start_time),
                "created_at": utcnow(),
            }
        )

    # --- helpers ----------------------------------------------------------

    def _camera_full(self, summary: BackgroundSummary, camera: str) -> bool:
        cap = self.settings.max_per_camera
        return bool(cap) and summary.per_camera.get(camera, 0) >= cap

    def _index_boxes(
        self, events, detect_sizes: dict[str, tuple[int, int]]
    ) -> dict[str, list[tuple[float, float, float, float]]]:
        """Every box that may touch a mined frame, as pixel coordinates.

        A frame is served seconds away from the event start its box was
        recorded at, so one event's boxes cover a ±``BOX_WINDOW_SECONDS``
        neighbourhood rather than a single instant. The over-rejection is
        deliberate: dropping a usable tile is cheap, relabelling an object as
        background is not.

        Frigate reports event boxes normalized to the detect frame
        (``frigate/events.py``), so they are scaled by the same size the frame
        was requested at before being compared against tile pixels.
        """
        grouped: dict[str, list[tuple[float, tuple[float, float, float, float]]]] = {}
        for event in events:
            size = detect_sizes.get(event.camera)
            if not event.box or size is None:
                continue
            width, height = size
            x1, y1, x2, y2 = event.box
            pixels = (x1 * width, y1 * height, x2 * width, y2 * height)
            grouped.setdefault(event.camera, []).append((float(event.start_time), pixels))
        index: dict[str, list[tuple[float, float, float, float]]] = {}
        for camera, rows in grouped.items():
            rows.sort(key=lambda row: row[0])
            busy: list[tuple[float, float, float, float]] = []
            lo = 0
            for start, box in rows:
                while lo < len(rows) and rows[lo][0] < start - BOX_WINDOW_SECONDS:
                    lo += 1
                busy.append(box)
                for other_start, other_box in rows[lo:]:
                    if other_start > start + BOX_WINDOW_SECONDS:
                        break
                    busy.append(other_box)
            index[camera] = busy
        return index

    def _detect_size_map(self) -> dict[str, tuple[int, int]]:
        if self._detect_sizes is None:
            try:
                self._detect_sizes = self.client.get_camera_frame_sizes()
            except Exception as exc:
                warning("camera detect sizes unavailable", error=str(exc))
                self._detect_sizes = {}
        return self._detect_sizes

    def _stored_hashes(self) -> set[str]:
        with self.db.session() as session:
            rows = session.query(Sample.image_hash).filter(
                Sample.source == BACKGROUND_SOURCE
            ).all()
        return {row[0] for row in rows if row[0]}

    def _tile_path(self, camera: str, timestamp: float, sample_id: str) -> Path:
        day = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y%m%d")
        return self.config.images_dir() / day / camera / f"{sample_id}.png"

    def _frame_path(self, camera: str, timestamp: float) -> Path:
        day = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y%m%d")
        return self.config.images_dir() / day / camera / f"bgframe-{uuid.uuid4().hex}.jpg"

    def _manifest_image_path(self, path: Path) -> str:
        """Absolute: tiles live in the shared image tree, not under the set dir.

        ``BackgroundSet.load`` resolves a relative entry against the set root, and
        the set root (``data/background``) is not an ancestor of the image tree
        (``data/images``), so a path relative to either would point at nothing.
        Absolute is also what the sample rows carry.
        """
        return str(path)

    def _append_manifest(self, record: dict) -> None:
        """Append mined-tile provenance, never the frozen eval manifest."""
        path = self.config.background_dir() / "mined.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def _window(rows: list[tuple[float, object]], start: float):
    """Rows in ``[start - BOX_WINDOW_SECONDS, start + BOX_WINDOW_SECONDS]``."""
    from bisect import bisect_left

    stamps = [row[0] for row in rows]
    index = bisect_left(stamps, start - BOX_WINDOW_SECONDS)
    return rows[index:]


__all__ = [
    "BACKGROUND_SOURCE",
    "BackgroundMiner",
    "BackgroundSummary",
]
