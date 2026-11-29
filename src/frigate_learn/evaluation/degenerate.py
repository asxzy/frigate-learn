"""Degenerate-input gate (Phase 11b).

The golden deltas and the mined background tiles are both blind to the failure
mode that shipped a broken model. Golden is built from detection crops, so every
image in it contains an object; the background set holds object-free *content*
tiles, mined through the snapshot path, which clips at the frame edge and never
pads. Neither can contain the input Frigate's detector actually receives when a
region does not fit inside the frame: a square canvas whose out-of-frame area is
filled black by ``yuv_crop_and_resize``.

A model can therefore score 0.99 mAP50 on golden, stay clean on every object-free
camera tile, and still call a featureless black tensor "cat" with high
confidence. That is a real, observed failure: the deployed model answered
``cat 0.754`` on a pure-black 320x320 image, and ~93% of cat events were a
full-width sliver pinned to the bottom frame edge -- the black padding clamped to
the frame.

This module materialises a fixed family of inputs that provably cannot contain an
object and scores them. Two sources:

* deterministic synthetic probes (pure black, the training path's grey letterbox
  fill, white, and a canvas reproducing the measured padding geometry);
* padding probes built from object-free background tiles, pasted into a real
  oversized region so the exact detector-domain input is exercised.

The criterion is absolute -- zero detections for any class that survives its
deployed ``min_confidence`` -- because no object can exist in these inputs. The
probe pass runs at the benchmark's ``conf_floor`` so that any firing is visible,
but a detection below the class's shipped floor is dropped by Frigate before
tracking and so is not a defect that reaches the camera (see KI-034). A missing
measurement is reported as such, never silently passed.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageOps

from ..frigate.region import materialize_detector_region
from ..logutil import info
from .background import DEFAULT_CONF_FLOOR

if TYPE_CHECKING:
    from .benchmark import ModelBackend

DEGENERATE_RESULTS = "degenerate-results.json"
DEGENERATE_SCHEMA = 2
PADDING_MULTIPLIER = 1.35
MEASURED_FRAME = (640, 360)
DEFAULT_FRAME_SIZE = (640, 360)
MEASURED_REGION = (0, 0, 860, 860)

# The solids are part of the probe identity by name and fill value, not by
# file: they are generated from these constants, so a change here is a change
# to the measurement and must move ``probe_set_id``.
SOLID_PROBES: tuple[tuple[str, int], ...] = (
    ("black", 0),
    ("flat_dark", 16),
    ("grey_114", 114),
    ("white_255", 255),
)
MEASURED_CANVAS_PROBE = "padding_canvas"
PROBE_SET_SEED = "degenerate-probes-v2"


def probe_set_id(probe_sample_ids: Iterable[str]) -> str:
    """Stable identity for the degenerate probe family.

    The padding probes are derived at evaluation time from the background set,
    which is append-only. Without an identity a tile appended after a candidate
    was scored silently redefines the measurement, and a stored ``0 detections``
    becomes unreproducible while still looking like a property of the model.
    Hashing the probe membership lets the gate tell "the model changed" from
    "the yardstick changed".

    Depends only on the probe *membership* (solid names plus the sample ids of
    the padded tiles), so it can be recomputed at gate time without decoding a
    single image.
    """
    digest = hashlib.sha256()
    digest.update(PROBE_SET_SEED.encode())
    for name, _ in SOLID_PROBES:
        digest.update(f"|solid:{name}".encode())
    digest.update(f"|canvas:{MEASURED_CANVAS_PROBE}".encode())
    for sample_id in sorted(set(probe_sample_ids)):
        digest.update(f"|pad:{sample_id}".encode())
    return digest.hexdigest()[:16]


@dataclass(frozen=True)
class DegenerateProbe:
    """One provably object-free input, materialised on disk."""

    name: str
    image_path: Path
    black_fraction: float = 0.0
    source: str = "synthetic"
    sample_id: str = ""


@dataclass
class DegenerateMetrics:
    name: str
    version: str
    images: int
    conf_floor: float
    total_detections: int
    per_probe: dict[str, dict[str, int]] = field(default_factory=dict)
    per_class: dict[str, int] = field(default_factory=dict)
    max_conf: dict[str, float] = field(default_factory=dict)
    latency_ms: float | None = None
    # Which yardstick produced these numbers. ``probe_set_id`` is the hash of
    # the probe membership; a verdict may only be compared with a result
    # measured on the same id (see ``evaluation.gate``).
    probe_set_id: str = ""
    probe_sample_ids: tuple[str, ...] = ()
    # Every detection's confidence per probe, by class. ``total_detections`` is
    # measured at ``conf_floor`` so that any firing stays visible; this is what
    # lets the gate re-score at the floor the model actually ships with.
    probe_confidences: dict[str, dict[str, list[float]]] = field(default_factory=dict)

    @property
    def fp_per_image(self) -> float:
        return (self.total_detections / self.images) if self.images else 0.0

    def detections_for(self, label: str) -> int:
        return int(self.per_class.get(label, 0))

    def offending(self) -> dict[str, dict[str, int]]:
        """Probes that produced at least one detection, by label."""
        return {name: counts for name, counts in sorted(self.per_probe.items()) if counts}

    def surviving_probes(self, floors: dict[str, float]) -> dict[str, dict[str, int]]:
        """Per probe, the detections that survive ``floors`` (class -> count).

        Probes carry per-detection confidences so the gate can ask what the model
        does at the operating point instead of at the measurement floor. A class
        absent from ``floors`` keeps all of its detections: there is no deployed
        threshold to filter it with.
        """
        surviving: dict[str, dict[str, int]] = {}
        for probe_name, counts in sorted(self.per_probe.items()):
            kept: dict[str, int] = {}
            confs_by_class = self.probe_confidences.get(probe_name, {})
            for label, count in sorted(counts.items()):
                floor = floors.get(label)
                confs = confs_by_class.get(label)
                if floor is None or not confs:
                    kept[label] = count
                    continue
                above = sum(1 for conf in confs if conf >= floor)
                if above:
                    kept[label] = above
            if kept:
                surviving[probe_name] = kept
        return surviving

    def surviving_detections(self, floors: dict[str, float]) -> int:
        return sum(
            sum(counts.values()) for counts in self.surviving_probes(floors).values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "kind": "degenerate",
            "images": self.images,
            "conf_floor": self.conf_floor,
            "total_detections": self.total_detections,
            "fp_per_image": round(self.fp_per_image, 6),
            "per_class": dict(sorted(self.per_class.items())),
            "per_probe": {
                name: dict(sorted(counts.items()))
                for name, counts in sorted(self.per_probe.items())
                if counts
            },
            "max_conf": {k: round(v, 4) for k, v in sorted(self.max_conf.items())},
            "latency_ms": round(self.latency_ms, 3) if self.latency_ms else None,
            "probe_set_id": self.probe_set_id,
            "probe_sample_ids": sorted(self.probe_sample_ids),
            "probe_confidences": {
                probe: {label: [round(c, 4) for c in confs] for label, confs in sorted(by_class.items())}
                for probe, by_class in sorted(self.probe_confidences.items())
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DegenerateMetrics:
        return cls(
            name=str(data.get("name", "degenerate")),
            version=str(data.get("version", "")),
            images=int(data.get("images", 0)),
            conf_floor=float(data.get("conf_floor", DEFAULT_CONF_FLOOR)),
            total_detections=int(data.get("total_detections", 0)),
            per_probe={k: dict(v) for k, v in (data.get("per_probe") or {}).items()},
            per_class=dict(data.get("per_class") or {}),
            max_conf={k: float(v) for k, v in (data.get("max_conf") or {}).items()},
            latency_ms=data.get("latency_ms"),
            probe_set_id=str(data.get("probe_set_id") or ""),
            probe_sample_ids=tuple(data.get("probe_sample_ids") or ()),
            probe_confidences={
                probe: {label: list(confs) for label, confs in (by_class or {}).items()}
                for probe, by_class in (data.get("probe_confidences") or {}).items()
            },
        )


def default_probes(root: Path, size: int) -> list[DegenerateProbe]:
    """Materialise the deterministic, provably object-free probe family."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    probes: list[DegenerateProbe] = []

    for name, value in SOLID_PROBES:
        path = root / f"{name}.jpg"
        Image.new("RGB", (size, size), (value, value, value)).save(path, quality=95)
        probes.append(DegenerateProbe(name=name, image_path=path))

    frame_w, frame_h = MEASURED_FRAME
    flat = Image.new("RGB", (frame_w, frame_h), (96, 96, 96))
    canvas = materialize_detector_region(flat, MEASURED_REGION, fill=0)
    path = root / f"{MEASURED_CANVAS_PROBE}.jpg"
    canvas.resize((size, size), Image.BILINEAR).save(path, quality=95)
    visible = (frame_w * frame_h) / (MEASURED_REGION[2] * MEASURED_REGION[3])
    probes.append(
        DegenerateProbe(
            name=MEASURED_CANVAS_PROBE,
            image_path=path,
            black_fraction=round(1.0 - visible, 6),
        )
    )
    return probes


def padding_probes(
    root: Path,
    images: Sequence[Path],
    *,
    multiplier: float = PADDING_MULTIPLIER,
    region_min_size: int = 320,
    frame_size: tuple[int, int] = DEFAULT_FRAME_SIZE,
    limit: int | None = None,
    sample_ids: Sequence[str] | None = None,
) -> list[DegenerateProbe]:
    """Pad object-free tiles into a real oversized detector region.

    The tile is first fitted to ``frame_size``, because the region the detector
    receives is a *frame* pasted into a square canvas: for a full-width box the
    side is ``multiplier * frame_width``, so the content occupies ~74% of the
    width and ~42% of the height on a 16:9 camera. Padding a square tile into a
    square canvas instead puts the black in two thick equal bands, which is a
    different input and measurably inflates a candidate's response (one candidate
    scored 0.512 on the square construction and 0.309 on this one).

    ``sample_ids`` gives each tile's background-set id so the probe family has a
    stable identity (``probe_set_id``) independent of the file names it happens
    to be written under.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    probes: list[DegenerateProbe] = []
    ids = list(sample_ids) if sample_ids is not None else []
    for index, image_path in enumerate(images):
        if limit is not None and len(probes) >= limit:
            break
        try:
            tile = Image.open(image_path).convert("RGB")
        except OSError:
            continue
        frame = ImageOps.fit(tile, frame_size)
        frame_w, frame_h = frame.size
        side = int((max(frame_w, frame_h) * multiplier) // 4 * 4)
        side = max(side, region_min_size)
        region = (0, 0, side, side)
        canvas = materialize_detector_region(frame, region, fill=0)
        side_out = canvas.size[0]
        canvas = canvas.resize((320, 320), Image.BILINEAR)
        path = root / f"pad_{index:04d}.jpg"
        canvas.save(path, quality=95)
        sample_id = ids[index] if index < len(ids) else Path(image_path).stem
        probes.append(
            DegenerateProbe(
                name=f"pad:{sample_id[:16]}",
                image_path=path,
                black_fraction=round(
                    1.0 - (frame_w * frame_h) / (side_out * side_out), 6
                ),
                source="background_tile",
                sample_id=sample_id,
            )
        )
    return probes


def build_probe_set(
    root: Path,
    size: int,
    tiles: Sequence[tuple[str, Path]],
) -> tuple[list[DegenerateProbe], str]:
    """Materialise the full probe family and return it with its identity.

    ``tiles`` is ``(sample_id, image_path)`` pairs from the probe pool. Both the
    CLI and any caller that needs the identity use this so the probes scored and
    the id recorded can never disagree.
    """
    probes = default_probes(root, size)
    if tiles:
        probes += padding_probes(
            root / "padding",
            [path for _, path in tiles],
            sample_ids=[sample_id for sample_id, _ in tiles],
        )
    return probes, probe_set_id(sample_id for sample_id, _ in tiles)


def probe_tiles(background_root: Path | str | None) -> list[tuple[str, Path]]:
    """The ``(sample_id, image_path)`` tiles that become padding probes.

    The background set is the gate's frozen eval corpus, but nothing stops it
    from growing: a tile appended later joins the probe pool and silently
    changes the measurement. Reading the membership through one function is what
    lets the gate compare a stored result's ``probe_set_id`` with the family in
    use now.
    """
    from ..dataset.padding import PROBE_POOL, padding_pool
    from .background import BackgroundSet

    if background_root is None or not Path(background_root).is_dir():
        return []
    try:
        background_set = BackgroundSet.load(Path(background_root))
    except (OSError, ValueError):
        return []
    return [
        (image.sample_id, image.image_path)
        for image in background_set.images
        if padding_pool(image.sample_id) == PROBE_POOL
    ]


def current_probe_set_id(background_root: Path | str | None) -> str:
    """Identity of the probe family that would be scored right now."""
    return probe_set_id(sample_id for sample_id, _ in probe_tiles(background_root))


def evaluate_degenerate(
    backend: ModelBackend,
    probes: Sequence[DegenerateProbe],
    *,
    conf_floor: float = DEFAULT_CONF_FLOOR,
    version: str = "",
    probe_set: str = "",
) -> DegenerateMetrics:
    """Score every probe; any detection at all is a finding.

    ``probe_set`` is the family's ``probe_set_id``; pass the value returned by
    ``build_probe_set`` so the stored result states which yardstick measured it.
    """
    info("degenerate probe scoring started", candidate=backend.name, images=len(probes))

    per_probe: dict[str, dict[str, int]] = {}
    per_class: dict[str, int] = {}
    max_conf: dict[str, float] = {}
    probe_confidences: dict[str, dict[str, list[float]]] = {}
    latencies: list[float] = []
    total = 0

    for probe in probes:
        start = time.perf_counter()
        predictions = list(backend.predict(probe.image_path, confidence=conf_floor))
        latencies.append((time.perf_counter() - start) * 1000.0)
        counts = per_probe.setdefault(probe.name, {})
        confs_by_class = probe_confidences.setdefault(probe.name, {})
        for pred in predictions:
            label = str(pred.label)
            counts[label] = counts.get(label, 0) + 1
            per_class[label] = per_class.get(label, 0) + 1
            max_conf[label] = max(max_conf.get(label, 0.0), float(pred.confidence))
            confs_by_class.setdefault(label, []).append(float(pred.confidence))
            total += 1

    return DegenerateMetrics(
        name=backend.name,
        version=version,
        images=len(probes),
        conf_floor=conf_floor,
        total_detections=total,
        per_probe=per_probe,
        per_class=per_class,
        max_conf=max_conf,
        latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
        probe_set_id=probe_set,
        probe_sample_ids=tuple(sorted(p.sample_id for p in probes if p.sample_id)),
        probe_confidences={
            probe: {label: sorted(confs) for label, confs in by_class.items()}
            for probe, by_class in probe_confidences.items()
        },
    )


def results_to_json(results: Sequence[DegenerateMetrics], path: Path) -> None:
    payload = {"schema": DEGENERATE_SCHEMA, "results": [r.to_dict() for r in results]}
    Path(path).write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def results_from_json(path: Path | str) -> list[DegenerateMetrics]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [DegenerateMetrics.from_dict(r) for r in data.get("results", [])]


def best_result(results: Sequence[DegenerateMetrics]) -> DegenerateMetrics | None:
    """Fewest detections on degenerate input; ties broken by lower peak confidence."""
    if not results:
        return None
    return min(
        results,
        key=lambda r: (r.total_detections, max(r.max_conf.values(), default=0.0)),
    )


__all__ = [
    "DEFAULT_FRAME_SIZE",
    "DEGENERATE_RESULTS",
    "DEGENERATE_SCHEMA",
    "MEASURED_CANVAS_PROBE",
    "MEASURED_FRAME",
    "MEASURED_REGION",
    "PADDING_MULTIPLIER",
    "PROBE_SET_SEED",
    "SOLID_PROBES",
    "DegenerateMetrics",
    "DegenerateProbe",
    "best_result",
    "build_probe_set",
    "current_probe_set_id",
    "default_probes",
    "evaluate_degenerate",
    "padding_probes",
    "probe_set_id",
    "probe_tiles",
    "results_from_json",
    "results_to_json",
]
