"""Detector-domain padding and degenerate negatives.

The detector does not send the snapshot crop. It sends the region Frigate's
``calculate_region`` chose, materialised by ``yuv_crop_and_resize``: the in-frame
part of an oversized region pasted at the top-left of a black square canvas.
Object-free camera tiles mined through the snapshot path clip at the frame edge
and can never contain that padding, so a version built only from them teaches
the model that black means nothing. It does not. The deployed model answered
``cat 0.754`` on a pure-black tensor, and every degenerate probe family that
exercises the padded canvas fires.

This module manufactures the missing evidence — the padded, provably
object-free inputs — as train-only empty-label negatives. Two families:

* ``padding_negative`` — an object-free background tile fitted to the frame,
  materialised through ``materialize_detector_region`` across the detector's
  real multipliers (1.0 / 1.35 / 2.0) and across region origins, so the black
  band appears where Frigate actually puts it rather than only where one
  measured camera happened to put it;
* ``degenerate_negative`` — uniform solids, the grey letterbox fill, blown-out
  frames and all-pad canvases. Nothing can live in them by construction.

Both are object-free by construction, not by verification, so they carry no
presence-check dependency. They are still train-only: the background set (never
mixed into a split) stays what measures hallucination.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from ..config import AppConfig
from ..frigate.region import materialize_detector_region

POOL_SEED = "frigate-learn-padding-v1"
TRAIN_POOL = "train"
PROBE_POOL = "probe"

DEGENERATE_NEGATIVE_SOURCE = "degenerate_negative"
PADDING_NEGATIVE_SOURCE = "padding_negative"

SOLID_VALUES = (0, 16, 114, 255)
GREY_LETTERBOX = 96
BLOWN_OUT = 255


@dataclass(frozen=True)
class PaddingVariant:
    """One materialised detector-domain canvas."""

    name: str
    image_path: Path
    multiplier: float
    origin: tuple[int, int]
    black_fraction: float
    kind: str
    source_id: str | None = None


def padding_pool(sample_id: str, seed: str = POOL_SEED) -> str:
    """Deterministically place a background tile in the train or probe pool.

    The pool split is what keeps the padding gate honest. The degenerate probe
    family is built from background tiles, and this build trains on padded
    variants of background tiles; if the same tile fed both, a candidate could
    memorise the padded image and score zero on probes it was trained on, and
    the gate would report a pass that says nothing about the failure mode it
    exists to catch. Hash bucketing assigns each tile to exactly one pool, so
    every padded probe is an input the candidate never saw.
    """
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    return TRAIN_POOL if digest[0] % 2 == 0 else PROBE_POOL


def _detector_side(frame_w: int, frame_h: int, multiplier: float, min_size: int) -> int:
    side = int((max(frame_w, frame_h) * multiplier) // 4 * 4)
    return max(side, min_size)


def _origins(side: int, frame_w: int, frame_h: int) -> list[tuple[int, int]]:
    """Region origins that produce each distinct padding shape.

    ``materialize_detector_region`` pastes the in-frame part of the region at
    the canvas top-left, so the origin only changes the padding once the origin
    leaves the frame: an origin inside the frame fills the canvas, an origin
    past the right or bottom edge leaves a black band, and an origin in the
    corner leaves both. Enumerating them is what turns one measured geometry
    into the family the detector can actually produce.
    """
    origins = [(0, 0)]
    if frame_w < side:
        origins.append((frame_w, 0))
    if frame_h < side:
        origins.append((0, frame_h))
    if frame_w < side and frame_h < side:
        origins.append((frame_w, frame_h))
    return origins


def padding_negatives(
    config: AppConfig,
    tiles: Sequence[Path],
    out_dir: Path,
    *,
    image_size: int | None = None,
    min_region_size: int = 320,
    multipliers: Sequence[float] = (1.0, 1.35, 2.0),
    frame_size: tuple[int, int] = (640, 360),
    limit: int | None = None,
    sample_ids: dict[str, str] | None = None,
) -> list[PaddingVariant]:
    """Materialise padded, object-free canvases from detector-domain tiles.

    Each tile is fitted to the frame size first, because the region the
    detector receives is a frame pasted into a square canvas, not a square tile
    pasted into a square canvas. The candidate that failed the gate scored 0.512
    on the square construction and 0.309 on this one, so the distinction is
    measured, not cosmetic. ``limit`` stops after that many canvases so a build
    can saturate the family without manufacturing images it will not emit.
    ``sample_ids`` maps a source tile path to the background-set ``sample_id``
    the degenerate probe family will later be built from; variants are named
    and tagged with it so a build can prove (and a gate can re-check) that no
    trained canvas came from a probe tile.
    """
    size = image_size or config.training.image_size
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants: list[PaddingVariant] = []

    for tile_index, tile_path in enumerate(tiles):
        if limit is not None and len(variants) >= limit:
            break
        try:
            tile = Image.open(tile_path).convert("RGB")
        except OSError:
            continue
        stem = Path(tile_path).stem
        source_id = (sample_ids or {}).get(str(tile_path), stem)
        frame = ImageOps.fit(tile, frame_size)
        frame_w, frame_h = frame.size
        for multiplier in multipliers:
            if limit is not None and len(variants) >= limit:
                break
            side = _detector_side(frame_w, frame_h, multiplier, min_region_size)
            for origin_x, origin_y in _origins(side, frame_w, frame_h):
                if limit is not None and len(variants) >= limit:
                    break
                region = (origin_x, origin_y, origin_x + side, origin_y + side)
                canvas = materialize_detector_region(frame, region, fill=0)
                visible = max(0, min(frame_w, region[2]) - max(0, origin_x)) * max(
                    0, min(frame_h, region[3]) - max(0, origin_y)
                )
                black_fraction = round(1.0 - visible / (side * side), 6)
                name = f"pad_{source_id[:8]}_{tile_index:04d}_m{multiplier:.2f}_{origin_x}x{origin_y}"
                image_path = out_dir / f"{name}.jpg"
                canvas.resize((size, size), Image.BILINEAR).save(image_path, quality=95)
                variants.append(
                    PaddingVariant(
                        name=name,
                        image_path=image_path,
                        multiplier=multiplier,
                        origin=(origin_x, origin_y),
                        black_fraction=black_fraction,
                        kind=PADDING_NEGATIVE_SOURCE,
                        source_id=source_id,
                    )
                )
    return variants


def degenerate_negatives(
    config: AppConfig,
    out_dir: Path,
    *,
    image_size: int | None = None,
    min_region_size: int = 320,
    frame_size: tuple[int, int] = (640, 360),
    region_multiplier: float = 1.35,
) -> list[PaddingVariant]:
    """Materialise uniform, blank and all-pad canvases nothing can live in."""
    size = image_size or config.training.image_size
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants: list[PaddingVariant] = []

    for value in SOLID_VALUES:
        name = f"solid_{value}"
        image_path = out_dir / f"{name}.jpg"
        Image.new("RGB", (size, size), (value, value, value)).save(image_path, quality=95)
        variants.append(
            PaddingVariant(
                name=name,
                image_path=image_path,
                multiplier=0.0,
                origin=(0, 0),
                black_fraction=0.0,
                kind=DEGENERATE_NEGATIVE_SOURCE,
            )
        )

    frame_w, frame_h = frame_size
    side = _detector_side(frame_w, frame_h, region_multiplier, min_region_size)
    for value, label in ((GREY_LETTERBOX, "letterbox"), (BLOWN_OUT, "blown_out")):
        frame = Image.new("RGB", frame_size, (value, value, value))
        canvas = materialize_detector_region(frame, (0, 0, side, side), fill=0)
        name = f"blank_{label}"
        image_path = out_dir / f"{name}.jpg"
        canvas.resize((size, size), Image.BILINEAR).save(image_path, quality=95)
        visible = frame_w * frame_h
        variants.append(
            PaddingVariant(
                name=name,
                image_path=image_path,
                multiplier=region_multiplier,
                origin=(0, 0),
                black_fraction=round(1.0 - visible / (side * side), 6),
                kind=DEGENERATE_NEGATIVE_SOURCE,
            )
        )

    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    name = "all_pad"
    image_path = out_dir / f"{name}.jpg"
    canvas.resize((size, size), Image.BILINEAR).save(image_path, quality=95)
    variants.append(
        PaddingVariant(
            name=name,
            image_path=image_path,
            multiplier=region_multiplier,
            origin=(0, 0),
            black_fraction=1.0,
            kind=DEGENERATE_NEGATIVE_SOURCE,
        )
    )
    return variants


def split_by_pool(sample_ids: Sequence[str], seed: str = POOL_SEED) -> dict[str, list[str]]:
    """Bucket sample ids into the train and probe pools."""
    result: dict[str, list[str]] = {TRAIN_POOL: [], PROBE_POOL: []}
    for sample_id in sample_ids:
        result[padding_pool(sample_id, seed)].append(sample_id)
    return result


__all__ = [
    "DEGENERATE_NEGATIVE_SOURCE",
    "PADDING_NEGATIVE_SOURCE",
    "POOL_SEED",
    "PROBE_POOL",
    "TRAIN_POOL",
    "PaddingVariant",
    "degenerate_negatives",
    "padding_negatives",
    "padding_pool",
    "split_by_pool",
]
