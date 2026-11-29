"""Server-side region-crop geometry (Frigate 0.18).

Mirrors ``frigate/util/image.py`` from the v0.18.0 tag: the snapshot crop is a
square region whose side is 1.1x the longest edge of the event box (min 300,
divisible by 4), centred on the box, clamped to the frame, sliced, then
resized to the requested height preserving aspect. The events API normalizes
boxes against the frame the detector saw (detect resolution), so callers pass
the per-camera detect size.

The returned box is normalized to the pre-resize crop; because the resize is
uniform, the same box applies to the served (resized) crop unchanged.
"""

from __future__ import annotations

from typing import Any


def region_crop_geometry(
    frame_w: int,
    frame_h: int,
    box: Any,
    crop_height: int,
    model_size: int = 300,
    multiplier: float = 1.1,
) -> tuple[int, int, tuple[float, float, float, float]] | None:
    """Replicate the server crop for a frame-relative box.

    ``box`` is a normalized xyxy (floats in [0, 1]). Returns
    ``(crop_w, crop_h, crop_box_xyxy_norm)`` where crop_w/crop_h are the
    pre-resize region pixel dimensions (the served width is
    ``int(crop_height * crop_w / crop_h)`` and crop_box is the box rescaled
    into the crop. Returns None for degenerate input/regions.
    """
    if crop_height <= 0 or frame_w <= 0 or frame_h <= 0:
        return None
    xmin = box[0] * frame_w
    ymin = box[1] * frame_h
    xmax = box[2] * frame_w
    ymax = box[3] * frame_h
    bw = xmax - xmin
    bh = ymax - ymin
    if bw <= 0 or bh <= 0:
        return None

    size = int((max(bw, bh) * multiplier) // 4 * 4)
    if size < model_size:
        size = model_size
    if size <= 0:
        return None

    x_offset = int((xmax - xmin) / 2.0 + xmin - size / 2.0)
    if x_offset < 0:
        x_offset = 0
    elif x_offset > (frame_w - size):
        x_offset = max(0, (frame_w - size))

    y_offset = int((ymax - ymin) / 2.0 + ymin - size / 2.0)
    if y_offset < 0:
        y_offset = 0
    elif y_offset > (frame_h - size):
        y_offset = max(0, (frame_h - size))

    crop_x1 = max(0, x_offset)
    crop_y1 = max(0, y_offset)
    crop_x2 = min(frame_w, x_offset + size)
    crop_y2 = min(frame_h, y_offset + size)
    crop_w = crop_x2 - crop_x1
    crop_h = crop_y2 - crop_y1
    if crop_w <= 0 or crop_h <= 0:
        return None

    crop_box = (
        (xmin - crop_x1) / crop_w,
        (ymin - crop_y1) / crop_h,
        (xmax - crop_x1) / crop_w,
        (ymax - crop_y1) / crop_h,
    )
    return crop_w, crop_h, crop_box


def served_crop_width(crop_w: int, crop_h: int, crop_height: int) -> int:
    """Replicate the server's resize width for a region of the given size."""
    return int(crop_height * crop_w / crop_h)


# --- detector path (frigate/util/object.py + frigate/util/image.py) ---------
#
# The detection path is NOT the snapshot path above. It mirrors
# ``frigate/util/image.py:calculate_region`` and ``yuv_crop_and_resize``
# (v0.18, commit 77a66e75):
#
#   * region side is ``max(box_w, box_h) * multiplier`` rounded down to a
#     multiple of 4, floored at ``region_min_size``;
#   * multipliers are 1.35 for tracked/untracked clusters, 2.0 for standalone
#     motion, 1.0 for the startup scan;
#   * the region ORIGIN is clamped inside the frame but the SIZE is not, so a
#     region can be larger than the frame;
#   * the out-of-frame remainder is filled black (Y=16 -> RGB 0,0,0) and the
#     frame is pasted at the top-left, then resized to the model input size.
#
# The snapshot path clips instead of padding and uses 300/1.1, which is why
# training images collected from it never contain this padding.

# `calculate_region` multipliers, per the call sites in frigate/util/object.py:
# tracked/untracked clusters 1.35, standalone motion the 2.0 default, the
# startup scan 1.0.
TRACK_MULTIPLIER = 1.35
MOTION_MULTIPLIER = 2.0
STARTUP_MULTIPLIER = 1.0


def detector_region_min_size(model_width: int, model_height: int) -> int:
    """Replicate ``get_min_region_size``: largest model dimension, capped at 320."""
    largest = max(int(model_width), int(model_height))
    return largest if largest < 320 else 320


def detector_region(
    frame_w: int,
    frame_h: int,
    box: Any,
    region_min_size: int,
    multiplier: float = 2.0,
) -> tuple[int, int, int, int] | None:
    """Replicate ``calculate_region`` for a frame-relative normalized xyxy box.

    Returns the pixel region ``(x1, y1, x2, y2)`` the detector ran on, which may
    extend beyond the frame on either axis. None for degenerate input.
    """
    if frame_w <= 0 or frame_h <= 0 or box is None or len(box) != 4:
        return None
    xmin = box[0] * frame_w
    ymin = box[1] * frame_h
    xmax = box[2] * frame_w
    ymax = box[3] * frame_h
    if xmax <= xmin or ymax <= ymin:
        return None

    size = int((max(xmax - xmin, ymax - ymin) * multiplier) // 4 * 4)
    if size < region_min_size:
        size = region_min_size
    if size <= 0:
        return None

    x_offset = int((xmax - xmin) / 2.0 + xmin - size / 2.0)
    if x_offset < 0:
        x_offset = 0
    elif x_offset > (frame_w - size):
        x_offset = max(0, frame_w - size)

    y_offset = int((ymax - ymin) / 2.0 + ymin - size / 2.0)
    if y_offset < 0:
        y_offset = 0
    elif y_offset > (frame_h - size):
        y_offset = max(0, frame_h - size)

    return (x_offset, y_offset, x_offset + size, y_offset + size)


def region_black_fraction(
    region: tuple[int, int, int, int], frame_w: int, frame_h: int
) -> float:
    """Fraction of a detector region canvas that lies outside the frame."""
    x1, y1, x2, y2 = region
    side = (x2 - x1) * (y2 - y1)
    if side <= 0:
        return 0.0
    visible_w = max(0, min(x2, frame_w) - max(x1, 0))
    visible_h = max(0, min(y2, frame_h) - max(y1, 0))
    return 1.0 - (visible_w * visible_h) / side


def region_pixels(
    region: tuple[float, float, float, float], frame_w: int, frame_h: int
) -> tuple[int, int, int, int]:
    """Normalized region xyxy (as the events API reports it) -> pixel xyxy."""
    return (
        int(round(region[0] * frame_w)),
        int(round(region[1] * frame_h)),
        int(round(region[2] * frame_w)),
        int(round(region[3] * frame_h)),
    )


def region_size_pixels(
    region: tuple[float, float, float, float], frame_w: int, frame_h: int
) -> int:
    """Region side in pixels, floored to a multiple of 4 as Frigate does."""
    px = region_pixels(region, frame_w, frame_h)
    return max(px[2] - px[0], px[3] - px[1]) // 4 * 4


def frame_box_to_region(
    box: tuple[float, float, float, float],
    region: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> tuple[float, float, float, float] | None:
    """Frame-normalized xyxy -> region-normalized xyxy.

    The inverse of what the detector does: Frigate scales its region-relative
    output by the region side and offsets it by the region origin, so mapping a
    frame box back into the region is ``(box - origin) / size`` per axis.
    """
    if len(box) != 4 or len(region) != 4 or frame_w <= 0 or frame_h <= 0:
        return None
    size_x = (region[2] - region[0]) * frame_w
    size_y = (region[3] - region[1]) * frame_h
    if size_x <= 0 or size_y <= 0:
        return None
    origin_x = region[0] * frame_w
    origin_y = region[1] * frame_h
    return (
        (box[0] * frame_w - origin_x) / size_x,
        (box[1] * frame_h - origin_y) / size_y,
        (box[2] * frame_w - origin_x) / size_x,
        (box[3] * frame_h - origin_y) / size_y,
    )


def region_box_to_frame(
    box: tuple[float, float, float, float],
    region: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> tuple[float, float, float, float] | None:
    """Region-normalized xyxy -> frame-normalized xyxy."""
    if len(box) != 4 or len(region) != 4 or frame_w <= 0 or frame_h <= 0:
        return None
    size_x = (region[2] - region[0]) * frame_w
    size_y = (region[3] - region[1]) * frame_h
    origin_x = region[0] * frame_w
    origin_y = region[1] * frame_h
    return (
        (box[0] * size_x + origin_x) / frame_w,
        (box[1] * size_y + origin_y) / frame_h,
        (box[2] * size_x + origin_x) / frame_w,
        (box[3] * size_y + origin_y) / frame_h,
    )


def materialize_detector_region(
    frame: Any, region: tuple[int, int, int, int], fill: int = 0
) -> Any:
    """Build the square detector canvas: the frame pasted at the region origin.

    Mirrors ``yuv_crop_and_resize``: a ``side x side`` canvas of ``fill`` with
    the in-frame part of the region copied in. ``frame`` is anything exposing
    Pillow's ``Image`` interface; the return has the same type.
    """
    from PIL import Image

    x1, y1, x2, y2 = region
    side = max(x2 - x1, y2 - y1)
    canvas = Image.new("RGB", (side, side), (fill, fill, fill))
    if frame is None or side <= 0:
        return canvas

    src = frame.convert("RGB") if hasattr(frame, "convert") else frame
    fw, fh = src.size
    left = max(0, x1)
    top = max(0, y1)
    right = min(fw, x2)
    bottom = min(fh, y2)
    if right <= left or bottom <= top:
        return canvas
    canvas.paste(src.crop((left, top, right, bottom)), (left - x1, top - y1))
    return canvas


__all__ = [
    "MOTION_MULTIPLIER",
    "STARTUP_MULTIPLIER",
    "TRACK_MULTIPLIER",
    "detector_region",
    "detector_region_min_size",
    "frame_box_to_region",
    "materialize_detector_region",
    "region_black_fraction",
    "region_box_to_frame",
    "region_crop_geometry",
    "region_pixels",
    "region_size_pixels",
    "served_crop_width",
]