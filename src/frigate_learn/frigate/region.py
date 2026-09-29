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


__all__ = ["region_crop_geometry", "served_crop_width"]