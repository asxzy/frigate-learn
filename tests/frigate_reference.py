"""Frigate v0.18 detector-input functions, transcribed as a test oracle.

Copied from blakeblackshear/frigate commit 77a66e75 (the release the running
instance reports as ``0.18.0-77a66e7``) so our collector path can be measured
against upstream rather than against itself. Deliberately naive: this should look
like Frigate's code, not like ours, so a divergence shows up as a failure here.

Only the RGB-input model path is transcribed, which is what the deployed Hailo
detector uses. ``calculate_region`` takes ``frame_shape`` as ``(height, width)``
in display terms even though the frame it is later applied to is a YUV420 buffer
whose first axis is ``height * 3 // 2``.
"""

from __future__ import annotations

import numpy as np

MODEL_INPUT = 320


def get_min_region_size(model_width: int, model_height: int) -> int:
    """frigate/util/object.py: get_min_region_size"""
    largest_model_dimension = max(model_width, model_height)
    # upstream writes this as a conditional rather than min(); "simplifying" it
    # would make the oracle stop being a faithful copy of what it measures.
    return largest_model_dimension if largest_model_dimension < 320 else 320  # noqa: FURB136


def calculate_region(
    frame_shape, xmin, ymin, xmax, ymax, model_size, multiplier=2
):
    """frigate/util/image.py: calculate_region"""
    size = int((max(xmax - xmin, ymax - ymin) * multiplier) // 4 * 4)
    if size < model_size:  # noqa: PLR1730
        size = model_size

    x_offset = int((xmax - xmin) / 2.0 + xmin - size / 2.0)
    if x_offset < 0:
        x_offset = 0
    elif x_offset > (frame_shape[1] - size):
        x_offset = max(0, (frame_shape[1] - size))

    y_offset = int((ymax - ymin) / 2.0 + ymin - size / 2.0)
    if y_offset < 0:
        y_offset = 0
    elif y_offset > (frame_shape[0] - size):
        y_offset = max(0, (frame_shape[0] - size))

    return (x_offset, y_offset, x_offset + size, y_offset + size)


def get_yuv_crop(frame_shape, crop):
    """frigate/util/image.py: get_yuv_crop"""
    frame_height = frame_shape[0] // 3 * 2
    frame_width = frame_shape[1]
    uv_width = frame_width // 2
    uv_height = frame_height // 4
    uv_x_offset = crop[0] // 2
    uv_y_offset = crop[1] // 4
    uv_crop_width = (crop[2] - crop[0]) // 2
    uv_crop_height = (crop[3] - crop[1]) // 4

    y = (crop[0], crop[1], crop[0] + uv_crop_width * 2, crop[1] + uv_crop_height * 4)
    u1 = (
        0 + uv_x_offset,
        frame_height + uv_y_offset,
        0 + uv_x_offset + uv_crop_width,
        frame_height + uv_y_offset + uv_crop_height,
    )
    u2 = (
        uv_width + uv_x_offset,
        frame_height + uv_y_offset,
        uv_width + uv_x_offset + uv_crop_width,
        frame_height + uv_y_offset + uv_crop_height,
    )
    v1 = (
        0 + uv_x_offset,
        frame_height + uv_height + uv_y_offset,
        0 + uv_x_offset + uv_crop_width,
        frame_height + uv_height + uv_y_offset + uv_crop_height,
    )
    v2 = (
        uv_width + uv_x_offset,
        frame_height + uv_height + uv_y_offset,
        uv_width + uv_x_offset + uv_crop_width,
        frame_height + uv_height + uv_y_offset + uv_crop_height,
    )
    return y, u1, u2, v1, v2


def yuv_crop_and_resize(frame, region):
    """frigate/util/image.py: yuv_crop_and_resize, minus the unused height arg."""
    height = frame.shape[0] // 3 * 2
    width = frame.shape[1]

    crop = (
        max(0, region[0]),
        max(0, region[1]),
        min(width, region[2]),
        min(height, region[3]),
    )
    y, u1, u2, v1, v2 = get_yuv_crop(frame.shape, crop)

    y_channel_x_offset = abs(min(0, region[0]))
    y_channel_y_offset = abs(min(0, region[1]))
    uv_channel_x_offset = y_channel_x_offset // 2
    uv_channel_y_offset = y_channel_y_offset // 4

    size = (region[3] - region[1]) // 4 * 4
    yuv_cropped_frame = np.zeros((size + size // 2, size), np.uint8)
    yuv_cropped_frame[:] = 128
    yuv_cropped_frame[0:size, 0:size] = 16

    yuv_cropped_frame[
        y_channel_y_offset : y_channel_y_offset + y[3] - y[1],
        y_channel_x_offset : y_channel_x_offset + y[2] - y[0],
    ] = frame[y[1] : y[3], y[0] : y[2]]

    uv_crop_width = u1[2] - u1[0]
    uv_crop_height = u1[3] - u1[1]

    yuv_cropped_frame[
        size + uv_channel_y_offset : size + uv_channel_y_offset + uv_crop_height,
        0 + uv_channel_x_offset : 0 + uv_channel_x_offset + uv_crop_width,
    ] = frame[u1[1] : u1[3], u1[0] : u1[2]]

    yuv_cropped_frame[
        size + uv_channel_y_offset : size + uv_channel_y_offset + uv_crop_height,
        size // 2
        + uv_channel_x_offset : size // 2
        + uv_channel_x_offset
        + uv_crop_width,
    ] = frame[u2[1] : u2[3], u2[0] : u2[2]]

    yuv_cropped_frame[
        size + size // 4 + uv_channel_y_offset : size
        + size // 4
        + uv_channel_y_offset
        + uv_crop_height,
        0 + uv_channel_x_offset : 0 + uv_channel_x_offset + uv_crop_width,
    ] = frame[v1[1] : v1[3], v1[0] : v1[2]]

    yuv_cropped_frame[
        size + size // 4 + uv_channel_y_offset : size
        + size // 4
        + uv_channel_y_offset
        + uv_crop_height,
        size // 2
        + uv_channel_x_offset : size // 2
        + uv_channel_x_offset
        + uv_crop_width,
    ] = frame[v2[1] : v2[3], v2[0] : v2[2]]

    return yuv_cropped_frame


def region_2_rgb(yuv_frame, region):
    """frigate/util/image.py: yuv_region_2_rgb"""
    import cv2

    return cv2.cvtColor(yuv_crop_and_resize(yuv_frame, region), cv2.COLOR_YUV2RGB_I420)


def create_tensor_input(yuv_frame, region, model_width=MODEL_INPUT,
                        model_height=MODEL_INPUT):
    """frigate/util/object.py: create_tensor_input for an RGB-input model."""
    import cv2

    cropped = region_2_rgb(yuv_frame, region)
    if cropped.shape != (model_height, model_width, 3):
        cropped = cv2.resize(
            cropped,
            dsize=(model_width, model_height),
            interpolation=cv2.INTER_LINEAR,
        )
    return np.expand_dims(cropped, axis=0)


def scale_box(model_box, region, detect_width, detect_height):
    """frigate/video/detect.py: scaling a region-normalized box back to the frame.

    The model's box is YOLO-ordered ``[y1, x1, y2, x2]``; ``region`` is in pixels.
    """
    size = region[2] - region[0]
    x_min = int(max(0, (model_box[1] * size) + region[0]))
    y_min = int(max(0, (model_box[0] * size) + region[1]))
    x_max = int(min(detect_width - 1, (model_box[3] * size) + region[0]))
    y_max = int(min(detect_height - 1, (model_box[2] * size) + region[1]))
    return x_min, y_min, x_max, y_max


# --- frame builders ---------------------------------------------------------


def grey_frame(frame_w, frame_h):
    """Neutral chroma, so a comparison isolates geometry from colour conversion."""
    rgb = np.full((frame_h, frame_w, 3), 128, np.uint8)
    rgb[0 : frame_h // 2, 0 : frame_w // 3] = 90
    rgb[frame_h // 2 :, frame_w // 3 :] = 200
    return rgb


def colour_frame(frame_w, frame_h, seed=11):
    """Smooth colour content with a floor above 0, so only padding reads as black."""
    import cv2

    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (frame_h, frame_w, 3), dtype=np.uint8)
    return np.clip(cv2.GaussianBlur(noise, (0, 0), 3.0), 40, 255)


def to_yuv(rgb):
    import cv2

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)
