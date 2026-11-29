"""Conformance: the collector's image must be the tensor Frigate feeds its model.

``docs/frigate-detector-preprocessing.md`` traces the detector path. This file is
the gate on that trace: ``tests/frigate_reference.py`` re-implements Frigate
v0.18's own functions, and these tests assert our collector path agrees with
them. A future edit to ``frigate/region.py`` that drifts from upstream fails
here instead of silently training on a different image.

What conformance can and cannot mean:

* Region geometry, canvas size, paste offset, pad colour and the box mapping are
  reproduced **exactly** -- they are integer arithmetic on values the events API
  reports, so equality is asserted bit-for-bit.
* Pixels are bit-exact for neutral-chroma (grey) content. Colour content differs
  by at most a few levels, because Frigate crops 4:2:0 planes and converts to RGB
  *after* cropping, while the collector receives a server-rendered JPEG of the
  whole frame and pastes decoded RGB. That residual is bounded here rather than
  assumed away.

The events API reports ``data.region`` normalized, so recovering the pixel region
is a rounding step; that is pinned too, since it is the one place our value can
differ from Frigate's integer region.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from frigate_reference import (
    MODEL_INPUT,
    calculate_region,
    colour_frame,
    create_tensor_input,
    get_min_region_size,
    grey_frame,
    scale_box,
    to_yuv,
)
from PIL import Image

from frigate_learn.frigate.region import (
    TRACK_MULTIPLIER,
    detector_region,
    detector_region_min_size,
    frame_box_to_region,
    materialize_detector_region,
    region_black_fraction,
    region_pixels,
)

# camera2 is the close-up camera: 640x360 detect, and the case that produced the
# 68.8% black canvas. The remaining rows cover the branches Frigate's clamp can
# take: origin pinned to 0 on an axis, origin pinned to frame-size on an axis,
# and a region that fits entirely inside the frame.
RECORDED_CASES = [
    ("camera2 frame-wide cat", 640, 360, (0.0, 0.9611, 0.9984, 0.9972)),
    ("person mid-left", 640, 360, (0.30, 0.40, 0.55, 0.95)),
    ("small top-left", 640, 360, (0.02, 0.03, 0.20, 0.30)),
    ("bottom-right edge", 640, 360, (0.80, 0.70, 0.99, 0.99)),
    ("tall object overflowing height", 1280, 720, (0.45, 0.05, 0.55, 0.95)),
    ("huge object filling the frame", 1920, 1080, (0.10, 0.10, 0.90, 0.90)),
]

CASE_IDS = [case[0] for case in RECORDED_CASES]
CASE_ARGS = [case[1:] for case in RECORDED_CASES]


def _upstream_region(frame_w, frame_h, box, model_size=MODEL_INPUT,
                     multiplier=TRACK_MULTIPLIER):
    return calculate_region(
        (frame_h, frame_w),
        box[0] * frame_w,
        box[1] * frame_h,
        box[2] * frame_w,
        box[3] * frame_h,
        model_size,
        multiplier,
    )


# --- region geometry --------------------------------------------------------


def test_region_min_size_matches_frigate():
    for width, height in [(320, 320), (640, 480), (256, 256), (320, 224), (192, 192)]:
        assert detector_region_min_size(width, height) == get_min_region_size(
            width, height
        )


@pytest.mark.parametrize("frame_w,frame_h,box", CASE_ARGS, ids=CASE_IDS)
def test_region_matches_frigate_calculate_region(frame_w, frame_h, box):
    ours = detector_region(frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER)
    assert ours == _upstream_region(frame_w, frame_h, box)


@pytest.mark.parametrize("frame_w,frame_h,box", CASE_ARGS, ids=CASE_IDS)
def test_region_origin_is_clamped_but_size_is_not(frame_w, frame_h, box):
    """The documented asymmetry: origin stays in frame, size may exceed it."""
    x1, y1, x2, y2 = detector_region(
        frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER
    )
    assert 0 <= x1 < frame_w and 0 <= y1 < frame_h
    assert x2 > x1 and y2 > y1


def test_a_small_box_is_floored_to_the_minimum_region():
    box = (0.40, 0.40, 0.50, 0.50)
    region = detector_region(640, 360, box, MODEL_INPUT, TRACK_MULTIPLIER)
    assert (region[2] - region[0], region[3] - region[1]) == (MODEL_INPUT, MODEL_INPUT)
    assert region_black_fraction(region, 640, 360) == 0.0


@pytest.mark.parametrize("multiplier", [1.0, 1.35, 2.0])
def test_every_multiplier_reproduces_its_upstream_region(multiplier):
    """1.0 startup scan, 1.35 track cluster, 2.0 standalone motion."""
    box = (0.10, 0.10, 0.40, 0.50)
    ours = detector_region(640, 360, box, MODEL_INPUT, multiplier)
    assert ours == _upstream_region(640, 360, box, multiplier=multiplier)


def test_normalized_region_round_trips_to_the_pixel_region():
    """The API reports data.region normalized; recovery is exact when it divides."""
    frame_w, frame_h = 640, 360
    box = (0.0, 0.9611, 0.9984, 0.9972)
    pixels = detector_region(frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER)
    normalized = (
        pixels[0] / frame_w,
        pixels[1] / frame_h,
        pixels[2] / frame_w,
        pixels[3] / frame_h,
    )
    assert region_pixels(normalized, frame_w, frame_h) == pixels


# --- the tensor -------------------------------------------------------------


@pytest.mark.parametrize("frame_w,frame_h,box", CASE_ARGS, ids=CASE_IDS)
def test_canvas_size_matches_frigate(frame_w, frame_h, box):
    region = detector_region(frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER)
    rgb = grey_frame(frame_w, frame_h)
    side = (region[3] - region[1]) // 4 * 4

    from frigate_reference import yuv_crop_and_resize

    assert yuv_crop_and_resize(to_yuv(rgb), region).shape == (side + side // 2, side)
    assert materialize_detector_region(
        Image.fromarray(rgb), region, fill=0
    ).size == (side, side)


@pytest.mark.parametrize("frame_w,frame_h,box", CASE_ARGS, ids=CASE_IDS)
def test_canvas_is_bit_exact_against_frigate(frame_w, frame_h, box):
    """The strong claim: same region, paste offset and black fill, bit for bit."""
    region = detector_region(frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER)
    rgb = grey_frame(frame_w, frame_h)

    from frigate_reference import region_2_rgb

    reference = region_2_rgb(to_yuv(rgb), region)
    ours = np.asarray(materialize_detector_region(Image.fromarray(rgb), region, fill=0))
    assert np.array_equal(reference, ours)


@pytest.mark.parametrize("frame_w,frame_h,box", CASE_ARGS, ids=CASE_IDS)
def test_colour_content_matches_frigate_within_chroma_tolerance(frame_w, frame_h, box):
    """Residual is the 4:2:0 upsampling filter, bounded rather than assumed."""
    region = detector_region(frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER)
    rgb = colour_frame(frame_w, frame_h)

    from frigate_reference import region_2_rgb

    reference = region_2_rgb(to_yuv(rgb), region)
    ours = np.asarray(materialize_detector_region(Image.fromarray(rgb), region, fill=0))
    assert reference.shape == ours.shape
    diff = np.abs(reference.astype(int) - ours.astype(int))
    assert diff.max() <= 16
    assert diff.mean() <= 2.0
    assert np.percentile(diff, 99) <= 8.0


@pytest.mark.parametrize("frame_w,frame_h,box", CASE_ARGS, ids=CASE_IDS)
def test_padding_is_exactly_black_and_lands_bottom_right(frame_w, frame_h, box):
    """calculate_region never returns a negative origin, so pad is bottom/right."""
    region = detector_region(frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER)
    assert region[0] >= 0 and region[1] >= 0
    canvas = np.asarray(
        materialize_detector_region(
            Image.fromarray(colour_frame(frame_w, frame_h)), region, fill=0
        )
    )
    if region[2] > frame_w:
        assert np.all(canvas[:, frame_w:] == 0)
    if region[3] > frame_h:
        assert np.all(canvas[frame_h:, :] == 0)
    assert float(np.all(canvas == 0, axis=2).mean()) == pytest.approx(
        region_black_fraction(region, frame_w, frame_h), abs=1e-6
    )


def test_frigate_pad_y16_is_rgb_zero():
    """The pad is Y=16/U=V=128; through cv2's I420->RGB that is exactly (0,0,0)."""
    from frigate_reference import region_2_rgb

    reference = region_2_rgb(to_yuv(grey_frame(640, 360)), (0, 0, 860, 860))
    assert tuple(reference[700, 500]) == (0, 0, 0)


def test_resized_model_input_converges_further_than_the_canvas():
    """Frigate resizes to the model input; do it to both and the gap narrows."""
    region = detector_region(640, 360, (0.0, 0.9611, 0.9984, 0.9972), MODEL_INPUT, 1.35)
    rgb = colour_frame(640, 360)
    reference = create_tensor_input(to_yuv(rgb), region)[0]
    ours = np.asarray(materialize_detector_region(Image.fromarray(rgb), region, fill=0))
    ours = cv2.resize(
        ours, dsize=(MODEL_INPUT, MODEL_INPUT), interpolation=cv2.INTER_LINEAR
    )
    assert reference.shape == ours.shape
    diff = np.abs(reference.astype(int) - ours.astype(int))
    assert diff.max() <= 16
    assert diff.mean() <= 2.0


# --- the recorded production event ------------------------------------------


def test_camera2_frame_wide_cat_event_replays_to_the_documented_numbers():
    """Event 1790857794.518031-g6a6xz: 640x360 detect, box across the frame.

    1.35 * 639 = 862.65 -> floored to a multiple of 4 -> 860, a region wider and
    taller than the frame, 68.8% black once it is padded. These are the numbers
    the degenerate-input probe and the padding PoC were built on.
    """
    frame_w, frame_h = 640, 360
    box = (0.0, 0.9611, 0.9984, 0.9972)
    region = detector_region(frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER)

    assert region == _upstream_region(frame_w, frame_h, box)
    assert region == (0, 0, 860, 860)
    assert region_black_fraction(region, frame_w, frame_h) == pytest.approx(
        0.6885, abs=1e-3
    )

    canvas = materialize_detector_region(
        Image.fromarray(grey_frame(frame_w, frame_h)), region, fill=0
    )
    assert canvas.size == (860, 860)
    assert canvas.getpixel((10, 10)) == (90, 90, 90)     # frame, pasted top-left
    assert canvas.getpixel((850, 850)) == (0, 0, 0)     # pad, bottom-right


# --- label coordinates ------------------------------------------------------


@pytest.mark.parametrize("frame_w,frame_h,box", CASE_ARGS, ids=CASE_IDS)
def test_box_mapping_inverts_detect_py_scaling(frame_w, frame_h, box):
    """(box_px - origin) / size is the inverse of detect.py's scaling.

    The frame box is chosen inside the frame, so detect.py's clamp to
    ``width - 1`` cannot bite and the round trip is exact up to int truncation.
    detect.py reads the model's box as ``[y1, x1, y2, x2]``; ours is ``xyxy``.
    """
    pixels = detector_region(frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER)
    region = (
        pixels[0] / frame_w,
        pixels[1] / frame_h,
        pixels[2] / frame_w,
        pixels[3] / frame_h,
    )
    side = pixels[2] - pixels[0]
    frame_box = (0.20, 0.15, 0.45, 0.55)

    region_box_xyxy = frame_box_to_region(frame_box, region, frame_w, frame_h)
    model_box = (
        region_box_xyxy[1],
        region_box_xyxy[0],
        region_box_xyxy[3],
        region_box_xyxy[2],
    )

    scaled = scale_box(model_box, pixels, frame_w, frame_h)
    assert scaled[0] < frame_w - 1 and scaled[1] < frame_h - 1, "fixture clamped"
    assert scaled[2] == pytest.approx(frame_box[2] * frame_w, abs=1)
    assert scaled[3] == pytest.approx(frame_box[3] * frame_h, abs=1)

    restored = frame_box_to_region(
        (
            scaled[0] / frame_w,
            scaled[1] / frame_h,
            scaled[2] / frame_w,
            scaled[3] / frame_h,
        ),
        region,
        frame_w,
        frame_h,
    )
    assert restored == pytest.approx(region_box_xyxy, abs=2.0 / side)


def test_a_box_on_the_padding_maps_to_the_region_edge():
    """Frigate clamps, so a detection on the pad lands on the frame edge.

    That is the production cat failure mode: the model answers from black and
    the caller reports a box pinned to the bottom-right of the frame. The model's
    box is ``[y1, x1, y2, x2]``, so a detection at the far corner of an 860px
    region is ``(0.8, 0.8, 1.0, 1.0)``.
    """
    frame_w, frame_h = 640, 360
    box = (0.0, 0.9611, 0.9984, 0.9972)
    pixels = detector_region(frame_w, frame_h, box, MODEL_INPUT, TRACK_MULTIPLIER)
    region = (
        pixels[0] / frame_w,
        pixels[1] / frame_h,
        pixels[2] / frame_w,
        pixels[3] / frame_h,
    )
    clamped = scale_box((0.8, 0.8, 1.0, 1.0), pixels, frame_w, frame_h)
    assert clamped == (688, 688, 639, 359)          # clamped to width/height - 1

    stored = frame_box_to_region(
        (
            clamped[0] / frame_w,
            clamped[1] / frame_h,
            clamped[2] / frame_w,
            clamped[3] / frame_h,
        ),
        region,
        frame_w,
        frame_h,
    )
    clamped_again = tuple(min(1.0, max(0.0, value)) for value in stored)
    assert all(0.0 <= value <= 1.0 for value in clamped_again)
    assert clamped_again[2] == pytest.approx(639 / 860, abs=1e-6)
    assert clamped_again[3] == pytest.approx(359 / 860, abs=1e-6)
