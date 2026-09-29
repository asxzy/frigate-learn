"""Region-crop geometry tests against validated real-case values."""

from __future__ import annotations

import pytest

from frigate_learn.frigate.region import region_crop_geometry, served_crop_width


def approx(vals, refs, places=4):
    assert len(vals) == len(refs)
    return all(abs(v - r) < 10 ** (-places) for v, r in zip(vals, refs))


def test_wide_vertical_box_matches_served_crop():
    box = (0.0036458333333333334, 0.003703703703703704, 0.6885416666666667, 0.6740740740740741)
    geom = region_crop_geometry(1920, 1080, box, 320)
    assert geom is not None
    crop_w, crop_h, crop_box = geom
    assert (crop_w, crop_h) == (1444, 1080)
    assert served_crop_width(crop_w, crop_h, 320) == 427
    assert approx(
        crop_box,
        (7.0 / 1444, 4.0 / 1080, 1322.0 / 1444, 728.0 / 1080),
    )


def test_full_height_box_matches_served_crop():
    box = (0.0005208333333333333, 0.030555555555555555, 0.5927083333333333, 0.9888888888888889)
    geom = region_crop_geometry(1920, 1080, box, 320)
    assert geom is not None
    crop_w, crop_h, crop_box = geom
    assert (crop_w, crop_h) == (1248, 1080)
    assert served_crop_width(crop_w, crop_h, 320) == 369
    assert approx(
        crop_box,
        (1.0 / 1248, 33.0 / 1080, 1138.0 / 1248, 1068.0 / 1080),
    )


def test_tiny_box_uses_min_region():
    box = (0.5, 0.5, 0.51, 0.51)
    geom = region_crop_geometry(1920, 1080, box, 320)
    assert geom is not None
    crop_w, crop_h, crop_box = geom
    assert (crop_w, crop_h) == (300, 300)
    assert served_crop_width(crop_w, crop_h, 320) == 320
    assert approx(crop_box, (0.47, 0.4833, 0.534, 0.5193), places=3)


def test_bottom_right_edge_box_clamps_region():
    box = (0.9, 0.9, 0.95, 0.95)
    geom = region_crop_geometry(1920, 1080, box, 320)
    assert geom is not None
    crop_w, crop_h, crop_box = geom
    assert (crop_w, crop_h) == (300, 300)
    assert approx(crop_box, (0.36, 0.64, 0.68, 0.82), places=3)


def test_oversize_box_region_clamps_to_frame():
    box = (0.0, 0.0, 0.99, 0.99)
    geom = region_crop_geometry(1920, 1080, box, 320)
    assert geom is not None
    crop_w, crop_h, crop_box = geom
    assert (crop_w, crop_h) == (1920, 1080)
    assert served_crop_width(crop_w, crop_h, 320) == 568
    assert approx(crop_box, (0.0, 0.0, 0.99, 0.99))


@pytest.mark.parametrize(
    "frame_w,frame_h,box",
    [
        (0, 1080, (0.1, 0.1, 0.2, 0.2)),
        (1920, 0, (0.1, 0.1, 0.2, 0.2)),
        (1920, 1080, (0.5, 0.5, 0.5, 0.6)),
        (1920, 1080, (0.5, 0.6, 0.5, 0.5)),
    ],
)
def test_degenerate_inputs_return_none(frame_w, frame_h, box):
    assert region_crop_geometry(frame_w, frame_h, box, 320) is None