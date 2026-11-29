"""Frigate event parsing tests."""

from __future__ import annotations

import pytest

from frigate_learn.frigate.events import parse_event


def test_parse_event_box_xywh_normalized_to_xyxy():
    evt = parse_event(
        {
            "id": "e1",
            "camera": "front",
            "label": "person",
            "start_time": 1.0,
            "data": {"box": [0.3578125, 0.46527778, 0.05625, 0.05833333], "score": 0.9},
        }
    )
    assert evt.box == pytest.approx((0.3578125, 0.46527778, 0.4140625, 0.52361111))


def test_parse_event_box_from_raw():
    evt = parse_event(
        {
            "id": "e1",
            "camera": "front",
            "label": "person",
            "start_time": 1786723200.0,
            "end_time": 1786723270.0,
            "top_score": 0.87,
            "false_positive": False,
            "zones": ["home"],
            "has_clip": True,
            "has_snapshot": True,
            "box": [0.1, 0.2, 0.3, 0.6],
            "data": {"score": 0.9},
        }
    )
    assert evt.id == "e1"
    assert evt.label == "person"
    assert evt.box == (0.1, 0.2, 0.4, 0.8)
    assert evt.score == pytest.approx(0.9)
    assert evt.top_score == pytest.approx(0.87)
    assert evt.completed is True


def test_parse_event_box_from_data():
    evt = parse_event(
        {
            "id": "e2",
            "camera": "front",
            "label": "dog",
            "start_time": 1.0,
            "data": {"box": [0.0, 0.0, 0.5, 0.5], "score": 0.6},
        }
    )
    assert evt.box == (0.0, 0.0, 0.5, 0.5)
    assert evt.completed is False


def test_incomplete_box_gives_none():
    evt = parse_event(
        {
            "id": "e3",
            "camera": "front",
            "label": "car",
            "start_time": 1.0,
            "box": [0.1, 0.2],
        }
    )
    assert evt.box is None
    assert evt.score is None
    assert evt.false_positive is None


def test_incomplete_event():
    evt = parse_event({"id": "e4", "camera": "front", "label": "person", "start_time": 1.0})
    assert evt.end_time is None
    assert evt.completed is False

def test_parse_event_region_xywh_normalized_to_xyxy():
    """``data.region`` arrives xywh, exactly like ``data.box``.

    Frigate stores both with ``to_relative_box`` (``frigate/util/builtin.py``),
    which returns ``(x/W, y/H, w/W, h/H)``.
    """
    evt = parse_event(
        {
            "id": "e5",
            "camera": "camera2",
            "label": "cat",
            "start_time": 1.0,
            "data": {"region": [0.2, 0.0, 0.8, 1.4222222222222223]},
        }
    )
    assert evt.region == pytest.approx((0.2, 0.0, 1.0, 1.4222222222222223))


def test_region_with_non_zero_x_origin_keeps_its_x_extent():
    """The xyxy misreading this guards costs the right edge of the region.

    Read as xyxy, ``[0.2, 0.0, 0.8, 1.422]`` yields a 384px x-extent on a 640px
    frame; read as xywh it is the full 512px, so the detector's real input is 512
    wide and the xyxy reading silently crops 128px off the right-hand side.
    """
    region = (0.2, 0.0, 0.8, 1.4222222222222223)
    evt = parse_event(
        {"id": "e6", "camera": "camera2", "label": "cat", "start_time": 1.0,
         "data": {"region": list(region)}}
    )
    x1, y1, x2, y2 = evt.region
    assert (x1 * 640, y1 * 360, x2 * 640, y2 * 360) == pytest.approx(
        (128, 0, 640, 512)
    )


def test_every_real_region_round_trips_to_a_square():
    """``calculate_region`` always returns a square, so a correct read is square.

    Recorded from live Frigate 0.18.0-77a66e7, camera2 (640x360). Under the xywh
    reading all seven round-trip to a square; under the xyxy reading only the
    four whose region happens to start at x=0 do — which is why the bug survived
    a test suite whose fixtures all had ``region_x1 = 0``.
    """
    recorded = [
        [0.0, 0.0, 1.0125, 1.8],
        [0.0, 0.0, 1.0, 1.7777777777777777],
        [0.01875, 0.0, 0.98125, 1.7444444444444445],
        [0.03125, 0.0, 0.96875, 1.7222222222222223],
        [0.2, 0.0, 0.8, 1.4222222222222223],
        [0.0, 0.0, 1.2375, 2.2],
    ]
    for raw in recorded:
        evt = parse_event(
            {"id": "e", "camera": "camera2", "label": "cat", "start_time": 1.0,
             "data": {"region": raw}}
        )
        x1, y1, x2, y2 = evt.region
        assert round(x2 * 640) - round(x1 * 640) == round(y2 * 360) - round(y1 * 360), raw


def test_degenerate_region_is_rejected():
    for raw in ([0.1, 0.1, 0.0, 0.5], [0.1, 0.1, 0.5], None, "nope"):
        evt = parse_event(
            {"id": "e", "camera": "camera2", "label": "cat", "start_time": 1.0,
             "data": {"region": raw}}
        )
        assert evt.region is None
