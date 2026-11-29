"""An unmeasurable comparison must be refused, not written as a zero.

`before_after.json` is the artifact the webapp reads to show "what training did".
It has four keys per segment. A skipped validation used to project onto zeros, so
a baseline that was never measured came out as `map50: 0.0` and — because the
delta is recomputed from the segments — produced a maximal, real-looking gain.

Measured before the guard existed (EXP-025): a skipped "before" plus a real 0.42
"after" produced `delta.map50 = 0.42`. Nothing in the JSON said the baseline had
not run, so a broken evaluation pipeline would advertise its best possible result.

The distinction these tests pin is between "measured 0.0" and "not measured".
The first is a legitimate outcome and must still be writable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from new_training.engine.pipeline import MeasurementError, _segment
from new_training.logging.artifacts import write_before_after


def test_a_skipped_segment_is_refused():
    with pytest.raises(MeasurementError) as caught:
        _segment("original", {"skipped": True, "reason": "empty val split"})
    message = str(caught.value)
    assert "original" in message, (
        f"the refusal must name which half was missing: {message!r}"
    )
    assert "empty val split" in message, (
        "the refusal must carry the validator's reason forward, otherwise the "
        f"operator cannot tell why it was unavailable: {message!r}"
    )
    assert "delta" in message, (
        "the refusal should say why a zero would be wrong, not just that it "
        f"cannot be reported: {message!r}"
    )


def test_a_real_zero_is_still_measurable():
    """The guard must reject blindness, not bad news.

    A model that genuinely scores 0.0 is a measurement; treating it as missing
    would hide the most important run there is.
    """
    segment = _segment("original", {"map50": 0.0, "recall": 0.0, "speed_ms": {}})
    assert segment["map50"] == 0.0
    assert segment["name"] == "original"


def test_before_after_refuses_when_a_segment_is_skipped(tmp_path: Path):
    """The refusal survives the path the trainer actually takes.

    `_segment` is also called inside `write_before_after`, which is what the
    pipeline invokes, so this asserts the artifact is not written at all rather
    than written and then corrected.
    """

    class Paths:
        root = tmp_path

    before = {"skipped": True, "reason": "no baseline checkpoint"}
    after = {"name": "student", "map50": 0.42, "recall": 0.55, "latency_ms": 3.0}
    with pytest.raises((MeasurementError, ValueError)) as caught:
        write_before_after(Paths(), before, after)
    assert "never measured" in str(caught.value), (
        f"the refusal did not say the segment was unmeasured: {caught.value}"
    )
    assert not (tmp_path / "before_after.json").exists(), (
        "a before_after.json was written despite the baseline never being measured"
    )
