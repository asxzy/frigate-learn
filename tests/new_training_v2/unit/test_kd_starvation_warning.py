"""The KD confidence gate must not fail silently.

``DistillationLoss`` scores the class and box terms only on anchors whose
teacher confidence clears a threshold (0.5 by default). On *pre-NMS* head
outputs that gate can select nothing at all — a low-``imgsz`` run then trains
with two of its three KD terms structurally inactive while the third
(``kd_obj``, unmasked) keeps reporting a healthy non-zero value.

That combination is the dangerous one: the run looks like it is distilling, the
loss table shows a plausible ``kd_obj``, and nothing anywhere says the class and
box terms contributed zero. These tests pin the warning that closes that gap, and
pin that the warning is *only* about the zero case — a small-but-nonzero anchor
count is a legitimate outcome that must stay quiet.
"""

from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from new_training.losses.distillation import DistillationLoss


class _Config:
    enabled = True
    cls_weight = 1.0
    obj_weight = 0.5
    box_weight = 0.5
    temperature = 2.0


def _loss(**kwargs) -> DistillationLoss:
    return DistillationLoss(_Config(), **kwargs)


def _messages(records) -> str:
    return " ".join(record.getMessage() for record in records)


def test_zero_anchors_warns_once(caplog):
    loss = _loss()
    with caplog.at_level(logging.WARNING):
        loss._warn_if_starved(0, 0)
        loss._warn_if_starved(0, 0)
    text = _messages(caplog.records)
    assert "no anchors" in text
    assert text.count("no anchors") == 1, (
        "the starvation warning must fire once per loss object, not once per "
        f"batch; got: {text!r}"
    )


def test_warning_names_the_thresholds_and_a_way_out(caplog):
    loss = _loss(score_threshold=0.4, box_threshold=0.3)
    with caplog.at_level(logging.WARNING):
        loss._warn_if_starved(0, 0)
    text = _messages(caplog.records)
    assert "0.4" in text and "0.3" in text, (
        f"the warning must report the thresholds actually in force: {text!r}"
    )
    assert "imgsz" in text, f"the warning must suggest a remedy: {text!r}"


def test_partial_starvation_still_warns(caplog):
    """Class anchors found but box anchors not is still a dead box term."""
    loss = _loss()
    with caplog.at_level(logging.WARNING):
        loss._warn_if_starved(12, 0)
    assert "no anchors" in _messages(caplog.records)


def test_healthy_anchor_counts_are_silent(caplog):
    loss = _loss()
    with caplog.at_level(logging.WARNING):
        loss._warn_if_starved(1, 1)
        loss._warn_if_starved(64, 64)
    assert not caplog.records, (
        "a non-zero anchor count is a legitimate outcome and must not warn; "
        f"got: {_messages(caplog.records)!r}"
    )


def test_warning_does_not_change_the_loss_value():
    """Observability must not perturb numerics."""
    from new_training.losses.distillation import objectness_proxy

    torch.manual_seed(0)
    scores = torch.randn(2, 3, 16) * 4.0
    quiet = _loss()
    quiet._warn_if_starved(1, 1)
    noisy = _loss()
    noisy._warn_if_starved(0, 0)
    a = quiet._obj_term(scores, scores)
    b = noisy._obj_term(scores, scores)
    assert torch.equal(a, b)
    assert float(a) == pytest.approx(0.0, abs=1e-6), (
        "identical score tensors must still produce a zero objectness term"
    )
