"""Detection metrics tests."""

from __future__ import annotations

import pytest

from frigate_learn.evaluation.metrics import (
    DetectionEvaluator,
    GroundTruth,
    Prediction,
    box_area,
    evaluate,
    iou,
)


def test_iou():
    a = (0.0, 0.0, 1.0, 1.0)
    assert iou(a, a) == pytest.approx(1.0)
    # two unit squares overlapping by half their area
    assert iou(a, (0.5, 0.0, 1.5, 1.0)) == pytest.approx(1 / 3)
    assert iou(a, (2.0, 2.0, 3.0, 3.0)) == pytest.approx(0.0)


def test_perfect_detection():
    gt = [GroundTruth("person", (0.1, 0.1, 0.5, 0.8)), GroundTruth("car", (0.2, 0.2, 0.6, 0.6))]
    preds = [
        Prediction("person", (0.1, 0.1, 0.5, 0.8), 0.99),
        Prediction("car", (0.2, 0.2, 0.6, 0.6), 0.98),
    ]
    m = evaluate(preds, gt)
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(1.0)
    assert m.f1 == pytest.approx(1.0)
    assert m.map50 == pytest.approx(1.0)
    assert m.map50_95 == pytest.approx(1.0)
    assert m.true_positives == 2
    assert m.false_positives == 0
    assert m.false_negatives == 0
    assert m.total_gt == 2


def test_no_predictions():
    gt = [GroundTruth("person", (0.1, 0.1, 0.5, 0.8))]
    m = evaluate([], gt)
    assert m.recall == 0.0
    assert m.precision == 0.0
    assert m.true_positives == 0
    assert m.false_negatives == 1


def test_false_positive():
    gt = [GroundTruth("person", (0.1, 0.1, 0.3, 0.3),)]
    preds = [Prediction("person", (0.7, 0.7, 0.9, 0.9), 0.9)]
    m = evaluate(preds, gt)
    assert m.true_positives == 0
    assert m.false_positives == 1
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.map50 == 0.0


def test_partial_precision_recall():
    gt = [GroundTruth("person", (0.1, 0.1, 0.3, 0.3)), GroundTruth("person", (0.6, 0.6, 0.9, 0.9))]
    preds = [
        Prediction("person", (0.1, 0.1, 0.3, 0.3), 0.9),  # TP
        Prediction("person", (0.4, 0.4, 0.55, 0.55), 0.7),  # FP
    ]
    m = evaluate(preds, gt)
    assert m.true_positives == 1
    assert m.false_positives == 1
    assert m.false_negatives == 1
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)


def test_no_ground_truth():
    preds = [Prediction("person", (0.1, 0.1, 0.3, 0.3), 0.9)]
    m = evaluate(preds, [])
    assert m.map50 == 0.0
    assert m.total_gt == 0
    assert "person" in m.per_class
    assert m.per_class["person"].count == 0


def test_per_class_metrics():
    gt = [GroundTruth("person", (0.1, 0.1, 0.3, 0.3))]
    preds = [Prediction("person", (0.1, 0.1, 0.3, 0.3), 0.9)]
    m = evaluate(preds, gt)
    assert m.per_class["person"].recall == pytest.approx(1.0)
    assert m.per_class["person"].count == 1


def test_small_object_recall():
    gt = [
        GroundTruth("person", (0.01, 0.01, 0.02, 0.02)),  # small
        GroundTruth("person", (0.01, 0.5, 0.02, 0.53)),   # small, missed
        GroundTruth("car", (0.1, 0.1, 0.6, 0.6)),         # big
    ]
    preds = [
        Prediction("person", (0.01, 0.01, 0.02, 0.02), 0.9),
        Prediction("car", (0.1, 0.1, 0.6, 0.6), 0.9),
    ]
    m = evaluate(preds, gt)
    assert m.small_object_recall == pytest.approx(0.5)


def test_reference_evaluator_matches_function():
    gt = [GroundTruth("person", (0.1, 0.1, 0.3, 0.3))]
    preds = [Prediction("person", (0.1, 0.1, 0.3, 0.3), 0.9)]
    direct = evaluate(preds, gt)
    wrapped = DetectionEvaluator().evaluate(preds, gt)
    assert direct.map50 == pytest.approx(wrapped.map50)
    assert direct.recall == pytest.approx(wrapped.recall)


def test_map50_equals_iou50_only_eval():
    gt = [GroundTruth("person", (0.1, 0.1, 0.3, 0.3)), GroundTruth("car", (0.2, 0.6, 0.7, 0.9))]
    preds = [
        Prediction("person", (0.11, 0.1, 0.3, 0.31), 0.95),
        Prediction("car", (0.6, 0.6, 0.9, 0.9), 0.6),
        Prediction("person", (0.5, 0.5, 0.7, 0.7), 0.3),
    ]
    full = evaluate(preds, gt)
    iou50 = evaluate(preds, gt, iou_thresholds=[0.5])
    assert full.map50 == pytest.approx(iou50.map50)


def test_ap_denominator_is_ground_truth_not_matched_predictions():
    """AP must fall when ground truth is missed (KI-018).

    Every other mAP test in this file has at least as many predictions as GT
    boxes, which is the one regime where ``tp / matched_predictions`` and
    ``tp / total_gt`` coincide — so the wrong denominator was invisible.
    """
    gt = [
        GroundTruth("person", (0.05 + i * 0.09, 0.1, 0.11 + i * 0.09, 0.3))
        for i in range(10)
    ]
    preds = [
        Prediction("person", g.box, 0.9 - 0.01 * i) for i, g in enumerate(gt[:5])
    ]

    m = evaluate(preds, gt)

    assert m.recall == pytest.approx(0.5)
    assert m.precision == pytest.approx(1.0)
    assert m.map50 == pytest.approx(0.5, abs=0.02), (
        "a model finding 5 of 10 objects perfectly must not score AP50 1.0"
    )
    assert m.map50_95 == pytest.approx(0.5, abs=0.02)
    assert m.per_class["person"].ap50 == pytest.approx(0.5, abs=0.02)


def test_ap_is_zero_when_nothing_is_found():
    gt = [GroundTruth("person", (0.1, 0.1, 0.3, 0.3))]
    m = evaluate([], gt)
    assert m.map50 == 0.0
    assert m.recall == 0.0


def test_ap_is_one_only_when_every_object_is_found():
    gt = [
        GroundTruth("person", (0.1, 0.1, 0.3, 0.3)),
        GroundTruth("person", (0.6, 0.6, 0.9, 0.9)),
    ]
    preds = [Prediction("person", g.box, 0.9) for g in gt]
    assert evaluate(preds, gt).map50 == pytest.approx(1.0)


def test_a_background_false_positive_cannot_cancel_a_missed_detection():
    """Matching must be image-aware.

    Crop-mode data centres every object in its crop, so a false positive on a
    background image overlaps the ground truth of a *different* image almost
    exactly. Image-blind matching paired them and reported perfect precision
    and recall for a model that had done neither: the false positive
    disappeared and the missed object counted as found.
    """
    gt = [GroundTruth("person", (0.25, 0.20, 0.75, 0.80), image_id="miss")]
    pred = [Prediction("person", (0.26, 0.21, 0.74, 0.79), 0.9, image_id="empty")]

    m = evaluate(pred, gt)

    assert m.true_positives == 0
    assert m.false_positives == 1
    assert m.false_negatives == 1
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.map50 == 0.0


def test_matching_still_works_within_one_image():
    gt = [GroundTruth("person", (0.25, 0.20, 0.75, 0.80), image_id="a")]
    pred = [Prediction("person", (0.26, 0.21, 0.74, 0.79), 0.9, image_id="a")]
    m = evaluate(pred, gt)
    assert m.true_positives == 1
    assert m.map50 == pytest.approx(1.0)


def test_boxes_without_image_ids_are_treated_as_one_image():
    gt = [GroundTruth("person", (0.1, 0.1, 0.4, 0.4))]
    pred = [Prediction("person", (0.1, 0.1, 0.4, 0.4), 0.9)]
    assert evaluate(pred, gt).true_positives == 1


def test_box_area():
    assert box_area((0.0, 0.0, 0.5, 0.5)) == pytest.approx(0.25)
    assert box_area((0.0, 0.0, 0.0, 1.0)) == 0.0