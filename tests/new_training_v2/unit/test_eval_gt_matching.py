"""Unit tests for the GT-centric matching taxonomy (``evaluation/gt_matching``).

Every test here is torch-free on purpose: the matching logic is the part that
must be readable and testable without an ML stack, and the pre-NMS decoding is
covered separately in the integration tests.
"""

from __future__ import annotations

import pytest

from new_training.evaluation.gt_matching import (
    DEFAULT_LOCALIZATION_FLOOR,
    match,
    match_detailed,
)
from new_training.interfaces import Detection, FnCategory, GTRecord, Stage

BOX = (0.20, 0.20, 0.60, 0.60)


def gt(label="person", box=BOX, image_id="img-1", camera="cam-a", area=0.0):
    return GTRecord(image_id=image_id, label=label, box=box, camera=camera, area=area)


def det(label="person", box=BOX, conf=0.9, image_id="img-1", stage=Stage.POST_NMS):
    return Detection(image_id=image_id, label=label, box=box, confidence=conf, stage=stage)


def det_on(image_id, **kwargs):
    return det(image_id=image_id, **kwargs)


def counts(detections, truths, conf_threshold=0.25, iou_threshold=0.5):
    return match(
        detections,
        truths,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    ).category_counts()


class TestFiveCategories:
    def test_detected(self):
        result = counts([det()], [gt()])
        assert result[FnCategory.DETECTED.value] == 1
        assert sum(result.values()) == 1

    def test_no_candidate_when_nothing_is_near(self):
        far = (0.80, 0.80, 0.95, 0.95)
        result = counts([det(box=far, conf=0.99)], [gt()])
        assert result[FnCategory.NO_CANDIDATE.value] == 1

    def test_no_candidate_when_there_are_no_detections_at_all(self):
        result = counts([], [gt()])
        assert result[FnCategory.NO_CANDIDATE.value] == 1
        assert result[FnCategory.DETECTED.value] == 0

    def test_low_confidence(self):
        result = counts([det(conf=0.10)], [gt()], conf_threshold=0.25)
        assert result[FnCategory.LOW_CONFIDENCE.value] == 1

    def test_poor_localization(self):
        shifted = (0.28, 0.28, 0.68, 0.68)
        iou = _iou(BOX, shifted)
        assert DEFAULT_LOCALIZATION_FLOOR <= iou < 0.5
        result = counts([det(box=shifted, conf=0.9)], [gt()])
        assert result[FnCategory.POOR_LOCALIZATION.value] == 1

    def test_wrong_class(self):
        result = counts([det(label="cat", conf=0.9)], [gt(label="person")])
        assert result[FnCategory.WRONG_CLASS.value] == 1
        detail = match_detailed(
            [det(label="cat", conf=0.9)], [gt(label="person")], conf_threshold=0.25
        )
        assert detail.matches[0].wrong_class_label == "cat"


class TestPrecedence:
    def test_wrong_class_beats_low_confidence_same_class(self):
        detections = [det(label="cat", conf=0.9), det(label="person", conf=0.05)]
        result = counts(detections, [gt(label="person")], conf_threshold=0.25)
        assert result[FnCategory.WRONG_CLASS.value] == 1
        assert result[FnCategory.LOW_CONFIDENCE.value] == 0

    def test_detected_beats_wrong_class(self):
        detections = [det(label="cat", conf=0.99), det(label="person", conf=0.30)]
        result = counts(detections, [gt(label="person")], conf_threshold=0.25)
        assert result[FnCategory.DETECTED.value] == 1
        assert result[FnCategory.WRONG_CLASS.value] == 0

    def test_confident_poor_box_beats_weak_good_box(self):
        shifted = (0.28, 0.28, 0.68, 0.68)
        detections = [det(box=shifted, conf=0.90), det(box=BOX, conf=0.05)]
        result = counts(detections, [gt()], conf_threshold=0.25)
        assert result[FnCategory.POOR_LOCALIZATION.value] == 1
        assert result[FnCategory.LOW_CONFIDENCE.value] == 0

    def test_low_confidence_wins_over_far_noise(self):
        far = (0.90, 0.90, 0.99, 0.99)
        detections = [det(conf=0.05), det(box=far, conf=0.99, label="cat")]
        result = counts(detections, [gt()], conf_threshold=0.25)
        assert result[FnCategory.LOW_CONFIDENCE.value] == 1
        assert result[FnCategory.NO_CANDIDATE.value] == 0


class TestOneToOneAssignment:
    def test_two_gt_one_detection(self):
        truths = [
            gt(box=BOX, image_id="img-1"),
            gt(box=(0.60, 0.20, 0.90, 0.60), image_id="img-1"),
        ]
        result = match_detailed([det()], truths, conf_threshold=0.25)
        assert result.summary.detected == 1
        assert result.summary.total_gt == 2
        assert result.recall == pytest.approx(0.5)
        undetected = [m for m in result.matches if not m.is_detected]
        assert len(undetected) == 1
        assert undetected[0].category is FnCategory.NO_CANDIDATE
        assert undetected[0].duplicate_evidence is False

    def test_duplicate_annotation_of_one_object_is_flagged(self):
        truths = [gt(box=BOX), gt(box=BOX)]
        result = match_detailed([det()], truths, conf_threshold=0.25)
        assert result.summary.detected == 1
        undetected = [m for m in result.matches if not m.is_detected]
        assert len(undetected) == 1
        assert undetected[0].duplicate_evidence is True
        assert len(result.duplicates) == 1

    def test_one_gt_two_detections_counts_one_false_positive(self):
        truths = [gt()]
        detections = [det(box=BOX, conf=0.9), det(box=(0.21, 0.21, 0.61, 0.61), conf=0.8)]
        result = match_detailed(detections, truths, conf_threshold=0.25)
        assert result.summary.detected == 1
        assert result.summary.false_positives == 1

    def test_best_iou_wins_the_assignment(self):
        truths = [gt(box=BOX)]
        near = det(box=(0.21, 0.21, 0.61, 0.61), conf=0.5)
        exact = det(box=BOX, conf=0.9)
        result = match_detailed([near, exact], truths, conf_threshold=0.25)
        assert result.matches[0].matched_detection == 1
        assert result.matches[0].matched_iou == pytest.approx(1.0)

    def test_assignment_is_independent_per_image(self):
        truths = [gt(image_id="a"), gt(image_id="b")]
        detections = [det(image_id="a"), det(image_id="b")]
        result = match_detailed(detections, truths, conf_threshold=0.25)
        assert result.summary.detected == 2


class TestThresholdBoundaries:
    def test_confidence_exactly_at_threshold_is_detected(self):
        result = counts([det(conf=0.25)], [gt()], conf_threshold=0.25)
        assert result[FnCategory.DETECTED.value] == 1

    def test_confidence_just_below_threshold_is_low_confidence(self):
        result = counts([det(conf=0.2499)], [gt()], conf_threshold=0.25)
        assert result[FnCategory.LOW_CONFIDENCE.value] == 1

    def test_iou_exactly_at_threshold_is_detected(self):
        half = (0.20, 0.20, 0.40, 0.40)
        pair = (0.20, 0.20, 0.40, 0.60)
        assert _iou(half, pair) == pytest.approx(0.5)
        result = counts([det(box=pair)], [gt(box=half)], iou_threshold=0.5)
        assert result[FnCategory.DETECTED.value] == 1

    def test_iou_just_below_threshold_is_not_detected(self):
        half = (0.20, 0.20, 0.40, 0.40)
        slightly_worse = (0.28, 0.20, 0.48, 0.40)
        score = _iou(half, slightly_worse)
        assert DEFAULT_LOCALIZATION_FLOOR <= score < 0.5
        result = counts([det(box=slightly_worse)], [gt(box=half)])
        assert result[FnCategory.DETECTED.value] == 0
        assert result[FnCategory.POOR_LOCALIZATION.value] == 1

    def test_invalid_thresholds_raise(self):
        with pytest.raises(ValueError):
            match([], [gt()], conf_threshold=0.25, iou_threshold=0.0)
        with pytest.raises(ValueError):
            match(
                [],
                [gt()],
                conf_threshold=0.25,
                iou_threshold=0.5,
                localization_floor=0.6,
            )


class TestGrouping:
    def test_per_camera_and_per_class_breakdown(self):
        truths = [
            gt(camera="cam-a", image_id="a1"),
            gt(box=(0.60, 0.20, 0.90, 0.60), camera="cam-b", image_id="b1"),
            gt(
                label="cat",
                box=(0.05, 0.70, 0.25, 0.95),
                camera="cam-b",
                image_id="b2",
            ),
        ]
        detections = [det_on("a1")]
        summary = match(detections, truths, conf_threshold=0.25)
        assert summary.per_camera["cam-a"]["detected"] == 1
        assert summary.per_camera["cam-b"]["total_gt"] == 2
        assert summary.per_class["person"]["detected"] == 1
        assert summary.per_class["cat"]["no_candidate"] == 1

    def test_missing_camera_groups_under_unknown(self):
        summary = match([], [gt(camera=None)], conf_threshold=0.25)
        assert set(summary.per_camera) == {"unknown"}

    def test_counts_always_sum_to_total_gt(self):
        truths = [
            gt(),
            gt(box=(0.60, 0.20, 0.90, 0.60)),
            gt(label="cat", box=(0.05, 0.70, 0.25, 0.95)),
        ]
        detections = [det(), det(label="cat", box=(0.05, 0.70, 0.25, 0.95), conf=0.1)]
        summary = match(detections, truths, conf_threshold=0.25)
        assert sum(summary.category_counts().values()) == summary.total_gt == 3


class TestStageHandling:
    def test_stage_is_recorded(self):
        details = match_detailed(
            [det(stage=Stage.PRE_NMS)], [gt()], conf_threshold=0.25
        )
        assert details.stage == Stage.PRE_NMS.value

    def test_mixed_stages_raise(self):
        detections = [det(stage=Stage.PRE_NMS), det(stage=Stage.POST_NMS)]
        with pytest.raises(ValueError, match="mixed detection stages"):
            match(detections, [gt()], conf_threshold=0.25)

    def test_declared_stage_must_agree(self):
        with pytest.raises(ValueError, match="disagrees"):
            match(
                [det(stage=Stage.PRE_NMS)],
                [gt()],
                conf_threshold=0.25,
                stage=Stage.POST_NMS,
            )

    def test_empty_inputs_are_fine(self):
        details = match_detailed([], [], conf_threshold=0.25)
        assert details.summary.total_gt == 0
        assert details.recall == 0.0


def _iou(a, b):
    from frigate_learn.evaluation.metrics import iou

    return iou(a, b)
