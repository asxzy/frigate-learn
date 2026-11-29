"""Unit tests for ``evaluation/false_negatives``."""

from __future__ import annotations

import pytest

from new_training.evaluation.false_negatives import (
    CONFIDENCE_BIN_EDGES,
    FnReport,
    category_table,
    false_negative_report,
    histogram,
)
from new_training.interfaces import Detection, EvaluationSettings, GTRecord

A = (0.10, 0.10, 0.30, 0.30)
B = (0.40, 0.40, 0.60, 0.60)
C = (0.70, 0.70, 0.90, 0.90)


def gt(image_id, camera="cam-a", label="person", box=A):
    return GTRecord(image_id=image_id, label=label, box=box, camera=camera)


def det(image_id, label="person", box=A, conf=0.9):
    return Detection(image_id=image_id, label=label, box=box, confidence=conf)


class TestHistogram:
    def test_counts_sum_to_number_of_values(self):
        values = [0.01, 0.07, 0.26, 0.5, 0.99, 1.0, 0.0]
        result = histogram(values, CONFIDENCE_BIN_EDGES)
        assert sum(result["counts"]) == len(values)
        assert result["total"] == len(values)

    def test_out_of_range_values_are_clamped_not_dropped(self):
        result = histogram([-0.5, 2.0], (0.0, 0.5, 1.0))
        assert sum(result["counts"]) == 2
        assert result["counts"][0] == 1
        assert result["counts"][-1] == 1

    def test_edges_are_echoed(self):
        result = histogram([], (0.0, 0.5, 1.0))
        assert result["edges"] == [0.0, 0.5, 1.0]
        assert result["counts"] == [0, 0]

    def test_single_edge_pair_rejected(self):
        with pytest.raises(ValueError):
            histogram([], (0.5,))


class TestCounts:
    def test_counts_match_the_taxonomy(self):
        truths = [
            gt("i1", box=A),
            gt("i2", box=B),
            gt("i3", box=C),
        ]
        detections = [
            det("i1", box=A, conf=0.9),
            det("i2", label="cat", box=B, conf=0.9),
        ]
        report = false_negative_report(
            detections, truths, settings=EvaluationSettings(confidence=0.25)
        )
        assert report.total_gt == 3
        assert report.detected == 1
        assert report.categories["detected"] == 1
        assert report.categories["wrong_class"] == 1
        assert report.categories["no_candidate"] == 1
        assert report.recall == pytest.approx(1 / 3)

    def test_per_camera_and_per_class_present(self):
        truths = [gt("i1", camera="cam-a"), gt("i2", camera="cam-b", label="cat", box=B)]
        report = false_negative_report([], truths, settings=EvaluationSettings())
        assert set(report.per_camera) == {"cam-a", "cam-b"}
        assert set(report.per_class) == {"person", "cat"}

    def test_confidence_histograms_cover_every_detection(self):
        detections = [det("i1", box=A, conf=0.9), det("i9", box=C, conf=0.3)]
        truths = [gt("i1", box=A)]
        report = false_negative_report(
            detections, truths, settings=EvaluationSettings(confidence=0.25)
        )
        all_hist = report.confidence_histograms["all_detections"]
        assert sum(all_hist["counts"]) == len(detections)
        tp_hist = report.confidence_histograms["true_positives"]
        fp_hist = report.confidence_histograms["false_positives"]
        assert sum(tp_hist["counts"]) == 1
        assert sum(fp_hist["counts"]) == 1
        assert sum(tp_hist["counts"]) + sum(fp_hist["counts"]) == sum(all_hist["counts"])

    def test_matched_iou_histogram(self):
        truths = [gt("i1", box=A)]
        detections = [det("i1", box=A, conf=0.9)]
        report = false_negative_report(
            detections, truths, settings=EvaluationSettings()
        )
        assert report.matched_iou_histogram["total"] == 1
        assert report.matched_iou_histogram["counts"][-1] == 1


class TestRecallCurve:
    def _report(self):
        truths = [
            gt("i1", box=A),
            gt("i2", box=B),
            gt("i3", box=C),
        ]
        detections = [
            det("i1", box=A, conf=0.9),
            det("i2", box=B, conf=0.35),
        ]
        return false_negative_report(
            detections,
            truths,
            settings=EvaluationSettings(confidence=0.25),
            sweep_thresholds=[0.25, 0.35, 0.5, 0.95],
        )

    def test_curve_is_monotone_decreasing_in_threshold(self):
        report = self._report()
        curve = report.recall_vs_confidence
        assert curve
        thresholds = [row["threshold"] for row in curve]
        assert thresholds == sorted(thresholds)
        recalls = [row["coverage_recall"] for row in curve]
        for lower, higher in zip(recalls, recalls[1:]):
            assert higher <= lower + 1e-12

    def test_deployment_threshold_is_marked_and_untouched(self):
        report = self._report()
        marked = [row for row in report.recall_vs_confidence if row["is_deployment_threshold"]]
        assert len(marked) == 1
        assert marked[0]["threshold"] == pytest.approx(0.25)
        assert report.conf_threshold == pytest.approx(0.25)

    def test_coverage_curve_is_an_upper_bound_on_assigned_recall(self):
        report = self._report()
        deployment = next(
            row for row in report.recall_vs_confidence if row["is_deployment_threshold"]
        )
        assert deployment["coverage_recall"] >= report.recall
        assert deployment["coverage_recall"] == pytest.approx(report.recall)


class TestWorstFalseNegatives:
    def test_worst_list_only_contains_failures_sorted_by_severity(self):
        truths = [
            gt("i1", box=A),
            gt("i2", box=B),
            gt("i3", box=C),
        ]
        detections = [det("i1", box=A, conf=0.9), det("i2", box=B, conf=0.05)]
        report = false_negative_report(
            detections, truths, settings=EvaluationSettings(confidence=0.25)
        )
        rows = report.worst_false_negatives
        assert all(row["category"] != "detected" for row in rows)
        assert [row["category"] for row in rows][0] == "no_candidate"
        assert {row["image_id"] for row in rows} == {"i2", "i3"}

    def test_limit_is_respected(self):
        truths = [gt(f"i{n}", box=A) for n in range(5)]
        report = false_negative_report(
            [], truths, settings=EvaluationSettings(), worst_limit=2
        )
        assert len(report.worst_false_negatives) == 2

    def test_worst_row_carries_best_iou_and_confidence(self):
        truths = [gt("i1", box=A)]
        detections = [det("i1", label="cat", box=(0.11, 0.11, 0.31, 0.31), conf=0.6)]
        report = false_negative_report(
            detections, truths, settings=EvaluationSettings(confidence=0.25)
        )
        row = report.worst_false_negatives[0]
        assert row["best_iou"] > 0.5
        assert row["best_confidence"] == pytest.approx(0.6)
        assert row["wrong_class_label"] == "cat"


class TestPayloadContract:
    def test_stage_and_settings_recorded(self):
        settings = EvaluationSettings(confidence=0.3, imgsz=512)
        report = false_negative_report([], [gt("i1")], settings=settings)
        payload = report.to_dict()
        assert payload["stage"] == "post_nms"
        assert payload["settings"] == settings.to_dict()
        assert payload["conf_threshold"] == pytest.approx(0.3)

    def test_pre_nms_stage_is_noted(self):
        from new_training.interfaces import Stage

        candidate = Detection(
            image_id="i1", label="person", box=A, confidence=0.9, stage=Stage.PRE_NMS
        )
        report = false_negative_report(
            [candidate], [gt("i1", box=A)], settings=EvaluationSettings()
        )
        assert report.stage == "pre_nms"
        assert any("pre-NMS" in note for note in report.notes)

    def test_declared_stage_must_match_the_detections(self):
        from new_training.interfaces import Stage

        with pytest.raises(ValueError, match="disagrees"):
            false_negative_report(
                [det("i1", box=A, conf=0.9)],
                [gt("i1", box=A)],
                settings=EvaluationSettings(),
                stage=Stage.PRE_NMS,
            )

    def test_category_table_shares_sum_to_one(self):
        truths = [gt("i1"), gt("i2", box=B), gt("i3", box=C)]
        report = false_negative_report(
            [det("i1", box=A)], truths, settings=EvaluationSettings()
        )
        rows = category_table(report)
        assert sum(row["share_of_gt"] for row in rows) == pytest.approx(1.0)
        assert sum(row["count"] for row in rows) == report.total_gt

    def test_empty_report_is_serialisable(self):
        report = false_negative_report([], [], settings=EvaluationSettings())
        payload = report.to_dict()
        assert payload["total_gt"] == 0
        assert payload["recall"] == 0.0
        assert isinstance(FnReport().to_dict(), dict)


class TestPerCameraRecallIsRendered:
    """The markdown per-camera table must report the recall the JSON has.

    ``per_camera`` rows carry ``total_gt``/``detected`` and per-category counts;
    they do not carry a ``recall`` key. The renderer read ``row.get('recall',
    0.0)``, so every camera printed ``0.0000`` regardless of how many objects
    were found. Measured on the real ``v022s`` run: a table where ``front``
    detected 536 of 563 and ``back_east`` detected 10 of 10 both showed
    ``0.0000``. The JSON was correct throughout, which is why nothing failed —
    the defect only existed in the document a human reads.
    """

    def test_recall_is_computed_from_detected_over_gt(self):
        from new_training.evaluation.reports import _render_false_negatives

        report = FnReport(
            total_gt=4,
            detected=3,
            per_camera={
                "cam-a": {"total_gt": 3, "detected": 3, "detected_count": 3},
                "cam-b": {"total_gt": 1, "detected": 0},
            },
        )
        text = _render_false_negatives(report)
        assert "| cam-a | 3 | 3 | 1.0000 |" in text
        assert "| cam-b | 1 | 0 | 0.0000 |" in text

    def test_a_camera_with_no_ground_truth_does_not_divide_by_zero(self):
        from new_training.evaluation.reports import _render_false_negatives

        report = FnReport(
            total_gt=0,
            detected=0,
            per_camera={"cam-empty": {"total_gt": 0, "detected": 0}},
        )
        text = _render_false_negatives(report)
        assert "| cam-empty | 0 | 0 | 0.0000 |" in text
