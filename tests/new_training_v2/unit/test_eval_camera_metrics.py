"""Unit tests for ``evaluation/camera_metrics``.

The numbers are hand-computed in the test, not snapshotted: a snapshot would
keep passing if the grouping logic silently changed which samples belong to
which camera.
"""

from __future__ import annotations

import pytest

from new_training.evaluation.camera_metrics import (
    MEDIUM_MAX_AREA,
    SMALL_MAX_AREA,
    camera_metrics,
    camera_table,
    size_bucket,
)
from new_training.interfaces import Detection, EvaluationSettings, GTRecord

A = (0.10, 0.10, 0.30, 0.30)
B = (0.40, 0.40, 0.60, 0.60)
C = (0.70, 0.70, 0.90, 0.90)


def gt(image_id, camera, label="person", box=A):
    return GTRecord(image_id=image_id, label=label, box=box, camera=camera)


def det(image_id, label="person", box=A, conf=0.9):
    return Detection(image_id=image_id, label=label, box=box, confidence=conf)


class TestHandComputed:
    def test_per_camera_numbers(self):
        truths = [
            gt("a1", "cam-a", box=A),
            gt("a2", "cam-a", box=B),
            gt("b1", "cam-b", box=C),
        ]
        detections = [
            det("a1", box=A, conf=0.9),
            det("a2", label="cat", box=B, conf=0.9),
            det("b1", box=C, conf=0.9),
        ]
        report = camera_metrics(detections, truths, settings=EvaluationSettings(confidence=0.25))

        cam_a = report.cameras["cam-a"]
        assert cam_a.metrics.total_gt == 2
        assert cam_a.metrics.true_positives == 1
        assert cam_a.metrics.recall == pytest.approx(0.5)
        assert cam_a.metrics.precision == pytest.approx(0.5)

        cam_b = report.cameras["cam-b"]
        assert cam_b.metrics.total_gt == 1
        assert cam_b.metrics.recall == pytest.approx(1.0)
        assert cam_b.metrics.precision == pytest.approx(1.0)

        assert report.overall.total_gt == 3
        assert report.overall.recall == pytest.approx(2 / 3)

    def test_worst_camera_is_the_lowest_recall(self):
        truths = [
            gt("a1", "cam-a", box=A),
            gt("a2", "cam-a", box=B),
            gt("b1", "cam-b", box=C),
        ]
        detections = [det("a1", box=A), det("b1", box=C)]
        report = camera_metrics(detections, truths, settings=EvaluationSettings())
        assert report.worst_camera == "cam-a"
        worst = report.worst_camera_report()
        assert worst["camera"] == "cam-a"
        assert worst["recall"] == pytest.approx(0.5)
        assert worst["delta_vs_overall"]["recall"] == pytest.approx(0.5 - 2 / 3)

    def test_worst_camera_follows_the_requested_criterion(self):
        truths = [
            gt("a1", "cam-a", box=A),
            gt("a2", "cam-a", box=B),
            gt("b1", "cam-b", box=C),
            gt("b2", "cam-b", box=(0.0, 0.0, 0.1, 0.1)),
        ]
        detections = [
            det("a1", box=A),
            det("a2", box=B),
            det("b1", box=C),
            det("b2", label="cat", box=(0.0, 0.0, 0.1, 0.1)),
        ]
        by_recall = camera_metrics(detections, truths, worst_criterion="recall")
        assert by_recall.worst_camera == "cam-b"
        by_precision_like = camera_metrics(detections, truths, worst_criterion="map50")
        assert by_precision_like.worst_camera in {"cam-a", "cam-b"}

    def test_per_class_breakdown(self):
        truths = [
            gt("a1", "cam-a", label="person", box=A),
            gt("a2", "cam-a", label="cat", box=B),
        ]
        detections = [det("a1", label="person", box=A)]
        report = camera_metrics(detections, truths, settings=EvaluationSettings())
        assert report.per_class["person"].recall == pytest.approx(1.0)
        assert report.per_class["cat"].recall == pytest.approx(0.0)
        assert report.per_class["cat"].false_positives == 0


class TestMissingMetadata:
    def test_no_camera_metadata_gives_one_unknown_group(self):
        truths = [
            GTRecord(image_id="i1", label="person", box=A),
            GTRecord(image_id="i2", label="person", box=B),
        ]
        detections = [det("i1", box=A)]
        report = camera_metrics(detections, truths, settings=EvaluationSettings())
        assert report.camera_metadata_available is False
        assert list(report.cameras) == ["unknown"]
        assert report.cameras["unknown"].metrics.total_gt == 2
        assert any("camera metadata absent" in note for note in report.notes)
        assert report.to_dict()["camera_metadata_available"] is False

    def test_metadata_available_is_true_when_any_camera_is_known(self):
        truths = [gt("i1", "cam-a"), GTRecord(image_id="i2", label="person", box=B)]
        report = camera_metrics([], truths, settings=EvaluationSettings())
        assert report.camera_metadata_available is True
        assert set(report.cameras) == {"cam-a", "unknown"}


class TestSizeStratification:
    def test_size_bucket_thresholds(self):
        assert size_bucket(SMALL_MAX_AREA - 1e-6) == "small"
        assert size_bucket(SMALL_MAX_AREA) == "medium"
        assert size_bucket(MEDIUM_MAX_AREA - 1e-6) == "medium"
        assert size_bucket(MEDIUM_MAX_AREA) == "large"

    def test_recall_stratified_by_size(self):
        small = (0.10, 0.10, 0.14, 0.14)
        medium = (0.20, 0.20, 0.30, 0.30)
        large = (0.40, 0.40, 0.80, 0.80)
        assert size_bucket(0.0016) == "small"
        assert size_bucket(0.01) == "medium"
        assert size_bucket(0.16) == "large"
        truths = [
            gt("s1", "cam-a", box=small),
            gt("m1", "cam-a", box=medium),
            gt("l1", "cam-a", box=large),
        ]
        detections = [det("m1", box=medium), det("l1", box=large)]
        report = camera_metrics(detections, truths, settings=EvaluationSettings())
        assert report.size_counts == {"small": 1, "medium": 1, "large": 1}
        assert report.size_recall["small"] == pytest.approx(0.0)
        assert report.size_recall["medium"] == pytest.approx(1.0)
        assert report.size_recall["large"] == pytest.approx(1.0)


class TestContract:
    def test_payload_records_stage_and_settings(self):
        settings = EvaluationSettings(confidence=0.4, iou=0.6, imgsz=416, max_det=50)
        report = camera_metrics([], [gt("i1", "cam-a")], settings=settings)
        payload = report.to_dict()
        assert payload["stage"] == "post_nms"
        assert payload["conf_threshold"] == pytest.approx(0.4)
        assert payload["iou_threshold"] == pytest.approx(0.5)
        assert payload["settings"] == settings.to_dict()

    def test_camera_table_is_worst_first(self):
        truths = [
            gt("a1", "cam-a", box=A),
            gt("a2", "cam-a", box=B),
            gt("b1", "cam-b", box=C),
        ]
        detections = [det("a1", box=A), det("b1", box=C)]
        report = camera_metrics(detections, truths, settings=EvaluationSettings())
        rows = camera_table(report)
        assert rows[0]["camera"] == "cam-a"
        assert rows[0]["recall_delta"] < 0

    def test_orphan_detections_are_noted(self):
        report = camera_metrics(
            [det("ghost", box=A)], [gt("i1", "cam-a")], settings=EvaluationSettings()
        )
        assert any("no ground truth" in note for note in report.notes)

    def test_invalid_criterion_raises(self):
        with pytest.raises(ValueError):
            camera_metrics([], [gt("i1", "cam-a")], worst_criterion="latency")


class TestPerClassIsIndependentOfTheClassFilter:
    """A class filtered out of NMS must not be reported as a detection failure.

    ``EvaluationSettings.classes`` narrows NMS to the configured classes, so a
    prediction for an unconfigured class is dropped before scoring. Reporting
    that class anyway makes its recall look like 0.0 -- a *measurement* artefact
    that reads exactly like the model having lost the class. Measured on the
    real run: the stored report said ``bicycle 0.0000`` and ``dog 0.0000`` while
    the same checkpoint, scored without the filter, matched the teacher exactly
    (bicycle recall 1.0000 / ap50 0.6023). That is the difference between "this
    class was destroyed" and "this class was never scored", and getting it wrong
    is how a retention guarantee gets declared broken when it is intact.
    """

    def test_a_class_outside_the_filter_is_omitted_not_zeroed(self):
        truths = [
            gt("a1", "cam-a", label="person", box=A),
            gt("a2", "cam-a", label="bicycle", box=B),
        ]
        detections = [det("a1", label="person", box=A)]
        settings = EvaluationSettings(classes=("person",))
        report = camera_metrics(detections, truths, settings=settings)
        assert "bicycle" not in report.per_class, (
            "bicycle was filtered out of NMS, so its 0.0 is an artefact, not a "
            "measurement; it must not be reported as a per-class failure"
        )
        assert "person" in report.per_class

    def test_every_class_is_reported_when_no_filter_is_set(self):
        truths = [
            gt("a1", "cam-a", label="person", box=A),
            gt("a2", "cam-a", label="bicycle", box=B),
        ]
        report = camera_metrics(
            [det("a1", label="person", box=A)], truths, settings=EvaluationSettings()
        )
        assert set(report.per_class) == {"person", "bicycle"}
        assert report.per_class["bicycle"].recall == pytest.approx(0.0)

    def test_a_filtered_class_with_predictions_still_reports_honestly(self):
        """Omitted because filtered, not because it scored well."""
        truths = [gt("a1", "cam-a", label="cat", box=A)]
        detections = [det("a1", label="cat", box=A)]
        report = camera_metrics(
            detections, truths, settings=EvaluationSettings(classes=("person",))
        )
        assert "cat" not in report.per_class
