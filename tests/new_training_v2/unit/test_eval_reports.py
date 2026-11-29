"""The report producers, tested on populations they do not have to infer.

Why a separate file
-------------------
``test_evaluation_reports.py`` proves a *run* writes the documents. It cannot
prove the documents carry the right numbers, because a one-epoch model on four
images detects nothing and a null measurement is indistinguishable from a
mis-wired one. These tests build the ``Detection``/``GTRecord`` population by
hand, so a perfect detector and a broken one are both expressible and the
producer's arithmetic is checked exactly.

The defect these pin
--------------------
``measure`` passed ``camera_metrics.to_dict()`` straight to ``build_payload``,
which reads ``precision``/``recall``/``map50`` at the *top* level while the
report nests them under ``overall``. Every comparison therefore read five
zeros and *accepted*. Measured on real data before the fix: a student with
``+0.1538`` and ``+0.1795`` per-camera recall deltas was reported as
``0.0000 -> 0.0000``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from new_training.interfaces import (
    Detection,
    EvaluationSettings,
    GTRecord,
)


def _box(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    return (x1, y1, x2, y2)


def _population(*, perfect: bool):
    from new_training.evaluation.predictions import InferencePopulation

    gt = [
        GTRecord(image_id="i1", label="person", box=_box(0.1, 0.1, 0.4, 0.5), camera="camA", area=0.12),
        GTRecord(image_id="i2", label="person", box=_box(0.2, 0.2, 0.5, 0.6), camera="camA", area=0.12),
        GTRecord(image_id="i3", label="car", box=_box(0.3, 0.3, 0.7, 0.8), camera="camB", area=0.20),
        GTRecord(image_id="i4", label="car", box=_box(0.1, 0.4, 0.5, 0.9), camera="camB", area=0.20),
    ]
    if perfect:
        detections = [
            Detection(image_id=r.image_id, label=r.label, box=r.box, confidence=0.9)
            for r in gt
        ]
    else:
        detections = [
            Detection(image_id="i1", label="car", box=_box(0.6, 0.6, 0.9, 0.9), confidence=0.8)
        ]
    return InferencePopulation(
        detections=detections,
        ground_truth=gt,
        image_ids=["i1", "i2", "i3", "i4"],
        cameras={f"i{i}": ("camA" if i <= 2 else "camB") for i in range(1, 5)},
        settings=EvaluationSettings(confidence=0.25, iou=0.7, imgsz=320).to_dict(),
    )


def test_measure_flattens_overall_so_the_payload_carries_real_numbers() -> None:
    from new_training.evaluation.reports import measure

    result = measure(_population(perfect=True), name="student")
    payload = result["payload"]

    assert payload["recall"] == pytest.approx(1.0), (
        "a perfect detector must produce recall 1.0 at the payload's top level; "
        "0.0 means the overall block was never flattened"
    )
    assert payload["precision"] == pytest.approx(1.0)
    assert payload["map50"] > 0.0
    assert payload["stage"] == "post_nms"
    assert payload["settings"]["confidence"] == pytest.approx(0.25)


def test_measure_groups_by_camera_and_names_a_worst_camera() -> None:
    from new_training.evaluation.reports import measure

    result = measure(_population(perfect=False), name="student")
    payload = result["payload"]
    assert set(payload["per_camera"]) == {"camA", "camB"}
    assert payload["worst_camera"]["camera"] in {"camA", "camB"}
    assert result["camera_report"].stage == "post_nms"


def test_a_perfect_student_beats_a_broken_baseline_in_the_comparison() -> None:
    from new_training.evaluation.reports import measure

    baseline = measure(_population(perfect=False), name="original")
    candidate = measure(_population(perfect=True), name="student")
    from new_training.evaluation.comparison import compare_evaluations

    report = compare_evaluations(
        baseline["payload"], candidate["payload"], baseline_name="original", candidate_name="student"
    )
    recall = next(row for row in report.overall if row.name == "recall")
    assert recall.baseline < 0.5
    assert recall.candidate == pytest.approx(1.0)
    assert recall.delta == pytest.approx(1.0 - recall.baseline)
    assert report.verdict != "incomparable"


def test_measure_refuses_to_report_a_skipped_population() -> None:
    from new_training.evaluation.reports import measure
    from new_training.evaluation.predictions import InferencePopulation

    empty = InferencePopulation(
        detections=[],
        ground_truth=[],
        image_ids=[],
        cameras={},
        settings=EvaluationSettings().to_dict(),
        skipped=True,
        reason="the sample set is empty",
    )
    result = measure(empty, name="student")
    assert result["skipped"] is True
    assert result["reason"] == "the sample set is empty"
    assert "payload" not in result, "a skipped measurement must not produce a payload"


def test_write_evaluation_records_a_skipped_measurement(tmp_path) -> None:
    from new_training.evaluation.reports import measure, write_evaluation
    from new_training.interfaces import RunPaths

    paths = RunPaths.under(tmp_path / "run").create()
    written = write_evaluation(paths, measure(_skipped(), name="student"))
    target = written["evaluation"]
    assert target.is_file()
    import json

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["skipped"] is True
    assert payload["reason"]


def _skipped():
    from new_training.evaluation.predictions import InferencePopulation

    return InferencePopulation(
        detections=[],
        ground_truth=[],
        image_ids=[],
        cameras={},
        settings=EvaluationSettings().to_dict(),
        skipped=True,
        reason="no images",
    )


class TestInferenceFollowsTheModelDevice:
    """The input batch must live where the model's parameters live.

    ``infer_population`` built the tensor on CPU unconditionally while
    ``_load_model`` moved the model to the requested device. On MPS that raised
    ``slow_conv2d_forward_mps: input(device='cpu') and weight(device='mps:0')
    must be on the same device`` — and it raised *after* a full training run had
    completed, so the entire evaluation report was lost to a one-line mistake.
    """

    def test_the_input_tensor_follows_the_model(self):
        from new_training.evaluation.predictions import _model_device

        torch = pytest.importorskip("torch")

        model = torch.nn.Linear(2, 2)
        assert _model_device(model) == torch.device("cpu")
        if torch.backends.mps.is_available():
            model = model.to("mps")
            assert _model_device(model).type == "mps"

    def test_a_parameterless_object_falls_back_to_cpu(self):
        from new_training.evaluation.predictions import _model_device

        class NoParams:
            pass

        assert _model_device(NoParams()) == "cpu"


def _filtered_population():
    """A population scored with a class filter: bicycle GT exists, predictions do not.

    ``EvaluationSettings.classes`` narrows NMS, so bicycle predictions were never
    produced. Reporting bicycle's recall as 0.0 is an artefact of the filter, and
    it is indistinguishable from the model having lost the class.
    """
    from new_training.evaluation.predictions import InferencePopulation

    gt = [
        GTRecord(image_id="i1", label="person", box=_box(0.1, 0.1, 0.4, 0.5), camera="camA", area=0.12),
        GTRecord(image_id="i2", label="bicycle", box=_box(0.2, 0.2, 0.5, 0.6), camera="camA", area=0.12),
    ]
    detections = [
        Detection(image_id="i1", label="person", box=_box(0.1, 0.1, 0.4, 0.5), confidence=0.9)
    ]
    settings = EvaluationSettings(confidence=0.25, iou=0.7, imgsz=320, classes=("person",))
    return InferencePopulation(
        detections=detections,
        ground_truth=gt,
        image_ids=["i1", "i2"],
        cameras={"i1": "camA", "i2": "camA"},
        settings=settings.to_dict(),
    )


def test_a_class_filtered_out_of_nms_is_not_reported_as_a_zero() -> None:
    """The payload's per_class must agree with the population that was scored.

    Measured on the real run: the stored report said ``bicycle 0.0000`` and
    ``dog 0.0000`` for a checkpoint that, scored without the filter, matched the
    teacher exactly (bicycle recall 1.0000 / ap50 0.6023). The zeros came from
    the filter dropping those predictions before scoring, not from the model.
    Reading them as a regression is how a working retention guarantee gets
    declared broken.
    """
    from new_training.evaluation.reports import measure

    payload = measure(_filtered_population(), name="student")["payload"]
    assert "person" in payload["per_class"]
    assert "bicycle" not in payload["per_class"], (
        "bicycle was excluded from NMS by settings.classes, so its 0.0 is a "
        "measurement artefact and must not appear as a per-class failure"
    )


def test_the_top_level_scalars_ignore_filtered_classes_too() -> None:
    """The aggregate must describe the same classes the per-class block does."""
    from new_training.evaluation.reports import measure

    payload = measure(_filtered_population(), name="student")["payload"]
    assert payload["recall"] == pytest.approx(1.0), (
        "the only scored class (person) was detected perfectly; a recall below "
        "1.0 means the filtered-out bicycle GT was still counted as a miss"
    )
