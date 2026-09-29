"""Acceptance gate tests (Phase 11)."""

from __future__ import annotations

from pathlib import Path

import pytest

from frigate_learn.config import DeploymentSettings
from frigate_learn.evaluation.benchmark import CandidateResult
from frigate_learn.evaluation.gate import (
    evaluate_gate,
    latest_deployment,
    record_deployment,
    save_gate_results,
)
from frigate_learn.evaluation.metrics import DetectionMetrics


def _result(name, map50=0.5, recall=0.6, latency=5.0, fpr=0.05) -> CandidateResult:
    return CandidateResult(
        name=name,
        metrics=DetectionMetrics(
            precision=0.5, recall=recall, f1=0.5, map50=map50, map50_95=0.3,
            small_object_recall=0.1, false_positive_rate=fpr, latency_ms=latency,
        ),
        version="golden-v001",
        kind="golden",
    )


def _limits(**kw) -> DeploymentSettings:
    base = DeploymentSettings()
    for k, v in kw.items():
        setattr(base, k, v)
    return base


def test_passes_when_within_envelope():
    baseline = _result("yolov8l", map50=0.5, recall=0.6)
    candidate = _result("yolov8n", map50=0.62, recall=0.65, latency=3.2)
    gate = evaluate_gate(candidate, _limits(), baseline)
    assert gate.passed is True


def test_no_baseline_skips_metric_deltas():
    gate = evaluate_gate(_result("yolov8n", map50=0.2, recall=0.2), _limits(), None)
    assert gate.passed is True  # latency ok, no metric floor yet


def test_fails_on_latency_breach():
    gate = evaluate_gate(
        _result("yolov8m", map50=0.5, latency=200.0),
        _limits(max_latency_ms=20.0),
        None,
    )
    assert gate.passed is False
    assert any("latency" in r for r in gate.reasons)


def test_fails_on_recall_regression_below_floor():
    baseline = _result("yolov8l", map50=0.5, recall=0.7)
    candidate = _result("yolov8n", map50=0.55, recall=0.6)  # -0.10 < -0.01
    gate = evaluate_gate(candidate, _limits(min_recall_delta=-0.01), baseline)
    assert gate.passed is False
    assert any("recall" in r for r in gate.reasons)


def test_fails_on_map50_regression():
    baseline = _result("yolov8l", map50=0.6, recall=0.6)
    candidate = _result("yolov8n", map50=0.5, recall=0.6)  # -0.10 < -0.01
    gate = evaluate_gate(candidate, _limits(), baseline)
    assert gate.passed is False


def test_fails_on_fp_rate_regression_above_floor():
    baseline = _result("yolov8l", fpr=0.05)
    candidate = _result("yolov8n", fpr=0.30)  # +0.25 > +0.05
    gate = evaluate_gate(candidate, _limits(), baseline)
    assert gate.passed is False
    assert any("fp rate regressed" in r for r in gate.reasons)


def test_fp_rate_within_delta_passes():
    baseline = _result("yolov8l", fpr=0.05)
    candidate = _result("yolov8n", fpr=0.10)  # +0.05 <= +0.05
    gate = evaluate_gate(candidate, _limits(), baseline)
    assert gate.passed is True
    assert any("fp rate" in r for r in gate.reasons)


def test_fp_rate_floor_configurable():
    baseline = _result("yolov8l", fpr=0.05)
    candidate = _result("yolov8n", fpr=0.20)  # +0.15 > +0.10
    gate = evaluate_gate(candidate, _limits(max_fp_rate_delta=0.10), baseline)
    assert gate.passed is False


def test_record_and_latest_deployment(config, db):
    gate = evaluate_gate(_result("yolov8n"), _limits(), None)
    record_deployment(
        config, db, _result("yolov8n", map50=0.6), gate,
        artifact_path="/tmp/model.hef", artifact_hash="abc", version="v001",
    )
    latest = latest_deployment(db)
    assert latest is not None
    assert latest["verdict"] == "PASS"
    assert latest["deployed"] is False
    assert latest["metrics"]["map50"] == 0.6


def test_latest_deployment_none_when_empty(db):
    assert latest_deployment(db) is None


def test_save_gate_results(tmp_path):
    from frigate_learn.evaluation.gate import GateResult

    gate = GateResult(passed=True, candidate="yolov8n", reasons=["latency ok"])
    out = tmp_path / "gate.json"
    save_gate_results(out, gate)
    import json

    assert json.loads(out.read_text(encoding="utf-8"))["passed"] is True


def test_results_from_json_accepts_str_path(tmp_path):
    from frigate_learn.evaluation.benchmark import results_from_json, results_to_json

    results = [_result("yolov8n", map50=0.4, recall=0.5, latency=3.0)]
    out = tmp_path / "benchmark-results.json"
    results_to_json(results, out)
    loaded = results_from_json(str(out))  # click passes str; must work
    assert [r.name for r in loaded] == ["yolov8n"]
    assert loaded[0].map50 == 0.4

def _background(name="yolov8n", images=100, total=7, per_class=None, thresholds=None):
    from frigate_learn.evaluation.background import BackgroundMetrics, ThresholdAdvice

    per_class = per_class or {"cat": 5, "person": 2}
    thresholds = thresholds or {
        "cat": ThresholdAdvice("cat", 0.4, 5, 0.98, 0.97, 0.01, True),
    }
    return BackgroundMetrics(
        name=name, version="background", images=images, conf_floor=0.05,
        total_detections=total, per_class=per_class, thresholds=thresholds,
    )


def test_background_limits_apply_without_a_baseline():
    candidate = _result("yolov8n")
    gate = evaluate_gate(
        candidate,
        _limits(max_background_fp_per_image=0.02, background_fp_by_class={"cat": 0}),
        None,
        background=_background(),
    )
    assert gate.passed is False
    assert any("background fp/image" in r for r in gate.reasons)
    assert any("background 'cat'" in r for r in gate.reasons)


def test_background_within_limits_passes():
    candidate = _result("yolov8n")
    gate = evaluate_gate(
        candidate,
        _limits(max_background_fp_per_image=0.2, background_fp_by_class={"cat": 5}),
        None,
        background=_background(),
    )
    assert gate.passed is True
    assert any("<=" in r and "background" in r for r in gate.reasons)


def test_background_unmeasured_fails_loudly_not_silently():
    candidate = _result("yolov8n")
    gate = evaluate_gate(
        candidate, _limits(background_fp_by_class={"cat": 0}), _result("yolov8l"),
    )
    assert gate.passed is False
    assert any("not measured" in r for r in gate.reasons)


def test_background_checks_skipped_when_unset():
    gate = evaluate_gate(_result("yolov8n"), _limits(), None, background=None)
    assert gate.passed is True
    assert not any("background" in r for r in gate.reasons)


def test_background_check_ignores_baseline_regression():
    """Absolute limits, not deltas: matching the baseline's background FP rate
    still fails when the absolute limit is zero."""
    baseline = _result("yolov8l", fpr=0.2)
    candidate = _result("yolov8n", fpr=0.2)
    gate = evaluate_gate(
        candidate, _limits(background_fp_by_class={"cat": 0}), baseline,
        background=_background(per_class={"cat": 3}, total=3),
    )
    assert gate.passed is False


def test_metric_deltas_skipped_on_schema_mismatch():
    old_payload = {
        "precision": 0.5, "recall": 0.6, "f1": 0.5, "map50": 0.5, "map50_95": 0.3,
        "small_object_recall": 0.1, "false_positive_rate": 0.05, "latency_ms": 5.0,
    }
    baseline = CandidateResult(
        name="yolov8l",
        metrics=DetectionMetrics.from_dict(old_payload),
        version="golden-v001",
        kind="golden",
    )
    assert baseline.metrics.metrics_schema == 1
    gate = evaluate_gate(_result("yolov8n", map50=0.1, recall=0.1), _limits(), baseline)
    assert any("metrics schema 1 != candidate 2" in r for r in gate.reasons)
    assert not any("regressed" in r for r in gate.reasons)


def test_record_deployment_stores_background_metrics(config, db):
    import json

    from frigate_learn.evaluation.gate import GateResult

    candidate = _result("yolov8n")
    gate = GateResult(passed=True, candidate="yolov8n", reasons=["latency ok"])
    deployment_id = record_deployment(
        config, db, candidate, gate, version="golden-v001", background=_background()
    )
    assert deployment_id
    from frigate_learn.models import Deployment

    with db.session() as session:
        row = session.get(Deployment, deployment_id)
    payload = json.loads(row.metrics_json)
    assert payload["background"]["per_class"] == {"cat": 5, "person": 2}
    assert payload["background"]["fp_per_image"] == pytest.approx(0.07)
