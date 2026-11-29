"""Unit tests for ``evaluation/comparison`` (original-vs-student verdicts)."""

from __future__ import annotations

import json

import pytest

from new_training.evaluation.comparison import (
    ACCEPT,
    INCOMPARABLE,
    REJECT,
    TRADEOFF,
    ComparisonPolicy,
    build_payload,
    compare_evaluations,
)

SETTINGS = {"confidence": 0.25, "iou": 0.7, "imgsz": 320, "max_det": 300, "classes": [], "device": None}


def payload(**overrides):
    base = {
        "name": "model",
        "stage": "post_nms",
        "settings": dict(SETTINGS),
        "precision": 0.80,
        "recall": 0.60,
        "f1": 0.6857,
        "map50": 0.65,
        "map50_95": 0.45,
        "per_class": {
            "person": {"precision": 0.8, "recall": 0.6, "f1": 0.6857, "map50": 0.65, "map50_95": 0.45}
        },
        "per_camera": {
            "cam-a": {"precision": 0.9, "recall": 0.8, "f1": 0.84, "map50": 0.8, "map50_95": 0.6},
            "cam-b": {"precision": 0.7, "recall": 0.4, "f1": 0.5, "map50": 0.5, "map50_95": 0.3},
        },
        "categories": {"detected": 60, "no_candidate": 20, "low_confidence": 10, "poor_localization": 5, "wrong_class": 5},
    }
    base.update(overrides)
    return base


class TestIdenticalCandidate:
    def test_zero_deltas_and_accept(self):
        baseline = payload(name="yolov8n")
        candidate = payload(name="student")
        report = compare_evaluations(baseline, candidate)
        assert report.verdict == ACCEPT
        assert report.accepted is True
        assert all(item.delta == pytest.approx(0.0) for item in report.overall)
        assert all(delta == 0 for delta in report.fn_categories.values())
        assert not report.tradeoffs

    def test_per_camera_deltas_are_zero_too(self):
        report = compare_evaluations(payload(), payload())
        for deltas in report.per_camera.values():
            assert all(item.delta == pytest.approx(0.0) for item in deltas)

    def test_worst_camera_is_reported_even_when_nothing_changed(self):
        report = compare_evaluations(payload(), payload())
        assert report.worst_camera["camera"] == "cam-b"
        assert report.worst_camera["recall_delta"] == pytest.approx(0.0)


class TestTradeoff:
    def test_recall_gain_with_precision_loss_is_a_reported_tradeoff(self):
        baseline = payload(precision=0.80, recall=0.60)
        candidate = payload(precision=0.70, recall=0.70)
        report = compare_evaluations(baseline, candidate)
        assert report.verdict == REJECT
        assert report.tradeoffs
        text = " ".join(report.tradeoffs).lower()
        assert "precision" in text and "recall" in text
        assert "tradeoff" in text

    def test_tradeoff_is_visible_in_markdown(self):
        report = compare_evaluations(
            payload(precision=0.80, recall=0.60), payload(precision=0.70, recall=0.70)
        )
        markdown = report.to_markdown()
        assert "Tradeoffs" in markdown
        assert "tradeoff" in markdown.lower()

    def test_explicit_opt_in_turns_tradeoff_into_a_tradeoff_verdict(self):
        policy = ComparisonPolicy(allow_material_tradeoff=True)
        report = compare_evaluations(
            payload(precision=0.800, recall=0.60),
            payload(precision=0.775, recall=0.65),
            policy=policy,
        )
        assert report.verdict == TRADEOFF
        assert report.accepted is False
        assert report.tradeoffs

    def test_small_recall_gain_without_precision_loss_is_accepted(self):
        report = compare_evaluations(
            payload(recall=0.60, precision=0.80), payload(recall=0.65, precision=0.81)
        )
        assert report.verdict == ACCEPT
        assert not report.tradeoffs

    def test_recall_gain_with_small_precision_dip_is_accepted_with_no_tradeoff(self):
        report = compare_evaluations(
            payload(recall=0.60, precision=0.800), payload(recall=0.65, precision=0.795)
        )
        assert report.verdict == ACCEPT
        assert not report.tradeoffs

    def test_precision_loss_beyond_floor_is_a_hard_reject(self):
        report = compare_evaluations(
            payload(precision=0.80, recall=0.60), payload(precision=0.70, recall=0.61)
        )
        assert report.verdict == REJECT
        assert any("precision regressed" in reason for reason in report.reasons)


class TestHardFailures:
    def test_recall_regression_rejects(self):
        report = compare_evaluations(payload(recall=0.60), payload(recall=0.50))
        assert report.verdict == REJECT
        assert any("recall regressed" in reason for reason in report.reasons)

    def test_map50_regression_rejects(self):
        report = compare_evaluations(payload(map50=0.65), payload(map50=0.55))
        assert report.verdict == REJECT
        assert any("mAP50 regressed" in reason for reason in report.reasons)

    def test_one_camera_collapsing_rejects_even_when_the_mean_improves(self):
        candidate = payload(recall=0.65, precision=0.81)
        candidate["per_camera"] = {
            "cam-a": {"precision": 0.9, "recall": 0.90, "f1": 0.9, "map50": 0.9, "map50_95": 0.7},
            "cam-b": {"precision": 0.7, "recall": 0.20, "f1": 0.31, "map50": 0.3, "map50_95": 0.2},
        }
        report = compare_evaluations(payload(), candidate)
        assert report.verdict == REJECT
        assert report.worst_camera["camera"] == "cam-b"
        assert report.worst_camera["breaches_floor"] is True
        assert any("cam-b" in reason for reason in report.reasons)

    def test_policy_thresholds_are_configurable(self):
        strict = ComparisonPolicy(max_recall_drop=0.0)
        report = compare_evaluations(
            payload(recall=0.60), payload(recall=0.595), policy=strict
        )
        assert report.verdict == REJECT


class TestIncomparable:
    def test_different_confidence_threshold_is_incomparable(self):
        candidate = payload(settings={**SETTINGS, "confidence": 0.4})
        report = compare_evaluations(payload(), candidate)
        assert report.verdict == INCOMPARABLE
        assert report.incomparable_reasons
        assert any("confidence" in reason for reason in report.incomparable_reasons)

    def test_different_stage_is_incomparable(self):
        candidate = payload(stage="pre_nms")
        report = compare_evaluations(payload(), candidate)
        assert report.verdict == INCOMPARABLE

    def test_missing_stage_is_incomparable(self):
        report = compare_evaluations(payload(stage=""), payload(stage=""))
        assert report.verdict == INCOMPARABLE

    def test_different_dataset_is_incomparable(self):
        report = compare_evaluations(
            payload(dataset="v001"), payload(dataset="v002")
        )
        assert report.verdict == INCOMPARABLE

    def test_stage_check_can_be_relaxed_explicitly(self):
        policy = ComparisonPolicy(require_same_stage=False, require_same_settings=False)
        report = compare_evaluations(
            payload(), payload(stage="pre_nms"), policy=policy
        )
        assert report.verdict == ACCEPT


class TestRenderers:
    def test_to_json_writes_and_round_trips(self, tmp_path):
        report = compare_evaluations(payload(), payload())
        path = tmp_path / "reports" / "comparison.json"
        report.to_json(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["verdict"] == ACCEPT
        assert data["policy"]["max_recall_drop"] == pytest.approx(0.02)
        assert len(data["overall"]) == 5
        assert data["baseline"] == "model"
        assert data["candidate"] == "model"

    def test_to_json_returns_text_without_a_path(self):
        text = compare_evaluations(payload(), payload()).to_json()
        assert json.loads(text)["accepted"] is True

    def test_to_markdown_contains_the_verdict_and_tables(self):
        report = compare_evaluations(payload(), payload(), candidate_name="student")
        markdown = report.to_markdown()
        assert "Verdict: ACCEPT" in markdown
        assert "student" in markdown
        assert "| recall |" in markdown
        assert "Per-camera recall" in markdown
        assert "Per-class recall" in markdown
        assert "False-negative category deltas" in markdown

    def test_markdown_worst_camera_is_a_table_not_a_dump(self):
        report = compare_evaluations(payload(), payload(), candidate_name="student")
        markdown = report.to_markdown()
        assert "| camera | baseline recall | candidate recall | delta | floor breach |" in markdown
        assert "| cam-b | 0.4000 | 0.4000 | +0.0000 | no |" in markdown
        assert "{'camera'" not in markdown

    def test_markdown_shows_incomparable_reasons(self):
        report = compare_evaluations(
            payload(), payload(settings={**SETTINGS, "confidence": 0.5})
        )
        markdown = report.to_markdown()
        assert "INCOMPARABLE" in markdown
        assert "Incomparable inputs" in markdown


class TestBuildPayload:
    def test_merges_the_three_reports(self):
        validation = {
            "stage": "post_nms",
            "settings": SETTINGS,
            "precision": 0.8,
            "recall": 0.6,
            "map50": 0.65,
            "map50_95": 0.45,
            "per_class": {"person": {"precision": 0.8, "recall": 0.6}},
        }
        cameras = {
            "stage": "post_nms",
            "settings": SETTINGS,
            "per_camera": {"cam-a": {"precision": 0.9, "recall": 0.8}},
            "worst_camera": {"camera": "cam-a", "recall": 0.8},
        }
        fns = {
            "stage": "post_nms",
            "settings": SETTINGS,
            "categories": {"detected": 6, "no_candidate": 4},
        }
        merged = build_payload(
            name="student",
            validation=validation,
            cameras=cameras,
            false_negatives=fns,
            dataset="v001",
        )
        assert merged["name"] == "student"
        assert merged["stage"] == "post_nms"
        assert merged["recall"] == pytest.approx(0.6)
        assert merged["per_camera"]["cam-a"]["recall"] == pytest.approx(0.8)
        assert merged["categories"]["no_candidate"] == 4
        assert merged["dataset"] == "v001"

    def test_mixing_stages_is_refused(self):
        with pytest.raises(ValueError, match="different stages"):
            build_payload(
                name="x",
                validation={"stage": "post_nms", "recall": 0.5},
                cameras={"stage": "pre_nms", "per_camera": {}},
            )

    def test_merged_payloads_can_be_compared(self):
        merged_a = build_payload(
            name="baseline",
            validation={"stage": "post_nms", "settings": SETTINGS, "precision": 0.8, "recall": 0.6},
        )
        merged_b = build_payload(
            name="student",
            validation={"stage": "post_nms", "settings": SETTINGS, "precision": 0.7, "recall": 0.7},
        )
        report = compare_evaluations(merged_a, merged_b)
        assert report.verdict == REJECT
        assert report.tradeoffs
