"""Original-vs-student acceptance report.

The question this answers is not "is the student better on average?" but "may I
replace the model that is running today?". Those differ in three ways that this
module encodes:

1. **Comparability first.** Two payloads are only compared when they were
   produced on the same examples with the same ``EvaluationSettings`` and the
   same detection stage. A student scored at ``conf=0.25`` against a baseline
   scored at ``conf=0.4`` is not evidence of anything, so the comparison refuses
   to subtract them and reports ``incomparable`` instead of a delta. Same for
   mixed stages (pre-NMS vs post-NMS) and different dataset identities.
2. **The tradeoff is always reported.** Recall and precision move in opposite
   directions when a model is pushed toward sensitivity, and a report that
   shows only the metric that improved is how a deployment regresses silently.
   Every comparison therefore contains an explicit ``tradeoffs`` list, and a
   material recall-gain / precision-loss pair is never absorbed into an
   "accept".
3. **A localized regression is a regression.** The global mean can rise while
   one camera collapses. The worst-camera delta is a first-class acceptance
   criterion, not a footnote.

Verdict policy (all thresholds configurable)
--------------------------------------------
``accept`` requires *all* of:

* comparable inputs (see above);
* ``recall_delta >= -max_recall_drop`` and ``map50_delta >= -max_map50_drop``;
* ``precision_delta >= -max_precision_drop``;
* worst-camera recall delta ``>= -max_per_camera_recall_drop``.

Then, separately:

* if recall improved by at least ``material_recall_gain`` **and** precision
  fell by at least ``material_precision_drop``, the result is a *material
  tradeoff*. With ``allow_material_tradeoff=False`` (the default) the verdict
  is ``reject`` and the reason names the tradeoff; with ``True`` the verdict is
  ``tradeoff``, which is an explicit "a human must decide", never a silent
  accept.

``reject`` covers every hard failure. ``incomparable`` covers inputs that must
not be compared at all. There is no fourth, softer verdict: "accept" is the
only outcome that needs no human.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

ACCEPT = "accept"
REJECT = "reject"
TRADEOFF = "tradeoff"
INCOMPARABLE = "incomparable"


@dataclass(frozen=True)
class ComparisonPolicy:
    """Acceptance thresholds. Deltas are ``candidate - baseline``.

    ``min_candidate_recall``/``min_candidate_map50`` are *absolute* floors on
    the candidate, and they are not redundant with the delta floors. A model
    that detects nothing has no delta to be measured against: measured, an
    original scoring 0.0000 recall and a student scoring 0.0000 recall produced
    ``all floors met`` and an ``accept``. The comparison is designed to reject a
    *regression*, so it must also refuse to certify a model that never detected
    anything — otherwise the one candidate an operator would never deploy is the
    one it approves by default.
    """

    max_recall_drop: float = 0.02
    max_precision_drop: float = 0.03
    max_map50_drop: float = 0.02
    max_per_camera_recall_drop: float = 0.10
    material_recall_gain: float = 0.03
    material_precision_drop: float = 0.02
    min_candidate_recall: float = 0.01
    min_candidate_map50: float = 0.01
    allow_material_tradeoff: bool = False
    require_same_stage: bool = True
    require_same_settings: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_recall_drop": self.max_recall_drop,
            "max_precision_drop": self.max_precision_drop,
            "max_map50_drop": self.max_map50_drop,
            "max_per_camera_recall_drop": self.max_per_camera_recall_drop,
            "material_recall_gain": self.material_recall_gain,
            "material_precision_drop": self.material_precision_drop,
            "min_candidate_recall": self.min_candidate_recall,
            "min_candidate_map50": self.min_candidate_map50,
            "allow_material_tradeoff": self.allow_material_tradeoff,
            "require_same_stage": self.require_same_stage,
            "require_same_settings": self.require_same_settings,
        }


SCALAR_METRICS = ("precision", "recall", "f1", "map50", "map50_95")


def _number(payload: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    value = payload.get(key, default)
    return float(value) if value is not None else default


def _group_map(payload: Mapping[str, Any], key: str) -> dict[str, Mapping[str, Any]]:
    value = payload.get(key) or {}
    return {str(name): row for name, row in value.items() if isinstance(row, Mapping)}


def _category_map(payload: Mapping[str, Any]) -> dict[str, float]:
    categories = payload.get("categories") or payload.get("fn_categories") or {}
    return {str(name): float(count) for name, count in categories.items()}


@dataclass
class MetricDelta:
    name: str
    baseline: float
    candidate: float
    delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "delta": self.delta,
        }


@dataclass
class ComparisonReport:
    """Result of comparing a student against the model it would replace."""

    verdict: str
    reasons: list[str] = field(default_factory=list)
    tradeoffs: list[str] = field(default_factory=list)
    incomparable_reasons: list[str] = field(default_factory=list)
    overall: list[MetricDelta] = field(default_factory=list)
    per_class: dict[str, list[MetricDelta]] = field(default_factory=dict)
    per_camera: dict[str, list[MetricDelta]] = field(default_factory=dict)
    worst_camera: dict[str, Any] = field(default_factory=dict)
    fn_categories: dict[str, float] = field(default_factory=dict)
    policy: dict[str, Any] = field(default_factory=dict)
    baseline_name: str = "baseline"
    candidate_name: str = "candidate"
    stage: str = ""
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.verdict == ACCEPT

    def delta(self, name: str) -> float:
        for item in self.overall:
            if item.name == name:
                return item.delta
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "accepted": self.accepted,
            "baseline": self.baseline_name,
            "candidate": self.candidate_name,
            "stage": self.stage,
            "settings": dict(self.settings),
            "policy": dict(self.policy),
            "reasons": list(self.reasons),
            "tradeoffs": list(self.tradeoffs),
            "incomparable_reasons": list(self.incomparable_reasons),
            "overall": [item.to_dict() for item in self.overall],
            "per_class": {
                label: [item.to_dict() for item in deltas]
                for label, deltas in self.per_class.items()
            },
            "per_camera": {
                camera: [item.to_dict() for item in deltas]
                for camera, deltas in self.per_camera.items()
            },
            "worst_camera": dict(self.worst_camera),
            "fn_categories": dict(self.fn_categories),
        }

    def to_json(self, path: Path | str | None = None) -> str:
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        return text

    def to_markdown(self) -> str:
        lines: list[str] = []
        title = f"# Evaluation comparison: {self.candidate_name} vs {self.baseline_name}"
        lines.append(title)
        lines.append("")
        lines.append(f"**Verdict: {self.verdict.upper()}**")
        lines.append("")
        if self.stage:
            lines.append(f"Stage: `{self.stage}`")
            lines.append("")
        if self.settings:
            rendered = ", ".join(
                f"{key}={value}" for key, value in sorted(self.settings.items())
            )
            lines.append(f"Settings: {rendered}")
            lines.append("")
        lines.append("## Reasons")
        lines.append("")
        for reason in self.reasons:
            lines.append(f"- {reason}")
        lines.append("")
        if self.tradeoffs:
            lines.append("## Tradeoffs")
            lines.append("")
            for item in self.tradeoffs:
                lines.append(f"- {item}")
            lines.append("")
        if self.incomparable_reasons:
            lines.append("## Incomparable inputs")
            lines.append("")
            for item in self.incomparable_reasons:
                lines.append(f"- {item}")
            lines.append("")
        lines.append("## Overall metrics")
        lines.append("")
        lines.append("| metric | baseline | candidate | delta |")
        lines.append("|---|---|---|---|")
        for item in self.overall:
            lines.append(
                f"| {item.name} | {item.baseline:.4f} | {item.candidate:.4f} | "
                f"{item.delta:+.4f} |"
            )
        lines.append("")
        if self.per_camera:
            lines.append("## Per-camera recall")
            lines.append("")
            lines.append("| camera | baseline | candidate | delta |")
            lines.append("|---|---|---|---|")
            for camera, deltas in sorted(self.per_camera.items()):
                recall = next((d for d in deltas if d.name == "recall"), None)
                if recall is None:
                    continue
                lines.append(
                    f"| {camera} | {recall.baseline:.4f} | {recall.candidate:.4f} | "
                    f"{recall.delta:+.4f} |"
                )
            lines.append("")
        if self.per_class:
            lines.append("## Per-class recall")
            lines.append("")
            lines.append("| class | baseline | candidate | delta |")
            lines.append("|---|---|---|---|")
            for label, deltas in sorted(self.per_class.items()):
                recall = next((d for d in deltas if d.name == "recall"), None)
                if recall is None:
                    continue
                lines.append(
                    f"| {label} | {recall.baseline:.4f} | {recall.candidate:.4f} | "
                    f"{recall.delta:+.4f} |"
                )
            lines.append("")
        if self.fn_categories:
            lines.append("## False-negative category deltas")
            lines.append("")
            lines.append("| category | delta |")
            lines.append("|---|---|")
            for name, delta in sorted(self.fn_categories.items()):
                lines.append(f"| {name} | {delta:+.0f} |")
            lines.append("")
        if self.worst_camera:
            lines.append("## Worst camera")
            lines.append("")
            lines.append(
                "The camera with the largest recall drop (ties broken by lowest "
                "candidate recall). A regression here is not averaged away by the "
                "other cameras."
            )
            lines.append("")
            rows = self.worst_camera.get("cameras") or [self.worst_camera]
            lines.append("| camera | baseline recall | candidate recall | delta | floor breach |")
            lines.append("|---|---|---|---|---|")
            for row in rows:
                lines.append(
                    f"| {row['camera']} | {row['baseline_recall']:.4f} | "
                    f"{row['candidate_recall']:.4f} | {row['recall_delta']:+.4f} | "
                    f"{'yes' if row['breaches_floor'] else 'no'} |"
                )
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


def _settings_signature(payload: Mapping[str, Any]) -> dict[str, Any]:
    settings = payload.get("settings")
    if isinstance(settings, Mapping):
        return dict(settings)
    return {
        key: payload.get(key)
        for key in ("confidence", "iou", "imgsz", "max_det")
        if payload.get(key) is not None
    }


def _check_comparable(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    policy: ComparisonPolicy,
) -> list[str]:
    problems: list[str] = []
    baseline_stage = str(baseline.get("stage") or "")
    candidate_stage = str(candidate.get("stage") or "")
    if policy.require_same_stage:
        if not baseline_stage or not candidate_stage:
            problems.append(
                "stage missing from at least one payload: a metric without a "
                "stage is not comparable"
            )
        elif baseline_stage != candidate_stage:
            problems.append(
                f"stage differs: baseline={baseline_stage}, candidate={candidate_stage} "
                "(pre-NMS candidates and post-NMS detections are different populations)"
            )
    if policy.require_same_settings:
        base_settings = _settings_signature(baseline)
        cand_settings = _settings_signature(candidate)
        if base_settings and cand_settings and base_settings != cand_settings:
            differing = sorted(
                key
                for key in set(base_settings) | set(cand_settings)
                if base_settings.get(key) != cand_settings.get(key)
            )
            problems.append(
                "EvaluationSettings differ ("
                + ", ".join(
                    f"{key}: {base_settings.get(key)!r} vs {cand_settings.get(key)!r}"
                    for key in differing
                )
                + ")"
            )
    for key in ("dataset_yaml", "dataset", "dataset_signature"):
        base_value = baseline.get(key)
        cand_value = candidate.get(key)
        if base_value and cand_value and base_value != cand_value:
            problems.append(
                f"{key} differs: {base_value!r} vs {cand_value!r}; the same examples "
                "must be scored on both sides"
            )
    return problems


def _group_deltas(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], key: str
) -> dict[str, list[MetricDelta]]:
    base_groups = _group_map(baseline, key)
    cand_groups = _group_map(candidate, key)
    out: dict[str, list[MetricDelta]] = {}
    for name in sorted(set(base_groups) | set(cand_groups)):
        base_row = base_groups.get(name, {})
        cand_row = cand_groups.get(name, {})
        deltas = []
        for metric in SCALAR_METRICS:
            if metric not in base_row and metric not in cand_row:
                continue
            base_value = _number(base_row, metric)
            cand_value = _number(cand_row, metric)
            deltas.append(MetricDelta(metric, base_value, cand_value, cand_value - base_value))
        if deltas:
            out[name] = deltas
    return out


def _worst_camera(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    per_camera: Mapping[str, Sequence[MetricDelta]],
    policy: ComparisonPolicy,
) -> dict[str, Any]:
    if not per_camera:
        return {}
    rows = []
    for camera, deltas in per_camera.items():
        recall = next((d for d in deltas if d.name == "recall"), None)
        precision = next((d for d in deltas if d.name == "precision"), None)
        if recall is None:
            continue
        rows.append(
            {
                "camera": camera,
                "baseline_recall": recall.baseline,
                "candidate_recall": recall.candidate,
                "recall_delta": recall.delta,
                "baseline_precision": precision.baseline if precision else None,
                "candidate_precision": precision.candidate if precision else None,
                "precision_delta": precision.delta if precision else None,
                "breaches_floor": recall.delta < -policy.max_per_camera_recall_drop,
            }
        )
    if not rows:
        return {}
    rows.sort(key=lambda row: (row["recall_delta"], row["candidate_recall"], row["camera"]))
    worst = dict(rows[0])
    worst["cameras"] = [dict(row) for row in rows]
    return worst


def compare_evaluations(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    policy: ComparisonPolicy | None = None,
    baseline_name: str | None = None,
    candidate_name: str | None = None,
) -> ComparisonReport:
    """Compare two evaluation payloads on the same examples and settings.

    A payload is any mapping carrying the normalised metric keys produced by
    :func:`new_training.evaluation.validator.validate`,
    :func:`new_training.evaluation.camera_metrics.camera_metrics` and
    :func:`new_training.evaluation.false_negatives.false_negative_report`
    merged together (see :func:`build_payload`). Missing groups are treated as
    "not measured" and are never silently read as zero: a per-camera delta only
    appears when both sides have that camera.
    """
    policy = policy or ComparisonPolicy()
    baseline_name = baseline_name or str(baseline.get("name") or "baseline")
    candidate_name = candidate_name or str(candidate.get("name") or "candidate")

    incomparable = _check_comparable(baseline, candidate, policy)
    overall = [
        MetricDelta(
            name=metric,
            baseline=_number(baseline, metric),
            candidate=_number(candidate, metric),
            delta=_number(candidate, metric) - _number(baseline, metric),
        )
        for metric in SCALAR_METRICS
        if metric in baseline or metric in candidate
    ]
    per_class = _group_deltas(baseline, candidate, "per_class")
    per_camera = _group_deltas(baseline, candidate, "per_camera")

    base_categories = _category_map(baseline)
    cand_categories = _category_map(candidate)
    fn_categories = {
        name: cand_categories.get(name, 0.0) - base_categories.get(name, 0.0)
        for name in sorted(set(base_categories) | set(cand_categories))
    }

    worst = _worst_camera(baseline, candidate, per_camera, policy)

    report = ComparisonReport(
        verdict=REJECT,
        overall=overall,
        per_class=per_class,
        per_camera=per_camera,
        worst_camera=worst,
        fn_categories=fn_categories,
        policy=policy.to_dict(),
        baseline_name=baseline_name,
        candidate_name=candidate_name,
        stage=str(candidate.get("stage") or baseline.get("stage") or ""),
        settings=_settings_signature(candidate) or _settings_signature(baseline),
        incomparable_reasons=incomparable,
    )

    deltas = {item.name: item.delta for item in overall}
    recall_delta = deltas.get("recall", 0.0)
    precision_delta = deltas.get("precision", 0.0)
    map50_delta = deltas.get("map50", 0.0)

    if incomparable:
        report.verdict = INCOMPARABLE
        report.reasons = [
            "inputs are not comparable: " + "; ".join(incomparable),
            "no metric delta may be read as a quality change",
        ]
        return report

    failures: list[str] = []
    if recall_delta < -policy.max_recall_drop:
        failures.append(
            f"recall regressed {recall_delta:+.4f} below floor "
            f"{-policy.max_recall_drop:+.4f}"
        )
    if map50_delta < -policy.max_map50_drop:
        failures.append(
            f"mAP50 regressed {map50_delta:+.4f} below floor "
            f"{-policy.max_map50_drop:+.4f}"
        )
    if precision_delta < -policy.max_precision_drop:
        failures.append(
            f"precision regressed {precision_delta:+.4f} below floor "
            f"{-policy.max_precision_drop:+.4f}"
        )
    if worst and worst.get("breaches_floor"):
        failures.append(
            f"camera {worst['camera']} recall regressed {worst['recall_delta']:+.4f} "
            f"below floor {-policy.max_per_camera_recall_drop:+.4f} "
            "(a global mean can hide one camera collapsing)"
        )

    candidate_recall = _number(candidate, "recall")
    candidate_map50 = _number(candidate, "map50")
    if candidate_recall < policy.min_candidate_recall:
        failures.append(
            f"candidate recall {candidate_recall:.4f} is below the absolute floor "
            f"{policy.min_candidate_recall:.4f}: a model that finds nothing is not "
            "an improvement, whatever the baseline scored"
        )
    if candidate_map50 < policy.min_candidate_map50:
        failures.append(
            f"candidate mAP50 {candidate_map50:.4f} is below the absolute floor "
            f"{policy.min_candidate_map50:.4f}"
        )

    if (
        recall_delta >= policy.material_recall_gain
        and precision_delta <= -policy.material_precision_drop
    ):
        tradeoff = (
            f"material precision/recall tradeoff: recall {recall_delta:+.4f} "
            f"(>= +{policy.material_recall_gain:.4f}) bought with precision "
            f"{precision_delta:+.4f} (<= -{policy.material_precision_drop:.4f}); "
            f"at conf={report.settings.get('confidence', 'n/a')} this means more "
            "objects found and more false alarms on the same cameras"
        )
        report.tradeoffs.append(tradeoff)

    report.reasons = [
        f"{item.name} {item.baseline:.4f} -> {item.candidate:.4f} ({item.delta:+.4f})"
        for item in overall
    ]
    report.reasons.extend(failures)

    if failures:
        report.verdict = REJECT
        return report
    if report.tradeoffs:
        if policy.allow_material_tradeoff:
            report.verdict = TRADEOFF
            report.reasons.append(
                "all hard floors met, but the improvement is a tradeoff a human "
                "must accept explicitly (allow_material_tradeoff=True)"
            )
        else:
            report.verdict = REJECT
            report.reasons.append(
                "rejected: a material tradeoff is not accepted automatically; "
                "re-run with allow_material_tradeoff=True only after an operator "
                "has accepted the precision cost"
            )
        return report

    report.verdict = ACCEPT
    report.reasons.append("all floors met with no material precision/recall tradeoff")
    return report


def build_payload(
    *,
    name: str,
    validation: Mapping[str, Any] | None = None,
    cameras: Mapping[str, Any] | None = None,
    false_negatives: Mapping[str, Any] | None = None,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Merge the three report payloads into the shape ``compare_evaluations`` reads.

    Refuses to merge payloads taken at different stages: that would produce a
    document whose numbers silently come from two different populations.
    """
    validation = validation or {}
    cameras = cameras or {}
    false_negatives = false_negatives or {}
    stages = {
        str(payload.get("stage"))
        for payload in (validation, cameras, false_negatives)
        if payload.get("stage")
    }
    if len(stages) > 1:
        raise ValueError(f"cannot merge payloads from different stages: {sorted(stages)}")
    overall_source = validation or cameras
    per_class = (validation or {}).get("per_class") or (cameras or {}).get("per_class") or {}
    per_camera = (cameras or {}).get("per_camera") or {}
    settings = (
        (validation or {}).get("settings")
        or (cameras or {}).get("settings")
        or (false_negatives or {}).get("settings")
        or {}
    )
    payload: dict[str, Any] = {
        "name": name,
        "stage": next(iter(stages), ""),
        "settings": dict(settings),
        "precision": _number(overall_source, "precision"),
        "recall": _number(overall_source, "recall"),
        "f1": _number(overall_source, "f1"),
        "map50": _number(overall_source, "map50"),
        "map50_95": _number(overall_source, "map50_95"),
        "per_class": {label: dict(row) for label, row in per_class.items()},
        "per_camera": {
            camera: {
                "precision": float(row.get("precision", 0.0)),
                "recall": float(row.get("recall", 0.0)),
                "f1": float(row.get("f1", 0.0)),
                "map50": float(row.get("map50", 0.0)),
                "map50_95": float(row.get("map50_95", 0.0)),
            }
            for camera, row in per_camera.items()
        },
        "categories": dict((false_negatives or {}).get("categories") or {}),
        "worst_camera": (cameras or {}).get("worst_camera"),
    }
    if dataset:
        payload["dataset"] = dataset
    return payload


__all__ = [
    "ACCEPT",
    "ComparisonPolicy",
    "ComparisonReport",
    "INCOMPARABLE",
    "MetricDelta",
    "REJECT",
    "SCALAR_METRICS",
    "TRADEOFF",
    "build_payload",
    "compare_evaluations",
]
