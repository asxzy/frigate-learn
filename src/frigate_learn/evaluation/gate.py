"""Acceptance gate (Phase 11).

A candidate passes only when it stays inside the deployment envelope:
- latency <= ``deployment.max_latency_ms``
- recall not worse than the baseline by more than ``min_recall_delta``
- mAP50 not worse than the baseline by more than ``min_map50_delta``
- FP rate not worse than the baseline by more than ``max_fp_rate_delta``
- CPU (when measured) <= ``max_cpu_percent``
- background false positives <= ``max_background_fp_per_image`` and per class
  <= ``background_fp_by_class`` (absolute — see below)
- degenerate-input detections <= ``max_degenerate_detections`` (absolute, default
  not enforced)

With no baseline (first deploy), the metric deltas are skipped and the gate is
latency/CPU-only — a fresh model must at least fit the latency budget.

The background criteria exist because the golden deltas are blind to the most
expensive failure mode. The golden set is built from detection crops, so every
image in it contains an object: a model can be perfect on golden and still call
the plain background of a fixed camera "cat" without moving the precision or
FP-rate delta. The background set (``evaluation.background_set``, mined by
``collection.background``) holds only object-free crops, so it is scored
separately and gated on absolute counts. Those checks run with or without a
baseline, and a missing measurement is reported as such — never a silent pass.

``metrics_schema`` guards the comparison itself: FP accounting changed in
schema 2 (a class with no ground truth now counts its predictions as false
positives). A baseline written under a different schema is not comparable, so
the deltas are skipped and the reason is recorded.

The degenerate check is the third absolute criterion and exists because both of
the above were blind to the failure that actually shipped: the detector is handed
a square region whose out-of-frame remainder Frigate fills black, golden contains
only objects, and the background set is mined through the snapshot path which
clips instead of padding. See ``evaluation.degenerate``.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import AppConfig, DeploymentSettings
from ..db import Database
from ..logutil import info
from ..models import Deployment, utcnow
from .benchmark import CandidateResult
from .metrics import METRICS_SCHEMA

if TYPE_CHECKING:
    from .background import BackgroundMetrics
    from .degenerate import DegenerateMetrics


@dataclass
class GateResult:
    passed: bool
    candidate: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "candidate": self.candidate, "reasons": self.reasons}

    @classmethod
    def from_dict(cls, data: dict) -> "GateResult":
        return cls(
            passed=bool(data.get("passed")),
            candidate=data.get("candidate", ""),
            reasons=list(data.get("reasons", [])),
        )


def _check_background(
    background: "BackgroundMetrics | None",
    limits: DeploymentSettings,
) -> list[tuple[bool, str]]:
    """Absolute background-FP criteria, independent of any baseline."""
    wanted_image = limits.max_background_fp_per_image
    wanted_class = limits.background_fp_by_class or {}
    if wanted_image is None and not wanted_class:
        return []
    if background is None:
        return [
            (
                False,
                "background set not measured for this candidate: run "
                "`frigate-learn benchmark` so it is scored by name "
                "(mine a set with `frigate-learn collect-background` if none "
                "exists and set evaluation.background_set)",
            )
        ]
    out: list[tuple[bool, str]] = []
    if wanted_image is not None:
        ok = background.fp_per_image <= wanted_image
        out.append(
            (
                ok,
                f"background fp/image {background.fp_per_image:.4f} "
                f"({'<=' if ok else '>'} limit {wanted_image:.4f})",
            )
        )
    for label in sorted(wanted_class):
        count = background.detections_for(label)
        limit = wanted_class[label]
        ok = count <= limit
        out.append(
            (
                ok,
                f"background '{label}' detections {count} "
                f"({'<=' if ok else '>'} limit {limit})",
            )
        )
    return out


def _check_degenerate(
    degenerate: "DegenerateMetrics | None",
    limits: DeploymentSettings,
    *,
    expected_probe_set: str = "",
) -> list[tuple[bool, str]]:
    """Absolute degenerate-input criteria, independent of any baseline.

    Every probe provably contains no object, so any detection is a defect --
    typically the model scoring Frigate's black out-of-frame padding as an
    object. The background set cannot detect this: it is mined through the
    snapshot path, which clips at the frame edge instead of padding.

    The probe family is rebuilt from an append-only background set, so a stored
    result may have been measured on a *different* set of probes than the one in
    use now. ``expected_probe_set`` is the current family's id; a result
    measured on anything else is not comparable and fails loudly rather than
    passing or failing on a yardstick that has since moved.
    """
    limit = limits.max_degenerate_detections
    if limit is None:
        return []
    if degenerate is None:
        return [
            (
                False,
                "degenerate inputs not measured: run `frigate-learn benchmark` "
                "(writes degenerate-results.json)",
            )
        ]
    out: list[tuple[bool, str]] = []
    measured = degenerate.probe_set_id
    if expected_probe_set and measured != expected_probe_set:
        out.append(
            (
                False,
                "degenerate probe set changed since measurement "
                f"(result set={measured or 'unrecorded'}, current set="
                f"{expected_probe_set}): re-run `frigate-learn benchmark` so the "
                "candidate is scored on the probes the gate is using",
            )
        )
        return out
    total = degenerate.total_detections
    ok = total <= limit
    out.append(
        (
            ok,
            f"degenerate inputs {total} detections "
            f"({'<=' if ok else '>'} limit {limit}) across {degenerate.images} probes",
        )
    )
    if not ok:
        for name, counts in degenerate.offending().items():
            detail = ", ".join(f"{label}={count}" for label, count in sorted(counts.items()))
            peak = max(
                (degenerate.max_conf.get(label, 0.0) for label in counts), default=0.0
            )
            out.append((False, f"degenerate '{name}': {detail} (peak conf {peak:.3f})"))
    return out


def evaluate_gate(
    candidate: CandidateResult,
    limits: DeploymentSettings,
    baseline: CandidateResult | None = None,
    *,
    background: "BackgroundMetrics | None" = None,
    degenerate: "DegenerateMetrics | None" = None,
    expected_probe_set: str = "",
) -> GateResult:
    reasons: list[str] = []
    ok = True

    # latency envelope
    if candidate.latency_ms is not None:
        if candidate.latency_ms <= limits.max_latency_ms:
            reasons.append(
                f"latency {candidate.latency_ms:.1f}ms <= {limits.max_latency_ms:.1f}ms"
            )
        else:
            reasons.append(
                f"latency {candidate.latency_ms:.1f}ms > limit {limits.max_latency_ms:.1f}ms"
            )
            ok = False
    else:
        reasons.append("latency not measured (skipped)")

    if candidate.metrics.cpu_percent is not None:
        if candidate.metrics.cpu_percent <= limits.max_cpu_percent:
            reasons.append(f"cpu {candidate.metrics.cpu_percent:.0f}% <= {limits.max_cpu_percent:.0f}%")
        else:
            reasons.append(
                f"cpu {candidate.metrics.cpu_percent:.0f}% > limit {limits.max_cpu_percent:.0f}%"
            )
            ok = False

    for passed, reason in _check_background(background, limits):
        reasons.append(reason)
        if not passed:
            ok = False

    for passed, reason in _check_degenerate(
        degenerate, limits, expected_probe_set=expected_probe_set
    ):
        reasons.append(reason)
        if not passed:
            ok = False

    if baseline is None:
        reasons.append("no baseline: metric deltas skipped")
    elif candidate.metrics.metrics_schema != baseline.metrics.metrics_schema:
        reasons.append(
            f"baseline metrics schema {baseline.metrics.metrics_schema} != candidate "
            f"{candidate.metrics.metrics_schema}: metric deltas skipped "
            f"(current schema {METRICS_SCHEMA})"
        )
    else:
        recall_delta = candidate.recall - baseline.recall
        map50_delta = candidate.map50 - baseline.map50
        if recall_delta >= limits.min_recall_delta:
            reasons.append(f"recall {candidate.recall:.3f} vs {baseline.recall:.3f} (delta {recall_delta:+.3f})")
        else:
            reasons.append(
                f"recall regressed {recall_delta:+.3f} below floor {limits.min_recall_delta:+.3f}"
            )
            ok = False
        if map50_delta >= limits.min_map50_delta:
            reasons.append(f"mAP50 {candidate.map50:.3f} vs {baseline.map50:.3f} (delta {map50_delta:+.3f})")
        else:
            reasons.append(
                f"mAP50 regressed {map50_delta:+.3f} below floor {limits.min_map50_delta:+.3f}"
            )
            ok = False
        fp_delta = (
            candidate.metrics.false_positive_rate
            - baseline.metrics.false_positive_rate
        )
        if fp_delta <= limits.max_fp_rate_delta:
            reasons.append(
                f"fp rate {candidate.metrics.false_positive_rate:.3f} vs "
                f"{baseline.metrics.false_positive_rate:.3f} (delta {fp_delta:+.3f})"
            )
        else:
            reasons.append(
                f"fp rate regressed {fp_delta:+.3f} above floor +{limits.max_fp_rate_delta:.3f}"
            )
            ok = False

    return GateResult(passed=ok, candidate=candidate.name, reasons=reasons)


def record_deployment(
    config: AppConfig,
    db: Database,
    result: CandidateResult,
    gate: GateResult,
    *,
    artifact_path: str | None = None,
    artifact_hash: str | None = None,
    version: str = "",
    deployed: bool = False,
    background: "BackgroundMetrics | None" = None,
    degenerate: "DegenerateMetrics | None" = None,
) -> str:
    """Persist one evaluation + verdict into the ``deployments`` ledger."""
    deployment_id = str(uuid.uuid4())
    metrics_payload = result.metrics.to_dict()
    if background is not None:
        metrics_payload["background"] = background.to_dict()
    if degenerate is not None:
        metrics_payload["degenerate"] = degenerate.to_dict()
    with db.session() as session:
        session.add(
            Deployment(
                id=deployment_id,
                model_name=result.name,
                version=version,
                artifact_path=artifact_path,
                artifact_hash=artifact_hash,
                metrics_json=json.dumps(metrics_payload, sort_keys=True),
                verdict="PASS" if gate.passed else "FAIL",
                reasons_json=json.dumps({"reasons": gate.reasons}, sort_keys=True),
                deployed=1 if deployed else 0,
                deployed_at=datetime.now(timezone.utc).isoformat() if deployed else None,
                created_at=utcnow(),
            )
        )
        session.commit()
    info("deployment recorded", model=result.name, verdict=gate.to_dict()["passed"])
    return deployment_id


def latest_deployment(db: Database, model_name: str | None = None) -> dict | None:
    """Return the most recent deployment row (optional per model)."""
    from ..models import Deployment as DeploymentModel

    with db.session() as session:
        query = session.query(DeploymentModel)
        if model_name:
            query = query.filter(DeploymentModel.model_name == model_name)
        row = query.order_by(DeploymentModel.created_at.desc()).first()
        if row is None:
            return None
        return {
            "id": row.id,
            "model_name": row.model_name,
            "version": row.version,
            "verdict": row.verdict,
            "deployed": bool(row.deployed),
            "deployed_at": row.deployed_at,
            "metrics": json.loads(row.metrics_json or "{}"),
        }


def save_gate_results(results_path: Path, gate: GateResult) -> None:
    results_path.write_text(
        json.dumps(gate.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


__all__ = [
    "GateResult",
    "evaluate_gate",
    "latest_deployment",
    "record_deployment",
    "save_gate_results",
]