"""Acceptance gate (Phase 11).

A candidate passes only when it stays inside the deployment envelope:
- latency <= ``deployment.max_latency_ms`` — **opt-in**: null (the default)
  disables it, because the benchmark times the host CPU while the shipped
  artifact is a HEF for a Hailo-8, and no device-side timing exists
- recall not worse than the baseline by more than ``min_recall_delta``
- mAP50 not worse than the baseline by more than ``min_map50_delta``
- FP rate not worse than the baseline by more than ``max_fp_rate_delta``
- CPU (when measured) <= ``max_cpu_percent``
- background false positives <= ``max_background_fp_per_image`` and per class
  <= ``background_fp_by_class`` (absolute — see below)
- degenerate-input detections <= ``max_degenerate_detections`` (absolute, default
  not enforced)

Both absolute checks are scored at the **deployed operating point**, not at the
confidence floor the benchmark measures at. The floor exists so low-confidence
hallucinations stay visible; the model never runs there. A class is counted above
its own shipped ``min_confidence`` (calibration plus ``hailo.class_min_confidence``,
the same merge ``deploy`` performs), and a class with no deployable floor keeps
every hit. See KI-034.

With no baseline (first deploy), the metric deltas are skipped and only the
absolute criteria and CPU apply — a fresh model is not compared to anything, so
there is no accuracy floor to miss.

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
    *,
    floors: dict[str, float] | None = None,
    inherited: "BackgroundMetrics | None" = None,
    default_floor: float = 0.0,
) -> list[tuple[bool, str]]:
    """Absolute background-FP criteria, independent of any baseline.

    Scored at the *deployed operating point*, not at the benchmark's confidence
    floor. The floor exists so low-confidence hallucinations stay visible in the
    measurement; the model never runs there. Gating the raw count compares a
    candidate against a threshold it will not be deployed with, which fails it on
    detections Frigate's ``min_confidence`` drops before the tracker ever sees
    them, and says nothing about what the camera will actually do.

    Each class is therefore counted above its own deployed floor. A class with no
    calibrated floor (no golden images to price the recall cost against, or a
    budget the recommendation could not meet) keeps every hit: there is no
    threshold to stand behind, so the detections are real.

    ``inherited`` is the same measurement taken on the *pretrained* model the
    candidate was built from. Those detections are not training damage: a frozen
    class row is bit-identical to the teacher's, so the hits were there before the
    run started and no amount of training can remove them. When supplied, the
    criterion becomes "do not fire on background *more than the model you started
    from*", which is the only claim a training run can be held to. Measured on
    198 tiles at the deployed floors, both the pretrained ``yolov8s.pt`` and the
    fine-tune from it score 0.0758 (bicycle 13); the absolute 0.02 limit failed
    both, so it was reporting the COCO prior rather than a regression.

    The inherited counts are re-scored through *this* call's ``floors``, not
    compared raw. The teacher and the candidate must be judged at the same
    operating point, or the teacher is credited with hits the candidate is never
    charged for.
    """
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
    measured_labels = set(background.per_class) | set(background.confidences)
    if inherited is not None:
        measured_labels |= set(inherited.per_class) | set(inherited.confidences)
    floors = _floors_for_labels(floors, measured_labels, default_floor)
    at_operating_point = background.fp_per_image_at(floors)
    suppressed = background.suppressed_by_floor(floors)
    if wanted_image is not None:
        if inherited is None:
            ok = at_operating_point <= wanted_image
            measured = (
                f"{at_operating_point:.4f} at the deployed floors"
                if suppressed
                else f"{at_operating_point:.4f}"
            )
            out.append(
                (
                    ok,
                    f"background fp/image {measured} "
                    f"({'<=' if ok else '>'} limit {wanted_image:.4f})",
                )
            )
        else:
            labels = sorted(
                set(background.per_class)
                | set(background.confidences)
                | set(inherited.per_class)
                | set(inherited.confidences)
            )
            at_point = {label: (floors or {}).get(label) for label in labels}
            above_floor = {
                label: background.detections_above_floor(label, at_point)
                for label in labels
            }
            inherited_above = {
                label: inherited.detections_above_floor(label, at_point)
                for label in labels
            }
            excess = {
                label: count - inherited_above.get(label, 0)
                for label, count in above_floor.items()
                if count > inherited_above.get(label, 0)
            }
            added = sum(excess.values())
            inherited_total = sum(inherited_above.values())
            budget = round(wanted_image * background.images)
            ok = added <= budget
            detail = ", ".join(f"{k}=+{v}" for k, v in sorted(excess.items()))
            out.append(
                (
                    ok,
                    f"background fp/image {at_operating_point:.4f} at the deployed "
                    f"floors, of which {inherited_total} inherited from the "
                    f"pretrained model; {added} added"
                    f"{f' ({detail})' if detail else ''} "
                    f"({'<=' if ok else '>'} {budget} allowed)",
                )
            )
    if suppressed:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(suppressed.items()))
        out.append(
            (
                True,
                f"background hits below the deployed floor suppressed "
                f"(conf floor {background.conf_floor:.2f}): {detail}",
            )
        )
    for label in sorted(wanted_class):
        count = background.detections_above_floor(label, floors)
        limit = wanted_class[label]
        if inherited is not None:
            limit += inherited.detections_above_floor(label, {label: (floors or {}).get(label)})
        ok = count <= limit
        out.append(
            (
                ok,
                f"background '{label}' detections {count} "
                f"({'<=' if ok else '>'} limit {limit}"
                f"{' including the pretrained model' if inherited is not None else ''})",
            )
        )
    return out


def _deployed_floors(
    background: "BackgroundMetrics | None",
    overrides: dict[str, float] | None = None,
    *,
    budget: float | None = None,
    default_floor: float = 0.0,
) -> dict[str, float]:
    """Per-class floors the model actually ships with.

    The deploy step renders ``min_confidence`` from the calibration
    (``background.recommended_min_confidence()``) with
    ``hailo.class_min_confidence`` merged on top, so the gate has to apply the
    same two sources. Reading only the calibration silently omits every class an
    operator pinned by hand -- here ``person``, which the calibration dropped for
    costing more golden recall than the budget while config still deploys it at
    0.65. The gate would then judge ``person`` at the measurement floor.

    ``default_floor`` is Frigate's own ``objects.filters.<label>.min_score``,
    which applies to every class the operator did not pin. It is a *lower
    bound*, not a fallback: Frigate drops anything below it before the tracker,
    so neither a calibrated recommendation nor an operator override can go
    under it. A calibration that says ``oven: 0.1`` does not make 0.1 the
    operating point -- it leaves the class at Frigate's 0.5.

    Treating an unconfigured class as floor 0.0 charged candidates for
    detections the camera never sees: on the 198-tile background set yolo11l
    fires ``oven`` 105 times at the 0.05 measurement floor but once above 0.5,
    and its single degenerate ``fire hydrant`` sits at 0.0536.
    """
    floors: dict[str, float] = {}
    if background is not None:
        floors.update(background.recommended_min_confidence(budget))
    if overrides:
        floors.update(overrides)
    if default_floor > 0.0:
        floors = {
            label: max(value, default_floor) for label, value in floors.items()
        }
    return floors


def _floors_for_labels(
    floors: dict[str, float] | None,
    labels: set[str] | list[str],
    default_floor: float,
) -> dict[str, float]:
    """Every measured class's floor, with Frigate's default filling the gaps.

    ``_deployed_floors`` only carries classes someone named. A class nobody
    named still has a floor -- Frigate's ``min_score`` -- and ``detections_above_floor``
    treats a missing key as "no floor, keep everything", which is the opposite
    of what the camera does.
    """
    explicit = dict(floors or {})
    return {label: max(explicit.get(label, 0.0), default_floor) for label in labels}


def _check_class_retention(
    candidate: "CandidateResult",
    baseline: "CandidateResult",
    limits: DeploymentSettings,
) -> list[tuple[bool, str]]:
    """Per-class floors: a class the baseline detects must not be lost.

    The aggregate deltas are dominated by the large classes. On golden, `person`
    and `car` are 92% of ground truth, so a candidate can take `cat` from 0.52
    recall to zero and the aggregate moves by less than ``min_map50_delta`` --
    the gate passes while a configured class has been erased. That is the KI-027
    failure measured on the real run (bicycle: 522 detections to zero), and no
    criterion here looked at it.

    A class is compared only when the baseline actually has ground truth for it:
    a class the golden set never measures cannot be regressed, and treating a
    zero-count class as a loss would fail every candidate on classes nobody
    scored.
    """
    recall_floor = limits.max_class_recall_drop
    ap50_floor = limits.max_class_ap50_drop
    if recall_floor is None and ap50_floor is None:
        return []
    base_classes = baseline.metrics.per_class or {}
    cand_classes = candidate.metrics.per_class or {}
    if not base_classes:
        return [
            (
                False,
                "per-class retention requested but the baseline recorded no "
                "per-class metrics: re-run `frigate-learn benchmark` so the "
                "baseline is scored per class",
            )
        ]
    out: list[tuple[bool, str]] = []
    regressed: list[str] = []
    for label in sorted(base_classes):
        base = base_classes[label]
        if int(getattr(base, "count", 0)) <= 0:
            continue
        cand = cand_classes.get(label)
        if cand is None:
            out.append(
                (
                    False,
                    f"class '{label}' present in the baseline but missing from the "
                    "candidate's per-class metrics",
                )
            )
            regressed.append(label)
            continue
        if recall_floor is not None:
            delta = float(cand.recall) - float(base.recall)
            ok = delta >= -abs(recall_floor)
            out.append(
                (
                    ok,
                    f"class '{label}' recall {cand.recall:.3f} vs {base.recall:.3f} "
                    f"(delta {delta:+.3f}, floor -{abs(recall_floor):.3f})",
                )
            )
            if not ok:
                regressed.append(label)
        if ap50_floor is not None:
            delta = float(cand.ap50) - float(base.ap50)
            ok = delta >= -abs(ap50_floor)
            out.append(
                (
                    ok,
                    f"class '{label}' ap50 {cand.ap50:.3f} vs {base.ap50:.3f} "
                    f"(delta {delta:+.3f}, floor -{abs(ap50_floor):.3f})",
                )
            )
            if not ok:
                regressed.append(label)
    checked = sum(1 for c in base_classes.values() if int(getattr(c, "count", 0)) > 0)
    if not regressed:
        out.insert(
            0,
            (
                True,
                f"class retention: {checked} classes with ground truth held "
                "within their per-class floors",
            ),
        )
    return out


def _check_degenerate(
    degenerate: "DegenerateMetrics | None",
    limits: DeploymentSettings,
    *,
    expected_probe_set: str = "",
    floors: dict[str, float] | None = None,
    inherited: "DegenerateMetrics | None" = None,
    default_floor: float = 0.0,
) -> list[tuple[bool, str]]:
    """Absolute degenerate-input criteria, independent of any baseline.

    Every probe provably contains no object, so any detection is a defect --
    typically the model scoring Frigate's black out-of-frame padding as an
    object. The background set cannot detect this: it is mined through the
    snapshot path, which clips at the frame edge instead of padding.

    ``floors`` are the per-class ``min_confidence`` the model is deployed with.
    The probe pass runs at ``conf_floor`` so that any firing is visible; a
    detection that cannot survive the class's deployed floor is dropped by
    Frigate before the tracker, so counting it would fail the candidate on a
    defect that does not reach the camera.

    ``inherited`` is the same measurement taken on the pretrained model the
    candidate was built from. Measured on this probe family, ``yolov8s.pt``
    itself fires 60 times -- ``refrigerator`` 37, ``person`` 9, ``toilet`` 7,
    ``dining table`` 4, ``cake`` 1 -- so the padding defect is a property of the
    COCO prior, not of the run. A frozen trunk cannot change it. When supplied,
    the criterion counts only detections the candidate *added*, which is the
    only part a training run is responsible for.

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
    measured_labels = set(degenerate.per_class)
    if inherited is not None:
        measured_labels |= set(inherited.per_class)
    applied = _floors_for_labels(floors, measured_labels, default_floor)
    surviving = degenerate.surviving_probes(applied)
    total = sum(sum(counts.values()) for counts in surviving.values())
    suppressed = degenerate.total_detections - total
    if inherited is not None:
        inherited_surviving = inherited.surviving_probes(applied)
        added = 0
        for probe, counts in surviving.items():
            base_counts = inherited_surviving.get(probe, {})
            for label, count in counts.items():
                added += max(0, count - base_counts.get(label, 0))
        inherited_total = sum(
            sum(counts.values()) for counts in inherited_surviving.values()
        )
        ok = added <= limit
        out.append(
            (
                ok,
                f"degenerate inputs {total} detections at the deployed floors, "
                f"of which {inherited_total} inherited from the pretrained model; "
                f"{added} added ({'<=' if ok else '>'} limit {limit}) "
                f"across {degenerate.images} probes",
            )
        )
        if suppressed:
            out.append(
                (
                    True,
                    f"degenerate hits below the deployed floor suppressed "
                    f"(conf floor {degenerate.conf_floor:.2f}): {suppressed}",
                )
            )
        for probe, counts in surviving.items():
            base_counts = inherited_surviving.get(probe, {})
            extra = {
                label: count - base_counts.get(label, 0)
                for label, count in counts.items()
                if count > base_counts.get(label, 0)
            }
            if extra:
                detail = ", ".join(f"{k}=+{v}" for k, v in sorted(extra.items()))
                out.append((False, f"degenerate '{probe}' added: {detail}"))
        return out
    measured_at = (
        f"{total} detections at the deployed floors"
        if suppressed
        else f"{total} detections"
    )
    ok = total <= limit
    out.append(
        (
            ok,
            f"degenerate inputs {measured_at} "
            f"({'<=' if ok else '>'} limit {limit}) across {degenerate.images} probes",
        )
    )
    if suppressed:
        out.append(
            (
                True,
                f"degenerate hits below the deployed floor suppressed "
                f"(conf floor {degenerate.conf_floor:.2f}): {suppressed}",
            )
        )
    if not ok:
        for name, counts in surviving.items():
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
    class_floors: dict[str, float] | None = None,
    inherited_background: "BackgroundMetrics | None" = None,
    inherited_degenerate: "DegenerateMetrics | None" = None,
    recall_budget: float | None = None,
    default_floor: float = 0.0,
) -> GateResult:
    reasons: list[str] = []
    ok = True

    # latency envelope (opt-in: the benchmark times the host CPU, not the NPU
    # the HEF runs on, so it is off unless a float limit is configured)
    if limits.max_latency_ms is None:
        if candidate.latency_ms is not None:
            reasons.append(
                f"latency {candidate.latency_ms:.1f}ms measured but not enforced "
                "(host-CPU timing does not predict the deployed NPU)"
            )
    elif candidate.latency_ms is not None:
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

    if limits.deltas_are_the_only_criterion:
        reasons.append(
            "background criterion not enforced (deployment.deltas_are_the_only_"
            "criterion): the switch is a declared recall tradeoff, not a claim "
            "that this model is quiet on background"
        )
        reasons.append(
            "degenerate criterion not enforced (deployment.deltas_are_the_only_"
            "criterion)"
        )
    else:
        for passed, reason in _check_background(
            background,
            limits,
            floors=_deployed_floors(
                background, class_floors, budget=recall_budget, default_floor=default_floor
            ),
            inherited=inherited_background,
            default_floor=default_floor,
        ):
            reasons.append(reason)
            if not passed:
                ok = False

        for passed, reason in _check_degenerate(
            degenerate,
            limits,
            expected_probe_set=expected_probe_set,
            floors=_deployed_floors(
                background, class_floors, budget=recall_budget, default_floor=default_floor
            ),
            inherited=inherited_degenerate,
            default_floor=default_floor,
        ):
            reasons.append(reason)
            if not passed:
                ok = False

    if baseline is None:
        reasons.append("no baseline: metric deltas skipped")
        if limits.baseline is not None:
            reasons.append(
                f"configured baseline {limits.baseline!r} is missing from the results: "
                "the deltas cannot be measured, so this verdict says nothing about "
                "regression -- benchmark the baseline and re-run"
            )
            ok = False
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

        for passed, reason in _check_class_retention(candidate, baseline, limits):
            reasons.append(reason)
            if not passed:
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
    class_floors: dict[str, float] | None = None,
) -> str:
    """Persist one evaluation + verdict into the ``deployments`` ledger."""
    deployment_id = str(uuid.uuid4())
    metrics_payload = result.metrics.to_dict()
    if background is not None:
        floors = _deployed_floors(background, class_floors)
        metrics_payload["background"] = background.to_dict(floors)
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


def record_artifact(
    config: AppConfig,
    db: Database,
    *,
    model_name: str,
    version: str,
    hef_path: Path,
    hw_arch: str = "",
    dry_run: bool = False,
) -> str:
    """Attach a compiled HEF to the ledger, inheriting the model's last verdict.

    ``deploy`` and ``gate`` are separate commands: the gate scores a checkpoint
    and records a verdict, then ``deploy`` compiles it. Recording the compile
    separately means the artifact the operator ships is traceable to the verdict
    that cleared it, instead of the ledger holding a verdict with no file and a
    file with no verdict.

    The verdict is inherited from the model's most recent row rather than
    assumed: a HEF compiled from a checkpoint the gate rejected must not appear
    as a passing deployment. A dry run is marked as such, so a placeholder can
    never be mistaken for a compiled model.
    """
    from ..models import Deployment as DeploymentModel

    previous = latest_deployment(db, model_name)
    verdict = previous["verdict"] if previous else None
    metrics_json = None
    reasons_json = None
    if previous is not None:
        with db.session() as session:
            row = session.get(DeploymentModel, previous["id"])
            if row is not None:
                metrics_json = row.metrics_json
                reasons_json = row.reasons_json
    payload = {
        "artifact": str(hef_path),
        "sha256": _sha256_path(hef_path),
        "hw_arch": hw_arch,
        "dry_run": dry_run,
    }
    if reasons_json:
        try:
            parsed = json.loads(reasons_json)
        except ValueError:
            parsed = {}
        parsed["artifact"] = payload
        reasons_json = json.dumps(parsed, sort_keys=True)
    else:
        reasons_json = json.dumps({"artifact": payload}, sort_keys=True)
    deployment_id = str(uuid.uuid4())
    with db.session() as session:
        session.add(
            DeploymentModel(
                id=deployment_id,
                model_name=model_name,
                version=version,
                artifact_path=str(hef_path),
                artifact_hash=payload["sha256"],
                metrics_json=metrics_json,
                verdict=verdict,
                reasons_json=reasons_json,
                deployed=0,
                deployed_at=None,
                created_at=utcnow(),
            )
        )
        session.commit()
    info(
        "artifact recorded",
        model=model_name,
        hef=hef_path.name,
        verdict=verdict,
        dry_run=dry_run,
    )
    return deployment_id


def _sha256_path(path: Path) -> str:
    import hashlib

    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def mark_deployed(db: Database, deployment_id: str) -> dict:
    """Record that this deployment is the one running on the box.

    A verdict is not a deployment. ``record_deployment`` stores what a candidate
    scored; this records the operator's decision that it is now live, which is
    the only way the ledger can later answer "which model is on the box, and
    when did it get there".

    Only a PASS can be marked: deploying a candidate the gate rejected would
    make the ledger claim a deployment that the criteria forbid, and the reason
    it failed would be lost. Exactly one deployment is live at a time -- every
    other row is cleared, so a superseded model is not reported as current.
    """
    from ..models import Deployment as DeploymentModel

    with db.session() as session:
        row = session.get(DeploymentModel, deployment_id)
        if row is None:
            raise ValueError(f"no deployment {deployment_id!r} in the ledger")
        if row.verdict != "PASS":
            raise ValueError(
                f"deployment {deployment_id!r} did not pass the gate "
                f"(verdict {row.verdict}): refusing to record it as deployed"
            )
        session.query(DeploymentModel).filter(
            DeploymentModel.id != deployment_id, DeploymentModel.deployed != 0
        ).update({DeploymentModel.deployed: 0, DeploymentModel.deployed_at: None})
        row.deployed = 1
        row.deployed_at = utcnow()
        session.commit()
        payload = {
            "id": row.id,
            "model_name": row.model_name,
            "version": row.version,
            "deployed_at": row.deployed_at,
        }
    info("deployment marked live", model=payload["model_name"])
    return payload


def latest_artifact(db: Database, model_name: str) -> dict | None:
    """The most recent row for ``model_name`` that actually has a compiled file.

    A model can have many rows -- one per gate evaluation, one per compile --
    and only some point at an artifact. Marking a model deployed must point at
    the HEF the operator will ship, not at a verdict row from before the
    compile, or the ledger claims a deployment with no file behind it.
    """
    from ..models import Deployment as DeploymentModel

    with db.session() as session:
        row = (
            session.query(DeploymentModel)
            .filter(
                DeploymentModel.model_name == model_name,
                DeploymentModel.artifact_path.isnot(None),
            )
            .order_by(DeploymentModel.created_at.desc())
            .first()
        )
        if row is None:
            return None
        return {
            "id": row.id,
            "model_name": row.model_name,
            "version": row.version,
            "verdict": row.verdict,
            "artifact_path": row.artifact_path,
            "artifact_hash": row.artifact_hash,
            "created_at": row.created_at,
        }


def deployed_model(db: Database) -> dict | None:
    """The deployment currently running, or None if nothing was ever marked."""
    from ..models import Deployment as DeploymentModel

    with db.session() as session:
        row = (
            session.query(DeploymentModel)
            .filter(DeploymentModel.deployed != 0)
            .order_by(DeploymentModel.deployed_at.desc())
            .first()
        )
        if row is None:
            return None
        return {
            "id": row.id,
            "model_name": row.model_name,
            "version": row.version,
            "verdict": row.verdict,
            "deployed_at": row.deployed_at,
            "artifact_path": row.artifact_path,
            "artifact_hash": row.artifact_hash,
        }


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
            "artifact_path": row.artifact_path,
            "artifact_hash": row.artifact_hash,
            "metrics": json.loads(row.metrics_json or "{}"),
        }


def save_gate_results(results_path: Path, gate: GateResult) -> None:
    results_path.write_text(
        json.dumps(gate.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


__all__ = [
    "GateResult",
    "deployed_model",
    "evaluate_gate",
    "latest_artifact",
    "latest_deployment",
    "mark_deployed",
    "record_artifact",
    "record_deployment",
    "save_gate_results",
]