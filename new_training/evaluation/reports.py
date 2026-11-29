"""Render and persist the evaluation reports a run is supposed to produce.

Why this module exists
----------------------
``camera_metrics``, ``false_negatives``, ``comparison`` and ``holdout`` compute
correct numbers. Until this module existed, nothing called them from a run: the
directories ``evaluation/reports`` and ``diagnostics/false_negatives`` were
created empty and a green test suite asserted only that the directories
existed. An operator reading a run directory saw no per-camera table, no
worst-camera line and no FN breakdown, and nothing failed.

The schema is fixed here, in one place, so the CLI, the trainer's final pass and
``--validate-only`` cannot drift into producing three subtly different documents
from the same measurement.

Artifact layout
---------------
Written under ``<run>/evaluation/reports`` and ``<run>/diagnostics``::

    evaluation/reports/
        evaluation.json        per-class, per-camera, size recall, worst camera
        comparison.json        original-vs-student verdict and deltas
        comparison.md          the same, for a human
        holdout.json           leave-one-camera-out report (only when requested)
        holdout.md
    diagnostics/
        false_negatives/false_negatives.json
        false_negatives/false_negatives.md
        confidence/confidence.json
        dataset/population.json

Every file records the ``settings`` it was measured with. A report that omits
its confidence threshold cannot be compared with another one, and the
comparison module refuses exactly that.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..interfaces import EvaluationSettings, RunPaths
from .camera_metrics import CameraReport, camera_metrics, camera_table
from .comparison import ComparisonReport, build_payload, compare_evaluations
from .false_negatives import FnReport, category_table, false_negative_report
from .predictions import InferencePopulation


def evaluate_checkpoint(
    paths: RunPaths,
    checkpoint: str | Path,
    samples: Sequence[Any],
    *,
    names: Mapping[int, str],
    settings: EvaluationSettings | None = None,
    name: str = "candidate",
    dataset: str | None = None,
    device: Any = None,
) -> dict[str, Any]:
    """Score one checkpoint over ``samples`` and write its report artifacts.

    This is the single call site every entry point uses (the trainer's final
    pass, ``--evaluate``'s student half, ``--validate-only``). Duplicating the
    sequence in three places is how the pipeline ended up with report modules
    that were never called: each caller assumed another one did it.
    """
    from .predictions import infer_population

    model = _load_model(checkpoint, device)
    population = infer_population(model, samples, settings=settings, names=names)
    measurement = measure(
        population,
        settings=settings,
        name=name,
        dataset=dataset,
    )
    written = write_evaluation(paths, measurement)
    written["population"] = write_population(paths, population)
    measurement["written"] = {key: str(path) for key, path in written.items()}
    return measurement


def _load_model(checkpoint: str | Path, device: Any = None) -> Any:
    """Load a stripped deployment checkpoint as an eval-mode FP32 model."""
    from ultralytics.nn.tasks import load_checkpoint

    model, _ = load_checkpoint(str(checkpoint), device="cpu", inplace=True, fuse=False)
    model.float().eval()
    if device is not None:
        model.to(device)
    return model


def measure(
    population: InferencePopulation,
    *,
    settings: EvaluationSettings | None = None,
    name: str = "candidate",
    dataset: str | None = None,
) -> dict[str, Any]:
    """Compute both report objects and the merged payload for one population.

    ``settings`` defaults to the settings the population was produced with, so
    a caller cannot accidentally report a 0.25 measurement as a 0.4 one.
    """
    if population.skipped:
        return {
            "name": name,
            "skipped": True,
            "reason": population.reason,
            "stage": "post_nms",
            "counts": population.counts(),
        }
    resolved = settings or EvaluationSettings(**population.settings)
    ground_truth = population.ground_truth
    if resolved.classes:
        ground_truth = [g for g in ground_truth if g.label in set(resolved.classes)]
    camera = camera_metrics(
        population.detections,
        ground_truth,
        settings=resolved,
        ap_detections=population.ap_detections or None,
    )
    fn = false_negative_report(
        population.detections,
        ground_truth,
        settings=resolved,
    )
    payload = build_payload(
        name=name,
        validation=_overall_block(camera),
        cameras=camera.to_dict(),
        false_negatives=fn.to_dict(),
        dataset=dataset,
    )
    return {
        "name": name,
        "skipped": False,
        "stage": camera.stage,
        "counts": population.counts(),
        "camera_report": camera,
        "fn_report": fn,
        "payload": payload,
    }


def _overall_block(camera: CameraReport) -> dict[str, Any]:
    """Flatten ``CameraReport.overall`` to the top-level scalars ``build_payload`` reads.

    ``build_payload`` looks for ``precision``/``recall``/``map50``/``map50_95``
    at the top level of each payload, but ``CameraReport.to_dict`` nests them
    under ``overall``. Passing the report alone therefore produced a comparison
    of five zeros that *accepted* — measured: a student whose true deltas were
    +0.1538 and +0.1795 recall on the two cameras was reported as
    ``0.0000 -> 0.0000`` and passed every floor. The nesting is right for the
    document; the flattened view is what the comparison needs.
    """
    return {
        "stage": camera.stage,
        "settings": dict(camera.settings),
        **camera.overall.to_dict(),
    }


def write_evaluation(
    paths: RunPaths,
    measurement: Mapping[str, Any],
    *,
    stem: str = "evaluation",
) -> dict[str, Path]:
    """Write the per-class / per-camera / FN documents for one measurement.

    A skipped measurement writes a file saying so. The alternative — no file —
    is indistinguishable from a report that was never attempted.
    """
    reports = paths.evaluation / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    paths.diagnostics.mkdir(parents=True, exist_ok=True)
    fn_dir = paths.diagnostics / "false_negatives"
    fn_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    if measurement.get("skipped"):
        target = reports / f"{stem}.json"
        _write_json(
            target,
            {
                "skipped": True,
                "reason": measurement.get("reason", ""),
                "counts": dict(measurement.get("counts") or {}),
            },
        )
        written["evaluation"] = target
        return written

    camera: CameraReport = measurement["camera_report"]
    fn: FnReport = measurement["fn_report"]

    evaluation_target = reports / f"{stem}.json"
    _write_json(
        evaluation_target,
        {
            "name": measurement.get("name", "candidate"),
            "stage": camera.stage,
            "settings": dict(camera.settings),
            "counts": dict(measurement.get("counts") or {}),
            "overall": camera.overall.to_dict(),
            "per_class": camera.to_dict()["per_class"],
            "per_camera": camera.to_dict()["per_camera"],
            "worst_camera": camera.worst_camera_report(),
            "size_recall": dict(camera.size_recall),
            "size_counts": dict(camera.size_counts),
            "camera_metadata_available": camera.camera_metadata_available,
            "notes": list(camera.notes),
        },
    )
    written["evaluation"] = evaluation_target

    fn_target = fn_dir / "false_negatives.json"
    _write_json(fn_target, fn.to_dict())
    written["false_negatives"] = fn_target

    md_target = reports / f"{stem}.md"
    md_target.write_text(_render_evaluation(measurement), encoding="utf-8")
    written["evaluation_markdown"] = md_target

    fn_md = fn_dir / "false_negatives.md"
    fn_md.write_text(_render_false_negatives(fn), encoding="utf-8")
    written["false_negatives_markdown"] = fn_md

    confidence_target = paths.diagnostics / "confidence" / "confidence.json"
    confidence_target.parent.mkdir(parents=True, exist_ok=True)
    _write_json(
        confidence_target,
        {
            "stage": fn.stage,
            "settings": dict(fn.settings),
            "conf_threshold": fn.conf_threshold,
            "confidence_histograms": {
                key: dict(value) for key, value in fn.confidence_histograms.items()
            },
            "matched_iou_histogram": dict(fn.matched_iou_histogram),
            "recall_vs_confidence": [dict(row) for row in fn.recall_vs_confidence],
        },
    )
    written["confidence"] = confidence_target

    return written


def write_comparison(
    paths: RunPaths,
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    policy: Any = None,
) -> tuple[ComparisonReport, dict[str, Path]]:
    """Compare two measurements and persist the verdict.

    Both sides must be *measured*. A skipped side is refused by the comparison
    module (it would otherwise read as a zero) and the refusal is re-raised
    here so a run cannot quietly write an "accepted" verdict about a model that
    was never scored.
    """
    for side, label in ((baseline, "baseline"), (candidate, "candidate")):
        if side.get("skipped"):
            raise ValueError(
                f"cannot compare: the {label} measurement was skipped because "
                f"{side.get('reason') or 'no reason recorded'}"
            )
    report = compare_evaluations(
        baseline["payload"],
        candidate["payload"],
        policy=policy,
        baseline_name=str(baseline.get("name") or "baseline"),
        candidate_name=str(candidate.get("name") or "candidate"),
    )
    reports = paths.evaluation / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    target = reports / "comparison.json"
    _write_json(target, report.to_dict())
    md_target = reports / "comparison.md"
    md_target.write_text(_render_comparison(report), encoding="utf-8")
    return report, {"comparison": target, "comparison_markdown": md_target}


def write_holdout(
    paths: RunPaths,
    report: Any,
    *,
    renderer: Any = None,
) -> dict[str, Path]:
    """Persist a holdout report, if the caller produced one."""
    reports = paths.evaluation / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    target = reports / "holdout.json"
    _write_json(target, report.to_dict())
    written = {"holdout": target}
    if renderer is not None:
        md_target = reports / "holdout.md"
        md_target.write_text(renderer(report), encoding="utf-8")
        written["holdout_markdown"] = md_target
    return written


def write_population(paths: RunPaths, population: InferencePopulation) -> Path:
    """Record what was scored, so a report's denominators are auditable."""
    target = paths.diagnostics / "dataset" / "population.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_json(
        target,
        {
            "counts": population.counts(),
            "settings": dict(population.settings),
            "skipped": population.skipped,
            "reason": population.reason,
            "cameras": {
                camera: sum(1 for value in population.cameras.values() if value == camera)
                for camera in sorted({str(v) for v in population.cameras.values()})
            },
        },
    )
    return target


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _render_evaluation(measurement: Mapping[str, Any]) -> str:
    camera: CameraReport = measurement["camera_report"]
    fn: FnReport = measurement["fn_report"]
    settings = camera.settings
    lines = [
        f"# Evaluation: {measurement.get('name', 'candidate')}",
        "",
        f"Stage: `{camera.stage}`  ",
        f"Confidence: {settings.get('confidence')}  ",
        f"IoU: {settings.get('iou')}  ",
        f"imgsz: {settings.get('imgsz')}",
        "",
        "## Overall",
        "",
        "| precision | recall | mAP50 | mAP50-95 | GT | detections |",
        "|---|---|---|---|---|---|",
        "| {p:.4f} | {r:.4f} | {m:.4f} | {m95:.4f} | {gt} | {pred} |".format(
            p=camera.overall.precision,
            r=camera.overall.recall,
            m=camera.overall.map50,
            m95=camera.overall.map50_95,
            gt=camera.overall.total_gt,
            pred=camera.overall.total_pred,
        ),
        "",
        "## Per class",
        "",
        "| class | instances | precision | recall | mAP50 | mAP50-95 |",
        "|---|---|---|---|---|---|",
    ]
    for label, row in sorted(
        camera.to_dict()["per_class"].items(), key=lambda item: (item[1]["recall"], item[0])
    ):
        lines.append(
            f"| {label} | {row['total_gt']} | {row['precision']:.4f} | {row['recall']:.4f} | "
            f"{row['map50']:.4f} | {row['map50_95']:.4f} |"
        )
    lines += [
        "",
        "## Per camera",
        "",
        "| camera | GT | detections | precision | recall | mAP50 | recall vs overall |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in camera_table(camera):
        lines.append(
            f"| {row['camera']} | {row['gt']} | {row['pred']} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['map50']:.4f} | {row['recall_delta']:+.4f} |"
        )
    worst = camera.worst_camera_report()
    lines += ["", "## Worst camera", ""]
    if worst is None:
        lines.append("No camera metadata was available; see notes.")
    else:
        delta = worst.get("delta_vs_overall", {})
        lines.append(
            f"**{worst['camera']}** by {worst.get('criterion')}: "
            f"recall {worst['recall']:.4f} ({delta.get('recall', 0.0):+.4f} vs overall), "
            f"mAP50 {worst['map50']:.4f} ({delta.get('map50', 0.0):+.4f} vs overall)."
        )
    lines += ["", "## Size-stratified recall", "", "| bucket | recall | GT |", "|---|---|---|"]
    for bucket in ("small", "medium", "large"):
        if bucket in camera.size_recall:
            lines.append(
                f"| {bucket} | {camera.size_recall[bucket]:.4f} | "
                f"{camera.size_counts.get(bucket, 0)} |"
            )
    lines += ["", "## False negatives", "", "| category | count | share of GT |", "|---|---|---|"]
    for row in category_table(fn):
        lines.append(
            f"| {row['category']} | {row['count']} | {row['share_of_gt']:.4f} |"
        )
    notes = list(camera.notes) + list(fn.notes)
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- {note}" for note in notes]
    return "\n".join(lines).rstrip() + "\n"


def _render_false_negatives(fn: FnReport) -> str:
    lines = [
        "# False negatives",
        "",
        f"Stage: `{fn.stage}`  ",
        f"Confidence: {fn.conf_threshold}  ",
        f"IoU: {fn.iou_threshold}",
        "",
        f"GT: {fn.total_gt}  ",
        f"Detected: {fn.detected}  ",
        f"Recall: {fn.recall:.4f}  ",
        f"False positives: {fn.false_positives}",
        "",
        "## Categories",
        "",
        "| category | count | share of GT |",
        "|---|---|---|",
    ]
    for row in category_table(fn):
        lines.append(f"| {row['category']} | {row['count']} | {row['share_of_gt']:.4f} |")
    if fn.per_camera:
        lines += ["", "## Per camera", "", "| camera | GT | detected | recall |", "|---|---|---|---|"]
        for camera, row in sorted(fn.per_camera.items()):
            total_gt = int(row.get("total_gt", 0))
            detected = int(row.get("detected", 0))
            recall = detected / total_gt if total_gt else 0.0
            lines.append(f"| {camera} | {total_gt} | {detected} | {recall:.4f} |")
    if fn.worst_false_negatives:
        lines += [
            "",
            "## Worst false negatives",
            "",
            "| image | class | category | confidence | best IoU |",
            "|---|---|---|---|---|",
        ]
        for row in fn.worst_false_negatives[:25]:
            lines.append(
                f"| {row.get('image_id', '')} | {row.get('label', '')} | "
                f"{row.get('category', '')} | {float(row.get('best_confidence', 0.0)):.4f} | "
                f"{float(row.get('best_iou', 0.0)):.4f} |"
            )
    if fn.notes:
        lines += ["", "## Notes", ""]
        lines += [f"- {note}" for note in fn.notes]
    return "\n".join(lines).rstrip() + "\n"


def _render_comparison(report: ComparisonReport) -> str:
    lines = [
        f"# Comparison: {report.baseline_name} -> {report.candidate_name}",
        "",
        f"Verdict: **{report.verdict}**",
        "",
    ]
    if report.reasons:
        lines += ["## Reasons", ""] + [f"- {reason}" for reason in report.reasons] + [""]
    if report.tradeoffs:
        lines += ["## Tradeoffs", ""] + [f"- {item}" for item in report.tradeoffs] + [""]
    lines += [
        "## Overall",
        "",
        "| metric | baseline | candidate | delta |",
        "|---|---|---|---|",
    ]
    for delta in report.overall:
        lines.append(
            f"| {delta.name} | {delta.baseline:.4f} | {delta.candidate:.4f} | "
            f"{delta.delta:+.4f} |"
        )
    if report.per_camera:
        lines += [
            "",
            "## Per camera (recall delta)",
            "",
            "| camera | baseline | candidate | delta |",
            "|---|---|---|---|",
        ]
        for camera, deltas in sorted(report.per_camera.items()):
            for delta in deltas:
                if delta.name == "recall":
                    lines.append(
                        f"| {camera} | {delta.baseline:.4f} | {delta.candidate:.4f} | "
                        f"{delta.delta:+.4f} |"
                    )
    if report.worst_camera:
        lines += ["", "## Worst camera", "", f"```json\n{json.dumps(report.worst_camera, indent=2, default=str)}\n```"]
    if report.fn_categories:
        lines += ["", "## FN category deltas", "", "| category | delta |", "|---|---|"]
        for name, value in sorted(report.fn_categories.items()):
            lines.append(f"| {name} | {value:+.0f} |")
    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "evaluate_checkpoint",
    "measure",
    "write_comparison",
    "write_evaluation",
    "write_holdout",
    "write_population",
]
