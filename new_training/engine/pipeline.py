"""Pipeline steps the CLI calls: real training, validation-only, final evaluation.

``new_training/pipeline.py`` is the thin front door (dry run, ``results.json``,
the ``TrainResult`` contract). This module holds the steps that actually need
torch, imported lazily so ``train-v2 --dry-run`` keeps working on a
collection-only install.

Three entry points, each returning the same :class:`TrainResult` shape so the CLI
does not branch:

``train_run``
    Full training. Delegates to :class:`new_training.engine.trainer.Trainer`.

``validate_run``
    Measure an existing checkpoint without training. This is the "how good is
    the model I already have" command, and it refuses to invent a number: a
    missing checkpoint or an empty val split is reported as such.

``evaluate_run``
    Score a run against the original checkpoint it started from and write
    ``before_after.json`` in the schema the webapp reads. Both halves are
    measured with the *same* settings, because a delta between two different
    confidence thresholds is not a delta.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from ..config import TrainingConfig
from ..interfaces import RunPaths, RunStatus
from ..logging.artifacts import update_run_status, write_before_after


class MeasurementError(RuntimeError):
    """A comparison was asked for between values that were never measured.

    Separate from the training errors because the run itself is fine: it is the
    *report* that would be a lie. The message always names which half was missing
    and why, so an operator can re-measure rather than read a fabricated delta.
    """


def _result(
    config: TrainingConfig,
    *,
    weights_path: Path | None,
    metrics: dict[str, Any],
    output_dir: Path | None = None,
) -> Any:
    from ..pipeline import TrainResult

    return TrainResult(
        model_name=config.model,
        dataset_version=config.dataset_version,
        output_dir=output_dir or config.run_dir,
        weights_path=weights_path,
        metrics=metrics,
        dry_run=False,
    )


def train_run(
    config: TrainingConfig,
    *,
    dataset_yaml: Mapping[str, Any] | None = None,
    resume: Path | None = None,
    evaluate: bool = False,
    holdout_cameras: Sequence[str] | None = None,
) -> Any:
    """Train from scratch (or resume), optionally scoring the result."""
    from .trainer import Trainer

    sidecar = resolve_resume_path(resume, config)
    trainer = Trainer(
        config,
        dataset_yaml=dataset_yaml,
        resume=sidecar,
        evaluate=evaluate,
        holdout_cameras=holdout_cameras,
    )
    outcome = trainer.fit()
    metrics: dict[str, Any] = {
        "best_fitness": outcome.best_fitness,
        "best_epoch": int(outcome.state.best_epoch),
        "epochs_run": len(outcome.history),
        "results_csv": str(outcome.paths.root / "results.csv"),
        "manifest": str(outcome.paths.root / "manifest.json"),
    }
    if outcome.best_metrics:
        metrics["best_metrics"] = dict(outcome.best_metrics)
    if outcome.validation:
        metrics["final_validation"] = dict(outcome.validation)

    if evaluate:
        baseline = _measure_original(config)
        after = _measure_checkpoint(config, outcome.best_weights)
        write_before_after(outcome.paths, baseline, after)
        metrics["before_after"] = {
            "before": baseline,
            "after": after,
            "delta": {
                "map50": round(after["map50"] - baseline["map50"], 4),
                "recall": round(after["recall"] - baseline["recall"], 4),
            },
        }
        comparison = _compare_original_to_student(config, outcome.paths, outcome.best_weights)
        if comparison is not None:
            metrics["comparison"] = comparison

    return _result(config, weights_path=outcome.best_weights, metrics=metrics)


def resolve_resume_path(resume: Path | str | None, config: TrainingConfig) -> Path | None:
    """Turn a ``--resume`` value into the resume sidecar that actually exists.

    The CLI documents ``--resume DIRECTORY`` (``click.Path(file_okay=False)``) and
    the run directory is what an operator naturally has in hand, but the trainer
    needs the sidecar file inside it. Accepting both is not laxity: the two are
    the same thing expressed at different levels, and forcing the operator to
    append ``checkpoints/resume_state.pt`` by hand is how a resume silently
    becomes a fresh run after a typo.

    ``None`` stays ``None`` (a fresh run). A path that exists as given is used as
    given, so a sidecar moved out of a run directory still works. A directory
    resolves to its sidecar. Anything else raises with the paths that were tried,
    because "checkpoint X does not exist" after a valid-looking invocation is not
    an actionable message.
    """
    if resume is None:
        return None
    given = Path(resume).expanduser()
    from .trainer import RESUME_FILE

    candidates = [given]
    if given.is_dir():
        candidates = [given / "checkpoints" / RESUME_FILE, given / RESUME_FILE]
    elif not given.is_file():
        candidates = [given, given / "checkpoints" / RESUME_FILE]
        if given.name == RESUME_FILE:
            candidates.append(given.parent / "checkpoints" / RESUME_FILE)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"no resume state found for --resume {given} (tried: {tried}). Pass a run "
        f"directory containing checkpoints/{RESUME_FILE}, or the sidecar itself."
    )


def _run_checkpoint(config: TrainingConfig) -> str | None:
    """This run directory's ``weights/best.pt``, if a training run left one."""
    from ..interfaces import RunPaths

    best = RunPaths.under(Path(config.run_dir)).weights / "best.pt"
    return str(best) if best.is_file() else None


def validate_run(
    config: TrainingConfig,
    *,
    weights: str | None = None,
    holdout_cameras: Sequence[str] | None = None,
) -> Any:
    """Validate an existing checkpoint without training.

    Precedence is explicit ``--weights``, then this run directory's own
    ``weights/best.pt``, then the config's starting weights. The middle step is
    the one that matters: ``--validate-only`` is normally asked right after a
    training run, and validating the *pretrained* checkpoint while the operator
    believes they are looking at their own model would produce a plausible report
    about the wrong network.
    """
    from ..evaluation.validator import validate

    target = weights or _run_checkpoint(config) or config.weights
    if target is None:
        raise ValueError(
            "validate-only needs a checkpoint: pass --weights or set "
            "training.model to a candidate with resolvable weights"
        )
    paths = RunPaths.under(Path(config.run_dir)).create()
    payload = validate(
        str(target),
        dataset_yaml=Path(config.dataset_yaml),
        settings=config.evaluation,
        split="val",
        save_dir=paths.evaluation / "validation",
    )
    update_run_status(paths, RunStatus.COMPLETED)
    metrics = {
        "checkpoint": str(target),
        "skipped": bool(payload.get("skipped")),
        "validation": dict(payload),
    }
    if not payload.get("skipped"):
        metrics["reports"] = _write_validation_reports(config, paths, Path(target))
    return _result(config, weights_path=Path(target), metrics=metrics, output_dir=paths.root)


def _write_validation_reports(
    config: TrainingConfig,
    paths: RunPaths,
    checkpoint: Path,
) -> dict[str, str]:
    """Write the per-camera / per-class / FN set for ``--validate-only``.

    Without this, the "how good is the model I already have" command produced
    the same four aggregate numbers as ``--evaluate`` and none of the evidence
    that makes them actionable. A skipped validation has already been reported
    as skipped by the caller, so this only runs on a real measurement.
    """
    from ..data.metadata import build_sample_index
    from ..evaluation.reports import evaluate_checkpoint
    from ..evaluation.validator import dataset_names

    dataset_yaml = Path(config.dataset_yaml)
    index = build_sample_index(dataset_yaml.parent)
    samples = index.by_split("val")
    if not samples:
        return {}
    measurement = evaluate_checkpoint(
        paths,
        checkpoint,
        samples,
        names=dataset_names(dataset_yaml),
        settings=config.evaluation,
        name="candidate",
        dataset=config.dataset_version,
    )
    return dict(measurement.get("written") or {})


def _segment(name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Project a validation payload onto the four ``before_after.json`` keys.

    A skipped validation is refused rather than projected onto zeros. The
    projection made an unmeasurable baseline indistinguishable from a real one:
    ``{"skipped": True}`` became ``map50: 0.0``, ``write_before_after`` then
    subtracted it, and the artifact the webapp reads reported a maximal gain
    (measured: a fake ``+0.42`` mAP50 from a validation that never ran — EXP-025).
    A zero-metric run and a failed-measurement run must not look the same.
    """
    if payload.get("skipped"):
        reason = payload.get("reason") or "no reason recorded"
        raise MeasurementError(
            f"cannot report the {name} measurement: validation was skipped because "
            f"{reason}. Writing 0.0 here would produce a delta indistinguishable "
            "from a real change."
        )
    return {
        "name": name,
        "map50": float(payload.get("map50", 0.0) or 0.0),
        "recall": float(payload.get("recall", 0.0) or 0.0),
        "latency_ms": _latency(payload),
    }


def _latency(payload: Mapping[str, Any]) -> float:
    speed = payload.get("speed_ms") or {}
    values = [float(value) for value in speed.values() if isinstance(value, (int, float))]
    return float(sum(values)) if values else 0.0


def _compare_original_to_student(
    config: TrainingConfig,
    paths: RunPaths,
    checkpoint: Path | None,
) -> dict[str, Any] | None:
    """Per-camera / per-class / FN comparison of the original against the student.

    ``before_after.json`` reports four aggregate numbers. It cannot show that a
    student gained two points of global mAP50 by losing eight points of recall
    on the camera that matters, which is the regression this pipeline exists to
    catch. Both halves are scored over the *same* validation samples with the
    *same* settings: a delta between two different populations is not a delta,
    and ``comparison`` refuses that pairing rather than averaging it away.

    Returns ``None`` when either checkpoint is unavailable; the aggregate
    ``before_after.json`` already reports that state and a comparison document
    built on a missing half would be the fabrication EXP-025 was about.
    """
    from ..data.metadata import build_sample_index
    from ..evaluation.reports import evaluate_checkpoint, write_comparison
    from ..evaluation.validator import dataset_names

    original = config.weights
    if not original or checkpoint is None:
        return None

    dataset_dir = Path(config.dataset_yaml).parent
    index = build_sample_index(dataset_dir)
    samples = index.by_split("val")
    if not samples:
        return None
    names = dataset_names(Path(config.dataset_yaml))

    baseline = evaluate_checkpoint(
        paths,
        original,
        samples,
        names=names,
        settings=config.evaluation,
        name="original",
        dataset=config.dataset_version,
    )
    student = evaluate_checkpoint(
        paths,
        checkpoint,
        samples,
        names=names,
        settings=config.evaluation,
        name="student",
        dataset=config.dataset_version,
    )
    if baseline.get("skipped") or student.get("skipped"):
        return None
    report, written = write_comparison(paths, baseline, student)
    return {
        "verdict": report.verdict,
        "accepted": report.accepted,
        "reasons": list(report.reasons),
        "overall": [delta.to_dict() for delta in report.overall],
        "worst_camera": dict(report.worst_camera),
        "files": {key: str(path) for key, path in written.items()},
    }


def _measure_original(config: TrainingConfig) -> dict[str, Any]:
    return _segment("original", _validate_checkpoint(config, config.weights))


def _measure_checkpoint(config: TrainingConfig, checkpoint: Path | None) -> dict[str, Any]:
    if checkpoint is None:
        return _segment("student", {})
    return _segment("student", _validate_checkpoint(config, str(checkpoint)))


def _validate_checkpoint(config: TrainingConfig, target: str | None) -> dict[str, Any]:
    from ..evaluation.validator import validate

    if not target:
        return {"skipped": True, "reason": "no checkpoint to measure"}
    return validate(
        str(target),
        dataset_yaml=Path(config.dataset_yaml),
        settings=config.evaluation,
        split="val",
    )


__all__ = ["MeasurementError", "resolve_resume_path", "train_run", "validate_run"]
