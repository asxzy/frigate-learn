"""Run orchestration: config -> data -> model -> train -> evaluate -> artifacts.

This module is the single entry point ``new_training/train.py`` calls. It owns
*sequencing and failure handling*, not the mechanics: each step delegates to the
module that owns it, so the pipeline reads as the run's table of contents.

Two behaviours are deliberate and worth stating up front:

* **Dry run is the default and is genuinely cheap.** It resolves the
  configuration, validates the dataset, writes ``results.json`` and exits
  *before* importing torch. That is what makes ``train-v2`` usable as a
  configuration check on a machine without the ``ml`` extra, matching the legacy
  command's behaviour.
* **A failure leaves evidence, never a half-written artifact.** ``run.json`` is
  moved to ``failed`` with the exception text, and the exception propagates so
  the CLI can report it. Checkpoint writes are atomic (``engine/checkpoint.py``),
  so a crash mid-run cannot produce a loadable-but-wrong ``best.pt``.

The pipeline never imports ``frigate_learn.training`` (decision D-001). Shared,
non-training modules are listed in ``new_training.SHARED_DEPENDENCIES``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .config import TrainingConfig, resolve_training_config
from .interfaces import RunPaths, RunStatus


@dataclass
class TrainResult:
    """Mirror of the legacy ``TrainResult`` so call sites can switch unchanged."""

    model_name: str
    dataset_version: str
    output_dir: Path
    weights_path: Path | None
    metrics: dict[str, Any]
    dry_run: bool

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def _dataset_yaml_payload(dataset_yaml: Path) -> dict[str, Any]:
    import yaml

    return dict(yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {})


def _dry_run_payload(config: TrainingConfig, dataset_yaml: dict[str, Any]) -> dict[str, Any]:
    return {
        "dry_run": True,
        "model": config.model,
        "dataset_version": config.dataset_version,
        "dataset_yaml": str(config.dataset_yaml),
        "run_dir": str(config.run_dir),
        "epochs": config.epochs,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "seed": config.seed,
        "device": config.device,
        "freeze": config.freeze,
        "label_space": config.label_space,
        "classes": list(config.classes),
        "model_classes": list(config.model_classes),
        "weights": config.weights,
        "augment": dict(config.augment),
        "dataset_names": dataset_yaml.get("names"),
        "new_training": {
            "sampling": config.new.sampling.__dict__,
            "replay": config.new.replay.__dict__,
            "distillation": config.new.distillation.__dict__,
            "l2_sp": config.new.l2_sp.__dict__,
            "fn_auxiliary": config.new.fn_auxiliary.__dict__,
            "class_support": config.new.class_support.__dict__,
            "optimizer": config.new.optimizer.__dict__,
            "scheduler": config.new.scheduler.__dict__,
            "grad_accum": config.new.grad_accum,
            "amp": config.new.amp,
            "ema": config.new.ema,
            "early_stopping": config.new.early_stopping.__dict__,
            "checkpointing": config.new.checkpointing.__dict__,
        },
        "evaluation": config.evaluation.to_dict(),
    }


def _load_new_training_overlay(config_path: Path | None) -> dict[str, Any] | None:
    """Read the optional ``new_training:`` block from the YAML file.

    Read directly from the file rather than through ``AppConfig`` on purpose:
    the legacy config schema is frozen and this pipeline may not add fields to
    it (``frigate_learn/config.py`` is untouched). A missing block, or a missing
    file, is not an error — the pipeline's own defaults apply.
    """
    if config_path is None:
        return None
    path = Path(config_path).expanduser()
    if not path.is_file():
        return None
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    block = raw.get("new_training")
    return dict(block) if isinstance(block, dict) else None


def _resolve_config(
    app: Any,
    *,
    config_path: Path | None = None,
    model: str,
    dataset_version: str,
    epochs: int | None,
    imgsz: int | None,
    batch: int | None,
    device: str | None,
    freeze: int | None,
    dry_run: bool,
    tag: str | None,
    weights: str | None,
) -> TrainingConfig:
    overlay = _load_new_training_overlay(config_path)
    return resolve_training_config(
        app,
        model=model,
        dataset_version=dataset_version,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        freeze=freeze,
        dry_run=dry_run,
        tag=tag,
        weights=weights,
        new_training_raw=overlay,
    )


def run(
    app: Any,
    *,
    config_path: Path | None = None,
    model: str,
    dataset_version: str,
    epochs: int | None = None,
    imgsz: int | None = None,
    batch: int | None = None,
    device: str | None = None,
    freeze: int | None = None,
    dry_run: bool = True,
    tag: str | None = None,
    resume: Path | None = None,
    validate_only: bool = False,
    weights: str | None = None,
    evaluate: bool = False,
    holdout_cameras: Sequence[str] | None = None,
) -> TrainResult:
    """Execute one run. See the module docstring for the two guarantees."""
    config = _resolve_config(
        app,
        config_path=config_path,
        model=model,
        dataset_version=dataset_version,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        freeze=freeze,
        dry_run=dry_run,
        tag=tag,
        weights=weights,
    )
    dataset_yaml = _dataset_yaml_payload(config.dataset_yaml)

    if validate_only:
        from .engine.pipeline import validate_run

        return validate_run(config, weights=weights, holdout_cameras=holdout_cameras)

    if dry_run:
        payload = _dry_run_payload(config, dataset_yaml)
        target = _write_json(config.run_dir / "results.json", payload)
        return TrainResult(
            model_name=config.model,
            dataset_version=config.dataset_version,
            output_dir=config.run_dir,
            weights_path=None,
            metrics={"dry_run": True, "results_json": str(target)},
            dry_run=True,
        )

    from .engine.pipeline import train_run

    return train_run(
        config,
        dataset_yaml=dataset_yaml,
        resume=resume,
        evaluate=evaluate,
        holdout_cameras=holdout_cameras,
    )


def prepare_run_paths(config: TrainingConfig) -> RunPaths:
    """Create the run tree without starting a run (used by dry run and tests)."""
    return RunPaths.under(config.run_dir).create()


def mark_failed(paths: RunPaths, error: BaseException | str) -> None:
    """Record a failure in ``run.json``; never raises over the original error."""
    from .logging.artifacts import update_run_status

    try:
        update_run_status(paths, RunStatus.FAILED, error=str(error))
    except Exception:
        pass


__all__ = [
    "TrainResult",
    "_load_new_training_overlay",
    "mark_failed",
    "prepare_run_paths",
    "run",
]
