"""Ultralytics training wrapper (Phase 7).

Thin, deliberate wrapper: ``train`` builds one candidate on a built dataset
version. torch / ultralytics are only imported when actually training, so a
collection-only install (or the test suite) never needs them. ``dry_run``
produces a credible placeholder run directory for smoke tests and empty-machine
dry marks.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..config import AppConfig
from ..db import Database
from ..logutil import error, info, warning
from .candidates import resolve
from .device import resolve_device

# ``training.augment`` keys forwarded to ultralytics, with the value types each
# one takes. The allowlist is deliberate: a typo in YAML should warn, not
# silently train with ultralytics' own default.
AUGMENT_KEYS: dict[str, type] = {
    "degrees": float,
    "scale": float,
    "translate": float,
    "shear": float,
    "perspective": float,
    "flipud": float,
    "fliplr": float,
    "bgr": float,
    "hsv_h": float,
    "hsv_s": float,
    "hsv_v": float,
    "mosaic": float,
    "mixup": float,
    "cutmix": float,
    "copy_paste": float,
    "erasing": float,
    "auto_augment": str,
    "close_mosaic": int,
    "weight_decay": float,
    "warmup_epochs": float,
    "multi_scale": float,
    "rect": bool,
    "cache": bool,
}

# Accepted by the ultralytics config schema but inert for detection training in
# 8.4.x: CopyPaste returns early when ``instances.segments`` is empty, and
# erasing/auto_augment only run on the classification path. Setting them looks
# like it changed the recipe; it did not.
AUGMENT_NO_OPS = ("copy_paste", "erasing", "auto_augment")


def _augment_overrides(config: AppConfig) -> dict:
    """Validate ``training.augment`` and return ultralytics kwargs."""
    out: dict = {}
    for key, value in (config.training.augment or {}).items():
        expected = AUGMENT_KEYS.get(key)
        if expected is None:
            warning("ignoring unknown training.augment key", key=key)
            continue
        if key in AUGMENT_NO_OPS:
            warning(
                "training.augment key is a no-op for detection",
                key=key,
                hint="use mixup/cutmix (or mined background negatives) instead",
            )
            continue
        if expected is bool:
            out[key] = bool(value)
        elif expected is str:
            out[key] = str(value)
        else:
            try:
                out[key] = expected(value)
            except (TypeError, ValueError):
                warning("ignoring non-numeric training.augment value", key=key, value=repr(value))
    return out


@dataclass
class TrainResult:
    model_name: str
    dataset_version: str
    output_dir: Path
    weights_path: Path | None
    metrics: dict = field(default_factory=dict)
    dry_run: bool = False
    degenerate_preflight: dict | None = None


def evaluate_on_golden(config: AppConfig, weights: str, *, name: str) -> dict | None:
    golden_dir = config.golden_dir() / config.evaluation.golden_dataset
    if not golden_dir.is_dir():
        return None
    try:
        from ..evaluation.backends import UltralyticsBackend
        from ..evaluation.benchmark import (
            BenchmarkConfig,
            benchmark_candidate,
            golden_to_examples,
        )
        from ..evaluation.golden import GoldenDataset
    except ImportError:
        return None

    golden = GoldenDataset.load(golden_dir)
    examples = golden_to_examples(golden, config.classes)
    if not examples:
        return None
    backend = UltralyticsBackend(
        weights, imgsz=config.training.image_size, name=name
    )
    result = benchmark_candidate(
        backend,
        examples,
        version=config.evaluation.golden_dataset,
        kind="golden",
        config=BenchmarkConfig(classes=list(config.classes)),
    )
    return {
        "name": result.name,
        "map50": result.map50,
        "recall": result.metrics.recall,
        "latency_ms": result.latency_ms,
    }


def _write_before_after(
    config: AppConfig,
    before_weights: str,
    after_weights: str,
    run_dir: Path,
    *,
    name: str,
) -> bool:
    before = evaluate_on_golden(config, before_weights, name=f"{name}-before")
    after = evaluate_on_golden(config, after_weights, name=name)
    if before is None or after is None:
        return False
    payload = {
        "before": before,
        "after": after,
        "delta": {
            "map50": round(after["map50"] - before["map50"], 4),
            "recall": round(after["recall"] - before["recall"], 4),
        },
    }
    (run_dir / "before_after.json").write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    info(
        "before/after on golden",
        before=f"{before['map50']:.3f}",
        after=f"{after['map50']:.3f}",
        delta=f"{payload['delta']['map50']:+.3f}",
    )
    return True


def _safe_before_after(
    config: AppConfig,
    before_weights: str,
    after_weights: str,
    run_dir: Path,
    *,
    name: str,
) -> bool:
    try:
        return _write_before_after(config, before_weights, after_weights, run_dir, name=name)
    except Exception as exc:
        error("before/after golden skipped", reason=str(exc))
        return False


# Below this, BatchNorm running statistics are estimated from too few images per
# step to be stable, and the drift shows up as detections on featureless inputs.
MIN_BATCH_FOR_GATE = 8
SMALL_BATCH_EPOCH_SCALE = 2.0


def _warn_small_batch(batch: int, epochs: int) -> None:
    """Warn when the step size is too small to trust BatchNorm statistics.

    A batch-4 run (``--low-resource``) produced the only model in the ledger that
    fired on the uniform solids — flat dark, mid grey and pure white — which
    every batch-16 run scores clean. The solids are byte-identical in every
    dataset version, so it is a property of the optimisation, not the data:
    normalisation statistics from four images per step are noisy enough that a
    featureless tensor lands in a region the model calls an object.
    """
    if batch >= MIN_BATCH_FOR_GATE:
        return
    suggested = round(epochs * SMALL_BATCH_EPOCH_SCALE)
    warning(
        "small batch size: BatchNorm statistics may be unstable",
        batch=batch,
        min_recommended=MIN_BATCH_FOR_GATE,
        epochs=epochs,
        epochs_suggested=suggested,
        note="a batch-4 run is not comparable with batch-16 gate results",
    )


def degenerate_preflight(config: AppConfig, weights: Path, *, name: str) -> dict | None:
    """Score the uniform solids right after training, before the full gate.

    The solids are the cheapest possible smoke test: they are generated from
    constants, contain nothing by construction, and any detection on them is a
    defect that no golden or background number reveals. Running it here means a
    broken optimisation shows up in minutes instead of after a full benchmark
    pass, and the numbers are written into the run's metrics for the record.

    Returns ``None`` when the ML stack is unavailable.
    """
    try:
        from ..evaluation.backends import UltralyticsBackend
        from ..evaluation.degenerate import default_probes, evaluate_degenerate
    except ImportError:
        return None
    try:
        root = config.resolve(config.data.root, "degenerate")
        probes = default_probes(root, config.training.image_size)
        backend = UltralyticsBackend(
            str(weights),
            imgsz=config.training.image_size,
            device=config.training.device,
            name=name,
        )
        metrics = evaluate_degenerate(backend, probes)
    except Exception as exc:
        error("degenerate preflight skipped", reason=str(exc))
        return None
    payload = {
        "total_detections": metrics.total_detections,
        "per_class": dict(metrics.per_class),
        "max_conf": {k: round(v, 4) for k, v in metrics.max_conf.items()},
    }
    if metrics.total_detections:
        warning(
            "degenerate preflight FIRES on featureless inputs",
            model=name,
            detections=metrics.total_detections,
            per_class=metrics.per_class,
            max_conf=payload["max_conf"],
        )
    else:
        info("degenerate preflight clean", model=name, probes=metrics.images)
    return payload


class _UltralyticsLogForwarder(logging.Handler):
    """Re-emit ultralytics records through the ``frigate_learn`` logger so the
    webapp job tail (which only sees that logger) shows live training output."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record) -> None:
        try:
            line = self.format(record).strip()
            if line:
                for part in line.splitlines():
                    info(f"[ultralytics] {part.strip()}")
        except Exception:
            pass


def _epoch_progress_callback(trainer) -> None:
    try:
        metrics = dict(getattr(trainer, "metrics", None) or {})
        kw: dict = {
            "epoch": int(getattr(trainer, "epoch", -1)) + 1,
            "epochs": int(getattr(trainer, "epochs", 0) or 0),
        }
        for label, key in (
            ("mAP50", "mAP50(B)"),
            ("recall", "R"),
            ("precision", "P"),
            ("loss", "train/box_loss"),
        ):
            value = metrics.get(key)
            if value is not None:
                kw[label] = round(float(value), 4)
        info("train epoch", **kw)
    except Exception:
        pass


def _attach_ultralytics_bridge(logger_name: str = "ultralytics"):
    """Route the ultralytics logger through ours for the duration of training."""
    forwarder = _UltralyticsLogForwarder()
    target = logging.getLogger(logger_name)
    previous = {
        "level": target.level,
        "handlers": list(target.handlers),
    }
    if target.level == logging.NOTSET or target.level > logging.INFO:
        target.setLevel(logging.INFO)
    for handler in list(target.handlers):
        target.removeHandler(handler)
    target.addHandler(forwarder)
    return target, forwarder, previous


def _forward_only(target, forwarder) -> None:
    for handler in list(target.handlers):
        if handler is not forwarder:
            target.removeHandler(handler)


def _attach_epoch_callback(likely_trainer, callback) -> None:
    add_callback = getattr(likely_trainer, "add_callback", None)
    if callable(add_callback):
        try:
            add_callback("on_fit_epoch_end", callback)
        except (TypeError, AttributeError):
            pass


def _detach_ultralytics_bridge(target, forwarder, previous) -> None:
    try:
        target.removeHandler(forwarder)
        target.setLevel(previous["level"])
        for handler in previous["handlers"]:
            if handler not in target.handlers:
                target.addHandler(handler)
    except Exception:
        pass


class Trainer:
    def __init__(self, config: AppConfig, db: Database) -> None:
        self.config = config
        self.db = db

    def train(
        self,
        model_name: str,
        dataset_version: str,
        *,
        epochs: int | None = None,
        imgsz: int | None = None,
        batch: int | None = None,
        device: str | None = None,
        freeze: int | None = None,
        seed: int | None = None,
        dry_run: bool = False,
        tag: str | None = None,
        low_resource: bool = False,
    ) -> TrainResult:
        cfg = self.config.training
        candidate = resolve(model_name)

        dataset_dir = self.config.datasets_dir() / dataset_version
        dataset_yaml = dataset_dir / "dataset.yaml"
        if not dataset_yaml.is_file():
            raise FileNotFoundError(
                f"dataset version {dataset_version!r} missing dataset.yaml at {dataset_yaml}"
            )

        project_dir = cfg.project
        if project_dir:
            project = Path(project_dir)
        else:
            project = self.config.resolve(self.config.data.root, "training")
        name = f"{model_name}-{tag or dataset_version}"
        run_dir = project / name
        run_dir.mkdir(parents=True, exist_ok=True)

        seed = seed or cfg.seed
        epochs = epochs or cfg.epochs
        imgsz = imgsz or cfg.image_size
        batch = batch or cfg.batch
        requested_device = device or cfg.device
        freeze = freeze if freeze is not None else cfg.freeze
        augment = _augment_overrides(self.config)

        info(
            "training launch",
            model=model_name,
            dataset=dataset_version,
            epochs=epochs,
            imgsz=imgsz,
            dry_run=dry_run,
            augment=len(augment) or None,
        )

        if dry_run:
            return self._dry_run_result(candidate.weights, dataset_version, run_dir, tag=tag)

        device = resolve_device(requested_device)
        info(
            "training device",
            device=device or "ultralytics-default",
            requested=requested_device or "auto",
            low_resource=low_resource,
        )
        if low_resource:
            import torch

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            augment["workers"] = 0
        _warn_small_batch(batch, epochs)

        bridge = None
        preflight: dict | None = None
        try:
            bridge = _attach_ultralytics_bridge()
            if cfg.label_space == "coco80":
                from .masked import MaskedDetectionTrainer

                trainable = self.config.trainable_class_mask()
                overrides: dict = {
                    "model": str(candidate.weights),
                    "data": str(dataset_yaml),
                    "epochs": epochs,
                    "imgsz": imgsz,
                    "batch": batch,
                    "project": str(project),
                    "name": name,
                    "exist_ok": True,
                    "seed": seed,
                    **augment,
                }
                if device is not None:
                    overrides["device"] = device
                if freeze is not None:
                    overrides["freeze"] = freeze
                if cfg.lr0 is not None:
                    overrides["lr0"] = cfg.lr0
                if cfg.lrf is not None:
                    overrides["lrf"] = cfg.lrf
                trainer = MaskedDetectionTrainer(
                    overrides=overrides, trainable=trainable
                )
                _attach_epoch_callback(trainer, _epoch_progress_callback)
                _forward_only(*bridge[:2])
                trainer.train()
                best = Path(trainer.best)
                metrics = dict(trainer.metrics or {})
            else:
                from ultralytics import YOLO

                model = YOLO(candidate.weights)
                _attach_epoch_callback(model, _epoch_progress_callback)
                _forward_only(*bridge[:2])
                kwargs: dict = {
                    "seed": seed,
                    **augment,
                }
                if device is not None:
                    kwargs["device"] = device
                if freeze is not None:
                    kwargs["freeze"] = freeze
                results = model.train(
                    data=str(dataset_yaml),
                    epochs=epochs,
                    imgsz=imgsz,
                    batch=batch,
                    project=str(project),
                    name=name,
                    exist_ok=True,
                    **kwargs,
                )
                best = Path(getattr(results, "save_dir", run_dir)) / "weights" / "best.pt"
                metrics = dict(getattr(results, "results_dict", {}) or {})
            if best.exists():
                _safe_before_after(
                    self.config, str(candidate.weights), str(best), run_dir, name=name
                )
                preflight = degenerate_preflight(self.config, best, name=model_name)
        except ImportError as exc:  # pragma: no cover - guarded by CLI precheck
            raise RuntimeError(
                "ultralytics/torch not installed; install the 'ml' extra on the "
                "training machine (pip install -e '.[ml]')"
            ) from exc
        finally:
            if bridge is not None:
                _detach_ultralytics_bridge(*bridge)

        info("training finished", model=model_name, best=str(best) if best.exists() else "n/a")
        return TrainResult(
            model_name=model_name,
            dataset_version=dataset_version,
            output_dir=run_dir,
            weights_path=best if best.exists() else None,
            metrics=metrics,
            dry_run=False,
            degenerate_preflight=preflight,
        )

    @staticmethod
    def _dry_run_result(weights: str, dataset_version: str, run_dir: Path, tag: str | None) -> TrainResult:
        payload = {
            "dry_run": True,
            "model": weights,
            "dataset_version": dataset_version,
            "epochs": None,
            "metrics": {},
            "note": "dry run: no training executed; install the 'ml' extra to train",
        }
        (run_dir / "results.json").write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        return TrainResult(
            model_name=weights,
            dataset_version=dataset_version,
            output_dir=run_dir,
            weights_path=None,
            metrics={},
            dry_run=True,
        )


__all__ = [
    "MIN_BATCH_FOR_GATE",
    "TrainResult",
    "Trainer",
    "_write_before_after",
    "degenerate_preflight",
    "evaluate_on_golden",
]