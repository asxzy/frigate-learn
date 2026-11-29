"""Standard validation via Ultralytics' own ``DetectionValidator``.

Why wrap it instead of reimplementing
-------------------------------------
``DetectionValidator`` is the reference implementation of the metric Frigate's
deployment decision is expressed in (P, R, mAP50, mAP50-95 on the val split).
Reimplementing it would create a second opinion that drifts. What this wrapper
adds is *normalisation and honesty*:

* one flat payload with fixed keys, so a metric file is comparable across runs
  without the caller knowing Ultralytics' ``metrics/mAP50(B)`` spelling;
* ``stage`` recorded explicitly (``post_nms``: the validator scores what
  ``predict()`` would return, after confidence thresholding and NMS — the
  deployment-relevant population, and *not* what
  ``gt_matching.candidates_from_raw`` analyses);
* the exact ``EvaluationSettings`` that produced the numbers, because a P/R
  pair without its ``conf``/``iou``/``imgsz`` is not a measurement;
* a graceful ``{"skipped": True, ...}`` when the split is empty, matching the
  architecture's error-handling table (``val split empty`` → recorded as
  ``validation=skipped``), instead of a ``FileNotFoundError`` from deep inside
  Ultralytics;
* the caller's model is left exactly as it was found (mode restored), so
  calling this mid-training cannot silently leave a model in eval mode.

Per-class values come from the validator's own ``DetMetrics`` object, not from a
second pass, so a class figure can never disagree with the aggregate. Classes
the model cannot predict are reported with ``evaluated=False`` rather than being
dropped, so a missing class is visible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from ..compat import MISSING_ML_HINT
from ..interfaces import EvaluationSettings, Stage

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


def _require_ml() -> None:
    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(MISSING_ML_HINT) from exc


def _dataset_payload(dataset_yaml: Path) -> dict[str, Any]:
    return yaml.safe_load(Path(dataset_yaml).read_text(encoding="utf-8")) or {}


def _resolve_split_path(payload: Mapping[str, Any], dataset_yaml: Path, split: str) -> tuple[Path | None, str | None]:
    entry = payload.get(split)
    if entry is None:
        return None, f"dataset.yaml has no {split!r} key"
    if isinstance(entry, (list, tuple)):
        return None, f"{split!r} is an inline list; expand it to a directory or .txt first"
    root = payload.get("path")
    base = Path(root) if root else Path(dataset_yaml).parent
    if not base.is_absolute():
        base = (Path(dataset_yaml).parent / base).resolve()
    candidate = Path(str(entry))
    return (candidate if candidate.is_absolute() else base / candidate), None


def count_split_images(dataset_yaml: Path, split: str) -> tuple[int, str | None]:
    """Number of images the validator would score; ``0`` means "skip"."""
    payload = _dataset_payload(dataset_yaml)
    resolved, problem = _resolve_split_path(payload, dataset_yaml, split)
    if resolved is None:
        return 0, problem
    if resolved.is_file() and resolved.suffix.lower() == ".txt":
        lines = [
            line.strip()
            for line in resolved.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return len(lines), None
    if not resolved.exists():
        return 0, f"{split} path does not exist: {resolved}"
    if resolved.is_file():
        return 1, None
    return (
        sum(1 for p in resolved.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES),
        None,
    )


def dataset_names(dataset_yaml: Path) -> dict[int, str]:
    """Class index -> name from a dataset yaml, as Ultralytics stores it."""
    names = _dataset_payload(dataset_yaml).get("names") or {}
    if isinstance(names, Mapping):
        return {int(index): str(name) for index, name in names.items()}
    return {i: str(name) for i, name in enumerate(names)}


def _class_indices(settings: EvaluationSettings, dataset_yaml: Path) -> list[int] | None:
    if not settings.classes:
        return None
    names = dataset_names(dataset_yaml)
    lookup = {name: index for index, name in names.items()}
    missing = [name for name in settings.classes if name not in lookup]
    if missing:
        raise ValueError(
            f"EvaluationSettings.classes names not present in {dataset_yaml}: "
            f"{missing} (dataset classes: {sorted(names.values())})"
        )
    return [lookup[name] for name in settings.classes]


def _validator_args(
    dataset_yaml: Path,
    settings: EvaluationSettings,
    *,
    split: str,
    save_dir: Path | None,
) -> Any:
    from ultralytics.cfg import get_cfg

    overrides: dict[str, Any] = {
        "data": str(dataset_yaml),
        "imgsz": int(settings.imgsz),
        "conf": float(settings.confidence),
        "iou": float(settings.iou),
        "max_det": int(settings.max_det),
        "batch": 8,
        "device": settings.device or "cpu",
        "split": split,
        "task": "detect",
        "mode": "val",
        "plots": False,
        "save_json": False,
        "save_txt": False,
        "save_conf": False,
        "save_crop": False,
        "show": False,
        "verbose": False,
        "rect": False,
        "augment": False,
        "single_cls": False,
        "half": False,
        "workers": 0,
        "classes": _class_indices(settings, dataset_yaml),
    }
    if save_dir is not None:
        overrides["project"] = str(Path(save_dir).parent)
        overrides["name"] = Path(save_dir).name
        overrides["exist_ok"] = True
    return get_cfg(overrides=overrides)


def unwrap_model(model: Any) -> Any:
    """Accept a ``YOLO`` wrapper, a bare ``nn.Module`` or a weights path alike.

    Returns the object to hand to ``DetectionValidator``. A high-level wrapper
    (``YOLO``) is itself an ``nn.Module`` but its forward is not the detection
    graph, so it must be unwrapped to its ``DetectionModel``; a
    ``DetectionModel`` is an ``ultralytics`` ``BaseModel`` and must be passed
    through untouched. Attribute sniffing alone cannot tell them apart
    (``DetectionModel`` also has ``.model`` — its layer ``Sequential``), hence
    the explicit ``BaseModel`` check.
    """
    try:
        import torch.nn as nn
        from ultralytics.nn.tasks import BaseModel
    except ImportError:
        return model
    if isinstance(model, BaseModel):
        return model
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    if isinstance(model, nn.Module):
        return model
    return model


def mode_owner(model: Any) -> Any:
    """The ``nn.Module`` whose ``.train()``/``.training`` is the real mode flag.

    For a ``YOLO`` wrapper, ``.train()`` *starts training* — it is not the mode
    setter — so the mode must be read and restored on its inner model.
    """
    try:
        import torch.nn as nn
        from ultralytics.nn.tasks import BaseModel
    except ImportError:
        return None
    if isinstance(model, BaseModel):
        return model
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    if isinstance(model, nn.Module):
        return model
    return None


def _per_class(metrics: Any, names: Mapping[int, str]) -> dict[str, dict[str, Any]]:
    evaluated = [int(i) for i in getattr(metrics, "ap_class_index", [])]
    counts = getattr(metrics, "nt_per_class", None)
    out: dict[str, dict[str, Any]] = {}
    for index in sorted(names):
        name = str(names[index])
        if index in evaluated:
            precision, recall, map50, map50_95 = metrics.class_result(
                evaluated.index(index)
            )
        else:
            precision = recall = map50 = map50_95 = 0.0
        instances = 0
        if counts is not None and index < len(counts):
            instances = int(counts[index])
        out[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "map50": float(map50),
            "map50_95": float(map50_95),
            "instances": instances,
            "evaluated": index in evaluated,
        }
    return out


def validate(
    model: Any,
    *,
    dataset_yaml: Path,
    settings: EvaluationSettings | None = None,
    split: str = "val",
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Ultralytics validation and return a normalised payload.

    ``model`` may be a ``YOLO`` instance, a bare ``nn.Module`` (a
    ``DetectionModel``) or a path to a ``.pt`` file. The model's training mode
    is saved and restored; nothing else about it is modified (the validator
    works on a deep copy).

    Returns either the metrics payload or ``{"skipped": True, "reason": ...}``
    when the split has no images — an empty split is a normal state for a camera
    holdout, not an error.
    """
    settings = settings or EvaluationSettings()
    dataset_yaml = Path(dataset_yaml)
    base: dict[str, Any] = {
        "stage": Stage.POST_NMS.value,
        "split": split,
        "dataset_yaml": str(dataset_yaml),
        "settings": settings.to_dict(),
        "skipped": False,
    }
    if not dataset_yaml.is_file():
        return {**base, "skipped": True, "reason": f"dataset.yaml not found: {dataset_yaml}"}

    images, problem = count_split_images(dataset_yaml, split)
    if images == 0:
        return {
            **base,
            "skipped": True,
            "reason": problem or f"{split} split has no images",
        }

    _require_ml()
    from ultralytics.models.yolo.detect import DetectionValidator

    args = _validator_args(dataset_yaml, settings, split=split, save_dir=save_dir)
    target = unwrap_model(model)
    model_arg: Any = target
    if isinstance(target, (str, Path)):
        args.model = str(target)
        model_arg = None

    was_training = getattr(mode_owner(target), "training", None)
    try:
        validator = DetectionValidator(args=args)
        raw = validator(model=model_arg)
    finally:
        owner = mode_owner(target)
        if was_training is not None and owner is not None and hasattr(owner, "train"):
            owner.train(bool(was_training))

    raw = raw or {}
    metrics = getattr(validator, "metrics", None)
    names = (
        getattr(metrics, "names", None)
        or getattr(validator, "names", None)
        or dataset_names(dataset_yaml)
    )
    per_class = _per_class(metrics, names) if metrics is not None else {}

    def _metric(key: str) -> float:
        return float(raw.get(key, 0.0) or 0.0)

    payload: dict[str, Any] = {
        **base,
        "precision": _metric("metrics/precision(B)"),
        "recall": _metric("metrics/recall(B)"),
        "map50": _metric("metrics/mAP50(B)"),
        "map50_95": _metric("metrics/mAP50-95(B)"),
        "fitness": _metric("fitness"),
        "per_class": per_class,
        "images": int(images),
        "instances": int(sum(row["instances"] for row in per_class.values())),
        "speed_ms": {
            key: float(value)
            for key, value in (getattr(validator, "speed", {}) or {}).items()
        },
        "imgsz": int(getattr(args, "imgsz", settings.imgsz)),
        "max_det": int(getattr(args, "max_det", settings.max_det)),
        "conf_threshold": float(getattr(args, "conf", settings.confidence)),
        "iou_threshold": float(getattr(args, "iou", settings.iou)),
        "classes": list(settings.classes),
    }
    if save_dir is not None:
        payload["save_dir"] = str(save_dir)
    return payload


def per_class_table(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flat rows for a report table: one per class, worst recall first."""
    rows = []
    for label, row in (payload.get("per_class") or {}).items():
        rows.append({"label": label, **row})
    rows.sort(key=lambda row: (row["recall"], row["label"]))
    return rows


__all__ = [
    "IMAGE_SUFFIXES",
    "count_split_images",
    "dataset_names",
    "per_class_table",
    "unwrap_model",
    "validate",
]
