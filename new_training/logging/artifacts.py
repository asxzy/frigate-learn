"""Run directory layout and atomic artifact writes.

The layout is the legacy one plus a richer tree beside it
(``01_architecture.md`` §7): ``weights/``, ``results.csv``, ``args.yaml`` and
``before_after.json`` stay exactly where every existing consumer expects them,
and the new directories are additive.

All small JSON/YAML writes are atomic (temp file in the same directory →
``fsync`` → ``os.replace`` → directory ``fsync``), because ``run.json`` is the
file a human reads to find out whether a crashed run finished: a half-written
``run.json`` would be worse than none.

Re-preparing an existing run directory is normal (that is what a resume is), so
``prepare_run`` never destroys state: it appends a ``run_start``/``resume``
event and keeps the original ``run_id``/``created_at``.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Mapping

import yaml

from ..interfaces import RunPaths, RunStatus
from .manifest import utc_now

BEFORE_AFTER_KEYS: tuple[str, ...] = ("before", "after", "delta")
SEGMENT_KEYS: tuple[str, ...] = ("name", "map50", "recall", "latency_ms")
"""The exact ``before_after.json`` contract read by
``webapp/queries._read_before_after``: ``{"before": {name, map50, recall,
latency_ms}, "after": {...}, "delta": {map50, recall}}``. Extra keys are
ignored by the consumer, missing ones blank the chart."""


def _fsync_dir(directory: Path) -> None:
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Write text atomically (temp in the same directory, fsync, replace)."""
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f".{final.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "w", encoding=encoding, newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, final)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    _fsync_dir(final.parent)
    return final


def atomic_write_json(path: str | Path, payload: Mapping[str, Any] | Any, *, indent: int = 2) -> Path:
    """``json.dumps`` with sorted keys (diffable) then :func:`atomic_write_text`."""
    text = json.dumps(payload, sort_keys=True, indent=indent, default=str) + "\n"
    return atomic_write_text(path, text)


def atomic_write_yaml(path: str | Path, payload: Mapping[str, Any]) -> Path:
    text = yaml.safe_dump(dict(payload), sort_keys=True, allow_unicode=True)
    return atomic_write_text(path, text)


def read_json(path: str | Path) -> dict[str, Any] | None:
    file = Path(path)
    if not file.is_file():
        return None
    try:
        payload = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _config_dict(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    if isinstance(config, Mapping):
        return dict(config)
    return {"value": config}


def prepare_run(
    root: str | Path,
    *,
    config: Any = None,
    resolved_config: Any = None,
    manifest: Mapping[str, Any] | None = None,
) -> RunPaths:
    """Create the full run tree and write ``run.json``/config/manifest.

    Re-preparing the same root is a resume: the existing ``run_id`` and
    ``created_at`` are kept, ``status`` returns to ``running``, ``resumed_at``
    is stamped and ``resume_count`` incremented. Nothing is truncated.
    """
    paths = RunPaths.under(Path(root)).create()
    run_file = paths.root / "run.json"
    existing = read_json(run_file) or {}
    now = utc_now()
    run_id = existing.get("run_id") or _run_id(config)
    payload: dict[str, Any] = {
        "run_id": run_id,
        "status": RunStatus.RUNNING.value,
        "created_at": existing.get("created_at") or now,
        "updated_at": now,
        "root": str(paths.root),
        "config_hash": _config_hash(config, resolved_config, manifest),
        "dataset_signature": (manifest or {}).get("dataset_signature"),
        "model": getattr(config, "model", None),
        "dataset_version": getattr(config, "dataset_version", None),
        "tag": getattr(config, "tag", None),
        "error": None,
        "resume_count": int(existing.get("resume_count") or 0) + (1 if existing else 0),
    }
    if existing:
        payload["resumed_at"] = now
        payload["previous_status"] = existing.get("status")
    else:
        payload["started_at"] = now
    atomic_write_json(run_file, payload)

    if config is not None:
        atomic_write_yaml(paths.root / "config.yaml", _config_dict(config))
    if resolved_config is not None:
        atomic_write_yaml(paths.root / "config_resolved.yaml", _config_dict(resolved_config))
    if manifest is not None:
        from .manifest import write_manifest

        write_manifest(paths, manifest)
    return paths


def _config_hash(config: Any, resolved_config: Any, manifest: Mapping[str, Any] | None) -> Any:
    if manifest and manifest.get("config_hash"):
        return manifest["config_hash"]
    for candidate in (resolved_config, config):
        if candidate is not None and hasattr(candidate, "config_hash"):
            try:
                return candidate.config_hash()
            except Exception:  # pragma: no cover - duck-typed stubs
                continue
    return None


def _run_id(config: Any) -> str:
    """Delegate to :func:`new_training.logging.manifest._run_id`.

    Single definition on purpose: ``run.json`` and ``manifest.json`` must agree on
    the run's identity, and two independent formatters had already drifted.
    """
    from .manifest import _run_id as _canonical_run_id

    return _canonical_run_id(config)


def update_run_status(
    paths: RunPaths,
    status: RunStatus | str,
    *,
    error: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Transition ``run.json`` atomically, preserving identity fields.

    Accepts the enum or its string value. ``error`` is cleared on a successful
    status change and kept on ``FAILED`` so a reader can see why.
    """
    run_file = Path(paths.root) / "run.json"
    payload = read_json(run_file) or {}
    value = status.value if isinstance(status, RunStatus) else str(status)
    now = utc_now()
    payload.setdefault("run_id", _run_id(None))
    payload.setdefault("created_at", now)
    payload["status"] = value
    payload["updated_at"] = now
    payload["root"] = str(paths.root)
    payload["error"] = error
    payload[f"{value}_at"] = now
    payload.update(fields)
    atomic_write_json(run_file, payload)
    return payload


def write_before_after(paths: RunPaths, before: Mapping[str, Any], after: Mapping[str, Any]) -> Path:
    """Write ``before_after.json`` in the exact legacy schema.

    ``delta`` is recomputed from the two segments (rounded to 4 decimals, as the
    legacy trainer does) rather than taken from a caller, so the three blocks
    can never disagree.
    """
    before_segment = _segment(before, "before")
    after_segment = _segment(after, "after")
    payload = {
        "before": before_segment,
        "after": after_segment,
        "delta": {
            "map50": round(after_segment["map50"] - before_segment["map50"], 4),
            "recall": round(after_segment["recall"] - before_segment["recall"], 4),
        },
    }
    return atomic_write_json(Path(paths.root) / "before_after.json", payload)


def _segment(segment: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(segment, Mapping):
        raise TypeError(f"{name} segment must be a mapping, got {type(segment).__name__}")
    if segment.get("skipped"):
        reason = segment.get("reason") or "no reason recorded"
        raise ValueError(
            f"{name} segment was never measured ({reason}); writing it as zeros "
            "would produce a delta indistinguishable from a real change"
        )
    out: dict[str, Any] = {}
    for key in SEGMENT_KEYS:
        if key not in segment:
            raise ValueError(f"{name} segment is missing required key {key!r}")
        value = segment[key]
        out[key] = value if key == "name" else _finite_float(value, f"{name}.{key}")
    return out


def _finite_float(value: Any, label: str) -> float:
    import math

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {number!r}")
    return number


def write_args_yaml(paths: RunPaths, args_dict: Mapping[str, Any]) -> Path:
    """Write the ultralytics-style ``args.yaml`` (superset of legacy allowed)."""
    return atomic_write_yaml(Path(paths.root) / "args.yaml", dict(args_dict))


__all__ = [
    "BEFORE_AFTER_KEYS",
    "SEGMENT_KEYS",
    "atomic_write_json",
    "atomic_write_text",
    "atomic_write_yaml",
    "prepare_run",
    "read_json",
    "update_run_status",
    "write_args_yaml",
    "write_before_after",
]
