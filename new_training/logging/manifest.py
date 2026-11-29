"""Run manifest: the record that makes a run reproducible and auditable.

A run directory must answer "what code, what data, what configuration, which
library versions, and which sampling/loss knobs produced this model?" without
the original shell history. Everything needed for that goes here, and anything
that cannot be determined is recorded as an explicit ``None``/``"unknown"``
rather than omitted — a missing key and a null key mean different things.

Git is best-effort: a run from an unpacked tarball, a Docker image without
``.git`` or a shallow export must still produce a manifest, so the git block
degrades to ``{"available": False, ...}`` instead of raising.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

MANIFEST_VERSION = 1

REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "manifest_version",
    "run_id",
    "created_at",
    "code_revision",
    "versions",
    "dataset_signature",
    "arch_hash",
    "config_hash",
    "shared_dependencies",
    "reproducibility",
    "git",
    "run",
)
"""Keys every manifest must contain; asserted by the tests and by
:func:`write_manifest` before it writes."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_command(args: list[str], cwd: Path | None) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def git_info(cwd: str | Path | None = None) -> dict[str, Any]:
    """Commit, branch, dirty flag and origin — or a graceful fallback.

    Returns ``{"available": False, "reason": ...}`` when git is absent, the
    directory is not a repository, or the command fails. It never raises: a
    missing git must not stop a training run, and the manifest records the
    fallback so a reader knows the revision is unknown rather than clean.
    """
    root = Path(cwd) if cwd else Path(__file__).resolve().parents[2]
    if not root.exists():
        return {"available": False, "reason": f"path does not exist: {root}"}
    commit = _git_command(["rev-parse", "HEAD"], root)
    if not commit:
        return {"available": False, "reason": "not a git repository or git not installed"}
    status = _git_command(["status", "--porcelain"], root)
    return {
        "available": True,
        "commit": commit,
        "short": commit[:12],
        "branch": _git_command(["rev-parse", "--abbrev-ref", "HEAD"], root),
        "dirty": bool(status),
        "dirty_files": len([line for line in (status or "").splitlines() if line.strip()]),
        "origin": _git_command(["config", "--get", "remote.origin.url"], root),
        "root": str(root),
    }


def library_versions() -> dict[str, Any]:
    """torch/ultralytics/python/numpy versions; ``absent`` when not installed."""
    found: dict[str, Any] = {"python": ".".join(str(v) for v in sys.version_info[:3])}
    for name in ("torch", "ultralytics", "numpy"):
        try:
            module = __import__(name)
        except ImportError:
            found[name] = "absent"
            continue
        found[name] = str(getattr(module, "__version__", "unknown"))
    found["platform"] = platform.platform()
    found["machine"] = platform.machine()
    return found


def config_hash(payload: Mapping[str, Any]) -> str:
    """Stable hash of a config mapping (sorted keys, JSON-safe projection)."""
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _sampling_and_loss(config: Any) -> dict[str, Any]:
    """The exact knobs that change the data order or the loss surface.

    Extracted field-by-field (not dumped wholesale) so the manifest shows
    precisely what a resume is allowed to compare, and so a config refactor
    cannot silently drop a knob from the audit trail.
    """
    new = getattr(config, "new", None)
    if new is None:
        return {"available": False}
    sampling = getattr(new, "sampling", None)
    replay = getattr(new, "replay", None)
    distill = getattr(new, "distillation", None)
    l2sp = getattr(new, "l2_sp", None)
    fn = getattr(new, "fn_auxiliary", None)
    optimizer = getattr(new, "optimizer", None)
    scheduler = getattr(new, "scheduler", None)
    early = getattr(new, "early_stopping", None)
    ckpt = getattr(new, "checkpointing", None)
    return {
        "available": True,
        "seed": getattr(new, "seed", None),
        "deterministic": getattr(new, "deterministic", None),
        "amp": getattr(new, "amp", None),
        "grad_accum": getattr(new, "grad_accum", None),
        "ema": getattr(new, "ema", None),
        "sampling": {
            "mode": getattr(sampling, "mode", None),
            "max_camera_share": getattr(sampling, "max_camera_share", None),
            "class_power": getattr(sampling, "class_power", None),
            "size_balanced": getattr(sampling, "size_balanced", None),
        },
        "replay": {
            "dataset": getattr(replay, "dataset", None),
            "ratio": getattr(replay, "ratio", None),
        },
        "distillation": {
            "enabled": getattr(distill, "enabled", None),
            "teacher": getattr(distill, "teacher", None),
            "cls_weight": getattr(distill, "cls_weight", None),
            "obj_weight": getattr(distill, "obj_weight", None),
            "box_weight": getattr(distill, "box_weight", None),
            "temperature": getattr(distill, "temperature", None),
        },
        "l2_sp": {
            "enabled": getattr(l2sp, "enabled", None),
            "weight": getattr(l2sp, "weight", None),
        },
        "fn_auxiliary": {
            "enabled": getattr(fn, "enabled", None),
            "weight": getattr(fn, "weight", None),
            "pos_iou": getattr(fn, "pos_iou", None),
        },
        "optimizer": {
            "name": getattr(optimizer, "name", None),
            "lr0": getattr(optimizer, "lr0", None),
            "lrf": getattr(optimizer, "lrf", None),
            "weight_decay": getattr(optimizer, "weight_decay", None),
            "warmup_epochs": getattr(optimizer, "warmup_epochs", None),
            "momentum": getattr(optimizer, "momentum", None),
        },
        "scheduler": {"name": getattr(scheduler, "name", None)},
        "early_stopping": {"patience": getattr(early, "patience", None)},
        "checkpointing": {
            "save_period": getattr(ckpt, "save_period", None),
            "keep_periodic": getattr(ckpt, "keep_periodic", None),
        },
    }


def build_manifest(
    *,
    config: Any,
    dataset_signature: str,
    arch_hash: str,
    versions: Mapping[str, Any] | None = None,
    code_revision: Mapping[str, Any] | str | None = None,
    seed_info: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    created_at: str | None = None,
    shared_dependencies: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble the run manifest.

    ``config`` is a :class:`new_training.config.TrainingConfig` (duck-typed so
    tests can pass a stub). ``versions``/``code_revision``/``seed_info`` default
    to live probes, which keeps the call site short while still letting a test
    (or a replayed manifest) inject fixed values.
    """
    from .. import SHARED_DEPENDENCIES

    if shared_dependencies is None:
        shared_dependencies = SHARED_DEPENDENCIES

    revision = code_revision if code_revision is not None else git_info()
    if isinstance(revision, str):
        revision = {"available": True, "commit": revision, "dirty": None}

    resolved_config_hash = (
        config.config_hash() if hasattr(config, "config_hash") else config_hash(config)
    )
    config_payload = config.to_dict() if hasattr(config, "to_dict") else dict(config)

    payload: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "run_id": run_id or _run_id(config),
        "created_at": created_at or utc_now(),
        "code_revision": revision,
        "git": revision,
        "versions": dict(versions) if versions is not None else library_versions(),
        "dataset_signature": str(dataset_signature),
        "arch_hash": str(arch_hash),
        "config_hash": resolved_config_hash,
        "shared_dependencies": dict(shared_dependencies),
        "reproducibility": {
            "seed": seed_info or {},
            "sampling_and_loss": _sampling_and_loss(config),
            "deterministic_algorithms": _deterministic_flag(seed_info),
        },
        "run": {
            "model": getattr(config, "model", None),
            "dataset_version": getattr(config, "dataset_version", None),
            "run_dir": str(getattr(config, "run_dir", "")),
            "epochs": getattr(config, "epochs", None),
            "imgsz": getattr(config, "imgsz", None),
            "batch": getattr(config, "batch", None),
            "device": getattr(config, "device", None),
            "label_space": getattr(config, "label_space", None),
            "freeze": getattr(config, "freeze", None),
            "tag": getattr(config, "tag", None),
        },
        "config": config_payload,
    }
    if extra:
        payload["extra"] = dict(extra)
    return payload


def _run_id(config: Any) -> str:
    """A run id shared by ``run.json`` and ``manifest.json``.

    The format is filesystem- and JSON-safe and sorts chronologically
    (``<model>-<version>-<UTC ISO without separators>``). It is defined **once**,
    here, and ``artifacts.py`` imports it: an earlier version of this code
    generated the id in both modules with different formats, so a single run
    directory ended up with a ``run.json`` and a ``manifest.json`` that disagreed
    about the run's identity. That is exactly the kind of drift a resume
    validation depends on being impossible.
    """
    model = getattr(config, "model", None) or "run"
    version = getattr(config, "dataset_version", None) or "unknown"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{model}-{version}-{stamp}"


def _deterministic_flag(seed_info: Mapping[str, Any] | None) -> Any:
    if not seed_info:
        return None
    return seed_info.get("deterministic_algorithms")


def write_manifest(paths: Any, manifest: Mapping[str, Any]) -> Path:
    """Write ``manifest.json`` atomically after checking required keys."""
    from .artifacts import atomic_write_json

    missing = [key for key in REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ValueError(f"manifest is missing required keys {missing}")
    return atomic_write_json(Path(paths.root) / "manifest.json", dict(manifest))


__all__ = [
    "MANIFEST_VERSION",
    "REQUIRED_MANIFEST_KEYS",
    "build_manifest",
    "config_hash",
    "git_info",
    "library_versions",
    "utc_now",
    "write_manifest",
]
