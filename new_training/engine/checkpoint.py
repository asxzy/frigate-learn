"""Atomic, verified checkpoint writing and typed loading.

Two artifacts are written here and they must never be confused:

* **deployment checkpoints** (``weights/best.pt``, ``weights/last.pt``,
  ``checkpoints/periodic/epochN.pt``) — ultralytics-conventional dicts with a
  live ``model``, written optimizer-stripped so ``ultralytics.YOLO(path)``
  loads them exactly like a legacy ``best.pt``;
* **resume state** (``checkpoints/resume_state.pt``) — ``state_dict``s only,
  never a pickled model, so it can never be mistaken for a deployable
  checkpoint.

Every write goes through :func:`atomic_torch_save`: temp file in the same
directory, flush, ``fsync``, load-back verification, ``os.replace``, directory
``fsync``. A crash therefore leaves either the previous valid file or no file,
never a truncated one, and never a stray temp file.

``torch`` is imported lazily so importing this module never breaks a
collection-only install (repo rule: ``.[ml]`` is optional).
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..compat import MISSING_ML_HINT

RESULTS_COLUMNS: tuple[str, ...] = (
    "epoch",
    "time",
    "train/box_loss",
    "train/cls_loss",
    "train/dfl_loss",
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
    "val/box_loss",
    "val/cls_loss",
    "val/dfl_loss",
    "lr/pg0",
    "lr/pg1",
    "lr/pg2",
)
RESULTS_HEADER = ",".join(RESULTS_COLUMNS)
"""Byte-identical to the header ultralytics 8.4.220 writes.

Verified from a real run (``00_repository_and_interface_analysis.md`` §5);
``webapp/queries.py`` reads ``metrics/mAP50(B)`` out of this file, so the
column names are a consumer contract, not cosmetics.
"""

ULTRALYTICS_CHECKPOINT_KEYS: tuple[str, ...] = (
    "best_fitness",
    "date",
    "docs",
    "ema",
    "epoch",
    "git",
    "license",
    "model",
    "modelopt",
    "optimizer",
    "scaler",
    "stopper",
    "train_args",
    "train_metrics",
    "train_results",
    "updates",
    "version",
)
"""Key set of a real ultralytics 8.4.220 ``best.pt``, verified by inspection."""

RESUME_REQUIRED_KEYS: tuple[str, ...] = (
    "model",
    "ema",
    "optimizer",
    "scheduler",
    "scaler",
    "rng",
    "sampler",
    "state",
    "meta",
)
"""Keys a resume sidecar must carry. ``scaler`` may be ``None`` (AMP off) but
must be present, so a resume can distinguish "disabled" from "payload
truncated". ``optimizer``/``scheduler`` may never be ``None``: silently
restarting them would change the optimisation trajectory while claiming to
resume."""

_TENSOR_STATE_KEYS = ("model", "ema", "optimizer", "scheduler", "scaler")


class CheckpointError(Exception):
    """Base class for every checkpoint problem."""


class CheckpointIntegrityError(CheckpointError):
    """A checkpoint file is missing, truncated, unreadable or wrongly shaped.

    Deliberately one class for "corrupt" and "missing": both mean the artifact
    cannot be used, and both must stop a run loudly rather than degrade it.
    """


class CheckpointMissingError(CheckpointIntegrityError, FileNotFoundError):
    """The artifact does not exist. Also a ``FileNotFoundError`` for callers
    that only want stdlib semantics."""


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on install extra
        raise RuntimeError(MISSING_ML_HINT) from exc
    return torch


def _fsync_file(handle: Any) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def _fsync_dir(directory: Path) -> None:
    """Persist the directory entry created by ``os.replace``.

    Without this the rename can be lost on a power failure even though the
    file contents were fsynced.
    """
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _temp_path(final: Path) -> Path:
    return final.with_name(f".{final.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")


def _discard(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:  # pragma: no cover - best effort cleanup
        pass


def _verify_torch_file(path: Path, expected_keys: Sequence[str] | None) -> dict[str, Any]:
    """Load the file back and check it is a dict with the expected keys."""
    torch = _torch()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointIntegrityError(
            f"{path} is not a readable torch checkpoint ({type(exc).__name__}: {exc}). "
            "The file is truncated or corrupt; it was not accepted as valid."
        ) from exc
    if not isinstance(payload, dict):
        raise CheckpointIntegrityError(
            f"{path} contains {type(payload).__name__}, expected a checkpoint dict"
        )
    if expected_keys:
        missing = [key for key in expected_keys if key not in payload]
        if missing:
            raise CheckpointIntegrityError(
                f"{path} is missing checkpoint keys {missing}; found {sorted(payload)}"
            )
    return payload


def atomic_torch_save(
    obj: Any,
    path: str | Path,
    *,
    expected_keys: Sequence[str] | None = None,
    post_write: Callable[[Path], None] | None = None,
    verify: bool = True,
) -> Path:
    """Write ``obj`` to ``path`` atomically and verify it.

    Algorithm:

    1. ``mkdir -p`` the parent.
    2. ``torch.save`` into ``.<name>.tmp-<pid>-<rand>`` in the *same*
       directory (a rename across filesystems is not atomic, so the temp file
       may not live in ``/tmp``).
    3. ``flush`` + ``fsync`` the file descriptor.
    4. optional ``post_write(tmp)`` hook — used to run ``strip_optimizer`` on
       the temp file so the expensive/irreversible step happens before the
       artifact becomes visible.
    5. load the temp file back (``weights_only=False``) and check it is a dict
       containing ``expected_keys``.
    6. ``os.replace(tmp, path)`` — atomic on POSIX and on Windows for an
       existing target.
    7. ``fsync`` the directory so the rename survives a crash.

    Any failure before step 6 unlinks the temp file and re-raises; the final
    path keeps its previous content (or stays absent). A failure in step 7
    leaves the *new* file in place, which is complete and valid — the only
    thing lost is the durability of the rename.
    """
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(final)
    try:
        with open(tmp, "wb") as handle:
            _torch().save(obj, handle)
            _fsync_file(handle)
        if post_write is not None:
            post_write(tmp)
        if verify:
            _verify_torch_file(tmp, expected_keys)
        os.replace(tmp, final)
    except BaseException:
        _discard(tmp)
        raise
    _fsync_dir(final.parent)
    return final


def load_checkpoint(
    path: str | Path,
    *,
    expect: Sequence[str] | None = None,
    state_dicts: Mapping[str, Mapping[str, tuple[int, ...] | None]] | None = None,
    allow_none: Sequence[str] = (),
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint, raising typed errors instead of pickle noise.

    ``expect`` names required top-level keys. ``state_dicts`` additionally
    validates nested ``state_dict`` payloads::

        load_checkpoint(
            "checkpoints/resume_state.pt",
            expect=RESUME_REQUIRED_KEYS,
            state_dicts={"model": state_dict_shapes(model)},
        )

    For each named payload: the key must exist, be a mapping, and — when a key
    set is given — contain exactly those tensor names with those shapes. That
    is what turns "resumed into a subtly different architecture" into a startup
    error instead of a silent partial load. Names in ``allow_none`` may be
    ``None`` (an EMA/scaler that is legitimately disabled).
    """
    file = Path(path)
    if not file.is_file():
        raise CheckpointMissingError(f"checkpoint {file} does not exist")
    torch = _torch()
    try:
        payload = torch.load(file, map_location=map_location, weights_only=False)
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointIntegrityError(
            f"checkpoint {file} is not loadable ({type(exc).__name__}: {exc}); "
            "it is truncated, corrupt or not a torch file"
        ) from exc
    if not isinstance(payload, dict):
        raise CheckpointIntegrityError(
            f"checkpoint {file} contains {type(payload).__name__}, expected a dict"
        )
    if expect:
        missing = [key for key in expect if key not in payload]
        if missing:
            raise CheckpointIntegrityError(
                f"checkpoint {file} is missing required keys {missing}; "
                f"present: {sorted(payload)}"
            )
    if state_dicts:
        for name, expected in state_dicts.items():
            if name in allow_none and payload.get(name) is None:
                continue
            _check_state_dict(file, payload, name, expected)
    return payload


def _check_state_dict(
    file: Path,
    payload: Mapping[str, Any],
    name: str,
    expected: Mapping[str, tuple[int, ...] | None],
) -> None:
    value = payload.get(name)
    if not isinstance(value, Mapping):
        raise CheckpointIntegrityError(
            f"checkpoint {file}: {name!r} must be a state_dict mapping, "
            f"got {type(value).__name__}"
        )
    missing = [key for key in expected if key not in value]
    extra = [key for key in value if key not in expected]
    if missing or extra:
        raise CheckpointIntegrityError(
            f"checkpoint {file}: {name!r} tensor keys do not match the target model "
            f"(missing={missing[:8]}, unexpected={extra[:8]}); "
            "the architecture changed since this checkpoint was written"
        )
    for key, shape in expected.items():
        if shape is None:
            continue
        found = value[key]
        found_shape = tuple(found.shape) if hasattr(found, "shape") else None
        if found_shape != tuple(shape):
            raise CheckpointIntegrityError(
                f"checkpoint {file}: {name}.{key} has shape {found_shape}, "
                f"expected {tuple(shape)}"
            )


def state_dict_shapes(state_dict: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Shape map for :func:`load_checkpoint` expectations."""
    return {
        key: tuple(value.shape) for key, value in state_dict.items() if hasattr(value, "shape")
    }


def _git_info() -> dict[str, Any]:
    from ..logging.manifest import git_info

    return git_info()


def _torch_version() -> str:
    try:
        return str(_torch().__version__)
    except RuntimeError:  # pragma: no cover - collection-only install
        return "absent"


def _ultralytics_version() -> str:
    try:
        import ultralytics
    except ImportError:  # pragma: no cover - collection-only install
        return "absent"
    return str(ultralytics.__version__)


def save_deployment_checkpoint(
    model: Any,
    *,
    path: str | Path,
    epoch: int,
    best_fitness: float,
    train_args: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
    strip: bool = True,
    ema: Any | None = None,
    updates: int | None = None,
    results: Any | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write a consumer-compatible ``best.pt``/``last.pt``.

    The payload uses ultralytics' own key names (``ULTRALYTICS_CHECKPOINT_KEYS``)
    so ``YOLO(path)``, ``strip_optimizer`` and the Hailo ONNX export path all
    behave exactly as they do for a legacy checkpoint.

    With ``strip=True`` (the default, and what the final ``weights/`` artifacts
    must use) ``strip_optimizer`` runs on the *temp* file: the model is replaced
    by the EMA, cast to FP16, frozen, and ``epoch``/``best_fitness``/
    ``optimizer``/``scaler``/``updates``/``stopper`` are nulled — byte-conventional
    with a real ultralytics artifact. ``strip=False`` keeps the raw dict, which
    is only useful for a mid-run ``last.pt`` an operator wants to inspect.

    ``epoch``/``best_fitness`` are preserved inside ``train_metrics`` before
    stripping, because a stripped checkpoint reports ``epoch=-1`` and
    ``best_fitness=None`` by convention and the numbers would otherwise be lost.
    """
    from datetime import datetime

    target = Path(path)
    stamp = datetime.now().astimezone().isoformat()
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "best_fitness": float(best_fitness),
        "stopper": {"best_fitness": float(best_fitness), "best_epoch": int(epoch)},
        "model": model,
        "ema": ema,
        "updates": updates,
        "modelopt": None,
        "optimizer": None,
        "scaler": None,
        "train_args": dict(train_args),
        "train_metrics": {
            **dict(metrics or {}),
            "fitness": float(best_fitness),
            "best_epoch": int(epoch),
        },
        "train_results": results if results is not None else [],
        "date": stamp,
        "version": _ultralytics_version(),
        "git": _git_info(),
        "license": "AGPL-3.0 (https://ultralytics.com/license)",
        "docs": "https://docs.ultralytics.com",
    }
    if extra:
        payload.update(dict(extra))

    def _strip(tmp: Path) -> None:
        from ultralytics.utils.torch_utils import strip_optimizer

        stripped = strip_optimizer(tmp)
        if not stripped:
            raise CheckpointIntegrityError(
                f"strip_optimizer refused {tmp}: the payload is not a valid "
                "ultralytics checkpoint dict"
            )

    return atomic_torch_save(
        payload,
        target,
        expected_keys=ULTRALYTICS_CHECKPOINT_KEYS,
        post_write=_strip if strip else None,
    )


def save_resume_state(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Write the resume sidecar (``state_dict``s only, never a model object)."""
    if not isinstance(payload, Mapping):
        raise CheckpointIntegrityError("resume payload must be a mapping")
    missing = [key for key in RESUME_REQUIRED_KEYS if key not in payload]
    if missing:
        raise CheckpointIntegrityError(
            f"refusing to write a resume state without {missing}; a partial "
            "payload would silently restart the optimizer/scheduler on resume"
        )
    if payload.get("optimizer") is None or payload.get("scheduler") is None:
        raise CheckpointIntegrityError(
            "resume state must carry optimizer and scheduler state; a missing "
            "one would silently reset the optimisation trajectory"
        )
    return atomic_torch_save(dict(payload), path, expected_keys=RESUME_REQUIRED_KEYS)


def prune_periodic(directory: str | Path, keep: int) -> list[Path]:
    """Delete all but the ``keep`` newest periodic checkpoints.

    Ordering is by the ``epochN`` number in the filename (what this pipeline
    writes) and falls back to mtime for any other name, so a hand-copied file
    does not sort wrongly.
    """
    folder = Path(directory)
    if keep < 0:
        raise ValueError("keep must be >= 0")
    if not folder.is_dir():
        return []
    files = [path for path in folder.glob("*.pt") if path.is_file()]

    def sort_key(path: Path) -> tuple[int, float, str]:
        stem = path.stem
        number = -1
        if stem.startswith("epoch") and stem[5:].isdigit():
            number = int(stem[5:])
        try:
            mtime = path.stat().st_mtime
        except OSError:  # pragma: no cover - racing deletion
            mtime = 0.0
        return (number, mtime, path.name)

    ordered = sorted(files, key=sort_key, reverse=True)
    removed: list[Path] = []
    for path in ordered[keep:]:
        try:
            path.unlink()
        except FileNotFoundError:  # pragma: no cover - racing deletion
            continue
        removed.append(path)
    return removed


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return "%.6g" % value
    return str(value)


def append_results_row(path: str | Path, row: Mapping[str, Any]) -> Path:
    """Append one ``results.csv`` row, creating the exact header if absent.

    The header is written only when the file does not exist, so a resumed run
    appends to the existing file instead of re-headering it. Missing columns
    are written empty (the webapp reads them back as ``None``). The line is
    flushed and fsynced so a crash cannot leave a half-written row that the
    next append would concatenate onto.
    """
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not file.exists() or file.stat().st_size == 0
    line = ",".join(_format_value(row.get(column)) for column in RESULTS_COLUMNS)
    with open(file, "a", encoding="utf-8", newline="") as handle:
        if needs_header:
            handle.write(RESULTS_HEADER + "\n")
        handle.write(line + "\n")
        _fsync_file(handle)
    return file


def read_results_rows(path: str | Path) -> list[dict[str, str]]:
    """Parse ``results.csv`` back into dicts (header-driven, no assumptions)."""
    import csv

    file = Path(path)
    if not file.is_file():
        raise CheckpointMissingError(f"results file {file} does not exist")
    with open(file, encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


__all__ = [
    "CheckpointError",
    "CheckpointIntegrityError",
    "CheckpointMissingError",
    "RESULTS_COLUMNS",
    "RESULTS_HEADER",
    "RESUME_REQUIRED_KEYS",
    "ULTRALYTICS_CHECKPOINT_KEYS",
    "append_results_row",
    "atomic_torch_save",
    "load_checkpoint",
    "prune_periodic",
    "read_results_rows",
    "save_deployment_checkpoint",
    "save_resume_state",
    "state_dict_shapes",
]
