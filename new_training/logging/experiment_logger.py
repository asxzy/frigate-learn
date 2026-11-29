"""Three append-only log streams for one run.

``<run>/logs/``:

* ``training.log`` — human-readable, routed through ``frigate_learn.logutil`` so
  the webapp job tail and the operator see the same ``key=value`` lines;
* ``metrics.jsonl`` — one :class:`~new_training.interfaces.EpochRecord` per
  line, the machine-readable history;
* ``events.jsonl`` — structured lifecycle events (``run_start``, ``resume``,
  ``epoch_start``, ``epoch_end``, ``checkpoint_saved``, ``validation``,
  ``error``, ``run_end``).

Append-only is a hard requirement, not a preference: a crash must leave a
readable partial log, so every stream is opened in append mode, each line is a
single ``write`` followed by ``flush`` + ``fsync``, and nothing is ever
truncated. Constructing the logger twice for the same run (a resume) appends
and records a ``resume`` event.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from ..interfaces import EpochRecord, RunPaths
from .manifest import utc_now

EVENT_KINDS: tuple[str, ...] = (
    "run_start",
    "resume",
    "epoch_start",
    "epoch_end",
    "checkpoint_saved",
    "validation",
    "error",
    "run_end",
)
"""Event kinds this pipeline emits. Not a closed set (a caller may add its own),
but the ones the recovery documentation and the tests rely on."""


def _fsync(handle: Any) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def _ends_mid_line(path: Path) -> bool:
    """True when the file exists, is non-empty and lacks a trailing newline."""
    try:
        if path.stat().st_size == 0:
            return False
        with open(path, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            return handle.read(1) != b"\n"
    except OSError:  # pragma: no cover - unreadable file
        return False


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (TypeError, ValueError):
            return repr(value)
    return repr(value)


class ExperimentLogger:
    """Append-only writer for ``training.log``, ``metrics.jsonl``, ``events.jsonl``."""

    def __init__(self, paths: RunPaths | str | Path, *, run_id: str | None = None) -> None:
        self.paths = paths if isinstance(paths, RunPaths) else RunPaths.under(Path(paths))
        self.paths.logs.mkdir(parents=True, exist_ok=True)
        self.training_log = self.paths.logs / "training.log"
        self.metrics_path = self.paths.logs / "metrics.jsonl"
        self.events_path = self.paths.logs / "events.jsonl"
        self.run_id = run_id
        self._resumed = self.events_path.is_file() and self.events_path.stat().st_size > 0
        for path in (self.training_log, self.metrics_path, self.events_path):
            path.touch(exist_ok=True)
        if self._resumed:
            self.log_event("resume", reason="logger constructed for an existing run")

    def _append(self, path: Path, line: str) -> None:
        """Append one line, repairing a truncated tail from an earlier crash.

        A crash can leave the file ending mid-line. Appending directly would
        glue the new record onto the fragment and lose *both*; writing a
        newline first keeps the fragment (still unreadable, skipped by the
        reader) and makes the new record valid. Nothing is ever truncated.
        """
        needs_separator = _ends_mid_line(path)
        with open(path, "a", encoding="utf-8", newline="") as handle:
            if needs_separator:
                handle.write("\n")
            handle.write(line + "\n")
            _fsync(handle)

    def _append_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        self._append(path, json.dumps(_jsonable(payload), sort_keys=True))

    def log_event(self, kind: str, **fields: Any) -> dict[str, Any]:
        """Append one structured event; returns the record as written."""
        if not kind:
            raise ValueError("event kind must be a non-empty string")
        payload: dict[str, Any] = {
            "ts": utc_now(),
            "kind": str(kind),
            "run_id": self.run_id,
        }
        payload.update(fields)
        self._append_json(self.events_path, payload)
        return payload

    def log_epoch(self, record: EpochRecord | Mapping[str, Any]) -> dict[str, Any]:
        """Append one epoch row to ``metrics.jsonl``."""
        payload = record.to_dict() if isinstance(record, EpochRecord) else dict(record)
        payload.setdefault("ts", utc_now())
        self._append_json(self.metrics_path, payload)
        return payload

    def log(self, message: str, *, level: str = "info", **fields: Any) -> None:
        """Write a human line to ``training.log`` and mirror it to logutil.

        The file line is written first: if the logging subsystem is not
        configured (library use), the on-disk record still exists.
        """
        tail = " ".join(f"{key}={value}" for key, value in fields.items())
        line = f"{utc_now()} {level.upper()} {message}{(' ' + tail) if tail else ''}"
        self._append(self.training_log, line)
        try:
            from frigate_learn import logutil
        except ImportError:  # pragma: no cover - collection-only install
            return
        emit = getattr(logutil, level, None) or logutil.info
        emit(message, **fields)

    def log_run_start(self, **fields: Any) -> dict[str, Any]:
        self.log("run start", **fields)
        return self.log_event("run_start", **fields)

    def log_epoch_start(self, epoch: int, **fields: Any) -> dict[str, Any]:
        self.log("epoch start", epoch=epoch, **fields)
        return self.log_event("epoch_start", epoch=epoch, **fields)

    def log_epoch_end(self, record: EpochRecord, **fields: Any) -> dict[str, Any]:
        """Close an epoch: one ``metrics.jsonl`` row, one log line, one event.

        This owns the metrics row, so a caller must not also call
        :meth:`log_epoch` for the same epoch. Doing both wrote every epoch twice —
        measured on a real 6-epoch run as 12 lines with 6 distinct epochs — which
        double-counts every epoch in any consumer that iterates the file, including
        the webapp's chart and any mean computed over the rows.
        """
        self.log_epoch(record)
        self.log(
            "epoch end",
            epoch=record.epoch,
            fitness=f"{record.fitness:.5f}",
            elapsed_s=f"{record.elapsed_s:.1f}",
        )
        return self.log_event("epoch_end", **{**record.to_dict(), **fields})

    def log_checkpoint(self, path: str | Path, **fields: Any) -> dict[str, Any]:
        self.log("checkpoint saved", path=str(path), **fields)
        return self.log_event("checkpoint_saved", path=str(path), **fields)

    def log_validation(self, metrics: Mapping[str, Any], **fields: Any) -> dict[str, Any]:
        payload = {"metrics": dict(metrics), **fields}
        self.log("validation", **{key: payload[key] for key in fields})
        return self.log_event("validation", **payload)

    def log_error(self, message: str, **fields: Any) -> dict[str, Any]:
        self.log(message, level="error", **fields)
        return self.log_event("error", message=message, **fields)

    def log_run_end(self, status: str, **fields: Any) -> dict[str, Any]:
        self.log("run end", status=status, **fields)
        return self.log_event("run_end", status=status, **fields)

    def read_events(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.events_path)

    def read_metrics(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.metrics_path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Tolerant reader: a truncated final line is skipped, not fatal."""
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


__all__ = ["EVENT_KINDS", "ExperimentLogger"]
