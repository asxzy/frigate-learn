"""Training bookkeeping: epoch/step counters, early-stop state and fitness.

``TrainingState`` is the small, JSON/pickle-safe part of a resume: it carries no
tensors and no modules, so it can be written next to (never inside) a deployment
checkpoint and inspected by a human.

The fitness definition is not a design choice: it must match the installed
ultralytics exactly, or ``best.pt`` selection would disagree with the legacy
pipeline and with the benchmark gate. See :class:`FitnessTracker`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

FITNESS_MAP50_WEIGHT = 0.0
FITNESS_MAP50_95_WEIGHT = 1.0
"""Ultralytics detection fitness weights.

``ultralytics.utils.metrics.Metric.fitness`` (8.4.220) is
``float((nan_to_num(mean_results()) * [0.0, 0.0, 0.0, 1.0]).sum())`` where
``mean_results() == [mp, mr, map50, map]``. So for detection fitness is
**mAP50-95 alone** (weight 1.0); precision, recall and mAP50 have weight 0.0.
Older ultralytics releases used ``0.1*mAP50 + 0.9*mAP50-95``; that is *not*
what this version does, and copying the old formula would make the new
pipeline pick a different "best" checkpoint than the consumer-facing
benchmark expects.
"""


class StateError(ValueError):
    """A ``TrainingState`` payload is malformed or inconsistent."""


def _as_int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise StateError(f"{name} must be an integer, got {value!r}") from exc


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise StateError(f"{name} must be a float, got {value!r}") from exc


@dataclass
class TrainingState:
    """Everything a resume needs that is not a ``state_dict``.

    ``rng`` holds the output of :func:`new_training.seed.capture_rng`;
    ``sampler`` holds at least ``{"epoch": int, "offset": int}`` so a resumed
    epoch can skip already-consumed samples. ``scaler`` is ``None`` when AMP is
    disabled (the trainer still writes the key so a resume can tell "absent
    because off" from "absent because the payload is incomplete").
    """

    epoch: int = 0
    global_step: int = 0
    best_fitness: float = 0.0
    best_epoch: int = 0
    epochs_without_improvement: int = 0
    stopped: bool = False
    rng: dict[str, Any] = field(default_factory=dict)
    sampler: dict[str, Any] = field(default_factory=lambda: {"epoch": 0, "offset": 0})
    scaler: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe projection. ``rng`` may contain torch tensors/bytes, which
        JSON cannot carry, so callers writing JSON must use ``pickle``-safe
        storage for the resume sidecar (see ``engine/checkpoint.py``)."""
        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_fitness": self.best_fitness,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
            "stopped": self.stopped,
            "rng": self.rng,
            "sampler": dict(self.sampler),
            "scaler": self.scaler,
            "history": [dict(row) for row in self.history],
        }

    def to_json_dict(self) -> dict[str, Any]:
        """Projection with the non-JSON RNG payload removed (for logs)."""
        payload = self.to_dict()
        payload["rng"] = sorted(self.rng)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainingState":
        if not isinstance(data, Mapping):
            raise StateError(f"state payload must be a mapping, got {type(data).__name__}")
        sampler = dict(data.get("sampler") or {})
        sampler.setdefault("epoch", _as_int(data.get("epoch", 0), "epoch"))
        sampler.setdefault("offset", 0)
        history = data.get("history") or []
        if not isinstance(history, Iterable) or isinstance(history, (str, bytes)):
            raise StateError("history must be a sequence of mappings")
        rows: list[dict[str, Any]] = []
        for index, row in enumerate(history):
            if not isinstance(row, Mapping):
                raise StateError(f"history[{index}] must be a mapping")
            rows.append(dict(row))
        return cls(
            epoch=_as_int(data.get("epoch", 0), "epoch"),
            global_step=_as_int(data.get("global_step", 0), "global_step"),
            best_fitness=_as_float(data.get("best_fitness", 0.0), "best_fitness"),
            best_epoch=_as_int(data.get("best_epoch", 0), "best_epoch"),
            epochs_without_improvement=_as_int(
                data.get("epochs_without_improvement", 0), "epochs_without_improvement"
            ),
            stopped=bool(data.get("stopped", False)),
            rng=dict(data.get("rng") or {}),
            sampler=sampler,
            scaler=data.get("scaler"),
            history=rows,
        )

    def begin_epoch(self, epoch: int | None = None) -> int:
        """Mark the epoch that is about to run and reset the batch offset."""
        target = self.epoch if epoch is None else _as_int(epoch, "epoch")
        self.epoch = target
        self.sampler = {**self.sampler, "epoch": target, "offset": 0}
        return target

    def advance_step(self, count: int = 1) -> int:
        """Account for consumed optimizer steps (post grad-accumulation)."""
        if count < 0:
            raise StateError("count must be >= 0")
        self.global_step += int(count)
        return self.global_step

    def advance_batch(self, count: int = 1) -> int:
        """Account for consumed *batches* so a mid-epoch resume can skip them."""
        if count < 0:
            raise StateError("count must be >= 0")
        self.sampler = {
            **self.sampler,
            "offset": _as_int(self.sampler.get("offset", 0), "sampler.offset") + int(count),
        }
        return _as_int(self.sampler["offset"], "sampler.offset")

    def end_epoch(
        self,
        *,
        fitness: float,
        record: Mapping[str, Any] | None = None,
        patience: int = 0,
    ) -> bool:
        """Close an epoch: update best/patience bookkeeping and history.

        Returns ``True`` when this epoch is the new best. Early stopping is
        decided by :class:`FitnessTracker` so both places cannot disagree.
        """
        tracker = FitnessTracker(
            best_fitness=self.best_fitness,
            best_epoch=self.best_epoch,
            patience=patience,
            epochs_without_improvement=self.epochs_without_improvement,
        )
        improved = tracker.update(self.epoch, fitness)
        self.best_fitness = tracker.best_fitness
        self.best_epoch = tracker.best_epoch
        self.epochs_without_improvement = tracker.epochs_without_improvement
        self.stopped = self.stopped or tracker.should_stop
        if record is not None:
            self.history.append({**dict(record), "epoch": self.epoch})
        self.sampler = {**self.sampler, "epoch": self.epoch + 1, "offset": 0}
        self.epoch = self.epoch + 1
        return improved


@dataclass
class FitnessTracker:
    """Ultralytics-compatible detection fitness and early-stopping bookkeeping.

    ``patience`` follows ultralytics semantics: ``0`` (or ``None``) disables
    early stopping. An epoch counts as an improvement when its fitness strictly
    exceeds the best seen so far, plus one exception: the *first* epoch always
    counts, so a run whose very first validation scores zero still produces a
    ``best.pt`` and a ``best_epoch`` that names it.

    That exception is deliberately narrower than ultralytics'. Their
    ``EarlyStopping.__call__`` uses ``fitness > best or best == 0``, which keeps
    treating *every* zero-fitness epoch as an improvement for as long as fitness
    stays zero — so ``epochs_without_improvement`` never grows, ``best_epoch``
    tracks the current epoch, and patience can never expire. Measured against the
    original rule: 12 epochs at fitness ``0.0`` with ``patience=3`` produced
    ``best_epoch=11`` and ``should_stop=False`` every time (EXP-022). For a run
    that genuinely never learns — a mislabelled dataset, a frozen backbone, a
    class space the model cannot fit — that turns early stopping silently off,
    which is the same "missing signal passes silently" shape as EXP-018.

    ``value > best_fitness`` already covers the 0 -> positive transition
    correctly, so the wider rule bought nothing there; its only effect was
    suppressing patience during a zero plateau. The default ``patience`` is ``0``
    (disabled), so this only changes runs that opted in.
    """

    best_fitness: float = 0.0
    best_epoch: int = 0
    patience: int = 0
    epochs_without_improvement: int = 0
    should_stop: bool = False
    improved: bool = False

    @staticmethod
    def compute(metrics: Mapping[str, Any]) -> float:
        """Fitness from a validation metrics payload.

        Accepts the ultralytics key spelling (``metrics/mAP50(B)``,
        ``metrics/mAP50-95(B)``) and the short spelling (``map50``,
        ``map50_95``/``map``). Missing keys are treated as 0.0 and non-finite
        values as 0.0, matching ``np.nan_to_num``.
        """
        map50 = _metric(metrics, ("metrics/mAP50(B)", "map50", "metrics/mAP50"))
        map50_95 = _metric(
            metrics,
            ("metrics/mAP50-95(B)", "map50_95", "map50-95", "map"),
        )
        return fitness_from_map(map50, map50_95)

    def update(self, epoch: int, fitness: float) -> bool:
        value = _as_float(fitness, "fitness")
        if not math.isfinite(value):
            value = 0.0
        first_epoch = self.best_fitness == 0.0 and self.best_epoch == 0 and _as_int(
            epoch, "epoch"
        ) == 0
        self.improved = value > self.best_fitness or first_epoch
        if self.improved:
            self.best_fitness = value
            self.best_epoch = _as_int(epoch, "epoch")
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        if self.patience and self.patience > 0:
            self.should_stop = (
                _as_int(epoch, "epoch") - self.best_epoch >= self.patience
            )
        return self.improved

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_fitness": self.best_fitness,
            "best_epoch": self.best_epoch,
            "patience": self.patience,
            "epochs_without_improvement": self.epochs_without_improvement,
        }


def fitness_from_map(map50: float, map50_95: float) -> float:
    """``0.0 * mAP50 + 1.0 * mAP50-95`` with ultralytics' NaN handling."""
    values = (map50, map50_95)
    cleaned = [value if isinstance(value, (int, float)) and math.isfinite(value) else 0.0 for value in values]
    weights = (FITNESS_MAP50_WEIGHT, FITNESS_MAP50_95_WEIGHT)
    return float(sum(value * weight for value, weight in zip(cleaned, weights)))


def _metric(metrics: Mapping[str, Any], names: tuple[str, ...]) -> float:
    for name in names:
        if name in metrics:
            value = metrics[name]
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                return float(value)
            return 0.0
    return 0.0


__all__ = [
    "FITNESS_MAP50_95_WEIGHT",
    "FITNESS_MAP50_WEIGHT",
    "FitnessTracker",
    "StateError",
    "TrainingState",
    "fitness_from_map",
]
