"""Resume validation and state restoration.

A resume is only honest if the run that continues is the run that stopped. This
module therefore does two things and refuses to do a third:

1. :func:`validate_resume` compares the recorded run identity (config hash,
   dataset signature, architecture hash, plus the individual behavioural knobs
   when they are supplied) against the current one, **warns** for changes that
   cannot corrupt the trajectory, and **raises** for changes that can.
2. :func:`restore_into` applies every ``state_dict`` and the captured RNG, and
   raises if any piece is missing.
3. It never "repairs" a resume by starting the optimizer or scheduler fresh.
   Silently resetting them would produce a run that claims continuity while
   optimising from scratch, which is worse than failing.

The safe/unsafe classification is documented on :data:`SAFE_KEYS` and
:data:`UNSAFE_KEYS`; the tests assert that every unsafe key really raises.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import seed as seed_mod
from .checkpoint import (
    RESUME_REQUIRED_KEYS,
    CheckpointIntegrityError,
    load_checkpoint,
    save_resume_state,
    state_dict_shapes,
)
from .state import TrainingState

RESUME_FORMAT = "new_training.resume/v1"

SAFE_KEYS: dict[str, str] = {
    "epochs": (
        "only the loop bound, and only for a run that is *continuing*. The trainer "
        "keeps the recorded span while the checkpoint is inside its original "
        "budget, so the remaining planned epochs land on the curve the run was "
        "launched with. Two things are deliberately different: a run that had "
        "already completed its budget is a new extension and its span is rescaled "
        "to the requested one (a decay at `lrf` has nothing left to continue), and "
        "epochs past an interrupted run's original plan sit at `lrf` and are warned "
        "about. Without the restore this key would not be safe at all — the "
        "schedule is rebuilt from `epochs`, so 50 -> 100 triples the LR near epoch "
        "40 (0.002037 -> 0.006184, EXP-026)."
    ),
    "workers": (
        "DataLoader worker count. The sampler is a pure function of "
        "(dataset signature, seed, epoch) and workers are seeded deterministically "
        "from torch's RNG, so the sample order does not depend on this number."
    ),
    "device": (
        "weights and optimizer state are device-independent, so the run continues "
        "correctly; only bitwise reproducibility is lost (different float kernels)."
    ),
    "log_level": "changes what is written, never what is computed.",
    "verbose": "changes what is written, never what is computed.",
    "log_every": "log cadence only.",
    "run_dir": "where artifacts land; excluded from the behavioural config hash.",
    "project": "run output root; where artifacts land.",
    "output_dir": "where artifacts land.",
    "evaluation": (
        "post-training measurement settings (confidence, iou, max_det, holdout "
        "cameras). They change reported numbers, not the weights, and every "
        "metric payload records them so a comparison is never made out of context."
    ),
    "early_stopping": (
        "patience decides when to stop, not what the gradients are; a longer "
        "patience only lets the current trajectory run further."
    ),
    "checkpointing": (
        "save_period/keep_periodic change how often artifacts are written. A "
        "resumed run re-saves immediately, so nothing is lost by changing them."
    ),
    "save_period": "checkpoint frequency only.",
    "keep_periodic": "checkpoint retention only.",
    "tag": "run naming only.",
    "name": "run naming only.",
}

UNSAFE_KEYS: dict[str, str] = {
    "arch_hash": (
        "a different architecture means different tensor names/shapes; the "
        "state_dict either fails to load or loads into the wrong head, silently "
        "producing garbage detections."
    ),
    "dataset_signature": (
        "the resumed trajectory belongs to different data. Loss history, sampler "
        "offset and validation metrics all refer to the old dataset, so the "
        "'resume' would be a new experiment wearing an old run's identity."
    ),
    "imgsz": (
        "anchor grids, assignment thresholds and box scales are imgsz-dependent "
        "(verified in the interface analysis), so the loss means something "
        "different at another resolution."
    ),
    "batch": (
        "changes gradient statistics, steps-per-epoch, BN/EMA dynamics and the "
        "meaning of global_step; the scheduler and sampler offsets no longer line up."
    ),
    "grad_accum": "changes the effective batch size for the same reason as batch.",
    "loss_weights": (
        "a different objective. Earlier epochs optimised a different loss surface, "
        "so the run cannot be described as one continuous optimisation."
    ),
    "box": "native loss weight; part of the objective (see loss_weights).",
    "cls": "native loss weight; part of the objective (see loss_weights).",
    "dfl": "native loss weight; part of the objective (see loss_weights).",
    "optimizer": (
        "the optimizer name determines the state_dict layout (momentum buffers vs "
        "exp_avg/exp_avg_sq) and the update rule; restoring across types either "
        "raises or silently drops state."
    ),
    "optimizer_name": "see optimizer.",
    "lr0": "learning-rate schedule position and magnitude; a different base LR is a different run.",
    "lrf": "final LR ratio; changes the schedule the resumed step lands on.",
    "weight_decay": "changes the update rule mid-run.",
    "momentum": "changes the update rule mid-run.",
    "warmup_epochs": "changes the LR applied in early epochs; a resumed step would land elsewhere on the curve.",
    "scheduler": "a different schedule means the restored scheduler position is meaningless.",
    "scheduler_name": "see scheduler.",
    "sampling": (
        "sampling mode/weights decide which samples are seen. The sampler offset "
        "only identifies a position in the old order."
    ),
    "sampling_mode": "see sampling.",
    "max_camera_share": "changes which samples are drawn (see sampling).",
    "class_power": "changes which samples are drawn (see sampling).",
    "size_balanced": "changes which samples are drawn (see sampling).",
    "seed": (
        "the seed defines the augmentation stream and the sampler order; changing "
        "it mid-run makes the 'same' epoch different data."
    ),
    "replay": "replay ratio/dataset change the mixture, hence the data.",
    "replay_ratio": "changes the data mixture (see replay).",
    "replay_dataset": "changes the data mixture (see replay).",
    "label_space": (
        "coco80 vs subset decides the head width and the label index space; the "
        "restored head would be interpreted against the wrong class mapping."
    ),
    "classes": "the class space (see label_space).",
    "nc": "head width (see label_space).",
    "class_names": "the index-to-name mapping the head was trained against.",
    "amp": (
        "AMP changes the numeric precision of every step (and the presence of a "
        "grad scaler); toggling it mid-run changes the trajectory."
    ),
    "deterministic": "changes which kernels run, hence the numbers.",
    "freeze": (
        "decides which parameters receive gradients; the optimizer state's "
        "parameter groups were built for a different trainable set."
    ),
    "distillation": "teacher/weights/temperature define the objective (see loss_weights).",
    "l2_sp": "the L2-SP anchor weight is part of the objective.",
    "fn_auxiliary": "the auxiliary FN term is part of the objective.",
    "model": "the model identifier selects the initial weights lineage.",
}

BEHAVIOUR_KEYS: tuple[str, ...] = tuple(sorted({*SAFE_KEYS, *UNSAFE_KEYS}))


class ResumeMismatchError(Exception):
    """The resume payload cannot honestly continue this run.

    ``reasons`` carries one line per offending knob so a caller can log them
    all instead of only the first.
    """

    def __init__(self, message: str, *, reasons: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.reasons = list(reasons or [message])


def write_resume_state(
    path: str | Path,
    *,
    model: Any,
    ema: Any | None,
    optimizer: Any,
    scheduler: Any,
    scaler: Any | None,
    state: TrainingState,
    meta: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Capture every ``state_dict`` plus RNG/sampler position into the sidecar."""
    payload: dict[str, Any] = {
        "format": RESUME_FORMAT,
        "model": model.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": seed_mod.capture_rng(),
        "sampler": dict(state.sampler),
        "state": state.to_dict(),
        "meta": dict(meta),
    }
    if extra:
        payload["extra"] = dict(extra)
    return save_resume_state(payload, path)


def read_resume_state(
    path: str | Path,
    *,
    expected_model_keys: Mapping[str, tuple[int, ...] | None] | None = None,
) -> dict[str, Any]:
    """Load a resume sidecar with full integrity checking.

    Missing file → :class:`CheckpointIntegrityError` (also a
    ``FileNotFoundError``). Truncated/garbage → ``CheckpointIntegrityError``
    naming the file. Wrong tensor keys/shapes → ``CheckpointIntegrityError``.
    """
    state_dicts: dict[str, Mapping[str, tuple[int, ...] | None]] = {}
    if expected_model_keys is not None:
        state_dicts["model"] = expected_model_keys
        state_dicts["ema"] = expected_model_keys
    payload = load_checkpoint(
        path,
        expect=RESUME_REQUIRED_KEYS,
        state_dicts=state_dicts or None,
        allow_none=("ema", "scaler"),
    )
    if payload.get("format") != RESUME_FORMAT:
        raise CheckpointIntegrityError(
            f"resume state {path} has format {payload.get('format')!r}, "
            f"expected {RESUME_FORMAT!r}; refusing to guess"
        )
    if not isinstance(payload.get("state"), Mapping):
        raise CheckpointIntegrityError(f"resume state {path} has no usable 'state' block")
    if not isinstance(payload.get("meta"), Mapping):
        raise CheckpointIntegrityError(f"resume state {path} has no usable 'meta' block")
    return payload


def _recorded(payload: Mapping[str, Any]) -> dict[str, Any]:
    meta = payload.get("meta") or {}
    recorded: dict[str, Any] = dict(meta.get("behaviour") or {})
    for key in BEHAVIOUR_KEYS:
        if key in meta and key not in recorded:
            recorded[key] = meta[key]
    return recorded


def _flatten(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _flatten(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_flatten(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) if isinstance(value, float) else value
    return value


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) and math.isnan(right):
            return True
        return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return False
        return all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def validate_resume(
    state_payload: Mapping[str, Any],
    *,
    current_config_hash: str | None,
    current_dataset_signature: str | None,
    current_arch_hash: str | None,
    safe_overrides: Mapping[str, Any] | Sequence[str] | None = None,
) -> list[str]:
    """Classify the differences between a resume payload and the current run.

    Returns human-readable warnings for changes in :data:`SAFE_KEYS` and raises
    :class:`ResumeMismatchError` listing **all** offending changes for anything
    in :data:`UNSAFE_KEYS`.

    ``safe_overrides`` is how per-knob values reach the check, because the three
    hashes alone cannot say *which* field changed:

    * a **mapping** ``{knob: current_value}`` — the recommended form. Current
      values are compared with the recorded ones; a safe knob that differs
      yields a warning, an unsafe one raises. Unknown knob names raise
      ``ValueError`` so a typo cannot silently disable a check.
    * a **sequence of names** — the operator explicitly declares these knobs
      changed. Every name must be in :data:`SAFE_KEYS`, otherwise the call
      raises ``ResumeMismatchError`` (declaring an unsafe knob "safe" is not a
      supported escape hatch).
    * ``None`` — only the hashes are compared.

    Hash policy: an identical config hash is authoritative and per-knob
    differences are then impossible (the hash covers them), so nothing is
    raised. A *different* config hash with no per-knob information raises,
    because "I cannot tell what changed" must not be treated as "nothing
    changed".
    """
    if not isinstance(state_payload, Mapping):
        raise ResumeMismatchError("resume payload is not a mapping")
    meta = state_payload.get("meta")
    if not isinstance(meta, Mapping):
        raise ResumeMismatchError(
            "resume payload has no 'meta' block; a resume without recorded run "
            "identity cannot be validated"
        )

    warnings: list[str] = []
    reasons: list[str] = []

    recorded_dataset = meta.get("dataset_signature")
    if current_dataset_signature is not None and recorded_dataset != current_dataset_signature:
        reasons.append(
            f"dataset_signature changed: recorded {recorded_dataset!r}, "
            f"current {current_dataset_signature!r} — {UNSAFE_KEYS['dataset_signature']}"
        )

    recorded_arch = meta.get("arch_hash")
    if current_arch_hash is not None and recorded_arch != current_arch_hash:
        reasons.append(
            f"arch_hash changed: recorded {recorded_arch!r}, current "
            f"{current_arch_hash!r} — {UNSAFE_KEYS['arch_hash']}"
        )

    recorded_config = meta.get("config_hash")
    config_changed = (
        current_config_hash is not None and recorded_config != current_config_hash
    )

    declared: set[str] = set()
    compared: dict[str, Any] = {}
    if safe_overrides is None:
        pass
    elif isinstance(safe_overrides, Mapping):
        unknown = [key for key in safe_overrides if key not in BEHAVIOUR_KEYS]
        if unknown:
            raise ValueError(
                f"safe_overrides contains unknown knob(s) {unknown}; known knobs are "
                f"{list(BEHAVIOUR_KEYS)}"
            )
        compared = dict(safe_overrides)
    elif isinstance(safe_overrides, (list, tuple, set, frozenset)):
        names = [str(name) for name in safe_overrides]
        unsafe_declared = [name for name in names if name not in SAFE_KEYS]
        if unsafe_declared:
            raise ResumeMismatchError(
                "these knobs cannot be declared safe for a resume: "
                + ", ".join(
                    f"{name} ({UNSAFE_KEYS.get(name, 'unknown knob')})"
                    for name in unsafe_declared
                )
            )
        declared = set(names)
        warnings.extend(
            f"{name}: operator declared the change safe; {SAFE_KEYS[name]}"
            for name in sorted(declared)
        )
    else:
        raise TypeError(
            "safe_overrides must be a mapping, a sequence of knob names, or None"
        )

    recorded_behaviour = _recorded(state_payload)
    differences: list[tuple[str, Any, Any]] = []
    for key in sorted(compared):
        if key not in recorded_behaviour:
            if key in UNSAFE_KEYS:
                reasons.append(
                    f"{key} is an unsafe knob that the resume payload did not "
                    f"record, so the change cannot be validated — {UNSAFE_KEYS[key]}"
                )
            else:
                warnings.append(
                    f"{key}: not recorded in the resume payload, so the change cannot "
                    "be compared (the payload predates this knob)"
                )
            continue
        old = recorded_behaviour[key]
        new = compared[key]
        if not _equal(_flatten(old), _flatten(new)):
            differences.append((key, old, new))

    for key, old, new in differences:
        if key in UNSAFE_KEYS:
            reasons.append(
                f"{key} changed: recorded {old!r}, current {new!r} — {UNSAFE_KEYS[key]}"
            )
        else:
            warnings.append(
                f"{key} changed: recorded {old!r}, current {new!r} — safe because "
                f"{SAFE_KEYS[key]}"
            )

    if reasons:
        raise ResumeMismatchError(
            "resume refused; the run would not be a continuation of the checkpoint:\n  "
            + "\n  ".join(reasons),
            reasons=reasons,
        )

    if config_changed:
        explained = bool(differences) or bool(declared)
        if not explained and safe_overrides is not None and isinstance(safe_overrides, Mapping):
            warnings.append(
                "config_hash changed but no recorded behavioural knob differs; the "
                "difference is in a non-behavioural or newly added field"
            )
        elif not explained and safe_overrides is None:
            raise ResumeMismatchError(
                "config_hash changed and no per-knob values were supplied, so the "
                "change cannot be classified. Pass safe_overrides={knob: current_value} "
                f"covering at least the documented knobs {list(BEHAVIOUR_KEYS)}; "
                f"recorded hash {recorded_config!r}, current {current_config_hash!r}"
            )
        else:
            warnings.append(
                "config_hash changed (expected when a safe knob such as epochs or "
                "workers differs)"
            )
    elif current_config_hash is not None:
        warnings.append("config_hash unchanged")

    return warnings


def _require(mapping: Mapping[str, Any], key: str, label: str) -> Any:
    if key not in mapping:
        raise CheckpointIntegrityError(
            f"resume payload is missing {label!r} ({key!r}); refusing to resume "
            "with partially restored state"
        )
    value = mapping[key]
    if value is None and key != "scaler" and key != "ema":
        raise CheckpointIntegrityError(
            f"resume payload has an empty {label!r} ({key!r}); a resume without it "
            "would silently restart that component"
        )
    return value


def restore_into(
    state_payload: Mapping[str, Any],
    *,
    model: Any,
    ema: Any | None = None,
    optimizer: Any = None,
    scheduler: Any = None,
    scaler: Any = None,
    expected_model_keys: Mapping[str, tuple[int, ...] | None] | None = None,
    expected_arch_hash: str | None = None,
    restore_rng_state: bool = True,
) -> TrainingState:
    """Apply a resume payload to live objects and return the restored state.

    Every component is verified: a missing ``state_dict`` key, an unexpected
    key, a shape mismatch or a missing RNG snapshot raises instead of being
    skipped. ``optimizer``/``scheduler`` payloads are mandatory — a resume that
    quietly restarts them is a different experiment.

    Returns the :class:`TrainingState` reconstructed from the payload, so the
    caller does not have to deserialise it twice.
    """
    if not isinstance(state_payload, Mapping):
        raise CheckpointIntegrityError("resume payload is not a mapping")
    meta = state_payload.get("meta") or {}
    if expected_arch_hash is not None:
        recorded = meta.get("arch_hash")
        if recorded != expected_arch_hash:
            raise ResumeMismatchError(
                f"arch_hash mismatch: checkpoint {recorded!r}, current "
                f"{expected_arch_hash!r}"
            )

    model_sd = _require(state_payload, "model", "model state_dict")
    if expected_model_keys is not None:
        missing = [key for key in expected_model_keys if key not in model_sd]
        extra = [key for key in model_sd if key not in expected_model_keys]
        if missing or extra:
            raise CheckpointIntegrityError(
                f"model state_dict does not match the target architecture "
                f"(missing={missing[:8]}, unexpected={extra[:8]})"
            )
    model.load_state_dict(model_sd, strict=True)

    ema_sd = state_payload.get("ema")
    if ema is not None:
        if not isinstance(ema_sd, Mapping):
            raise CheckpointIntegrityError(
                "resume payload has no EMA state_dict but EMA is enabled; "
                "restarting the EMA would silently discard its history"
            )
        ema.load_state_dict(ema_sd, strict=True)

    optimizer_sd = _require(state_payload, "optimizer", "optimizer state_dict")
    optimizer.load_state_dict(optimizer_sd)
    scheduler_sd = _require(state_payload, "scheduler", "scheduler state_dict")
    scheduler.load_state_dict(scheduler_sd)

    scaler_sd = state_payload.get("scaler")
    if scaler is not None and scaler_sd is not None:
        scaler.load_state_dict(scaler_sd)

    rng_state = state_payload.get("rng")
    if restore_rng_state:
        if not isinstance(rng_state, Mapping) or not rng_state:
            raise CheckpointIntegrityError(
                "resume payload has no RNG snapshot; resuming without it would "
                "restart the augmentation/sampler stream mid-run"
            )
        if not seed_mod.restore_rng(dict(rng_state)):
            raise CheckpointIntegrityError("RNG snapshot could not be restored")

    restored = TrainingState.from_dict(_require(state_payload, "state", "training state"))
    sampler = state_payload.get("sampler")
    if isinstance(sampler, Mapping) and sampler:
        restored.sampler = {**restored.sampler, **dict(sampler)}
    return restored


def _effective_seed(config: Any, new: Any) -> Any:
    """The seed the trainer actually uses, not the parallel one in the new block.

    ``trainer._prepare`` seeds from ``config.seed``, while
    ``new_training.seed`` is a separate field that ``resolve_training_config``
    never copies into it. Recording the latter meant changing
    ``training.seed`` from 11 to 999 produced an identical recorded value, so a
    resume across two different seeds was accepted as unchanged — the sample
    order and augmentation draws would silently differ from the run being
    continued (EXP-021).
    """
    seed = getattr(config, "seed", None)
    if seed is None:
        seed = getattr(new, "seed", None)
    return seed


def _effective_optimizer_value(config: Any, optimizer: Any, name: str) -> Any:
    """The value ``build_optimizer`` resolves for ``name``, in its own order.

    The trainer passes the *run-level* ``config.lr0``/``config.lrf`` as explicit
    keywords, which outrank ``new.optimizer``; recording the block alone meant a
    ``training.lr0`` change from 0.01 to 0.5 — a fiftyfold step size — compared
    equal against the recorded ``None`` and resumed silently (EXP-021). The
    precedence here is deliberately the same one ``build_optimizer`` uses, ending
    at its default, so the record describes the run rather than the config file.
    """
    from .optimizer import DEFAULT_LR0, DEFAULT_LRF

    defaults = {"lr0": DEFAULT_LR0, "lrf": DEFAULT_LRF}
    for value in (getattr(config, name, None), getattr(optimizer, name, None)):
        if value is not None:
            return float(value)
    return float(defaults[name])


def _requested_warmup_epochs(config: Any) -> float:
    """The warmup length the operator asked for, before clamping.

    This is the *knob* and the one resume compares, because it is stable across an
    epoch-budget change. The clamped value is derived from it plus ``epochs`` and is
    recorded separately as ``warmup_epochs_effective`` for the trainer to rebuild
    the curve with.

    Recording only the clamped value made an ordinary extension look unsafe: a
    4-epoch run clamps the default ``3.0`` to ``1.5``, a 10-epoch run clamps it to
    ``3.0``, so "the same warmup, a longer budget" presented as "the operator
    changed warmup" and resume refused. The value that changed was derived from a
    knob that is allowed to change.
    """
    optimizer = getattr(getattr(config, "new", None), "optimizer", None)
    requested = getattr(optimizer, "warmup_epochs", None)
    if requested is None:
        requested = 3.0
    return float(requested)


def _effective_warmup_epochs(config: Any) -> float:
    """The warmup length the run actually uses, after clamping.

    Clamped to at most ``(epochs - 1) / 2`` so a short run still has a decay phase
    after warmup (D-024). Recorded because the trainer must restore the *same*
    warmup when it keeps a recorded span: rebuilding a 4-epoch run's schedule from a
    10-epoch config moved warmup from ``1.5`` to ``4.5`` and rewrote the learning
    rate of epochs the original run had already planned (measured through the CLI:
    ``0.001`` instead of ``0.00067`` then ``1e-05``).
    """
    optimizer = getattr(getattr(config, "new", None), "optimizer", None)
    requested = getattr(optimizer, "warmup_epochs", None)
    if requested is None:
        requested = 3.0
    limit = max(0.0, (int(getattr(config, "epochs", 1)) - 1) / 2.0)
    return float(min(float(requested), limit))


def meta_from_config(
    config: Any,
    *,
    dataset_signature: str,
    arch_hash: str,
    code_revision: Any = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ``meta`` block recorded in ``resume_state.pt``.

    The ``behaviour`` sub-dict is the per-knob record :func:`validate_resume`
    compares against; keeping it flat and explicit is what makes a safe/unsafe
    classification possible at all (a single hash can only say "something
    changed").
    """
    new = getattr(config, "new", None)
    sampling = getattr(new, "sampling", None)
    replay = getattr(new, "replay", None)
    distill = getattr(new, "distillation", None)
    l2sp = getattr(new, "l2_sp", None)
    fn = getattr(new, "fn_auxiliary", None)
    optimizer = getattr(new, "optimizer", None)
    scheduler = getattr(new, "scheduler", None)
    early = getattr(new, "early_stopping", None)
    ckpt = getattr(new, "checkpointing", None)
    evaluation = getattr(config, "evaluation", None)
    behaviour = {
        "epochs": getattr(config, "epochs", None),
        "device": getattr(config, "device", None),
        "imgsz": getattr(config, "imgsz", None),
        "batch": getattr(config, "batch", None),
        "grad_accum": getattr(new, "grad_accum", None),
        "amp": getattr(new, "amp", None),
        "deterministic": getattr(new, "deterministic", None),
        "seed": _effective_seed(config, new),
        "freeze": getattr(config, "freeze", None),
        "label_space": getattr(config, "label_space", None),
        "classes": list(getattr(config, "model_classes", ()) or ()),
        "model": getattr(config, "model", None),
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
        "optimizer": getattr(optimizer, "name", None),
        "lr0": _effective_optimizer_value(config, optimizer, "lr0"),
        "lrf": _effective_optimizer_value(config, optimizer, "lrf"),
        "weight_decay": getattr(optimizer, "weight_decay", None),
        "momentum": getattr(optimizer, "momentum", None),
        "warmup_epochs": _requested_warmup_epochs(config),
        "scheduler": getattr(scheduler, "name", None),
        "early_stopping": {"patience": getattr(early, "patience", None)},
        "checkpointing": {
            "save_period": getattr(ckpt, "save_period", None),
            "keep_periodic": getattr(ckpt, "keep_periodic", None),
        },
        "evaluation": (
            evaluation.to_dict() if hasattr(evaluation, "to_dict") else dict(evaluation or {})
        ),
    }
    payload: dict[str, Any] = {
        "format": RESUME_FORMAT,
        "config_hash": (
            config.config_hash() if hasattr(config, "config_hash") else None
        ),
        "dataset_signature": dataset_signature,
        "arch_hash": arch_hash,
        "code_revision": code_revision,
        "behaviour": behaviour,
        "derived": {
            "warmup_epochs_effective": _effective_warmup_epochs(config),
        },
        "versions": _versions(),
    }
    if extra:
        payload.update(dict(extra))
    return payload


def _versions() -> dict[str, str]:
    found: dict[str, str] = {}
    for name in ("torch", "ultralytics"):
        try:
            module = __import__(name)
        except ImportError:
            found[name] = "absent"
            continue
        found[name] = str(getattr(module, "__version__", "unknown"))
    return found


def shapes_for(module: Any) -> dict[str, tuple[int, ...]]:
    """Convenience: expected tensor shapes for :func:`read_resume_state`."""
    return state_dict_shapes(module.state_dict())


__all__ = [
    "BEHAVIOUR_KEYS",
    "RESUME_FORMAT",
    "ResumeMismatchError",
    "SAFE_KEYS",
    "UNSAFE_KEYS",
    "meta_from_config",
    "read_resume_state",
    "restore_into",
    "shapes_for",
    "validate_resume",
    "write_resume_state",
]
