"""The epoch loop: one optimizer step per batch, one validation per epoch.

Scope
-----
This module owns *the loop* and nothing else. Data, loss composition, evaluation
and checkpoint I/O each have an owner elsewhere; the trainer's job is to call
them in the right order with the right state, and to make every failure leave the
run directory in a state an operator can read.

Deliberate choices worth knowing before reading the code
--------------------------------------------------------
**One backward per batch.** ``CompositeLoss`` returns a single tensor that already
contains the weighted sum of every active term. Splitting it into several
``backward()`` calls would be slower and, worse, would let one term's gradient
accumulation interfere with another's.

**Gradient accumulation is a mean, not a sum.** With ``grad_accum=N`` each batch's
loss is divided by the number of batches in its group before ``backward``, so the
effective learning rate does not change with ``N``. The optimizer steps on the
boundary batch, and a trailing partial group is still stepped — divided by its
*own* size, not by ``N``. Dividing by ``N`` made that step ``n/N`` of a true mean
(EXP-023); dropping it instead would silently change the epoch's meaning.

**The optimizer steps before the EMA updates.** The EMA must track the
post-step weights, otherwise it lags by one step forever. This ordering is the
same one ``ultralytics.engine.trainer.BaseTrainer.optimizer_step`` uses.

**Validation runs on the EMA.** ``best.pt`` is the EMA (that is what
``strip_optimizer`` keeps), so the number that decides ``best.pt`` must come from
the EMA too. Validating the raw model and saving the EMA is how a run ends up
with a "best" checkpoint that does not match its recorded metric.

**AMP only where it is verified.** ``build_scaler`` enables fp16 AMP on CUDA
only. On MPS and CPU the scaler is constructed disabled, so the autocast region
is a no-op rather than an unverified numeric path.

Resume
------
Resume restores model/EMA/optimizer/scheduler/scaler/RNG *and* the sampler
epoch, then continues at ``state.epoch``. The sampler offset is recorded but the
supported granularity is the epoch boundary; a mid-epoch resume re-runs the
whole epoch from its recorded order, which is reproducible because the sampler
is a pure function of ``(dataset signature, seed, epoch)``.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import compat
from ..config import TrainingConfig
from ..engine import device as device_mod
from ..engine.checkpoint import (
    append_results_row,
    prune_periodic,
    save_deployment_checkpoint,
)
from ..engine.optimizer import build_optimizer
from ..engine.resume import (
    _effective_optimizer_value,
    _effective_warmup_epochs,
    meta_from_config,
    read_resume_state,
    restore_into,
    shapes_for,
    validate_resume,
    write_resume_state,
)
from ..engine.state import FitnessTracker, TrainingState, fitness_from_map
from ..interfaces import EpochRecord, LossContext, RunPaths, RunStatus
from ..logging.artifacts import prepare_run, read_json, update_run_status, write_args_yaml
from ..logging.experiment_logger import ExperimentLogger
from ..logging.manifest import build_manifest, write_manifest

RESUME_FILE = "resume_state.pt"

DATA_WORKERS = 0
"""Dataloader worker count.

``0`` (load in the main process) is the default on purpose. The legacy config
schema has no ``workers`` field, so there is nothing to inherit; and worker
processes add a second source of RNG and a second place a batch can be silently
re-ordered. This pipeline's reproducibility promise is that a resume replays the
same sample order, which is cheaper to guarantee with no workers. Raise it via
``new_training.workers`` once that field exists if loading dominates.
"""


class TrainerError(RuntimeError):
    """The loop cannot proceed; the message says what to fix."""


@dataclass
class TrainOutcome:
    """What one completed training run produced."""

    paths: RunPaths
    state: TrainingState
    history: list[dict[str, Any]] = field(default_factory=list)
    best_weights: Path | None = None
    last_weights: Path | None = None
    best_metrics: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)

    @property
    def best_fitness(self) -> float:
        return float(self.state.best_fitness)


def _move_batch(batch: Mapping[str, Any], device: Any) -> dict[str, Any]:
    """Copy a batch to the device and normalise images to ``[0, 1]`` floats.

    The loader hands back ``uint8`` images (that is what ``YOLODataset`` produces
    and what keeps host memory small); the network needs float. This is the exact
    transformation ``DetectionTrainer.preprocess_batch`` performs, re-implemented
    here because this pipeline owns its loop.
    """
    import torch

    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    if "img" in moved:
        image = moved["img"]
        moved["img"] = image.float() / 255.0 if image.dtype == torch.uint8 else image.float()
    return moved


def _mean_losses(totals: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return {key: 0.0 for key in totals}
    return {key: value / count for key, value in totals.items()}


def _accumulate(totals: dict[str, float], values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            totals[key] = totals.get(key, 0.0) + number


def _clone_sample_set(sample_set: Any, samples: Sequence[Any]) -> Any:
    """A sample set with ``samples``, preserving the dataset-version extras.

    ``DatasetSampleSet`` carries ``dataset_dir``/``classes``/``replay_ratio``
    that later stages read; dropping them by constructing a bare ``SampleSet``
    would silently disable the class-space check and the replay accounting. The
    cached signature is dropped on purpose: a filtered set has a different
    content signature, and a stale one would make a resume believe the dataset
    had not changed.
    """
    from ..data.metadata import DatasetSampleSet

    if isinstance(sample_set, DatasetSampleSet):
        return DatasetSampleSet(
            samples=list(samples),
            dataset_dir=sample_set.dataset_dir,
            classes=sample_set.classes,
            replay_ratio=sample_set.replay_ratio,
            notes=list(sample_set.notes),
        )
    return type(sample_set)(samples=list(samples))


def _load_for_report(checkpoint: Path, device: Any) -> Any:
    """Load a stripped deployment checkpoint as an eval-mode ``DetectionModel``.

    The ``weights/`` artifacts are ultralytics-conventional: ``strip_optimizer``
    has already replaced ``model`` with the EMA, cast it to FP16 and frozen it.
    ``load_checkpoint`` restores FP32 and eval mode, which is what inference
    needs — feeding an FP16 module the FP32 input this module builds would
    fail, and leaving a module in train mode would make BatchNorm use batch
    statistics on a single image.
    """
    from ultralytics.nn.tasks import load_checkpoint

    model, _ = load_checkpoint(str(checkpoint), device="cpu", inplace=True, fuse=False)
    model.float().eval()
    if device is not None:
        model.to(device)
    return model


def _freeze_layers(model: Any, freeze: int | None) -> list[str]:
    """Freeze the first ``freeze`` layers, ultralytics-style (``model.<i>.``).

    ``.dfl`` is always frozen: the DFL projection is a fixed integral, and
    ultralytics freezes it unconditionally in every training run. Reproducing
    that here keeps a frozen-layer count meaning the same thing in both
    pipelines.
    """
    if not freeze or freeze <= 0:
        frozen: list[str] = []
        targets = [".dfl"]
    else:
        frozen = [f"model.{index}." for index in range(int(freeze))]
        targets = frozen + [".dfl"]
    names: list[str] = []
    for name, parameter in model.named_parameters():
        if any(target in name for target in targets):
            parameter.requires_grad_(False)
            names.append(name)
    return names


CLASS_ROW_PATTERN = re.compile(r"\.cv3\.\d+\.2\.(?:weight|bias)$")


def _is_class_row(name: str) -> bool:
    """Whether a state name is one of the per-class projection rows.

    The three ``cv3.<level>.2`` convolutions each hold an ``nc``-row weight and an
    ``nc``-entry bias. Every other ``cv3`` parameter is a hidden channel shared by
    all classes, which is exactly the part that must stay pretrained for a frozen
    row to keep meaning what it meant.

    Anchored on ``\\.cv3\\.\\d+\\.2\\.(weight|bias)$`` rather than a substring test:
    a substring test would also match a hypothetical ``cv3.2.2.bn.weight``, and
    selecting a BatchNorm scale as if it were a class row would silently widen the
    trainable set.
    """
    return bool(CLASS_ROW_PATTERN.search(name))


def _freeze_trunk(model: Any) -> tuple[list[str], list[str]]:
    """Freeze everything but the per-class projection rows, returning both lists.

    This is the structural retention mechanism. A frozen class row is only frozen
    if the features it reads are frozen too: the measured failure (KI-027) was a
    row that drifted by exactly ``0.0`` and still died, because the shared trunk
    moved under it. Freezing the trunk removes that possibility instead of
    penalising it, which is the only form of retention that survived measurement.
    """
    trainable: list[str] = []
    frozen: list[str] = []
    for name, parameter in model.named_parameters():
        if _is_class_row(name):
            parameter.requires_grad_(True)
            trainable.append(name)
        else:
            parameter.requires_grad_(False)
            frozen.append(name)
    return trainable, frozen


def _snapshot_masked_rows(model: Any, mask: Any) -> list[tuple[Any, Any, Any]]:
    """Capture the class rows the mask will never train.

    A frozen class row is not actually frozen by a zero gradient: AdamW applies
    *decoupled* weight decay to every parameter in the optimizer, so a row whose
    gradient is exactly zero still shrinks by ``lr * weight_decay`` per step.
    Measured on the two 12-epoch runs, the unmasked rows drifted by up to
    ``2.8e-3`` while their gradients were identically zero, and the bias rows
    (which carry no decay) did not move at all — the signature of decoupled
    decay rather than a gradient leak.

    Over 12 epochs that is enough to move a rare class's firing count, which is
    the difference measured between the two runs (92.7% vs 88.9% frozen-class
    retention). Snapshotting the values and restoring them after each step makes
    "the frozen rows did not move" an exact property rather than an approximate
    one.
    """
    import torch

    keep: list[tuple[Any, Any, Any]] = []
    if mask is None:
        return keep
    trainable = torch.as_tensor(mask).bool().reshape(-1)
    for name, parameter in model.named_parameters():
        if not _is_class_row(name) or not parameter.requires_grad:
            continue
        width = parameter.shape[0]
        if int(trainable.numel()) != width:
            continue
        frozen_rows = ~trainable
        if not bool(frozen_rows.any()):
            continue
        keep.append((parameter, frozen_rows, parameter.detach().clone()))
    return keep


def _restore_masked_rows(snapshot: list[tuple[Any, Any, Any]]) -> None:
    """Undo any movement in the rows the class mask excludes."""
    import torch

    for parameter, frozen_rows, original in snapshot:
        with torch.no_grad():
            parameter[frozen_rows] = original[frozen_rows]


def _pin_batch_norm(model: Any) -> list[str]:
    """Stop every BatchNorm from updating its running statistics.

    Ultralytics does this for ``freeze``-ed layers in ``_model_train`` because a
    frozen convolution whose normalisation keeps moving is not frozen. Measured
    on the 50-epoch run, the running variance had drifted by a median of 101x and
    the class branch by up to 1553x, which is how a bit-identical class row
    stopped firing.

    Pinning ``momentum`` at ``0.0`` freezes the running statistics, but that is
    only half the job: in training mode BatchNorm normalises with *batch*
    statistics regardless of momentum, so a frozen row would read features
    normalised differently from inference. Returning the module names lets
    :func:`_hold_frozen_batch_norm` put them back in eval mode every epoch, which
    is what makes the frozen trunk behave identically in training and evaluation.
    """
    pinned: list[str] = []
    import torch.nn as nn

    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.momentum = 0.0
            module.track_running_stats = True
            pinned.append(name)
    return pinned


def _hold_frozen_batch_norm(model: Any, names: Sequence[str]) -> int:
    """Put the named BatchNorm modules back into eval mode after ``model.train()``.

    ``Module.train()`` is recursive, so the epoch's ``set_train_mode`` call
    undoes this; it has to be re-applied per epoch. Returns how many modules were
    held, which the trainer logs so a silently-dropped regime is visible.
    """
    if not names:
        return 0
    import torch.nn as nn

    wanted = set(names)
    held = 0
    for name, module in model.named_modules():
        if name in wanted and isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            held += 1
    return held



def _results_row(record: EpochRecord, train: Mapping[str, float], val: Mapping[str, float]) -> dict[str, Any]:
    """Map one epoch onto the ultralytics ``results.csv`` column set."""
    metrics = record.metrics
    return {
        "epoch": record.epoch,
        "time": round(float(record.elapsed_s), 6),
        "train/box_loss": train.get("box_loss"),
        "train/cls_loss": train.get("cls_loss"),
        "train/dfl_loss": train.get("dfl_loss"),
        "metrics/precision(B)": metrics.get("precision"),
        "metrics/recall(B)": metrics.get("recall"),
        "metrics/mAP50(B)": metrics.get("map50"),
        "metrics/mAP50-95(B)": metrics.get("map50_95"),
        "val/box_loss": val.get("box_loss"),
        "val/cls_loss": val.get("cls_loss"),
        "val/dfl_loss": val.get("dfl_loss"),
        "lr/pg0": record.lr,
        "lr/pg1": record.lr,
        "lr/pg2": record.lr,
    }


def _train_args(config: TrainingConfig, resolved_device: str | None) -> dict[str, Any]:
    """The ``train_args`` block written into every checkpoint and ``args.yaml``.

    Keys are ultralytics names so ``strip_optimizer`` keeps them (it filters
    ``train_args`` down to ``DEFAULT_CFG_KEYS``) and so a consumer reading a
    checkpoint sees a familiar dict.
    """
    return {
        "model": config.weights,
        "data": str(config.dataset_yaml),
        "epochs": int(config.epochs),
        "imgsz": int(config.imgsz),
        "batch": int(config.batch),
        "device": resolved_device,
        "seed": int(config.seed),
        "freeze": config.freeze,
        "project": str(config.project),
        "name": config.run_dir.name,
        "task": "detect",
        "mode": "train",
        "exist_ok": True,
        "single_cls": False,
        "label_space": config.label_space,
        "classes": list(config.classes),
        "lr0": _effective_optimizer_value(config, config.new.optimizer, "lr0"),
        "lrf": _effective_optimizer_value(config, config.new.optimizer, "lrf"),
        "deterministic": bool(config.new.deterministic),
        "amp": bool(config.new.amp),
        "grad_accum": int(config.new.grad_accum),
        "ema": bool(config.new.ema),
        "distillation": bool(config.new.distillation.enabled),
        "l2_sp": bool(config.new.l2_sp.enabled),
        "fn_auxiliary": bool(config.new.fn_auxiliary.enabled),
        "class_support_positive_only": bool(config.new.class_support.positive_only),
        "replay_ratio": float(config.new.replay.ratio),
    }


class Trainer:
    """Drives one run from a resolved config to a written ``best.pt``.

    The object is single-use: :meth:`fit` prepares the run directory, trains,
    evaluates and returns a :class:`TrainOutcome`. Construction is cheap and
    side-effect free, so a caller can build one to inspect its resolved settings
    without touching the filesystem.
    """

    def __init__(
        self,
        config: TrainingConfig,
        *,
        dataset_yaml: Mapping[str, Any] | None = None,
        resume: Path | None = None,
        evaluate: bool = False,
        holdout_cameras: Sequence[str] | None = None,
    ) -> None:
        self.config = config
        self.dataset_yaml = dict(dataset_yaml or {})
        self.resume_from = Path(resume) if resume is not None else None
        self.evaluate_after = bool(evaluate)
        self.holdout_cameras = list(holdout_cameras or ())
        self.paths = RunPaths.under(Path(config.run_dir))
        self.logger: ExperimentLogger | None = None
        self.state = TrainingState()
        self.tracker = FitnessTracker(patience=int(config.new.early_stopping.patience))
        self._student: Any = None
        self._pinned_batch_norm: list[str] = []
        self._masked_rows: list[tuple[Any, Any, Any]] = []
        self._teacher: Any = None
        self._ema: Any = None
        self._loss: Any = None
        self._detection: Any = None
        self._class_mask: Any = None
        self._optimizer: Any = None
        self._loaders: Any = None
        self._sample_set: Any = None
        self._device: Any = None
        self._resolved_device: str | None = None
        self._manifest: dict[str, Any] = {}
        self._seed_info: dict[str, Any] = {}
        self._existing_run: dict[str, Any] = {}
        self._arch_hash = ""
        self._train_args: dict[str, Any] = {}
        self._history: list[dict[str, Any]] = []
        self._best_metrics: dict[str, Any] = {}


    def fit(self) -> TrainOutcome:
        """Run the whole lifecycle, recording a failure in ``run.json``."""
        self._prepare()
        try:
            self._build()
            self._loop()
            outcome = self._finish()
        except BaseException as exc:
            self._record_failure(exc)
            raise
        update_run_status(self.paths, RunStatus.COMPLETED)
        return outcome


    def _prepare(self) -> None:
        """Resolve data, build the run tree and write the manifest."""
        compat.require_ml()
        from ..data.metadata import build_sample_index
        from ..data.split_validator import assert_no_leakage
        from ..seed import seed_everything

        seed_info = seed_everything(
            int(self.config.seed), deterministic=bool(self.config.new.deterministic)
        )
        self._seed_info = seed_info
        self._resolved_device = device_mod.resolve_device(self.config.device)
        self._device = device_mod.torch_device(self._resolved_device)

        replay_dir = None
        if self.config.new.replay.dataset:
            replay_dir = Path(self.config.new.replay.dataset).expanduser()
        dataset_dir = Path(self.config.dataset_yaml).parent
        self._sample_set = build_sample_index(
            dataset_dir,
            replay_dir=replay_dir,
            replay_ratio=float(self.config.new.replay.ratio),
        )
        self._leakage = assert_no_leakage(self._sample_set)
        self._holdout: Any = None
        if self.holdout_cameras:
            self._sample_set = self._apply_holdout(self._sample_set)
        self._assert_validation_is_measurable()

        self._train_args = _train_args(self.config, self._resolved_device)
        self._existing_run = read_json(self.paths.root / "run.json") or {}
        prepare_run(
            self.paths.root,
            config=self.config,
            resolved_config=self.config,
        )

    def _build(self) -> None:
        """Construct model, teacher, loaders, criterion, loss, optimizer, EMA."""
        from ..data.loader import build_loaders
        from ..losses.composite import CompositeLoss
        from ..losses.detection import NativeDetectionLoss
        from ..models.model_factory import build_student
        from ..models.teacher import Teacher

        names = self._names()
        model, student = build_student(
            self.config.weights,
            nc=len(names),
            names=names,
            imgsz=self.config.imgsz,
            overrides={"data": str(self.config.dataset_yaml)},
            allow_head_rebuild=self._allows_head_rebuild(len(names)),
        )
        model.to(self._device)
        from ..models.model_factory import arch_hash

        self._arch_hash = arch_hash(model)
        self._write_manifest()
        frozen = _freeze_layers(model, self.config.freeze)
        if frozen and self.logger is not None:
            self.logger.log_event("freeze", layers=len(frozen), names=frozen[:8])
        trunk_frozen: list[str] = []
        pinned: list[str] = []
        if self.config.new.class_support.trunk == "frozen":
            trainable_rows, trunk_frozen = _freeze_trunk(model)
            pinned = _pin_batch_norm(model)
            if self.logger is not None:
                self.logger.log_event(
                    "trunk",
                    policy="frozen",
                    trainable_rows=len(trainable_rows),
                    frozen_tensors=len(trunk_frozen),
                    pinned_batch_norm=len(pinned),
                )
        self._student = student
        self._pinned_batch_norm = list(pinned)

        self._teacher = None
        if self.config.new.distillation.enabled:
            teacher_weights = self.config.new.distillation.teacher or self.config.weights
            teacher_model, _ = build_student(
                teacher_weights,
                nc=len(names),
                names=names,
                imgsz=self.config.imgsz,
                overrides={"data": str(self.config.dataset_yaml)},
                allow_head_rebuild=self._allows_head_rebuild(len(names)),
            )
            self._teacher = Teacher(teacher_model, nc=len(names), names=names, device=self._device)
            self._assert_shared_class_space()

        self._loaders = build_loaders(
            self._sample_set,
            data_yaml=self.dataset_yaml,
            imgsz=self.config.imgsz,
            batch=self.config.batch,
            workers=int(getattr(self.config.new, "workers", DATA_WORKERS) or DATA_WORKERS),
            seed=self.config.seed,
            sampling=self.config.new.sampling,
            augment_hyp=self.config.augment,
            device=self._resolved_device,
            mosaic=self.config.augment.get("mosaic"),
            close_mosaic=int(self.config.augment.get("close_mosaic") or 0),
            total_epochs=int(self.config.epochs),
        )
        if self.logger is not None:
            schedule = getattr(self._loaders, "mosaic_schedule", None)
            if schedule is not None:
                self.logger.log_event("mosaic", **schedule.to_dict())

        self._class_mask = self._build_class_mask(model, names)
        self._masked_rows = _snapshot_masked_rows(model, self._class_mask)
        self._report_class_support(names)
        self._detection = NativeDetectionLoss(
            model,
            class_mask=self._class_mask,
            positive_only=bool(self.config.new.class_support.positive_only),
        )
        self._loss = CompositeLoss.build(
            self._detection,
            student=student,
            distillation_config=self.config.new.distillation,
            l2_sp_config=self.config.new.l2_sp,
            fn_config=self.config.new.fn_auxiliary,
            teacher_available=self._teacher is not None,
            score_threshold=self.config.new.distillation.score_threshold,
            box_threshold=self.config.new.distillation.box_threshold,
        )
        self._optimizer = build_optimizer(
            model,
            self.config.new.optimizer,
            epochs=int(self.config.epochs),
            scheduler_cfg=self.config.new.scheduler,
            lr0=self.config.lr0,
            lrf=self.config.lrf,
            weight_decay=self.config.augment.get("weight_decay"),
            warmup_epochs=self._effective_warmup(),
            device=self._resolved_device,
            amp=bool(self.config.new.amp),
        )
        if self.config.new.ema:
            from ultralytics.utils.torch_utils import ModelEMA

            self._ema = ModelEMA(model)
            self._ema.ema.to(self._device)

        if self.logger is not None:
            self.logger.log_event(
                "model",
                arch_hash=self._arch_hash,
                parameters=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                frozen_layers=len(frozen),
                loss=self._loss.describe(),
                ema=self._ema is not None,
            )
            self.logger.log_event("sampling", **dict(self._loaders.sampling_report))

        if self.resume_from is not None:
            self._restore()


    def _restore(self) -> None:
        """Load the resume sidecar and continue from its epoch."""
        assert self.resume_from is not None
        payload = read_resume_state(
            self.resume_from, expected_model_keys=shapes_for(self._student.model)
        )
        meta = payload.get("meta") or {}
        warnings = validate_resume(
            payload,
            current_config_hash=self.config.config_hash(),
            current_dataset_signature=self._sample_set.signature(),
            current_arch_hash=self._arch_hash,
            safe_overrides=self._current_behaviour(),
        )
        if self.logger is not None:
            for message in warnings:
                self.logger.log(f"resume warning: {message}", level="warn")
            self.logger.log_event("resume", epoch=meta.get("behaviour", {}).get("epochs"))
        self.state = restore_into(
            payload,
            model=self._student.model,
            ema=self._ema.ema if self._ema is not None else None,
            optimizer=self._optimizer.optimizer,
            scheduler=self._optimizer.scheduler,
            scaler=self._optimizer.scaler,
            expected_arch_hash=self._arch_hash,
        )
        self._restore_schedule_span(meta, payload)
        self._history = [dict(row) for row in self.state.history]
        self.tracker = FitnessTracker(
            best_fitness=self.state.best_fitness,
            best_epoch=self.state.best_epoch,
            patience=int(self.config.new.early_stopping.patience),
            epochs_without_improvement=self.state.epochs_without_improvement,
        )
        self._best_metrics = {
            "fitness": self.state.best_fitness,
            "best_epoch": self.state.best_epoch,
        }


    def _loop(self) -> None:
        import torch

        assert self._loaders is not None
        accum = max(1, int(self.config.new.grad_accum))
        total_epochs = int(self.config.epochs)
        start = int(self.state.epoch)

        for epoch in range(start, total_epochs):
            if self.state.stopped:
                break
            began = time.time()
            self.state.begin_epoch(epoch)
            self._loaders.set_epoch(epoch)
            if self._ema is not None:
                self._ema.ema.train()
            self._student.set_train_mode()
            pinned = getattr(self, "_pinned_batch_norm", None)
            if pinned:
                _hold_frozen_batch_norm(self._student.model, pinned)

            lr = self._optimizer.lr_at(epoch)
            for group in self._optimizer.optimizer.param_groups:
                group["lr"] = lr

            totals: dict[str, float] = {}
            batches = 0
            pending = 0
            self._optimizer.zero_grad()

            per_epoch = int(self._loaders.batches_per_epoch)
            for batch in self._loaders.train:
                moved = _move_batch(batch, self._device)
                group_size = min(accum, per_epoch - (batches - pending))
                loss_tensor, components, weights = self._step(moved, group_size)
                pending += 1
                batches += 1
                self.state.advance_batch()
                _accumulate(totals, components)

                boundary = pending >= accum or batches >= per_epoch
                if boundary:
                    self._optimizer.scaler.unscale_(self._optimizer.optimizer)
                    torch.nn.utils.clip_grad_norm_(self._student.parameters(), max_norm=10.0)
                    self._optimizer.scaler.step(self._optimizer.optimizer)
                    self._optimizer.scaler.update()
                    self._optimizer.zero_grad()
                    masked = getattr(self, "_masked_rows", None)
                    if masked:
                        _restore_masked_rows(masked)
                    if self._ema is not None:
                        self._ema.update(self._student.model)
                    self.state.advance_step()
                    pending = 0

            train_losses = _mean_losses(totals, batches)
            validation = self._validate(epoch)
            metrics = self._metric_view(validation)
            fitness = fitness_from_map(metrics.get("map50", 0.0), metrics.get("map50_95", 0.0))

            record = EpochRecord(
                epoch=epoch,
                global_step=int(self.state.global_step),
                lr=float(lr),
                losses=train_losses,
                metrics=metrics,
                fitness=fitness,
                elapsed_s=time.time() - began,
            )
            improved = self.state.end_epoch(
                fitness=fitness,
                record=record.to_dict(),
                patience=int(self.config.new.early_stopping.patience),
            )
            record.is_best = improved
            self._history.append(record.to_dict())
            if improved:
                self._best_metrics = {**metrics, "fitness": fitness, "best_epoch": epoch}

            self._checkpoint_epoch(epoch, record, train_losses, metrics, validation, improved)

            if self.logger is not None:
                self.logger.log_epoch_end(
                    record,
                    best_fitness=self.state.best_fitness,
                    best_epoch=self.state.best_epoch,
                    improved=improved,
                )
            self._optimizer.step_scheduler()

    def _step(
        self, batch: dict[str, Any], divisor: int
    ) -> tuple[Any, dict[str, Any], dict[str, float]]:
        """One forward + backward for one batch, scaled by its group's size.

        ``divisor`` is the number of batches that will contribute to the step this
        batch belongs to — ``grad_accum`` for a full group, and the remainder for
        the trailing partial group at the end of an epoch. Dividing by the full
        ``grad_accum`` in the partial group makes that step ``n/accum`` of a true
        mean; measured with ``batches_per_epoch=4, grad_accum=3`` the trailing
        single-batch step carried ``1/3`` of its batches' average gradient, so half
        that epoch's steps were wrongly weighted (EXP-023).

        The divisor is decided *before* the batch is processed, which is why
        ``_loop`` computes it rather than passing a constant; a trailing group
        cannot know its own size until the epoch's batch count is known.
        """
        images = batch["img"]
        preds = self._student.raw_forward(images)
        teacher_preds = None
        if self._teacher is not None:
            teacher_preds = self._teacher.raw_forward(images)

        ctx = LossContext(
            batch=batch,
            preds=preds,
            teacher_preds=teacher_preds,
            criterion=self._detection,
            student=self._student,
            teacher=self._teacher,
            epoch=int(self.state.epoch),
            step=int(self.state.global_step),
            imgsz=int(self.config.imgsz),
        )
        total, components, weights = self._loss.compute_tensor(ctx)
        scaled = total / max(int(divisor), 1)
        if self._optimizer.scaler.is_enabled():
            self._optimizer.scaler.scale(scaled).backward()
        else:
            scaled.backward()
        return total, {key: float(value) for key, value in components.items()}, weights


    def _validate(self, epoch: int) -> dict[str, Any]:
        """Validate the EMA (or the model when EMA is disabled)."""
        from ..evaluation.validator import validate

        settings = self.config.evaluation
        model = self._ema.ema if self._ema is not None else self._student.model
        if self._ema is not None:
            self._ema.ema.eval()
        payload = validate(
            model,
            dataset_yaml=Path(self.config.dataset_yaml),
            settings=settings,
            split="val",
            save_dir=self.paths.evaluation / "validation" / f"epoch{epoch}",
        )
        if self.logger is not None:
            self.logger.log_validation(payload, epoch=epoch)
        return payload

    @staticmethod
    def _metric_view(payload: Mapping[str, Any]) -> dict[str, float]:
        if payload.get("skipped"):
            return {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}
        return {
            "precision": float(payload.get("precision", 0.0) or 0.0),
            "recall": float(payload.get("recall", 0.0) or 0.0),
            "map50": float(payload.get("map50", 0.0) or 0.0),
            "map50_95": float(payload.get("map50_95", 0.0) or 0.0),
        }


    def _checkpoint_epoch(
        self,
        epoch: int,
        record: EpochRecord,
        train_losses: Mapping[str, float],
        metrics: Mapping[str, float],
        validation: Mapping[str, Any],
        improved: bool,
    ) -> None:
        model = self._ema.ema if self._ema is not None else self._student.model
        deploy_metrics = {
            **dict(metrics),
            "fitness": float(record.fitness),
            "epoch": int(epoch),
        }

        last_path = self.paths.weights / "last.pt"
        save_deployment_checkpoint(
            model,
            path=last_path,
            epoch=epoch,
            best_fitness=float(self.state.best_fitness),
            train_args=self._train_args,
            metrics=deploy_metrics,
            ema=None,
            strip=True,
        )
        if improved:
            save_deployment_checkpoint(
                model,
                path=self.paths.weights / "best.pt",
                epoch=epoch,
                best_fitness=float(self.state.best_fitness),
                train_args=self._train_args,
                metrics=deploy_metrics,
                ema=None,
                strip=True,
            )

        append_results_row(
            self.paths.root / "results.csv",
            _results_row(record, train_losses, validation.get("losses", {}) or {}),
        )
        self._write_resume(epoch)
        self._maybe_periodic(epoch)

        if self.logger is not None:
            self.logger.log_checkpoint(last_path, epoch=epoch, best=bool(improved))

    def _write_resume(self, epoch: int) -> None:
        meta = meta_from_config(
            self.config,
            dataset_signature=self._sample_set.signature(),
            arch_hash=self._arch_hash,
            extra={"epoch": int(epoch)},
        )
        write_resume_state(
            self.paths.checkpoints / RESUME_FILE,
            model=self._student.model,
            ema=self._ema.ema if self._ema is not None else None,
            optimizer=self._optimizer.optimizer,
            scheduler=self._optimizer.scheduler,
            scaler=self._optimizer.scaler,
            state=self.state,
            meta=meta,
        )

    def _maybe_periodic(self, epoch: int) -> None:
        every = int(self.config.new.checkpointing.save_period)
        if every <= 0:
            return
        if (epoch + 1) % every != 0:
            return
        model = self._ema.ema if self._ema is not None else self._student.model
        target = self.paths.periodic / f"epoch{epoch + 1}.pt"
        save_deployment_checkpoint(
            model,
            path=target,
            epoch=epoch,
            best_fitness=float(self.state.best_fitness),
            train_args=self._train_args,
            metrics={"fitness": float(self.state.best_fitness)},
            ema=None,
            strip=True,
        )
        removed = prune_periodic(self.paths.periodic, int(self.config.new.checkpointing.keep_periodic))
        if self.logger is not None:
            self.logger.log_checkpoint(target, epoch=epoch, pruned=len(removed))


    def _finish(self) -> TrainOutcome:
        best = self.paths.weights / "best.pt"
        last = self.paths.weights / "last.pt"
        if not best.is_file() and last.is_file():
            best = last
        validation: dict[str, Any] = {}
        if self.evaluate_after:
            validation = self._evaluate_best()
        elif best.is_file():
            self._write_evaluation_reports(best)
        if self.logger is not None:
            self.logger.log_run_end(
                RunStatus.COMPLETED.value,
                best_fitness=float(self.state.best_fitness),
                best_epoch=int(self.state.best_epoch),
                epochs_run=len(self._history),
                weights=str(best),
            )
        return TrainOutcome(
            paths=self.paths,
            state=self.state,
            history=list(self._history),
            best_weights=best if best.is_file() else None,
            last_weights=last if last.is_file() else None,
            best_metrics=dict(self._best_metrics),
            validation=validation,
        )

    def _evaluate_best(self) -> dict[str, Any]:
        from ..evaluation.validator import validate

        target = self.paths.weights / "best.pt"
        if not target.is_file():
            return {"skipped": True, "reason": "no best.pt to evaluate"}
        payload = validate(
            str(target),
            dataset_yaml=Path(self.config.dataset_yaml),
            settings=self.config.evaluation,
            split="val",
            save_dir=self.paths.evaluation / "final",
        )
        if self.logger is not None:
            self.logger.log_event("final_evaluation", **self._metric_view(payload))
        self._write_evaluation_reports(target)
        return payload

    def _write_evaluation_reports(self, checkpoint: Path) -> dict[str, Any]:
        """Produce the per-camera / per-class / FN / holdout documents for a run.

        This is the step that was missing: the report modules were correct and
        unit-tested, but nothing in a run ever called them, so a finished run
        directory carried empty ``evaluation/reports`` and
        ``diagnostics/false_negatives`` directories. The evidence that a model
        regressed on one camera existed nowhere an operator would look.

        Failures are logged and re-raised: a report that cannot be written is a
        broken deliverable, not a warning, but the run's weights are already on
        disk so the operator needs the traceback *and* the run directory.
        """
        from ..evaluation.reports import evaluate_checkpoint

        names = self._names()
        settings = self.config.evaluation
        written: dict[str, str] = {}
        try:
            measurement = evaluate_checkpoint(
                self.paths,
                checkpoint,
                self._sample_set.by_split("val"),
                names=names,
                settings=settings,
                name="student",
                dataset=self.config.dataset_version,
                device=self._device,
            )
            written = dict(measurement.get("written") or {})
            if self.logger is not None:
                counts = (measurement.get("counts") or {})
                self.logger.log_event(
                    "evaluation_reports",
                    counts=counts,
                    worst_camera=(
                        measurement["camera_report"].worst_camera
                        if not measurement.get("skipped")
                        else None
                    ),
                )
        except Exception as exc:
            if self.logger is not None:
                self.logger.log_error(f"evaluation reports failed: {type(exc).__name__}: {exc}")
            raise

        if self.holdout_cameras:
            written.update(self._write_holdout_reports(checkpoint, names, settings))
        return written

    def _write_holdout_reports(
        self,
        checkpoint: Path,
        names: Mapping[int, str],
        settings: Any,
    ) -> dict[str, str]:
        """Leave-one-camera-out evaluation for the cameras the operator named.

        ``select_holdout`` refuses a camera that occurs nowhere, so a typo in
        ``--holdout-cameras`` surfaces as an error instead of a report about an
        empty set. The held-out samples are materialized into the run's own
        ``evaluation/holdout`` directory rather than reusing the training
        split: evaluating the val split while claiming it is held out would
        report a number the model was selected on.
        """
        from ..evaluation.holdout import evaluate_holdout, select_holdout, to_markdown
        from ..evaluation.predictions import infer_population
        from ..evaluation.reports import write_holdout

        model = _load_for_report(checkpoint, self._device)
        selection = self._holdout or select_holdout(self._sample_set, self.holdout_cameras)

        def evaluator(dataset_yaml: Path, split: str) -> dict[str, Any]:
            """Score the selection's own samples, not the materialised copy.

            ``materialize_holdout`` copies images and labels but has no camera
            metadata to copy, so re-indexing the materialised directory yields
            every sample under ``unknown`` — measured: a report headed "held
            out: camB" whose entire camera table was ``unknown``. The directory
            is still written because it is the reproducible artifact, but the
            measurement must come from samples that still know their camera.
            """
            from ..evaluation.camera_metrics import camera_metrics

            samples = selection.evaluation if split == "test" else selection.train
            population = infer_population(
                model,
                samples,
                settings=settings,
                names=names,
            )
            report = camera_metrics(
                population.detections,
                population.ground_truth,
                settings=settings,
            )
            return report.to_dict()

        report = evaluate_holdout(
            selection,
            evaluator,
            destination=self.paths.evaluation / "holdout",
            classes=[names[index] for index in sorted(names)],
            link=True,
        )
        return {
            key: str(path)
            for key, path in write_holdout(self.paths, report, renderer=to_markdown).items()
        }


    def _record_failure(self, exc: BaseException) -> None:
        message = f"{type(exc).__name__}: {exc}"
        if self.logger is not None:
            try:
                self.logger.log_error(message)
                self.logger.log_run_end(RunStatus.FAILED.value, error=message)
            except Exception:
                pass
        try:
            update_run_status(self.paths, RunStatus.FAILED, error=message)
        except Exception:
            pass

    def _write_manifest(self) -> None:
        """Write ``manifest.json`` once the architecture hash is known.

        The manifest is written here rather than in :meth:`_prepare` because
        ``arch_hash`` needs a *built model* — passing the weights path to it
        silently produced an empty hash, which in turn silently disabled
        architecture checking on resume. Writing the manifest later is cheap; a
        resume check that cannot fire is not.
        """
        self._manifest = build_manifest(
            config=self.config,
            dataset_signature=self._sample_set.signature(),
            arch_hash=self._arch_hash,
            seed_info=self._seed_info,
            run_id=self._existing_run.get("run_id"),
            created_at=self._existing_run.get("created_at"),
            extra={
                "split_validation": self._leakage,
                "holdout": (
                    {
                        "held_out_cameras": list(self._holdout.held_out_cameras),
                        "training_cameras": list(self._holdout.training_cameras),
                        "train_samples": len(self._holdout.train),
                        "eval_samples": len(self._holdout.evaluation),
                        "missing_cameras": list(self._holdout.missing_cameras),
                    }
                    if self._holdout is not None
                    else None
                ),
            },
        )
        write_manifest(self.paths, self._manifest)
        self.logger = ExperimentLogger(self.paths, run_id=self._manifest.get("run_id"))
        self.logger.log_run_start(
            model=self.config.model,
            dataset_version=self.config.dataset_version,
            epochs=self.config.epochs,
            imgsz=self.config.imgsz,
            batch=self.config.batch,
            device=self._resolved_device,
        )
        write_args_yaml(self.paths, self._train_args)
        self.logger.log_event(
            "dataset",
            signature=self._sample_set.signature(),
            samples=len(self._sample_set),
            errors=len(self._leakage.get("errors", [])),
            warnings=len(self._leakage.get("warnings", [])),
        )

    def _allows_head_rebuild(self, nc: int) -> bool:
        """Whether a class-space mismatch may be resolved by rebuilding the head.

        This reproduces the legacy ``label_space`` semantics exactly, because
        they are a *policy* about class spaces and not an implementation detail:

        * ``coco80`` — the model keeps its 80-class head and the 72 unconfigured
          columns are frozen by the label-space masking. A mismatch is therefore
          a configuration error, never something to "fix" by rebuilding: doing so
          would throw away every learned class column including the ones this
          deployment actually predicts.
        * ``subset`` — the dataset *is* the class space, so the head must match
          it. Ultralytics does the same thing internally
          (``DetectionTrainer.get_model`` constructs ``DetectionModel(nc=...)``
          and then loads whatever pretrained weights still fit), which is why
          this is not a deviation: a 2-class subset run is expected to start from
          a 2-class head warm-started off the backbone and box branch.
        """
        if str(self.config.label_space) == "coco80":
            return False
        return True

    def _effective_warmup(self) -> float:
        """Warmup length clamped so a short run still has a schedule after it.

        ``build_optimizer`` refuses ``warmup_epochs >= epochs``, and that refusal
        is right: a schedule that never leaves warmup is not a schedule. But the
        default warmup is 3 epochs, which would make *every* run shorter than four
        epochs impossible — including the 1-2 epoch smoke runs an operator uses to
        check a config before committing a GPU-day.

        Ultralytics tolerates the contradiction by letting warmup silently
        consume the whole run. Clamping to at most half the run keeps the warmup
        phase meaningful and always leaves decay behind it, and it is recorded in
        the run manifest (via ``meta_from_config``) so the effective schedule is
        never a surprise.
        """
        requested = self.config.new.optimizer.warmup_epochs
        epochs = int(self.config.epochs)
        if requested is None:
            requested = 3.0
        effective = _effective_warmup_epochs(self.config)
        if effective < float(requested) and self.logger is not None:
            self.logger.log_event(
                "warmup_clamped",
                requested=float(requested),
                effective=effective,
                epochs=epochs,
            )
        return effective

    def _apply_holdout(self, sample_set: Any) -> Any:
        """Remove the held-out cameras from *training*, keeping them for evaluation.

        A holdout that only changes which samples are *scored* is not a
        holdout: the model has already seen those cameras, so the report's
        claim ("generalization to an unseen camera") is false. Measured before
        this method existed: a run told to hold out ``camB`` trained on camB's
        samples and reported a camera table whose only measured row was
        ``unknown``, because the materialized copy carries no camera metadata.

        The held-out samples are removed from the sample set the loaders see and
        kept on ``self._holdout`` for the final evaluation. ``select_holdout``
        raises when the camera occurs nowhere or when nothing would remain to
        train on, so a typo cannot silently produce an empty holdout.
        """
        from ..evaluation.holdout import select_holdout

        selection = select_holdout(sample_set, self.holdout_cameras)
        self._holdout = selection
        remaining = list(selection.train)
        if not any(sample.split == "val" for sample in remaining):
            raise TrainerError(
                f"holding out {list(self.holdout_cameras)} leaves no validation "
                "samples, so no epoch could be selected; train without "
                "--holdout-cameras or hold out fewer cameras"
            )
        replacement = _clone_sample_set(sample_set, remaining)
        return replacement

    def _assert_validation_is_measurable(self) -> None:
        """Refuse to train when the validation split cannot measure anything.

        Every decision this run makes downstream reads validation: `best.pt` is
        whichever epoch scored highest, the early-stopping tracker consumes the
        fitness, and the deployment gate compares the resulting metrics against
        the baseline. An empty validation split makes the validator return
        ``{"skipped": True}``, which ``_metric_view`` projects onto zeros — so the
        run completes, writes a ``best.pt`` chosen arbitrarily among epochs that
        all scored 0.0, and reports ``status: completed`` with no metrics at all.

        That is a silent pass of exactly the kind the repository forbids. Probed
        before this guard existed: a train-only dataset produced a completed run,
        a ``best.pt``, and a ``run.json`` with no record that validation had been
        skipped. Failing here costs one clear error at launch instead of a
        meaningless checkpoint that looks deployable.
        """
        validation = self._sample_set.by_split("val")
        if not validation:
            raise TrainerError(
                "the validation split is empty, so no metric in this run would "
                "mean anything: best.pt would be chosen arbitrarily among epochs "
                "that all score 0.0 and the deployment gate would compare against "
                "zeros. Add validation samples (the dataset builder emits a val "
                "split) or point dataset.yaml at one that has them."
            )

    def _restore_schedule_span(
        self, meta: Mapping[str, Any], payload: Mapping[str, Any]
    ) -> None:
        """Resolve the learning-rate span for a resumed run.

        ``epochs`` is classified safe because "extending training continues the
        same trajectory". That was false as implemented: the schedule is rebuilt
        from the *current* ``epochs`` and ``lr = lr_at(epoch)`` is recomputed every
        epoch, so the two spans disagree about where the curve is. Measured for
        50 -> 100: the LR at epoch 40 is ``0.002037`` vs ``0.006184``, a factor of
        ``3.04`` (EXP-026).

        One span cannot serve both jobs, so the choice is keyed on whether the
        checkpoint had already **completed** its recorded budget — not on whether
        the requested budget is larger:

        **Interrupted** (``resume_epoch < recorded``). The run was cut short and
        some of its plan has not run yet. The recorded span is kept, so every
        remaining planned epoch lands on the curve the run was launched with.
        Rescaling here would rewrite epochs the operator already paid for, which is
        exactly the defect. If the requested budget also exceeds the recorded one,
        the epochs past the plan have no curve left to follow and sit at ``lrf``;
        that is logged and warned about, because it is a real consequence.

        **Completed** (``resume_epoch >= recorded``). The decay has already reached
        ``lrf``, so freezing the span would put every added epoch at ``lrf`` — full
        training time for a fine-tune at the floor of the schedule. There is no
        planned curve left to preserve, so the span is rescaled to the requested
        budget. This is the common extension path and it is genuinely new work.

        The LR at the first resumed epoch is recorded either way, so the size of any
        discontinuity is visible in the event log rather than inferred.
        """
        behaviour = meta.get("behaviour") or {}
        state = payload.get("state") or {}
        recorded = state.get("epochs")
        total = behaviour.get("epochs")
        if not isinstance(total, int):
            total = recorded
        if not isinstance(total, int) or total < 1:
            return
        recorded_warmup = (meta.get("derived") or {}).get("warmup_epochs_effective")
        if not isinstance(recorded_warmup, (int, float)):
            recorded_warmup = behaviour.get("warmup_epochs")
        if not isinstance(recorded_warmup, (int, float)):
            recorded_warmup = self._optimizer.schedule.warmup_epochs
        requested = int(self.config.epochs)
        resume_epoch = int(self.state.epoch)
        completed = resume_epoch >= total
        chosen = requested if completed else total
        before = _rescaled_schedule(
            self._optimizer.schedule, total, warmup_epochs=float(recorded_warmup)
        ).lr_at(resume_epoch)
        if int(self._optimizer.schedule.epochs) != chosen:
            warmup = float(recorded_warmup) if not completed else (
                self._optimizer.schedule.warmup_epochs
            )
            self._optimizer.schedule = _rescaled_schedule(
                self._optimizer.schedule, chosen, warmup_epochs=warmup
            )
        after = self._optimizer.schedule.lr_at(resume_epoch)
        reason = (
            "the run had completed its budget, so the schedule is rescaled to the "
            "requested span"
            if completed
            else "the run was interrupted, so its original span and curve are kept"
        )
        if self.logger is not None:
            self.logger.log_event(
                "resume_schedule",
                recorded_epochs=total,
                requested_epochs=requested,
                schedule_epochs=chosen,
                resume_epoch=resume_epoch,
                completed=completed,
                lr_before=before,
                lr_after=after,
                reason=reason,
            )
            if after > before * 1.5:
                self.logger.log(
                    f"resume schedule: the learning rate at epoch {resume_epoch} "
                    f"changes from {before:.3e} to {after:.3e} ({reason}). The added "
                    "epochs are not on the curve the checkpoint was trained with",
                    level="warn",
                )
            elif not completed and requested > total:
                self.logger.log(
                    f"resume schedule: the original {total}-epoch curve ends at "
                    f"lrf, so epochs {total}..{requested - 1} will train at "
                    f"{after:.3e}. Start a new run if you want a fresh cycle",
                    level="warn",
                )

    def _current_behaviour(self) -> dict[str, Any]:
        """The full behaviour mapping for this run, for resume validation.

        Passing only ``{"epochs": ...}`` silently disabled every other check:
        ``validate_resume`` compares exactly the knobs it is handed, so ``imgsz``,
        ``batch``, ``lr0``, ``seed``, ``freeze`` and — worst — a
        ``label_space: coco80 -> subset`` change were all accepted on resume. The
        last one rebuilds the head and trains unmasked, which is the failure
        EXP-015 fixed, reachable through the resume path.

        The mapping is derived from the same function that *wrote* the payload, so
        the two sides cannot drift apart in naming or nesting.
        """
        from ..engine.resume import meta_from_config

        meta = meta_from_config(
            self.config,
            dataset_signature=self._sample_set.signature(),
            arch_hash=self._arch_hash,
        )
        return dict(meta.get("behaviour") or {})

    def _build_class_mask(self, model: Any, names: Mapping[int, str]) -> Any:
        """Build the class-space mask, or ``None`` when the head is already narrow.

        In ``coco80`` mode the head is wider than the configured set, so the
        unconfigured columns must be frozen in the loss or a fine-tune silently
        teaches the model that a bus is not a bus (measured: 5 053 of gradient into
        frozen columns on a two-class dataset). In ``subset`` mode the head was
        built at the dataset's own ``nc`` and every column is trainable, so no mask
        is applied at all — a no-op multiply would suggest the path was exercised
        when it was not.

        The spec is recorded in the run log either way, because "how many classes
        were actually trainable" is obvious at launch and invisible later.
        """
        from ..losses.class_space import (
            MaskError,
            build_mask,
            spec_for,
            supported_classes,
        )

        model_names = [str(names[index]) for index in sorted(names)]
        floor = int(self.config.new.class_support.min_train_samples)
        counts = self._class_support_counts(names)
        kept, dropped = supported_classes(list(self.config.classes), counts, floor)
        if dropped and not kept:
            raise TrainerError(
                "every configured class is below "
                f"new_training.class_support.min_train_samples={floor} "
                f"({dropped}); nothing would be trainable"
            )
        try:
            spec = spec_for(str(self.config.label_space), kept, model_names)
        except MaskError as exc:
            raise TrainerError(str(exc)) from exc
        nc = int(getattr(model, "nc", len(model_names)))
        if self.logger is not None:
            payload = spec.as_dict()
            payload["frozen_classes"] = max(0, nc - len(spec.indices))
            payload["total_classes"] = nc
            payload["support_floor"] = floor
            if dropped:
                payload["excluded_for_no_support"] = dropped
                payload["support_counts"] = {name: counts.get(name, 0) for name in dropped}
            self.logger.log_event("class_space", **payload)
        if dropped and self.logger is not None:
            self.logger.log(
                "excluded from the class mask for having fewer than "
                f"{floor} training samples: "
                + ", ".join(f"{name}={counts.get(name, 0)}" for name in dropped)
                + " — their output rows stay frozen, so they keep the pretrained "
                "behaviour instead of being trained into collapse (KI-027)",
                level="warn",
            )
        if not spec.enabled:
            return None
        return build_mask(list(spec.indices), nc, device=self._device)

    def _class_support_counts(self, names: Mapping[int, str]) -> dict[str, int]:
        """How many training samples contain each configured class."""
        train = self._sample_set.by_split("train")
        counts = {name: 0 for name in self.config.classes}
        for sample in train:
            for label in sample.labels:
                if label in counts:
                    counts[label] += 1
        return counts

    def _report_class_support(self, names: Mapping[int, str]) -> None:
        """Log how many training samples contain each configured class.

        A class with zero support cannot be learned and, worse, is actively
        unlearned: with no positive anywhere, the classification term only ever
        pushes its logit down (KI-026 — `bicycle` collapsed to the neutral point
        and became undetectable). That fact is one line of counting and was
        invisible for a whole 8-hour run, so it is logged before training starts
        rather than discovered in the report afterwards.
        """
        if self.logger is None:
            return
        train = self._sample_set.by_split("train")
        counts = self._class_support_counts(names)
        unsupported = [name for name, count in counts.items() if count == 0]
        sparse = [name for name, count in counts.items() if 0 < count < 10]
        payload: dict[str, Any] = {
            "train_samples": len(train),
            "per_class": counts,
            "unsupported": unsupported,
            "sparse_under_10": sparse,
            "positive_only": bool(self.config.new.class_support.positive_only),
        }
        if unsupported:
            payload["hint"] = (
                "these classes have no training samples; a configured class with "
                "zero positives receives only 'not this class' gradient and its "
                "shared class features get re-purposed by the classes that do "
                "train (KI-027: measured collapse to 0.0000). positive_only "
                "removes the gradient from the class term but not the feature "
                "drift. Exclude them from `classes` to freeze the column instead"
            )
        if self.config.new.distillation.enabled and self._teacher is not None:
            silent = self._teacher_silent_classes(names)
            payload["teacher_silent"] = silent
            if silent:
                payload["teacher_hint"] = (
                    "the teacher never predicts these classes on this training "
                    "data, so KD cannot transfer them; expect the student to lose "
                    "them regardless of kd weight"
                )
        self.logger.log_event("class_support", **payload)
        if unsupported:
            self.logger.log(
                "classes with zero training support: "
                + ", ".join(unsupported)
                + " — a configured class with no positives is actively destroyed, "
                "not merely unlearned (KI-027); exclude it from `classes` so the "
                "class mask freezes the column instead",
                level="warn",
            )
        silent = payload.get("teacher_silent") or []
        if silent:
            self.logger.log(
                "teacher is silent on: "
                + ", ".join(silent)
                + " — it never predicts them on this training data, so "
                "distillation cannot preserve them",
                level="warn",
            )

    def _teacher_silent_classes(self, names: Mapping[int, str]) -> list[str]:
        """Configured classes the teacher never predicts on the training crops.

        The KD class term only scores anchors where the teacher is confident, so a
        class the teacher never fires on receives no distillation signal at all —
        regardless of `kd_cls_weight`. Measured on `v022s`: the teacher predicts
        zero bicycles across 400 training crops (it calls them person/boat/chair),
        and the student lost bicycles entirely while the KD ratio looked healthy.
        That is invisible in every aggregate, so it is counted here.

        The probe spends its budget on each watched class's own samples before
        filling from the head of train. Reading ``train[:64]`` alone finds a rare
        class only by luck: train is ordered by camera, and on `v023ss` that
        window held 1 of 103 `cat` crops. The teacher fires on cat (39 of 40
        crops checked directly), yet the check reported it silent and warned that
        distillation could not preserve the very class the false-positive work
        was about. A rare class is exactly the one worth asking about.
        """
        import torch

        train = self._sample_set.by_split("train")
        if not train:
            return []
        lookup = {str(name): index for index, name in names.items()}
        watched = [name for name in self.config.classes if name in lookup]
        if not watched:
            return []
        seen: set[str] = set()
        device = self._device
        batch_size = 8
        per_class_budget = max(4, 64 // max(len(watched), 1))
        probes: list = []
        claimed: set[str] = set()
        for name in watched:
            taken = 0
            for sample in train:
                if taken >= per_class_budget:
                    break
                if name not in (getattr(sample, "labels", ()) or ()):
                    continue
                if getattr(sample, "sample_id", id(sample)) in claimed:
                    continue
                probes.append(sample)
                claimed.add(getattr(sample, "sample_id", id(sample)))
                taken += 1
        for sample in train:
            if len(probes) >= 128:
                break
            key = getattr(sample, "sample_id", id(sample))
            if key in claimed:
                continue
            probes.append(sample)
            claimed.add(key)
        indices = [lookup[name] for name in watched]
        with torch.no_grad():
            for start in range(0, len(probes), batch_size):
                chunk = probes[start : start + batch_size]
                images = []
                for sample in chunk:
                    try:
                        from PIL import Image
                        import numpy as np

                        array = np.asarray(
                            Image.open(sample.image_path).convert("RGB").resize(
                                (int(self.config.imgsz), int(self.config.imgsz))
                            ),
                            dtype=np.float32,
                        ) / 255.0
                    except (OSError, ValueError):
                        continue
                    images.append(
                        torch.from_numpy(array).permute(2, 0, 1).to(device)
                    )
                if not images:
                    continue
                raw = self._teacher(torch.stack(images))
                scores = raw["scores"].sigmoid()
                for position, name in enumerate(watched):
                    if float(scores[:, indices[position]].max().item()) >= 0.5:
                        seen.add(name)
        return [name for name in watched if name not in seen]

    def _assert_shared_class_space(self) -> None:
        """Refuse a teacher whose class space differs from the student's.

        The KD class term compares ``scores`` anchor-by-anchor over the class
        axis. Two heads with different ``nc`` cannot be compared at all, and a
        teacher that was *rebuilt* has random class columns — distilling from it
        would teach the student noise while looking like a normal KD signal.
        ``build_student`` already guarantees the shape, so this checks the part
        it cannot: that the teacher's class branch is actually learned.
        """
        if self._teacher is None:
            return
        teacher_nc = int(getattr(self._teacher, "nc", -1))
        student_nc = int(getattr(self._student, "nc", -1))
        if teacher_nc != student_nc:
            raise TrainerError(
                f"teacher nc={teacher_nc} does not match student nc={student_nc}; "
                "the class-distillation term would compare incompatible tensors"
            )
        if str(self.config.label_space) != "coco80":
            teacher_names = dict(getattr(self._teacher, "names", {}) or {})
            student_names = dict(getattr(self._student, "names", {}) or {})
            if teacher_names != student_names:
                raise TrainerError(
                    "teacher and student disagree on class names "
                    f"({teacher_names} vs {student_names}); distillation is only "
                    "meaningful when both heads index the same classes"
                )

    def _names(self) -> dict[int, str]:
        """The model's class space, taken from the dataset ``names`` mapping."""
        names = self.dataset_yaml.get("names")
        if isinstance(names, Mapping):
            return {int(key): str(value) for key, value in names.items()}
        if isinstance(names, (list, tuple)):
            return {index: str(value) for index, value in enumerate(names)}
        classes = list(self.config.model_classes or self.config.classes)
        return {index: str(value) for index, value in enumerate(classes)}
def _rescaled_schedule(
    schedule: Any, total_epochs: int, *, warmup_epochs: float | None = None
) -> Any:
    """A schedule identical to ``schedule`` except for its total span.

    Rebuilt rather than mutated so ``LearningRateSchedule`` stays a frozen value
    object.

    ``warmup_epochs`` defaults to the schedule's own, which is right when the span
    is being changed for a schedule that already carries the correct warmup. A
    continuation must pass the **recorded** warmup instead: warmup is clamped to
    ``(epochs - 1) / 2``, so rebuilding a 4-epoch run's schedule from a 10-epoch
    config moved warmup from ``1.5`` to ``4.5`` and rewrote the learning rate of
    epochs the original run had already planned (measured: ``0.001`` instead of
    ``0.00067`` then ``1e-05``). This is D-030 again — carry the recorded value,
    not the current config's.
    """
    from ..engine.optimizer import LearningRateSchedule

    return LearningRateSchedule(
        lr0=schedule.lr0,
        lrf=schedule.lrf,
        epochs=int(total_epochs),
        warmup_epochs=(
            schedule.warmup_epochs if warmup_epochs is None else float(warmup_epochs)
        ),
        mode=schedule.mode,
    )


__all__ = ["RESUME_FILE", "TrainOutcome", "Trainer", "TrainerError"]
