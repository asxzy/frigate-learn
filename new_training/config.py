"""Resolved configuration for the independent training pipeline.

Legacy compatibility is the first requirement: every ``training.*`` field is
read with the same meaning and precedence the existing trainer uses. The new
behaviour lives in an optional ``new_training:`` YAML block whose absence must
never change legacy semantics.

Precedence (highest first):

1. explicit CLI overrides
2. ``new_training.*``
3. legacy ``training.*``
4. dataclass defaults
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from .interfaces import EvaluationSettings


class ConfigError(ValueError):
    """A configuration value is invalid or internally inconsistent."""


@dataclass
class SamplingConfig:
    mode: str = "camera_balanced"
    max_camera_share: float = 0.25
    class_power: float = 0.5
    size_balanced: bool = False
    log_distribution: bool = True

    VALID_MODES = ("uniform", "class_balanced", "camera_balanced", "hybrid")

    def validate(self) -> None:
        if self.mode not in self.VALID_MODES:
            raise ConfigError(
                f"new_training.sampling.mode {self.mode!r} is not one of {list(self.VALID_MODES)}"
            )
        if not 0.0 < self.max_camera_share <= 1.0:
            raise ConfigError("new_training.sampling.max_camera_share must be in (0, 1]")
        if not 0.0 <= self.class_power <= 1.0:
            raise ConfigError("new_training.sampling.class_power must be in [0, 1]")


@dataclass
class ReplayConfig:
    """General replay set mixed into each training epoch.

    ``ratio`` defaults to 0 because this deployment has no replay dataset yet
    (decision D-010). When a dataset *is* configured, the parser supplies the
    recommended starting ratio of 0.30, so adding the dataset is the only step an
    operator takes. ``ratio > 0`` without a dataset is rejected rather than
    silently ignored: silently dropping replay would hide the loss of
    anti-forgetting protection.
    """

    dataset: str | None = None
    ratio: float = 0.0

    def validate(self) -> None:
        if not 0.0 <= self.ratio < 1.0:
            raise ConfigError("new_training.replay.ratio must be in [0, 1)")
        if self.ratio > 0 and not self.dataset:
            raise ConfigError(
                "new_training.replay.ratio > 0 requires new_training.replay.dataset; "
                "set ratio: 0 to explicitly run without replay (anti-forgetting is weaker)"
            )


@dataclass
class DistillationConfig:
    enabled: bool = True
    teacher: str | None = None
    cls_weight: float = 1.0
    obj_weight: float = 0.5
    box_weight: float = 0.5
    temperature: float = 2.0
    score_threshold: float | None = None
    box_threshold: float | None = None

    def validate(self) -> None:
        for name in ("cls_weight", "obj_weight", "box_weight"):
            if getattr(self, name) < 0:
                raise ConfigError(f"new_training.distillation.{name} must be >= 0")
        if self.temperature <= 0:
            raise ConfigError("new_training.distillation.temperature must be > 0")
        if self.score_threshold is not None and not 0.0 <= self.score_threshold < 1.0:
            raise ConfigError("new_training.distillation.score_threshold must be in [0, 1)")
        if self.box_threshold is not None and not 0.0 < self.box_threshold <= 1.0:
            raise ConfigError("new_training.distillation.box_threshold must be in (0, 1]")
        if self.enabled and not any(
            (self.cls_weight, self.obj_weight, self.box_weight)
        ):
            raise ConfigError(
                "new_training.distillation.enabled with all weights 0 does nothing; "
                "disable it instead"
            )


@dataclass
class L2SpConfig:
    """Anchor to the pretrained parameters, optionally narrowed by regex.

    ``include``/``exclude`` are what make this a targeted tool rather than a
    blanket one. The measurement that motivated them: on the real 50-epoch run,
    the *shared* hidden convs of the classification branch drifted by 8.2-9.1x
    their original norm while the per-class projection rows drifted by 0.64x. A
    class whose output row is frozen (zero training support, masked) is therefore
    still destroyed, because the features feeding that row are shared with the
    classes that do train and get re-purposed (KI-026). Anchoring
    ``model\\.22\\.cv3\\.\\d+\\.[01]\\.`` keeps the shared class features near their
    pretrained values so a frozen row keeps meaning what it meant.
    """

    enabled: bool = True
    weight: float = 1e-4
    include: str | None = None
    exclude: str | None = None

    def validate(self) -> None:
        if self.weight < 0:
            raise ConfigError("new_training.l2_sp.weight must be >= 0")
        for name in ("include", "exclude"):
            pattern = getattr(self, name)
            if pattern:
                try:
                    re.compile(pattern)
                except re.error as error:
                    raise ConfigError(
                        f"new_training.l2_sp.{name} is not a valid regex: {error}"
                    ) from error


@dataclass
class FnAuxConfig:
    enabled: bool = False
    weight: float = 0.1
    pos_iou: float = 0.5

    def validate(self) -> None:
        if self.weight < 0:
            raise ConfigError("new_training.fn_auxiliary.weight must be >= 0")
        if not 0.0 < self.pos_iou <= 1.0:
            raise ConfigError("new_training.fn_auxiliary.pos_iou must be in (0, 1]")


@dataclass
class OptimizerConfig:
    name: str = "auto"
    lr0: float | None = None
    lrf: float | None = None
    weight_decay: float | None = None
    warmup_epochs: float | None = None
    momentum: float | None = None

    VALID = ("auto", "adamw", "adam", "sgd")

    def validate(self) -> None:
        if self.name not in self.VALID:
            raise ConfigError(
                f"new_training.optimizer.name {self.name!r} is not one of {list(self.VALID)}"
            )
        for name in ("lr0", "lrf", "weight_decay", "warmup_epochs", "momentum"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ConfigError(f"new_training.optimizer.{name} must be >= 0")


@dataclass
class SchedulerConfig:
    name: str = "auto"

    VALID = ("auto", "linear", "cosine", "constant")

    def validate(self) -> None:
        if self.name not in self.VALID:
            raise ConfigError(
                f"new_training.scheduler.name {self.name!r} is not one of {list(self.VALID)}"
            )


@dataclass
class EarlyStoppingConfig:
    patience: int = 0

    def validate(self) -> None:
        if self.patience < 0:
            raise ConfigError("new_training.early_stopping.patience must be >= 0")


@dataclass
class CheckpointingConfig:
    save_period: int = -1
    keep_periodic: int = 3

    def validate(self) -> None:
        if self.keep_periodic < 0:
            raise ConfigError("new_training.checkpointing.keep_periodic must be >= 0")


@dataclass
class ClassSupportConfig:
    """Whether a class is trained by samples that do not contain it.

    ``positive_only: true`` restricts each sample's classification gradient to the
    classes that sample actually contains, so a class the dataset never shows is
    never taught by negatives. See KI-026 for the measured failure this prevents.

    Off by default: it changes the class term's meaning, and a dataset where every
    configured class is well represented has nothing to gain from it.

    ``trunk: frozen`` is the structural retention policy. It freezes every
    parameter outside the per-class projection rows and pins their BatchNorm
    running statistics, so the features that feed the frozen class rows stay
    exactly what the pretrained model learned. A frozen row multiplied by a frozen
    feature is a frozen logit, so a class the local data never shows keeps its
    pretrained behaviour by construction rather than by a loss weight. Measured:
    with the trunk restored, 12 of 12 frozen classes reproduced the teacher's
    firing counts exactly on 250 val images (EXP-038), where the same run trained
    end to end lost all 25.
    """

    positive_only: bool = False
    trunk: str = "train"
    min_train_samples: int = 1

    def validate(self) -> None:
        allowed = ("train", "frozen")
        if self.trunk not in allowed:
            raise ConfigError(
                f"new_training.class_support.trunk must be one of {allowed}, "
                f"got {self.trunk!r}"
            )
        if self.min_train_samples < 0:
            raise ConfigError(
                "new_training.class_support.min_train_samples must be >= 0, "
                f"got {self.min_train_samples!r}"
            )


@dataclass
class NewTrainingSettings:
    """The optional ``new_training:`` YAML block."""

    enabled: bool = True
    seed: int = 1234
    deterministic: bool = True
    amp: bool = True
    grad_accum: int = 1
    ema: bool = True
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    l2_sp: L2SpConfig = field(default_factory=L2SpConfig)
    fn_auxiliary: FnAuxConfig = field(default_factory=FnAuxConfig)
    class_support: ClassSupportConfig = field(default_factory=ClassSupportConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    checkpointing: CheckpointingConfig = field(default_factory=CheckpointingConfig)
    evaluation: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.grad_accum < 1:
            raise ConfigError("new_training.grad_accum must be >= 1")
        if self.seed < 0:
            raise ConfigError("new_training.seed must be >= 0")
        self.sampling.validate()
        self.replay.validate()
        self.distillation.validate()
        self.l2_sp.validate()
        self.fn_auxiliary.validate()
        self.class_support.validate()
        self.optimizer.validate()
        self.scheduler.validate()
        self.early_stopping.validate()
        self.checkpointing.validate()


@dataclass
class TrainingConfig:
    """Fully resolved training configuration (legacy fields + new block)."""

    model: str
    dataset_version: str
    dataset_yaml: Path
    run_dir: Path
    project: Path

    epochs: int
    imgsz: int
    batch: int
    seed: int
    device: str | None
    freeze: int | None
    label_space: str
    classes: tuple[str, ...]
    model_classes: tuple[str, ...]
    lr0: float | None
    lrf: float | None
    augment: dict[str, Any]

    new: NewTrainingSettings
    evaluation: EvaluationSettings

    dry_run: bool = False
    tag: str | None = None
    weights: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dataset_yaml"] = str(self.dataset_yaml)
        payload["run_dir"] = str(self.run_dir)
        payload["project"] = str(self.project)
        payload["classes"] = list(self.classes)
        payload["model_classes"] = list(self.model_classes)
        payload["evaluation"] = self.evaluation.to_dict()
        return payload

    def config_hash(self) -> str:
        """Hash of the *behavioural* configuration.

        Excludes paths that legitimately change between resumes (run dir) and
        volatile fields, so a resume on the same machine is not rejected while a
        real recipe change is.
        """
        payload = self.to_dict()
        for key in ("run_dir", "dataset_yaml", "dry_run", "tag"):
            payload.pop(key, None)
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=True)


LEGACY_AUGMENT_TYPES: dict[str, type] = {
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
    "erasing": float,
    "auto_augment": str,
    "close_mosaic": int,
    "weight_decay": float,
    "warmup_epochs": float,
    "multi_scale": float,
    "rect": bool,
    "cache": bool,
}


def parse_new_training(raw: Mapping[str, Any] | None) -> NewTrainingSettings:
    """Map the optional YAML block onto :class:`NewTrainingSettings`."""
    if not raw:
        return NewTrainingSettings()
    data = dict(raw)
    settings = NewTrainingSettings(
        enabled=bool(data.get("enabled", True)),
        seed=int(data.get("seed", 1234)),
        deterministic=bool(data.get("deterministic", True)),
        amp=bool(data.get("amp", True)),
        grad_accum=int(data.get("grad_accum", 1)),
        ema=bool(data.get("ema", True)),
        evaluation=dict(data.get("evaluation") or {}),
    )

    def section(name: str) -> dict[str, Any]:
        value = data.get(name) or {}
        return dict(value) if isinstance(value, Mapping) else {}

    sampling = section("sampling")
    settings.sampling = SamplingConfig(
        mode=str(sampling.get("mode", "camera_balanced")),
        max_camera_share=float(sampling.get("max_camera_share", 0.25)),
        class_power=float(sampling.get("class_power", 0.5)),
        size_balanced=bool(sampling.get("size_balanced", False)),
        log_distribution=bool(sampling.get("log_distribution", True)),
    )
    replay = section("replay")
    replay_dataset = replay.get("dataset") or None
    default_ratio = 0.30 if replay_dataset else 0.0
    settings.replay = ReplayConfig(
        dataset=replay_dataset,
        ratio=float(replay.get("ratio", default_ratio)),
    )
    distill = section("distillation")
    settings.distillation = DistillationConfig(
        enabled=bool(distill.get("enabled", True)),
        teacher=distill.get("teacher") or None,
        cls_weight=float(distill.get("cls_weight", 1.0)),
        obj_weight=float(distill.get("obj_weight", 0.5)),
        box_weight=float(distill.get("box_weight", 0.5)),
        temperature=float(distill.get("temperature", 2.0)),
        score_threshold=(
            None
            if distill.get("score_threshold") is None
            else float(distill["score_threshold"])
        ),
        box_threshold=(
            None
            if distill.get("box_threshold") is None
            else float(distill["box_threshold"])
        ),
    )
    sp = section("l2_sp")
    settings.l2_sp = L2SpConfig(
        enabled=bool(sp.get("enabled", True)),
        weight=float(sp.get("weight", 1e-4)),
        include=sp.get("include"),
        exclude=sp.get("exclude"),
    )
    fn = section("fn_auxiliary")
    settings.fn_auxiliary = FnAuxConfig(
        enabled=bool(fn.get("enabled", False)),
        weight=float(fn.get("weight", 0.1)),
        pos_iou=float(fn.get("pos_iou", 0.5)),
    )
    support = section("class_support")
    settings.class_support = ClassSupportConfig(
        positive_only=bool(support.get("positive_only", False)),
        trunk=str(support.get("trunk", "train")),
        min_train_samples=int(support.get("min_train_samples", 1)),
    )
    opt = section("optimizer")
    settings.optimizer = OptimizerConfig(
        name=str(opt.get("name", "auto")),
        lr0=_opt_float(opt.get("lr0")),
        lrf=_opt_float(opt.get("lrf")),
        weight_decay=_opt_float(opt.get("weight_decay")),
        warmup_epochs=_opt_float(opt.get("warmup_epochs")),
        momentum=_opt_float(opt.get("momentum")),
    )
    sched = section("scheduler")
    settings.scheduler = SchedulerConfig(name=str(sched.get("name", "auto")))
    es = section("early_stopping")
    settings.early_stopping = EarlyStoppingConfig(patience=int(es.get("patience", 0)))
    ckpt = section("checkpointing")
    settings.checkpointing = CheckpointingConfig(
        save_period=int(ckpt.get("save_period", -1)),
        keep_periodic=int(ckpt.get("keep_periodic", 3)),
    )
    settings.validate()
    return settings


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def filter_augment(augment: Mapping[str, Any] | None) -> dict[str, Any]:
    """Coerce legacy ``training.augment`` into validated ultralytics kwargs.

    Unknown keys are dropped (the legacy trainer warns; the caller logs the
    dropped keys). ``copy_paste``/``erasing``/``auto_augment`` are inert for
    detection in this ultralytics line and are dropped for the same reason.

    ``mosaic`` and ``close_mosaic`` survive so the loader can act on them: they
    are consumed by ``data.loader.MosaicSchedule``, not passed to ultralytics as
    dataset hyperparameters. ``close_mosaic`` is validated here because a value
    the schedule cannot honour must fail at parse time rather than silently
    never close mosaic.
    """
    inert = {"copy_paste", "erasing", "auto_augment"}
    out: dict[str, Any] = {}
    for key, value in dict(augment or {}).items():
        if key in inert or key not in LEGACY_AUGMENT_TYPES:
            continue
        expected = LEGACY_AUGMENT_TYPES[key]
        if expected is bool:
            out[key] = bool(value)
        elif expected is str:
            out[key] = str(value)
        else:
            try:
                out[key] = expected(value)
            except (TypeError, ValueError):
                continue
    _validate_augment(out)
    return out


def _validate_augment(out: Mapping[str, Any]) -> None:
    mosaic = out.get("mosaic")
    if mosaic is not None and not 0.0 <= float(mosaic) <= 1.0:
        raise ConfigError(f"training.augment.mosaic must be in [0, 1], got {mosaic}")
    close = out.get("close_mosaic")
    if close is not None and int(close) < 0:
        raise ConfigError(
            f"training.augment.close_mosaic must be >= 0, got {close}"
        )


def dropped_augment_keys(augment: Mapping[str, Any] | None) -> list[str]:
    inert = {"copy_paste", "erasing", "auto_augment"}
    return sorted(
        key
        for key in dict(augment or {})
        if key in inert or key not in LEGACY_AUGMENT_TYPES
    )


def _inherit_weight_decay(optimizer: OptimizerConfig, augment: Mapping[str, Any]) -> None:
    """Make the resolved optimizer state the weight decay it will actually use.

    ``training.augment.weight_decay`` is the legacy key the configs set, and it is
    where ultralytics takes the value from. ``new_training.optimizer.weight_decay``
    is the newer, more specific override. Leaving the latter ``None`` while the
    optimizer used ``DEFAULT_WEIGHT_DECAY`` meant the resolved config documented
    one number and training used another (KI-032).

    Filling it here rather than at the optimizer keeps a single resolution point:
    ``config_resolved.yaml`` then reports the value that is in force, which is the
    property that would have made the bug visible. An explicit
    ``new_training.optimizer.weight_decay`` still wins.
    """
    if optimizer.weight_decay is not None:
        return
    inherited = augment.get("weight_decay")
    if inherited is not None:
        optimizer.weight_decay = float(inherited)


def resolve_training_config(
    app,
    *,
    model: str,
    dataset_version: str,
    epochs: int | None = None,
    imgsz: int | None = None,
    batch: int | None = None,
    device: str | None = None,
    freeze: int | None = None,
    seed: int | None = None,
    dry_run: bool = False,
    tag: str | None = None,
    weights: str | None = None,
    new_training_raw: Mapping[str, Any] | None = None,
) -> TrainingConfig:
    """Combine an ``AppConfig`` with CLI overrides into a :class:`TrainingConfig`.

    Precedence and defaults reproduce the legacy trainer exactly, including its
    quirks (``epochs or cfg.epochs``), so a given config + flags pair means the
    same thing in both pipelines. The only addition is the optional
    ``new_training:`` block.
    """
    training = app.training
    datasets_dir = app.datasets_dir()
    dataset_dir = datasets_dir / dataset_version
    dataset_yaml = dataset_dir / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise FileNotFoundError(
            f"dataset version {dataset_version!r} missing dataset.yaml at {dataset_yaml}"
        )

    project = Path(training.project) if training.project else app.resolve(
        app.data.root, "training"
    )
    resolved_tag = tag or dataset_version
    run_dir = project / f"{model}-{resolved_tag}"

    from .candidates import resolve as resolve_candidate

    candidate_weights = resolve_candidate(model).weights

    resolved_seed = seed or training.seed
    settings = parse_new_training(new_training_raw)
    if seed is not None:
        settings.seed = seed
    augment = filter_augment(training.augment)
    _inherit_weight_decay(settings.optimizer, augment)

    evaluation = EvaluationSettings(
        confidence=float(
            settings.evaluation.get("confidence")
            or getattr(app.evaluation, "confidence", 0.25)
        ),
        imgsz=int(imgsz or training.image_size),
        classes=tuple(app.classes),
    )

    return TrainingConfig(
        model=model,
        dataset_version=dataset_version,
        dataset_yaml=dataset_yaml,
        run_dir=run_dir,
        project=project,
        epochs=int(epochs or training.epochs),
        imgsz=int(imgsz or training.image_size),
        batch=int(batch or training.batch),
        seed=int(resolved_seed),
        device=device if device is not None else training.device,
        freeze=freeze if freeze is not None else training.freeze,
        label_space=str(training.label_space),
        classes=tuple(app.classes),
        model_classes=tuple(app.model_class_names()),
        lr0=training.lr0,
        lrf=training.lrf,
        augment=augment,
        new=settings,
        evaluation=evaluation,
        dry_run=dry_run,
        tag=tag,
        weights=weights or candidate_weights,
    )


__all__ = [
    "CheckpointingConfig",
    "ConfigError",
    "DistillationConfig",
    "EarlyStoppingConfig",
    "FnAuxConfig",
    "L2SpConfig",
    "NewTrainingSettings",
    "OptimizerConfig",
    "ReplayConfig",
    "SamplingConfig",
    "SchedulerConfig",
    "TrainingConfig",
    "dropped_augment_keys",
    "filter_augment",
    "parse_new_training",
    "resolve_training_config",
]
