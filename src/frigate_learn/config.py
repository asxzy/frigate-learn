"""Configuration loading.

Config is YAML, with ``${VAR}`` / ``$VAR`` / ``${VAR:-default}`` tokens
interpolated from the environment (optionally seeded from a `.env` file).
Relative paths inside the config are anchored to the config file's directory,
so the same config works regardless of where the CLI is invoked from.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .classes import COCO_80, coco_index, trainable_mask
from .logutil import warning

Env = dict[str, str]

_ENV_TOKEN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")

DEFAULT_CLASSES = ["person", "car", "bicycle", "motorcycle", "bus", "truck", "dog", "cat"]

# Coordinate spaces a stored sample image can be in. `detector_region` is the
# only one the model is ever fed at inference; the rest are legacy. A dataset
# must not mix them.
IMAGE_DOMAINS = ("detector_region", "snapshot_crop", "full_frame", "legacy_unknown")
DETECTOR_DOMAIN = "detector_region"
CROP_DOMAINS = ("detector_region", "snapshot_crop")


@dataclass
class FrigateSettings:
    base_url: str = "http://frigate:8971"
    token: str | None = None
    timeout_seconds: float = 30.0
    max_retries: int = 3
    retry_backoff: float = 1.5
    # Only fetch completed events (Frigate refuses snapshots for in-progress
    # events). Kept as config so it can be pinned to whatever the VM serves.
    completed_events_only: bool = True


@dataclass
class BackgroundSettings:
    """Background-only crop mining (``collection.background``).

    Tiles cut from clean full frames of the same cameras, in the same
    detector-shaped geometry the region crop produces, are stored as samples
    with ``source="background"`` and become train-only empty-label images in the
    dataset build. They are the only negatives the pipeline can produce for
    regions the detector *did not* fire on: an event-free background cannot be
    reached through Frigate's event/review API.

    ``dedup`` deliberately defaults to ``exact``. A fixed camera produces
    near-identical tiles and the collector's perceptual-hash threshold (10
    dHash bits) would collapse a whole camera's background into one sample.

    Event frames alone cannot cover every camera: an event snapshot is by
    definition a frame with an object in it, and a close-up camera whose
    detections span the frame (a cat filling the view) has no empty region left
    to cut. ``snapshot`` adds the second frame source — the camera's recording at
    a quiet moment, which Frigate serves without any event attached — and is
    sampled only while the camera's event log is empty, so a tile is only kept
    from a frame with nothing traceable in it.
    """

    enabled: bool = False
    cameras: list[str] = field(default_factory=list)
    days: int = 3
    # classes whose stored crop sizes determine the tile side ([] = every class
    # stored for the camera)
    classes: list[str] = field(default_factory=list)
    side: int | None = None
    stride_ratio: float = 0.25
    max_per_frame: int = 4
    max_per_camera: int = 200
    # negatives stay at most this fraction of the emitted train images
    ratio: float = 0.25
    dedup: str = "exact"
    verify_presence: bool = False
    # sample recording snapshots of quiet cameras instead of event frames
    snapshot: bool = False
    snapshot_seconds: float = 120.0
    snapshot_interval: float = 5.0
    # a camera with an event inside this window is not quiet; its frames hold
    # something trackable and every tile would be untrustworthy
    quiet_seconds: float = 90.0
    # the recording is written in segments, so "now" is not on disk yet; ask
    # the server for a frame this far in the past
    snapshot_lag: float = 10.0


@dataclass
class CollectionSettings:
    default_days: int = 7
    cameras: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    severity: list[str] = field(default_factory=lambda: ["detection", "alert"])
    max_reviews: int | None = None
    max_events: int | None = None
    concurrency: int = 8
    download_timeout_seconds: float = 60.0
    keep_annotated_snapshots: bool = False
    # P3 near-duplicate suppression. Exact SHA-256 dupes are always skipped;
    # phash_threshold (0..64 Hamming bits) additionally catches near-identical
    # frames from the same camera.
    dedup_enabled: bool = True
    phash_threshold: int = 10
    # Coordinate space of the stored image. This IS the training-domain
    # invariant, and the correction to a long-standing mistake: the detector is
    # NOT fed a `crop=1&height=<H>` snapshot. Frigate core builds a square
    # region of side `max(box_w, box_h) * multiplier` (1.35 tracked / 2.0 motion
    # / 1.0 startup, floor 320), clamps its ORIGIN inside the frame but not its
    # SIZE, fills the out-of-frame remainder BLACK (Y=16) and resizes to the
    # model input size. See docs/frigate-detector-preprocessing.md.
    #
    #   detector_region  the square region canvas, black-padded -- what the
    #                    model actually receives. The only aligned mode.
    #   snapshot_crop    legacy: `calculate_region(300, 1.1)` then a numpy clip.
    #   full_frame       legacy: the whole detect frame.
    #
    # Modes must never be mixed inside one dataset; the builder enforces that.
    image_domain: str = "detector_region"
    # Deprecated. Kept so old configs and callers keep loading; it is a view on
    # `image_domain` with the meaning it always actually had: `true` selected
    # the snapshot crop (`crop=1&height=<H>`), which is NOT the detector region.
    # Setting it to `true` never selects the aligned path.
    # Legacy snapshot-crop output height (`snapshot_crop` mode only).
    region_crop_height: int | None = None
    # Refuse to write a region canvas above this many pixels (defends against a
    # pathological region filling the disk); larger canvases are downscaled.
    max_region_pixels: int = 4_000_000
    # background-only crop mining (see BackgroundSettings)
    background: BackgroundSettings = field(default_factory=BackgroundSettings)

    @property
    def region_crop(self) -> bool:
        return self.image_domain == "snapshot_crop"

    @region_crop.setter
    def region_crop(self, value: bool | None) -> None:
        if value is None:
            return
        self.image_domain = "snapshot_crop" if value else "full_frame"

    @property
    def assume_crop(self) -> bool:
        """True when stored boxes are normalized to the stored crop image.

        Both crop domains qualify: `detector_region` (the aligned mode) and the
        legacy `snapshot_crop`. Do not use `region_crop` for this: it is a view
        that is False under `detector_region`, and a False here selects the
        annotations table, which is empty in a collector-only database.
        """
        return self.image_domain in CROP_DOMAINS

    def set_image_domain(self, domain: str) -> None:
        if domain not in IMAGE_DOMAINS:
            raise ValueError(f"image_domain must be one of {IMAGE_DOMAINS}, got {domain!r}")
        self.image_domain = domain


@dataclass
class SamplingSettings:
    enabled: bool = False
    max_samples_per_event: int = 3
    min_seconds_between_samples: float = 2.0


@dataclass
class DatasetSettings:
    """Versioned dataset build behavior (used by `run` and the webapp)."""

    # Include samples labeled only by Frigate (verified=0). Verified
    # annotations are always preferred; with verified_only=false the build
    # consumes the Frigate detections (stored annotation rows or the
    # recovered frigate_* metadata) as the training labels.
    verified_only: bool = True
    # Only samples with an audit KEEP decision enter dataset versions. The
    # SAM+VLM audit (not the base detector) is the label gate: the label
    # comes from the audited decision and the box is SAM-refined. Un-audited
    # and DROPPED samples are excluded. Set false to fall back to detector
    # labels (verified_only semantics).
    audited_only: bool = True
    # With audited_only, DROP samples whose audit decision carries the
    # confirmed no-object condition ("object_present" failing) are written
    # to the train split as empty-label images (YOLO background samples) so
    # confirmed false positives actively suppress hallucinated detections.
    hard_negatives: bool = True
    # Samples mined by `collection.background` (source="background") and
    # Frigate events the operator marked as false positives
    # (source="frigate_fp") are written as train-only empty-label images too.
    # These rows carry no audit decision, so this branch is independent of
    # audited_only. background_ratio caps them as a fraction of the emitted
    # train images.
    background_negatives: bool = True
    background_ratio: float = 0.25
    # Emit the padded, object-free detector-domain canvases manufactured by
    # `dataset.padding`: object-free background tiles fitted to the frame and
    # materialised through the detector's real multipliers and region origins,
    # plus uniform and all-pad canvases. These are the inputs the snapshot path
    # structurally cannot produce, and a candidate that never sees them keeps
    # answering "cat" to the black padding Frigate actually sends. The
    # separate ratio is deliberate: padding tiles carry their own cap rather
    # than competing with content negatives, and that cap must be able to sit
    # well above `background_ratio` for the degenerate probe family to be
    # suppressed.
    padding_negatives: bool = True
    padding_ratio: float = 0.5


@dataclass
class TrainingSettings:
    image_size: int = 320
    epochs: int = 50
    model: str = "yolov8s"
    batch: int = 16
    device: str | None = None
    freeze: int | None = None
    project: str | None = None    # output dir for runs (default: data/training)
    seed: int = 1234
    label_space: str = "coco80"
    lr0: float | None = None
    lrf: float | None = None
    # Ultralytics hyperparameter overrides passed straight to train(). Only
    # allowlisted keys are forwarded (see training.trainer._AUGMENT_KEYS);
    # unknown keys are dropped with a warning. Note that copy_paste and
    # erasing/auto_augment have no effect on detection datasets in
    # ultralytics 8.4.x — use mixup/cutmix to break context correlations.
    augment: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationSettings:
    golden_dataset: str = "golden-v001"
    candidates: list[str] = field(default_factory=lambda: ["yolov8n", "yolov8s"])
    # score-time confidence floor for the golden benchmark
    confidence: float = 0.25
    # background-only set scored for false positives, relative to data.root
    # (null disables the background pass; e.g. "background" -> data/background)
    background_set: str | None = None
    # confidence floor of the background pass: deliberately far below the
    # golden benchmark so low-confidence hallucinations stay visible
    background_conf_floor: float = 0.05
    # recall the recommended per-class min_confidence may cost on golden
    background_recall_budget: float = 0.02
    # Frigate's ``objects.filters.<label>.min_score`` for every class the
    # operator did not pin (0.5 is Frigate's documented default). It is a lower
    # bound on the deployed floor: a calibrated recommendation below it does not
    # move the operating point, because Frigate drops those detections before
    # the tracker. Set 0.0 to model a deployment that truly runs unfiltered.
    frigate_min_score: float = 0.5


@dataclass
class DeploymentSettings:
    # Host-side latency envelope. ``null`` disables it, and null is the default:
    # the benchmark times the model with PyTorch on the host CPU, but the
    # artifact that ships is a HEF compiled for a Hailo-8, and nothing measures
    # device latency. The number is real; what it predicts about deployment is
    # not. Set a float to enforce a host-side budget anyway.
    max_latency_ms: float | None = None
    min_recall_delta: float = -0.01
    min_map50_delta: float = -0.01
    max_cpu_percent: float = 80.0
    # FP-rate regression floor vs baseline: a candidate may not exceed the
    # baseline false_positive_rate by more than this (absolute). Guards
    # against deploying models that boost recall/mAP by firing everywhere.
    max_fp_rate_delta: float = 0.05
    # Absolute background-FP envelope, checked even without a baseline (the
    # golden set cannot see background hallucinations, so this needs its own
    # criterion). null = not enforced; a per-class map caps the number of
    # detections a single class may fire across the whole background set
    # (e.g. {cat: 0} = "never call background a cat").
    max_background_fp_per_image: float | None = None
    background_fp_by_class: dict[str, int] = field(default_factory=dict)
    # Absolute cap on detections across the degenerate-input probe family
    # (evaluation.degenerate): pure black, uniform fills, and object-free tiles
    # pasted into an oversized region with the detector's black padding. No
    # object can exist in any probe, so the only correct count is 0. This is
    # deliberately separate from the background envelope: the background set is
    # mined through the snapshot path, which clips instead of padding, so it
    # structurally cannot contain the input that broke the deployed model.
    # null = not enforced; a missing measurement never counts as a pass.
    max_degenerate_detections: int | None = None
    # Per-class retention floor. The aggregate deltas above are dominated by the
    # large classes -- on golden `person` and `car` are 92% of ground truth, so a
    # candidate can erase `cat` or `dog` and still show a healthy mean. This
    # makes "the model must not lose a class it used to detect" a criterion
    # instead of a sentence: any class with ground truth in the baseline must
    # keep its recall and ap50 within this absolute distance of the baseline's.
    # null = not enforced. Classes absent from the baseline (count 0) are skipped,
    # because a class the golden set never measures cannot be regressed.
    max_class_recall_drop: float | None = None
    max_class_ap50_drop: float | None = None
    # Which criteria a candidate is allowed to be judged by. ``"deltas"``
    # enforces the relative floors above and skips the absolute ones; anything
    # else (the default) enforces everything. It exists because "this model has
    # a slightly lower recall" and "this model hallucinates on empty background"
    # are not the same kind of failure, and a tradeoff between two models that
    # both behave is a policy decision, whereas a background or degenerate
    # detection is a defect. Switching on a recall tradeoff therefore has to say
    # so explicitly instead of nulling every limit until the gate passes.
    deltas_are_the_only_criterion: bool = False
    baseline: str = "yolov8l"        # candidate name treated as the deployment baseline


@dataclass
class HailoSettings:
    """Hailo ONNX -> HEF compilation (P12, `deploy/hailo.py`)."""

    hw_arch: str = "hailo8"             # DFC `--hw-arch`; the Frigate box is a Hailo-8
    docker_image: str | None = None     # compiled DFC image, required to compile on macOS
    calib_images: str | None = None     # dir of .jpg/.png/.jpeg frames for quantization
    calib_samples: int = 64             # how many frames to fold into the calibration .npy
    interactive: bool = False           # True drops `-y`, leaving the DFC prompts to a human
    nms_meta_arch: str = "yolov8"       # `meta_arch=` of the nms_postprocess model script
    class_min_confidence: dict[str, float] | None = None



@dataclass
class AuditSamSettings:
    """SAM 3.1 teacher settings for the audit pipeline.

    ``backend`` selects the teacher: ``mlx`` runs SAM 3.1 locally through
    ``sam3_mlx`` (Apple Silicon); ``http`` calls a remote
    ``frigate-learn sam-server`` endpoint with the settings below, so the
    pipeline can run on a small VM that only performs HTTP calls. The
    MLX-only fields (checkpoint/hf_repo/quantize_bits/resolution/
    confidence_threshold/candidate_classes) are ignored in ``http`` mode.
    """

    backend: str = "mlx"                # "mlx" (local sam3_mlx) or "http" (remote endpoint)
    checkpoint: str = ""                # path to a converted sam3 checkpoint
    load_from_hf: bool = True           # download/load weights from HF repo
    hf_repo: str = "mlx-community/sam3-image"   # HF repo (quantized variants: sam3-8bit, sam3-4bit, ...)
    quantize_bits: int = 0              # 0 = keep precision; 4/8 = in-memory mx.quantize
    resolution: int = 1008              # SAM image resolution (multiple of 14)
    confidence_threshold: float = 0.5   # filter SAM detections below this score
    candidate_classes: list[str] = field(default_factory=list)
    base_url: str = ""                  # remote server root, e.g. http://192.168.1.50:8001
    api_key: str = ""                   # optional shared secret sent as a Bearer token
    model: str = ""                     # remote model label mixed into the cache key
    timeout_seconds: float = 120.0      # hard wall-clock deadline per HTTP attempt
    max_retries: int = 2                # extra attempts on transport/5xx failures


@dataclass
class AuditVlmSettings:
    """VLM verifier (oMLX, OpenAI-compatible) settings."""

    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = ""
    api_key: str = ""
    temperature: float = 0.0
    timeout_seconds: float = 180.0
    max_retries: int = 2
    json_mode: bool = True


@dataclass
class AuditOpencodeVlmSettings:
    """opencode subagent reader settings (replaces the oMLX VLM server)."""

    model: str = "asxzy/mimo-v2.6-flash-free"
    agent: str = "general"
    timeout_seconds: float = 180.0
    cwd: str = ""


@dataclass
class AuditGeometrySettings:
    """Deterministic geometry gates (opt-in; defaults record only)."""

    min_mask_area: int = 0
    min_bbox_iou: float = 0.0
    mask_bbox_ratio_min: float = 0.0
    mask_bbox_ratio_max: float = 9999.0
    min_mask_frigate_containment: float = 0.0


@dataclass
class AuditDeciderSettings:
    """On-device decision-model verifier (decider-2b-vision) settings.

    When ``enabled``, the local decider model becomes the blind reading
    source instead of the oMLX VLM: same input (crop + Frigate box), same
    strict verdict shape (a ``VlmResult``), same decision rule and caches —
    only the reader changes. Disabled by default: nothing is imported or
    loaded while disabled, so an audit run behaves exactly as before.
    """

    enabled: bool = False
    model: str = "Mapika/decider-2b-vision"
    max_side: int = 1024
    device: str = "auto"


@dataclass
class AuditSystemOneSettings:
    """oMLX SystemOne typed-decision verifier settings.

    When ``enabled``, ``POST /v1/systemone`` answers the same two-stage
    questions as the oMLX VLM (reported class + box coverage, then a
    label-free presence check), but every answer carries a probability per
    option instead of generated text, so no JSON parsing is involved.

    ``fallback`` controls whether the oMLX VLM is consulted as well:
    ``never``, ``band`` only when a SystemOne probability lands inside
    ``band_low``/``band_high`` (an undecided typed answer), or ``always``.
    In the band the VLM verdict wins and both readings are recorded in the
    verdict's ``raw`` payload. The YAML booleans ``off``/``on`` are accepted
    as aliases for ``never``/``always``.
    """

    enabled: bool = False
    base_url: str = "http://127.0.0.1:4001"
    model: str = "clef-oQ4e"
    api_key: str = ""
    timeout_seconds: float = 180.0
    max_retries: int = 2
    fallback: str = "band"
    band_low: float = 0.25
    band_high: float = 0.75


@dataclass
class AuditSettings:
    """Dataset audit and pseudo-labeling pipeline configuration."""

    pipeline_version: int = 1
    max_consecutive_vlm_errors: int = 5
    vlm_concurrency: int = 1
    per_label_limit: dict[str, int] = field(default_factory=dict)
    reader: str = "vlm"
    input: str = "data"
    output: str = "audit"
    training: str = "training_audit"
    labels: list[str] = field(default_factory=list)
    sam: AuditSamSettings = field(default_factory=AuditSamSettings)
    vlm: AuditVlmSettings = field(default_factory=AuditVlmSettings)
    opencode_vlm: AuditOpencodeVlmSettings = field(default_factory=AuditOpencodeVlmSettings)
    decider: AuditDeciderSettings = field(default_factory=AuditDeciderSettings)
    systemone: AuditSystemOneSettings = field(default_factory=AuditSystemOneSettings)
    geometry: AuditGeometrySettings = field(default_factory=AuditGeometrySettings)
    hard_negatives_enabled: bool = False
    sam_grounding_ratio: float = 0.02
    negative_sampling_enabled: bool = False
    samples_per_crop: int = 0

@dataclass
class AutomationSettings:
    enable: list[str] = field(default_factory=lambda: ["collect", "build"])
    till: str = "build"
    schedule: str = "0 3 * * *"   # cron used by the generated systemd timer docs


@dataclass
class DataSettings:
    root: str = "data"
    images: str = "images"
    previews: str = "previews"
    datasets: str = "datasets"
    golden: str = "golden"
    database: str = "frigate_learn.db"
    migrations: str = "migrations"


@dataclass
class AppConfig:
    """Fully-resolved application configuration."""

    classes: list[str] = field(default_factory=lambda: list(DEFAULT_CLASSES))
    frigate: FrigateSettings = field(default_factory=FrigateSettings)
    collection: CollectionSettings = field(default_factory=CollectionSettings)
    sampling: SamplingSettings = field(default_factory=SamplingSettings)
    dataset: DatasetSettings = field(default_factory=DatasetSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    deployment: DeploymentSettings = field(default_factory=DeploymentSettings)
    hailo: HailoSettings = field(default_factory=HailoSettings)
    automation: AutomationSettings = field(default_factory=AutomationSettings)
    audit: AuditSettings = field(default_factory=AuditSettings)
    data: DataSettings = field(default_factory=DataSettings)
    # absolute directory the config file lives in; anchors relative paths
    base_dir: Path = field(default_factory=Path.cwd)

    def resolve(self, *parts: str) -> Path:
        """Resolve a consumer of `data.*` paths relative to the anchor.

        Absolute parts anchor the join from that position (pathlib semantics):
        ``resolve("data", "db")`` = ``<base>/data/db`` while
        ``resolve("/abs/root", "db")`` = ``/abs/root/db``.
        """
        return self.base_dir.joinpath(*parts)

    def database_path(self) -> Path:
        return self.resolve(self.data.root, self.data.database)

    def images_dir(self) -> Path:
        return self.resolve(self.data.root, self.data.images)

    def previews_dir(self) -> Path:
        return self.resolve(self.data.root, self.data.previews)

    def datasets_dir(self) -> Path:
        return self.resolve(self.data.root, self.data.datasets)

    def golden_dir(self) -> Path:
        return self.resolve(self.data.root, self.data.golden)

    def background_dir(self) -> Path:
        """Where mined background tiles keep their manifest (data/background)."""
        return self.resolve(self.data.root, "background")

    def background_set_dir(self) -> Path | None:
        """Configured background-only eval set, or None when disabled."""
        name = self.evaluation.background_set
        if not name:
            return None
        return self.resolve(self.data.root, name)

    def migrations_dir(self) -> Path:
        return self.resolve(self.data.migrations)

    def model_class_names(self) -> list[str]:
        if self.training.label_space == "coco80":
            return list(COCO_80)
        return list(self.classes)

    def trainable_class_mask(self) -> list[bool] | None:
        if self.training.label_space != "coco80":
            return None
        return trainable_mask(len(COCO_80), self.classes)


def _interpolate(value: str, env: Env) -> str:
    def _replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(4)
        if name is None:
            return match.group(0)
        if match.group(1):  # ${VAR} or ${VAR:-default}
            resolved = env.get(name)
            if match.group(3) is not None:  # ${VAR:-default} -> default if unset/empty
                return resolved if resolved not in (None, "") else match.group(3)
            return resolved or ""
        # $VAR
        return env.get(name, "")

    return _ENV_TOKEN.sub(_replace, value)


def _interpolate_value(value: Any, env: Env) -> Any:
    if isinstance(value, str):
        return _interpolate(value, env)
    if isinstance(value, list):
        return [_interpolate_value(v, env) for v in value]
    if isinstance(value, dict):
        return {k: _interpolate_value(v, env) for k, v in value.items()}
    return value


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value:
        return [v.strip() for v in value.split(",") if v.strip()]
    return []


def _as_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _as_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _as_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _pop(data: dict[str, Any], key: str, default: Any = None) -> Any:
    return data.get(key, default)


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    section = data.get(name) or {}
    if section is None:
        return {}
    return section if isinstance(section, dict) else {}


def build_config(raw: dict[str, Any], base_dir: Path) -> AppConfig:
    """Map a (already-interpolated) raw dict onto dataclasses."""
    cfg = AppConfig(base_dir=Path(base_dir).resolve())

    cfg.classes = _as_str_list(_pop(raw, "classes")) or list(DEFAULT_CLASSES)

    fr = _section(raw, "frigate")
    cfg.frigate.base_url = str(_pop(fr, "base_url", cfg.frigate.base_url)).rstrip("/")
    cfg.frigate.token = _pop(fr, "token", None)
    cfg.frigate.timeout_seconds = float(_pop(fr, "timeout_seconds", cfg.frigate.timeout_seconds))
    cfg.frigate.max_retries = int(_pop(fr, "max_retries", cfg.frigate.max_retries))
    cfg.frigate.retry_backoff = float(_pop(fr, "retry_backoff", cfg.frigate.retry_backoff))
    cfg.frigate.completed_events_only = bool(
        _pop(fr, "completed_events_only", cfg.frigate.completed_events_only)
    )

    col = _section(raw, "collection")
    cfg.collection.default_days = int(_pop(col, "default_days", cfg.collection.default_days))
    cfg.collection.cameras = _as_str_list(_pop(col, "cameras", []))
    cfg.collection.labels = _as_str_list(_pop(col, "labels", []))
    cfg.collection.severity = _as_str_list(_pop(col, "severity", cfg.collection.severity)) or [
        "detection",
        "alert",
    ]
    cfg.collection.max_reviews = _as_optional_int(_pop(col, "max_reviews", None))
    cfg.collection.max_events = _as_optional_int(_pop(col, "max_events", None))
    cfg.collection.concurrency = int(_pop(col, "concurrency", cfg.collection.concurrency))
    cfg.collection.download_timeout_seconds = float(
        _pop(col, "download_timeout_seconds", cfg.collection.download_timeout_seconds)
    )
    cfg.collection.keep_annotated_snapshots = bool(
        _pop(col, "keep_annotated_snapshots", cfg.collection.keep_annotated_snapshots)
    )
    cfg.collection.dedup_enabled = bool(_pop(col, "dedup_enabled", cfg.collection.dedup_enabled))
    cfg.collection.phash_threshold = int(
        _pop(col, "phash_threshold", cfg.collection.phash_threshold)
    )
    # `image_domain` wins when set. Otherwise a legacy `region_crop` is mapped:
    # true -> snapshot_crop (what it always actually meant), false -> full_frame.
    explicit_domain = _pop(col, "image_domain", None)
    legacy_crop = _pop(col, "region_crop", None)
    if explicit_domain is not None:
        domain = str(explicit_domain)
        if domain not in IMAGE_DOMAINS:
            raise ValueError(
                f"collection.image_domain must be one of {IMAGE_DOMAINS}, got {domain!r}"
            )
        cfg.collection.image_domain = domain
        if legacy_crop is not None:
            warning(
                "collection.image_domain is set; ignoring the deprecated region_crop"
            )
    elif legacy_crop is not None:
        cfg.collection.region_crop = bool(legacy_crop)
        warning(
            "collection.region_crop is deprecated and never meant the detector "
            "region; mapped to image_domain=" + cfg.collection.image_domain + ". "
            "Set collection.image_domain: detector_region to train on what the "
            "detector actually receives."
        )
    cfg.collection.region_crop_height = _as_optional_int(
        _pop(col, "region_crop_height", None)
    )
    cfg.collection.max_region_pixels = int(
        _pop(col, "max_region_pixels", cfg.collection.max_region_pixels)
    )
    bg = _section(col, "background")
    cfg.collection.background.enabled = bool(
        _pop(bg, "enabled", cfg.collection.background.enabled)
    )
    cfg.collection.background.cameras = _as_str_list(_pop(bg, "cameras", []))
    cfg.collection.background.days = int(_pop(bg, "days", cfg.collection.background.days))
    cfg.collection.background.classes = _as_str_list(_pop(bg, "classes", []))
    cfg.collection.background.side = _as_optional_int(_pop(bg, "side", None))
    cfg.collection.background.stride_ratio = float(
        _pop(bg, "stride_ratio", cfg.collection.background.stride_ratio)
    )
    cfg.collection.background.max_per_frame = int(
        _pop(bg, "max_per_frame", cfg.collection.background.max_per_frame)
    )
    cfg.collection.background.max_per_camera = int(
        _pop(bg, "max_per_camera", cfg.collection.background.max_per_camera)
    )
    cfg.collection.background.ratio = float(_pop(bg, "ratio", cfg.collection.background.ratio))
    cfg.collection.background.snapshot = bool(
        _pop(bg, "snapshot", cfg.collection.background.snapshot)
    )
    cfg.collection.background.snapshot_seconds = float(
        _pop(bg, "snapshot_seconds", cfg.collection.background.snapshot_seconds)
    )
    cfg.collection.background.snapshot_interval = float(
        _pop(bg, "snapshot_interval", cfg.collection.background.snapshot_interval)
    )
    cfg.collection.background.quiet_seconds = float(
        _pop(bg, "quiet_seconds", cfg.collection.background.quiet_seconds)
    )
    cfg.collection.background.snapshot_lag = float(
        _pop(bg, "snapshot_lag", cfg.collection.background.snapshot_lag)
    )
    cfg.collection.background.dedup = str(_pop(bg, "dedup", cfg.collection.background.dedup))
    if cfg.collection.background.dedup not in ("exact", "none"):
        raise ValueError(
            f"unknown collection.background.dedup {cfg.collection.background.dedup!r}; "
            "expected 'exact' or 'none'"
        )
    cfg.collection.background.verify_presence = bool(
        _pop(bg, "verify_presence", cfg.collection.background.verify_presence)
    )

    au = _section(raw, "audit")
    cfg.audit.pipeline_version = int(_pop(au, "pipeline_version", cfg.audit.pipeline_version))
    cfg.audit.max_consecutive_vlm_errors = int(
        _pop(au, "max_consecutive_vlm_errors", cfg.audit.max_consecutive_vlm_errors)
    )
    cfg.audit.vlm_concurrency = max(
        1, int(_pop(au, "vlm_concurrency", cfg.audit.vlm_concurrency))
    )
    raw_limits = _pop(au, "per_label_limit", cfg.audit.per_label_limit)
    if isinstance(raw_limits, dict):
        cfg.audit.per_label_limit = {
            str(k): max(0, int(v)) for k, v in raw_limits.items()
        }
    cfg.audit.reader = str(_pop(au, "reader", cfg.audit.reader))
    if cfg.audit.reader not in ("vlm", "opencode_vlm", "systemone", "decider"):
        raise ValueError(
            f"unknown audit.reader {cfg.audit.reader!r}; expected 'vlm', "
            "'opencode_vlm', 'systemone' or 'decider'"
        )
    cfg.audit.input = str(_pop(au, "input", cfg.audit.input))
    cfg.audit.output = str(_pop(au, "output", cfg.audit.output))
    cfg.audit.training = str(_pop(au, "training", cfg.audit.training))
    cfg.audit.labels = _as_str_list(_pop(au, "labels", cfg.audit.labels))
    cfg.audit.hard_negatives_enabled = bool(
        _pop(au, "hard_negatives_enabled", cfg.audit.hard_negatives_enabled)
    )
    cfg.audit.sam_grounding_ratio = float(
        _pop(au, "sam_grounding_ratio", cfg.audit.sam_grounding_ratio)
    )
    cfg.audit.negative_sampling_enabled = bool(
        _pop(au, "negative_sampling_enabled", cfg.audit.negative_sampling_enabled)
    )
    cfg.audit.samples_per_crop = int(
        _pop(au, "samples_per_crop", cfg.audit.samples_per_crop)
    )
    au_models = _section(au, "models")
    au_sam = _section(au_models, "sam")
    cfg.audit.sam.checkpoint = str(_pop(au_sam, "checkpoint", cfg.audit.sam.checkpoint))
    cfg.audit.sam.load_from_hf = bool(
        _pop(au_sam, "load_from_hf", cfg.audit.sam.load_from_hf)
    )
    cfg.audit.sam.hf_repo = str(_pop(au_sam, "hf_repo", cfg.audit.sam.hf_repo))
    cfg.audit.sam.quantize_bits = int(
        _pop(au_sam, "quantize_bits", cfg.audit.sam.quantize_bits)
    )
    cfg.audit.sam.resolution = int(_pop(au_sam, "resolution", cfg.audit.sam.resolution))
    cfg.audit.sam.confidence_threshold = float(
        _pop(au_sam, "confidence_threshold", cfg.audit.sam.confidence_threshold)
    )
    cfg.audit.sam.candidate_classes = _as_str_list(
        _pop(au_sam, "candidate_classes", cfg.audit.sam.candidate_classes)
    )
    cfg.audit.sam.backend = str(_pop(au_sam, "backend", cfg.audit.sam.backend))
    cfg.audit.sam.base_url = str(_pop(au_sam, "base_url", cfg.audit.sam.base_url)).rstrip("/")
    cfg.audit.sam.api_key = str(_pop(au_sam, "api_key", cfg.audit.sam.api_key))
    cfg.audit.sam.model = str(_pop(au_sam, "model", cfg.audit.sam.model))
    cfg.audit.sam.timeout_seconds = float(
        _pop(au_sam, "timeout_seconds", cfg.audit.sam.timeout_seconds)
    )
    cfg.audit.sam.max_retries = int(_pop(au_sam, "max_retries", cfg.audit.sam.max_retries))
    if cfg.audit.sam.backend not in ("mlx", "http"):
        raise ValueError(
            f"unknown audit.models.sam.backend {cfg.audit.sam.backend!r}; "
            "expected 'mlx' (local sam3_mlx) or 'http' (remote sam-server)"
        )
    au_models = _section(au, "models")
    au_vlm = _section(au_models, "vlm")
    cfg.audit.vlm.base_url = str(_pop(au_vlm, "base_url", cfg.audit.vlm.base_url))
    cfg.audit.vlm.model = str(_pop(au_vlm, "model", cfg.audit.vlm.model))
    cfg.audit.vlm.api_key = str(_pop(au_vlm, "api_key", cfg.audit.vlm.api_key))
    cfg.audit.vlm.temperature = float(
        _pop(au_vlm, "temperature", cfg.audit.vlm.temperature)
    )
    cfg.audit.vlm.timeout_seconds = float(
        _pop(au_vlm, "timeout_seconds", cfg.audit.vlm.timeout_seconds)
    )
    cfg.audit.vlm.max_retries = int(_pop(au_vlm, "max_retries", cfg.audit.vlm.max_retries))
    cfg.audit.vlm.json_mode = bool(_pop(au_vlm, "json_mode", cfg.audit.vlm.json_mode))
    au_oc = _section(au_models, "opencode_vlm")
    cfg.audit.opencode_vlm.model = str(
        _pop(au_oc, "model", cfg.audit.opencode_vlm.model)
    )
    cfg.audit.opencode_vlm.agent = str(
        _pop(au_oc, "agent", cfg.audit.opencode_vlm.agent)
    )
    cfg.audit.opencode_vlm.timeout_seconds = float(
        _pop(au_oc, "timeout_seconds", cfg.audit.opencode_vlm.timeout_seconds)
    )
    cfg.audit.opencode_vlm.cwd = str(_pop(au_oc, "cwd", cfg.audit.opencode_vlm.cwd))
    au_dec = _section(au_models, "decider")
    cfg.audit.decider.enabled = bool(
        _pop(au_dec, "enabled", cfg.audit.decider.enabled)
    )
    cfg.audit.decider.model = str(_pop(au_dec, "model", cfg.audit.decider.model))
    cfg.audit.decider.max_side = int(
        _pop(au_dec, "max_side", cfg.audit.decider.max_side)
    )
    cfg.audit.decider.device = str(_pop(au_dec, "device", cfg.audit.decider.device))
    au_so = _section(au_models, "systemone")
    cfg.audit.systemone.enabled = bool(
        _pop(au_so, "enabled", cfg.audit.systemone.enabled)
    )
    cfg.audit.systemone.base_url = str(
        _pop(au_so, "base_url", cfg.audit.systemone.base_url)
    )
    cfg.audit.systemone.model = str(_pop(au_so, "model", cfg.audit.systemone.model))
    cfg.audit.systemone.api_key = str(
        _pop(au_so, "api_key", cfg.audit.systemone.api_key)
    )
    cfg.audit.systemone.timeout_seconds = float(
        _pop(au_so, "timeout_seconds", cfg.audit.systemone.timeout_seconds)
    )
    cfg.audit.systemone.max_retries = int(
        _pop(au_so, "max_retries", cfg.audit.systemone.max_retries)
    )
    raw_fallback = _pop(au_so, "fallback", cfg.audit.systemone.fallback)
    cfg.audit.systemone.fallback = str(raw_fallback)
    cfg.audit.systemone.band_low = float(
        _pop(au_so, "band_low", cfg.audit.systemone.band_low)
    )
    cfg.audit.systemone.band_high = float(
        _pop(au_so, "band_high", cfg.audit.systemone.band_high)
    )
    if isinstance(raw_fallback, bool):
        cfg.audit.systemone.fallback = "always" if raw_fallback else "never"
    elif cfg.audit.systemone.fallback in ("off", "false", "False"):
        cfg.audit.systemone.fallback = "never"
    elif cfg.audit.systemone.fallback in ("on", "true", "True"):
        cfg.audit.systemone.fallback = "always"
    if cfg.audit.systemone.fallback not in ("never", "band", "always"):
        raise ValueError(
            f"unknown audit.models.systemone.fallback {cfg.audit.systemone.fallback!r}; "
            "expected 'never' (SystemOne only), 'band' (VLM when the typed answer is "
            "undecided) or 'always' (VLM on every sample)"
        )
    au_geom = _section(au, "geometry")
    cfg.audit.geometry.min_mask_area = int(
        _pop(au_geom, "min_mask_area", cfg.audit.geometry.min_mask_area)
    )
    cfg.audit.geometry.min_bbox_iou = float(
        _pop(au_geom, "min_bbox_iou", cfg.audit.geometry.min_bbox_iou)
    )
    cfg.audit.geometry.mask_bbox_ratio_min = float(
        _pop(au_geom, "mask_bbox_ratio_min", cfg.audit.geometry.mask_bbox_ratio_min)
    )
    cfg.audit.geometry.mask_bbox_ratio_max = float(
        _pop(au_geom, "mask_bbox_ratio_max", cfg.audit.geometry.mask_bbox_ratio_max)
    )
    cfg.audit.geometry.min_mask_frigate_containment = float(
        _pop(au_geom, "min_mask_frigate_containment",
               cfg.audit.geometry.min_mask_frigate_containment)
    )
    samp = _section(raw, "sampling")
    cfg.sampling.enabled = bool(_pop(samp, "enabled", cfg.sampling.enabled))
    cfg.sampling.max_samples_per_event = int(
        _pop(samp, "max_samples_per_event", cfg.sampling.max_samples_per_event)
    )
    cfg.sampling.min_seconds_between_samples = float(
        _pop(samp, "min_seconds_between_samples", cfg.sampling.min_seconds_between_samples)
    )

    ds = _section(raw, "dataset")
    cfg.dataset.verified_only = bool(_pop(ds, "verified_only", cfg.dataset.verified_only))
    cfg.dataset.audited_only = bool(_pop(ds, "audited_only", cfg.dataset.audited_only))
    cfg.dataset.hard_negatives = bool(_pop(ds, "hard_negatives", cfg.dataset.hard_negatives))
    cfg.dataset.background_negatives = bool(
        _pop(ds, "background_negatives", cfg.dataset.background_negatives)
    )
    cfg.dataset.background_ratio = float(
        _pop(ds, "background_ratio", cfg.dataset.background_ratio)
    )
    cfg.dataset.padding_negatives = bool(
        _pop(ds, "padding_negatives", cfg.dataset.padding_negatives)
    )
    cfg.dataset.padding_ratio = float(
        _pop(ds, "padding_ratio", cfg.dataset.padding_ratio)
    )

    tr = _section(raw, "training")
    cfg.training.image_size = int(_pop(tr, "image_size", cfg.training.image_size))
    cfg.training.epochs = int(_pop(tr, "epochs", cfg.training.epochs))
    cfg.training.model = str(_pop(tr, "model", cfg.training.model))
    cfg.training.batch = int(_pop(tr, "batch", cfg.training.batch))
    cfg.training.device = _pop(tr, "device", None)
    cfg.training.freeze = _as_optional_int(_pop(tr, "freeze", None))
    cfg.training.project = _pop(tr, "project", None)
    cfg.training.seed = int(_pop(tr, "seed", cfg.training.seed))
    cfg.training.label_space = str(_pop(tr, "label_space", cfg.training.label_space))
    cfg.training.lr0 = _as_optional_float(_pop(tr, "lr0", None))
    cfg.training.lrf = _as_optional_float(_pop(tr, "lrf", None))
    cfg.training.augment = {
        str(k): v for k, v in _section(tr, "augment").items()
    }

    if cfg.training.label_space not in ("coco80", "subset"):
        raise ValueError(
            f"unknown training.label_space {cfg.training.label_space!r}; "
            "expected 'coco80' or 'subset'"
        )
    if cfg.training.label_space == "coco80":
        offenders = []
        for name in cfg.classes:
            try:
                coco_index(name)
            except ValueError:
                offenders.append(name)
        if offenders:
            raise ValueError(
                f"classes not in COCO-80 under label_space=coco80: {offenders}"
            )

    ev = _section(raw, "evaluation")
    cfg.evaluation.golden_dataset = str(_pop(ev, "golden_dataset", cfg.evaluation.golden_dataset))
    cfg.evaluation.candidates = _as_str_list(
        _pop(ev, "candidates", cfg.evaluation.candidates)
    ) or list(cfg.evaluation.candidates)
    cfg.evaluation.confidence = float(_pop(ev, "confidence", cfg.evaluation.confidence))
    cfg.evaluation.background_set = _pop(ev, "background_set", None)
    if cfg.evaluation.background_set is not None:
        cfg.evaluation.background_set = str(cfg.evaluation.background_set)
    cfg.evaluation.background_conf_floor = float(
        _pop(ev, "background_conf_floor", cfg.evaluation.background_conf_floor)
    )
    cfg.evaluation.background_recall_budget = float(
        _pop(ev, "background_recall_budget", cfg.evaluation.background_recall_budget)
    )
    cfg.evaluation.frigate_min_score = float(
        _pop(ev, "frigate_min_score", cfg.evaluation.frigate_min_score)
    )

    dep = _section(raw, "deployment")
    cfg.deployment.max_latency_ms = _as_optional_float(
        _pop(dep, "max_latency_ms", cfg.deployment.max_latency_ms)
    )
    cfg.deployment.min_recall_delta = float(
        _pop(dep, "min_recall_delta", cfg.deployment.min_recall_delta)
    )
    cfg.deployment.min_map50_delta = float(
        _pop(dep, "min_map50_delta", cfg.deployment.min_map50_delta)
    )
    cfg.deployment.max_cpu_percent = float(
        _pop(dep, "max_cpu_percent", cfg.deployment.max_cpu_percent)
    )
    cfg.deployment.max_fp_rate_delta = float(
        _pop(dep, "max_fp_rate_delta", cfg.deployment.max_fp_rate_delta)
    )
    cfg.deployment.max_background_fp_per_image = _as_optional_float(
        _pop(dep, "max_background_fp_per_image", None)
    )
    cfg.deployment.background_fp_by_class = {
        str(k): int(v)
        for k, v in _section(dep, "background_fp_by_class").items()
    }
    cfg.deployment.max_degenerate_detections = _as_optional_int(
        _pop(dep, "max_degenerate_detections", None)
    )
    cfg.deployment.max_class_recall_drop = _as_optional_float(
        _pop(dep, "max_class_recall_drop", None)
    )
    cfg.deployment.max_class_ap50_drop = _as_optional_float(
        _pop(dep, "max_class_ap50_drop", None)
    )
    cfg.deployment.deltas_are_the_only_criterion = bool(
        _pop(dep, "deltas_are_the_only_criterion", False)
    )
    cfg.deployment.baseline = str(_pop(dep, "baseline", cfg.deployment.baseline))

    hai = _section(raw, "hailo")
    cfg.hailo.hw_arch = str(_pop(hai, "hw_arch", cfg.hailo.hw_arch))
    cfg.hailo.docker_image = _pop(hai, "docker_image", None)
    if cfg.hailo.docker_image is not None:
        cfg.hailo.docker_image = str(cfg.hailo.docker_image)
    cfg.hailo.calib_images = _pop(hai, "calib_images", None)
    if cfg.hailo.calib_images is not None:
        cfg.hailo.calib_images = str(cfg.hailo.calib_images)
    cfg.hailo.calib_samples = int(_pop(hai, "calib_samples", cfg.hailo.calib_samples))
    cfg.hailo.interactive = bool(_pop(hai, "interactive", cfg.hailo.interactive))
    cfg.hailo.nms_meta_arch = str(_pop(hai, "nms_meta_arch", cfg.hailo.nms_meta_arch))
    override = _pop(hai, "class_min_confidence", None)
    if override is not None:
        if not isinstance(override, dict):
            raise TypeError(
                f"hailo.class_min_confidence must be a mapping of class name to "
                f"confidence, got {type(override).__name__}"
            )
        known = set(cfg.model_class_names())
        floors: dict[str, float] = {}
        for label, value in override.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(
                    f"hailo.class_min_confidence[{label!r}] must be a number, "
                    f"got {value!r}"
                )
            floor = float(value)
            if not 0.0 < floor <= 1.0:
                raise ValueError(
                    f"hailo.class_min_confidence[{label!r}] must be in (0, 1], "
                    f"got {floor}"
                )
            if known and str(label) not in known:
                raise ValueError(
                    f"hailo.class_min_confidence names unknown class {label!r}; "
                    f"expected one of {sorted(known)}"
                )
            floors[str(label)] = floor
        cfg.hailo.class_min_confidence = floors or None
    if cfg.hailo.nms_meta_arch not in (
        "yolov5", "yolov5_seg", "yolov6", "yolov8", "yolox", "ssd", "damoyolo", "centernet",
    ):
        raise ValueError(
            f"unknown hailo.nms_meta_arch {cfg.hailo.nms_meta_arch!r}; expected a DFC "
            "NMS meta architecture ('yolov5', 'yolov5_seg', 'yolov6', 'yolov8', "
            "'yolox', 'ssd', 'damoyolo' or 'centernet')"
        )
    if cfg.hailo.hw_arch not in ("hailo8", "hailo8l", "hailo8r"):
        raise ValueError(
            f"unknown hailo.hw_arch {cfg.hailo.hw_arch!r}; "
            "expected 'hailo8', 'hailo8l' or 'hailo8r' (DFC 3.x supported archs)"
        )

    auto = _section(raw, "automation")
    cfg.automation.enable = (
        _as_str_list(_pop(auto, "enable", cfg.automation.enable))
        or list(cfg.automation.enable)
    )
    cfg.automation.till = str(_pop(auto, "till", cfg.automation.till))
    cfg.automation.schedule = str(_pop(auto, "schedule", cfg.automation.schedule))

    data = _section(raw, "data")
    cfg.data.root = str(_pop(data, "root", cfg.data.root))
    cfg.data.images = str(_pop(data, "images", cfg.data.images))
    cfg.data.previews = str(_pop(data, "previews", cfg.data.previews))
    cfg.data.datasets = str(_pop(data, "datasets", cfg.data.datasets))
    cfg.data.golden = str(_pop(data, "golden", cfg.data.golden))
    cfg.data.database = str(_pop(data, "database", cfg.data.database))
    cfg.data.migrations = str(_pop(data, "migrations", cfg.data.migrations))

    return cfg


def load_dotenv(path: Path | None = None):
    """Lightweight .env loader (no external dependency required to be robust)."""
    specs: list[Path] = []
    if path is not None:
        specs.append(Path(path))
    else:
        for candidate in (Path.cwd() / ".env",):
            specs.append(candidate)
    loaded: Env = {}
    for spec in specs:
        try:
            text = spec.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                loaded[key] = value
    return loaded


def _merged_env(dotenv: Env | None) -> Env:
    env = dict(os.environ)
    if dotenv:
        for k, v in dotenv.items():
            env.setdefault(k, v)
    return env


def load_config(
    path: str | Path | None = None,
    env_file: str | Path | None = None,
    overrides: Env | None = None,
) -> AppConfig:
    """Load YAML config, interpolate environment, and build an `AppConfig`.

    Config resolution order:
      1. explicit ``path`` argument
      2. ``FRIGATE_LEARN_CONFIG`` env var
      3. ``config.yaml`` in the current directory
      4. ``config.example.yaml`` in the project root (safe defaults fallback)
    """
    if path is None:
        path = os.environ.get("FRIGATE_LEARN_CONFIG") or "config.yaml"

    signal = Path(path)
    if not Path(path).expanduser().is_file():
        candidate = Path.cwd() / "config.example.yaml"
        if candidate.is_file():
            signal = candidate
        else:
            raise FileNotFoundError(
                f"Config file not found: {path}. Pass --config or set FRIGATE_LEARN_CONFIG."
            )

    config_path = Path(path).expanduser() if Path(path).is_file() else signal
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    env = _merged_env(load_dotenv(env_file) if env_file else load_dotenv())
    if overrides:
        env.update(overrides)

    base_dir = config_path.resolve().parent
    raw = _interpolate_value(raw, env)
    return build_config(raw, base_dir)