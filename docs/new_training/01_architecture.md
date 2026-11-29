# 01 — Architecture

Status: **APPROVED (Gate 2)**
Owner: Master agent (design), Subagent B (independent review of design)
Date: 2026-11-26
Supersedes: nothing. Read after `00_repository_and_interface_analysis.md`.

This document is the frozen design contract. Every subagent implements against
the interfaces defined here. Changing an interface requires a decision record in
`08_decisions.md` and a master-level update to this file.

---

## 1. Design principles

1. **Own the lifecycle.** The epoch loop, optimizer, scheduler, AMP, EMA,
   checkpointing, sampling and evaluation are implemented here. Ultralytics is
   used as a *library of verified primitives*, never as a trainer.
2. **Additive, not invasive.** No existing file is modified. The only touch
   points are new files plus one new opt-in CLI command (`train-v2`).
3. **Contract-first.** Data, checkpoint, config and metrics contracts are
   defined before implementation and tested by dedicated compatibility tests.
4. **Fail loudly.** Missing metadata, mismatched class spaces, unverified
   Ultralytics versions, absent measurements — all raise or warn; nothing
   silently degrades.
5. **Verify, don't assume.** Every Ultralytics call in this pipeline was probed
   against 8.4.220 (see `00_...` §8). Version-gated assumptions live in one
   module (`compat.py`).
6. **Everything is auditable.** A run directory explains what ran, with what
   data, with what code, and what it produced.

## 2. Package layout

```
new_training/
  __init__.py            package docstring + audited shared-dependency list
  compat.py              Ultralytics/PyTorch version gate + verified API probes
  config.py              NewTrainingConfig: resolve from AppConfig + YAML overlay
  interfaces.py          Protocols/typed dataclasses that cross module boundaries
  seed.py                deterministic seeding + RNG capture/restore
  train.py               CLI entrypoint (argparse; mirrors legacy train flags)

  data/
    metadata.py          per-sample metadata index (camera/session/size/labels)
    dataset_inspector.py dataset statistics + split validation + leakage checks
    split_validator.py   leakage + coverage diagnostics
    sampler.py           camera/class/scene-aware deterministic sampler
    replay.py            general replay dataset + mixing
    loader.py            own DataLoader construction (YOLODataset + collate)

  models/
    model_factory.py     build student from weights/yaml, class-space handling
    teacher.py           frozen teacher wrapper with raw-output forwarding
    student.py           student wrapper (train-mode raw outputs)

  losses/
    detection.py         native loss adapter (thin; no reimplementation)
    distillation.py      KD-cls / KD-obj(proxy) / KD-box on raw head outputs
    l2_sp.py             L2-SP regularizer
    fn_auxiliary.py      optional FN-aware auxiliary loss (default OFF)
    composite.py         CompositeLoss: assembles + logs all components

  engine/
    state.py             TrainingState dataclass + (de)serialization
    checkpoint.py        atomic writes, integrity, ultralytics-conventional save
    resume.py            resume validation + state restoration
    optimizer.py         optimizer/scheduler/AMP/EMA construction
    trainer.py           the epoch loop

  evaluation/
    validator.py         standard validation via DetectionValidator
    gt_matching.py       GT-centric matching + FN classification (pre-NMS aware)
    camera_metrics.py    per-camera / per-class / worst-camera breakdown
    false_negatives.py   FN diagnostics + score distributions
    comparison.py        original-vs-student acceptance report
    holdout.py           leave-one-camera-out evaluation

  logging/
    experiment_logger.py metrics.jsonl + events.jsonl + training.log
    manifest.py          run manifest (code rev, versions, dataset identity)
    artifacts.py         run directory layout + atomic artifact writes

  tests/                 unit/ integration/ compatibility/ recovery/
```

`tests/new_training_v2/` holds the pytest files (the repo's `testpaths` is
`tests`, so a directory named `new_training/tests` would not be collected).
The `_v2` suffix is not cosmetic: a nested `tests/new_training/conftest.py`
would be imported by pytest under the bare module name `conftest` and shadow
`tests/conftest.py`, breaking collection of the existing suite. Naming the
directory `new_training_v2` makes it a distinct package, so its `conftest.py`
gets the qualified name `tests.new_training_v2.conftest` and cannot collide
(D-017).

## 3. Module boundaries and interfaces

The single source of truth is `new_training/interfaces.py`. Summarised:

### 3.1 Data

```python
@dataclass(frozen=True)
class SampleMeta:
    sample_id: str
    image_path: Path
    label_path: Path
    camera: str | None        # None when the dataset carries no camera metadata
    timestamp: float | None
    split: str                # train | val | test
    source: str               # frigate | background | frigate_fp | replay
    labels: tuple[str, ...]   # class names present
    box_areas: tuple[float, ...]  # normalized areas, same order as labels
    session: str | None       # derived: camera + time bucket

class SampleIndex(Protocol):
    def __len__(self) -> int: ...
    def all(self) -> list[SampleMeta]: ...
    def by_split(self, split: str) -> list[SampleMeta]: ...
    def signature(self) -> str: ...   # stable hash of the full index
```

`signature()` is the **dataset identity** used for resume validation and the run
manifest. It must be stable across processes and machines: hash of sorted
`(sample_id, image_relpath, label_content_hash, camera, split)`.

### 3.2 Losses

```python
@dataclass
class LossOutput:
    total: Tensor                     # scaled by batch size, ready for backward
    components: dict[str, Tensor]     # detached, for logging
    weights: dict[str, float]         # effective weights used

class LossTerm(Protocol):
    name: str
    enabled: bool
    def __call__(self, ctx: LossContext) -> tuple[Tensor, dict[str, Tensor]]: ...

@dataclass
class LossContext:
    student: nn.Module
    teacher: nn.Module | None
    batch: dict
    preds: dict                       # student raw head outputs
    teacher_preds: dict | None        # teacher raw head outputs
    criterion: object                 # ultralytics v8DetectionLoss instance
    epoch: int
    step: int
    imgsz: int
```

The composite returns `LossOutput`; the trainer performs one backward on
`total`. No term may perform its own backward.

### 3.3 Engine

```python
@dataclass
class TrainingState:
    epoch: int
    global_step: int
    best_fitness: float
    best_epoch: int
    epochs_without_improvement: int
    stopped: bool
    rng: dict[str, Any]          # python/numpy/torch/cuda
    sampler: dict[str, Any]      # epoch + offset for deterministic resume
    scaler: dict | None
    history: list[dict]
```

`engine/checkpoint.py` owns two distinct artifacts:

| Artifact | Format | Purpose |
|---|---|---|
| `checkpoints/best.pt`, `checkpoints/last.pt`, `checkpoints/periodic/*.pt` | ultralytics checkpoint dict, optimizer-stripped | deployment + consumers |
| `checkpoints/resume_state.pt` | own dict: model/ema/optimizer/scheduler/scaler/RNG/sampler/state/config hash/dataset signature/versions | exact resume |

The resume file **never** contains a modified `model` object; it stores
`state_dict`s so it can never be confused with a deployable checkpoint.

### 3.4 Evaluation

```python
@dataclass(frozen=True)
class GTRecord:
    image_id: str
    label: str
    box: tuple[float, float, float, float]
    camera: str | None
    area: float

@dataclass(frozen=True)
class Detection:
    image_id: str
    label: str
    box: tuple[float, float, float, float]
    confidence: float
    stage: str          # "post_nms" | "pre_nms"

class FnCategory(str, Enum):
    NO_CANDIDATE = "no_candidate"
    LOW_CONFIDENCE = "low_confidence"
    POOR_LOCALIZATION = "poor_localization"
    WRONG_CLASS = "wrong_class"
    DETECTED = "detected"
```

Every metric payload records `stage`, `conf_threshold`, `iou_threshold`,
`imgsz`, `max_det` so a number can never be compared out of context.

## 4. Training lifecycle

```
train.py
  ├─ parse args (legacy-compatible)
  ├─ load AppConfig (reuse frigate_learn.config.load_config)
  ├─ resolve NewTrainingConfig (legacy fields + new_training: overlay)
  ├─ compat.verify()                        # version gate, loud failure
  ├─ build SampleIndex from dataset version + optional replay
  ├─ inspector + split validation -> diagnostics/dataset/*
  ├─ dry_run? -> write results.json, exit (legacy behaviour)
  ├─ resolve device (own implementation)
  ├─ build student (from candidate weights) + teacher (same weights, frozen)
  ├─ build loaders (own DataLoader + CameraAwareSampler)
  ├─ build optimizer/scheduler/AMP/EMA
  ├─ resume? -> validate + restore
  ├─ for epoch in range(start, epochs):
  │     train_one_epoch  (batch -> preds -> composite loss -> backward -> step)
  │     validate (DetectionValidator on val split)
  │     EMA update, scheduler step, fitness, early-stop bookkeeping
  │     atomic save last.pt + resume_state.pt (+ periodic)
  │     if fitness improved: atomic save best.pt
  │     append metrics.jsonl + events.jsonl
  ├─ final: strip + verify best.pt, write manifest, before_after.json
  └─ optional: holdout-camera + original-vs-student report
```

## 5. Configuration schema

`NewTrainingConfig` **inherits every legacy field** from `TrainingSettings`
(via `AppConfig.training`) and adds an optional `new_training:` YAML block:

```yaml
new_training:
  enabled: true                 # only used by `train-v2`; legacy `train` ignores it
  seed: 1234
  deterministic: true
  sampling:
    mode: camera_balanced       # uniform | class_balanced | camera_balanced | hybrid
    max_camera_share: 0.25      # no camera may exceed this share of an epoch
    class_power: 0.5            # inverse-frequency exponent (0 = off)
    size_balanced: false
    log_distribution: true
  replay:
    dataset: null               # path to a YOLO dataset (or dataset version name)
    ratio: 0.30                 # share of each epoch drawn from replay
  distillation:
    enabled: true
    teacher: null               # null -> the student's own init weights
    cls_weight: 1.0
    obj_weight: 0.5
    box_weight: 0.5
    temperature: 2.0
  l2_sp:
    enabled: true
    weight: 0.0001
  fn_auxiliary:
    enabled: false
    weight: 0.1
    pos_iou: 0.5
  optimizer:
    name: auto                  # auto -> adamw
    lr0: null
    lrf: null
    weight_decay: null
    warmup_epochs: null
  scheduler:
    name: auto                  # auto -> linear
  amp: true
  grad_accum: 1
  ema: true
  early_stopping:
    patience: 0                 # 0 = disabled (ultralytics default semantics)
  checkpointing:
    save_period: -1             # <0 disabled
    keep_periodic: 3
  evaluation:
    confidence: null            # null -> evaluation.confidence from AppConfig
    holdout_cameras: []
```

Precedence: `new_training.*` > legacy `training.*` > defaults. Legacy fields
remain authoritative for anything the new block does not name.

**Sampling is the only place camera metadata is used.** It never reaches the
model, the loss or the inference path.

## 6. Checkpoint contract

1. `best.pt` / `last.pt` are ultralytics-conventional and optimizer-stripped:
   `{model, epoch, best_fitness, train_args, date, version, ...}`.
2. `resume_state.pt` holds everything needed to continue: see §3.3.
3. Writes are atomic: `tmp` in the same directory → `fsync` → `os.replace`.
4. Every write is followed by an integrity check (loadable, expected keys).
5. A corrupt/partial file is never presented as valid: the loader raises a typed
   `CheckpointIntegrityError`.
6. `resume_state.pt` records `config_hash`, `dataset_signature`, `code_rev`,
   `torch_version`, `ultralytics_version`, `student_arch_hash`. Mismatch policy
   in `05_reliability_and_recovery.md` §4.

## 7. Output layout

New run directory (all additive to the legacy contract):

```
<project|data/training>/<model>-<tag|version>/          # legacy-compatible root
  weights/best.pt            # legacy consumer contract
  weights/last.pt
  results.csv                # legacy consumer contract (ultralytics header)
  args.yaml                  # legacy / audit
  before_after.json          # legacy consumer contract
  run.json                   # NEW: run id, status, timestamps
  manifest.json              # NEW: code rev, versions, dataset identity, config hash
  config.yaml                # NEW: config as given
  config_resolved.yaml       # NEW: fully resolved config
  checkpoints/
    best.pt last.pt resume_state.pt periodic/
  logs/
    training.log metrics.jsonl events.jsonl
  evaluation/
    baseline/ validation/ final/ reports/
  diagnostics/
    dataset/ sampling/ false_negatives/ confidence/
  documentation/
    run_notes.md decisions.md failures.md
```

`weights/`, `results.csv`, `args.yaml` and `before_after.json` are written for
compatibility; the richer tree lives beside them.

## 8. Determinism

* `seed.py::seed_everything(seed, deterministic=True)` seeds python, numpy,
  torch, cuda; sets `cudnn.deterministic`, disables `benchmark`.
* Sampler is a pure function of `(signature, epoch, seed)` — no `random` state
  carried between epochs.
* RNG states are captured into `resume_state.pt` after every epoch.
* DataLoader workers are seeded via `worker_init_fn` + `generator`.
* Determinism caveat: `torch.use_deterministic_algorithms(True)` is *not*
  enabled by default (some YOLO ops lack deterministic kernels); the run
  manifest records whether it was.

## 9. Error handling policy

| Condition | Behaviour |
|---|---|
| ultralytics/torch missing | `RuntimeError` with the `.[ml]` install hint (legacy parity) |
| ultralytics version outside verified range | `CompatError`, loud, with tested versions |
| dataset version missing | `FileNotFoundError` (legacy parity) |
| class space mismatch (dataset names vs model names) | `ConfigError` with both mappings |
| camera metadata absent | sampling degrades to uniform, logged as `sampling_meta=absent` |
| replay dataset missing but ratio > 0 | `ConfigError` (silently dropping replay hides forgetting risk) |
| resume with changed config/dataset | `ResumeMismatchError` unless the change is in the safe list |
| checkpoint fails integrity check | `CheckpointIntegrityError`, never silently ignored |
| val split empty | validation skipped, recorded as `validation=skipped(no val samples)` |

## 10. Testing strategy

| Layer | Location | Scope |
|---|---|---|
| unit | `tests/new_training_v2/unit/` | losses, sampler determinism, L2-SP math, checkpoint roundtrip, RNG restore, config validation |
| integration | `tests/new_training_v2/integration/` | tiny dataset + real model, 1-2 epochs CPU, validation, best/last writing |
| compatibility | `tests/new_training_v2/compatibility/` | legacy CLI args, legacy config file, output layout, `YOLO(best.pt)` loads, no old-training imports |
| recovery | `tests/new_training_v2/recovery/` | interruption, resume, corrupt checkpoint, missing artifacts, config change |

All new tests are skipped cleanly when `ultralytics`/`torch` are absent
(`pytest.importorskip`), matching repo convention.

## 11. Ownership map

| Area | Files | Owner |
|---|---|---|
| Foundation | `compat.py`, `config.py`, `interfaces.py`, `seed.py` | Master |
| Data | `data/*` | Subagent C |
| Training + losses | `models/*`, `losses/*`, `engine/optimizer.py`, `engine/trainer.py` | Subagent D |
| Evaluation | `evaluation/*` | Subagent E |
| Reliability | `engine/state.py`, `engine/checkpoint.py`, `engine/resume.py`, `logging/*` | Subagent F |
| Review | — | Subagent G |
| Integration | `train.py`, `cli` bridge, docs | Master |

Files with two owners are coordinated by the master; no subagent edits a file
outside its row.
