# 00 — Repository and Interface Analysis

Status: **COMPLETE (Gate 1 approved)**
Owner: Master agent (discovery executed directly; independently audited by Subagent A)
Date: 2026-11-26
Scope: everything that must be preserved by the new, independent training pipeline.

This document is the frozen **compatibility contract**. Implementation work may
not contradict it; a contradiction requires a new decision in
`08_decisions.md` and an update to this file.

---

## 1. Repository structure relevant to training

```
src/frigate_learn/
  cli.py                     click CLI; `train` subcommand (line 861)
  run.py                     nightly orchestrator; `_step_train` (line 236)
  config.py                  AppConfig + YAML loader; TrainingSettings (157)
  classes.py                 COCO-80 order + trainable_mask()
  logutil.py                 key=value structured logging
  dataset/
    builder.py               versioned dataset build -> data/datasets/<v>/
    splits.py                deterministic hash splits
    manifest.py              JSONL manifest reader/writer
    yolo.py                  label parse/write helpers
  training/
    trainer.py               THE existing training implementation (434 lines)
    candidates.py            candidate model registry
    device.py                resolve_device() (auto -> cuda -> mps -> cpu)
    masked.py                MaskedDetectionLoss / MaskedDetectionTrainer
  evaluation/
    metrics.py               detector-agnostic COCO-style metrics
    benchmark.py             benchmark runner + latest_trained_run()
    backends.py              UltralyticsBackend (predict path)
    golden.py                immutable golden dataset
    gate.py                  deployment acceptance gate
  webapp/queries.py          reads results.csv / weights/best.pt / before_after.json
  deploy/hailo.py            ONNX export from a .pt weights file
tests/                       655 passing tests (baseline, see §9)
```

Training-adjacent but **not** training code (shared, generic, allowed):
`dataset/yolo.py`, `dataset/manifest.py`, `dataset/splits.py`,
`evaluation/metrics.py`, `evaluation/golden.py`, `evaluation/benchmark.py`,
`evaluation/backends.py`, `config.py`, `logutil.py`, `classes.py`.

Project-specific training code that the new pipeline **must not** import,
subclass, copy or invoke: `training/trainer.py`, `training/masked.py`,
`training/candidates.py`, `training/device.py` (device logic is re-implemented,
not imported — see decision D-004).

---

## 2. Existing training execution flow

Three entry paths, all converging on `training.trainer.Trainer.train`:

1. **CLI**
   `frigate-learn --config config.yaml train MODEL DATASET_VERSION`
   → `cli.train()` (cli.py:883) → `Trainer(config, db).train(...)`.

2. **Nightly orchestrator**
   `frigate-learn run` → `run.py::run_pipeline` → stage `train` →
   `run.py::_step_train` (run.py:236) →
   `Trainer.train(cfg.training.model, version, dry_run=..., tag="nightly", device=...)`.

3. **Webapp**
   `POST` job → `webapp/jobs.py` → `run_pipeline` → same `_step_train`.

`Trainer.train` flow (trainer.py:266-409):

1. `candidates.resolve(model_name)` → candidate weights spec.
2. Require `data/datasets/<version>/dataset.yaml`.
3. `run_dir = (cfg.project or <data.root>/training) / f"{model}-{tag or version}"`,
   `mkdir(parents=True, exist_ok=True)`.
4. Resolve defaults: `seed|epochs|imgsz|batch|device|freeze` from
   `TrainingSettings`; build `augment` overrides from an allowlist.
5. `dry_run` → write `results.json`, return `TrainResult(weights_path=None)`.
6. `resolve_device()`.
7. Attach an ultralytics log forwarder + `on_fit_epoch_end` progress callback.
8. `label_space == "coco80"` → `MaskedDetectionTrainer(overrides=...)` with
   frozen non-configured class columns; otherwise plain
   `ultralytics.YOLO(weights).train(...)`.
9. `best = <save_dir>/weights/best.pt`.
10. `_write_before_after` → `before_after.json` (golden before vs after).
11. Return `TrainResult`.

---

## 3. Existing CLI/API contract

### 3.1 CLI (exact, from cli.py:861-918)

| Argument | Type | Default | Notes |
|---|---|---|---|
| `MODEL` (positional) | str | — | candidate name (`yolov8n`…) or a `*.pt`/`*.onnx` path |
| `DATASET_VERSION` (positional) | str | — | directory name under `data/datasets/` |
| `--epochs` | int | `None` → `training.epochs` (50) | |
| `--imgsz` | int | `None` → `training.image_size` (320) | |
| `--batch` | int | `None` → `training.batch` (16) | |
| `--device` | str | `None` → `training.device` (null) | `auto`, `mps`, `cuda`, `cuda:0`, `cpu` |
| `--mps` | flag | False | sugar for `--device mps`; mutually exclusive with `--device` |
| `--freeze` | int | `None` → `training.freeze` (null) | first N layers |
| `--dry-run` / `--real` | flag pair | **dry_run=True** | `--real` is the opt-in to actually train |

Global: `--config PATH` (default `config.yaml` or `$FRIGATE_LEARN_CONFIG`),
`-v/--verbose`.

Output on stdout (consumed by humans/scripts, must be preserved):

```
model=<name> version=<version>
out=<run_dir>
weights=<path>            (or "dry-run (no weights; install '.[ml]' to train)")
```

### 3.2 Python API

```python
Trainer(config: AppConfig, db: Database).train(
    model_name: str,
    dataset_version: str,
    *,
    epochs=None, imgsz=None, batch=None, device=None, freeze=None,
    seed=None, dry_run=False, tag=None,
) -> TrainResult
```

`TrainResult(model_name, dataset_version, output_dir, weights_path, metrics, dry_run)`.

New pipeline must expose an equivalent callable surface (same keyword names and
semantics) so callers can be switched without changing their call sites.

### 3.3 Configuration (YAML, `config.py`)

`training:` section → `TrainingSettings`:

| Field | Default | Meaning |
|---|---|---|
| `image_size` | 320 | imgsz |
| `epochs` | 50 | |
| `model` | `yolov8s` | candidate name |
| `batch` | 16 | |
| `device` | null | `auto` sentinel resolved by `resolve_device` |
| `freeze` | null | first N layers |
| `project` | null | run output root, default `<data.root>/training` |
| `seed` | 1234 | |
| `label_space` | `coco80` | `coco80` (80-class head, 72 frozen) or `subset` |
| `lr0` | null | |
| `lrf` | null | |
| `augment` | {} | allowlisted ultralytics hyperparameters |

Environment: `${VAR}` / `$VAR` / `${VAR:-default}` interpolation from env,
optionally seeded from `.env` (config.py `_interpolate`). The **webapp never
reads `.env`**; the new pipeline must not either — it receives an `AppConfig`.

### 3.4 Dataset conventions

```
data/datasets/<version>/
  dataset.yaml        {path, train: images/train, val: images/val, test: images/test, names: {i: name}}
  images/{train,val,test}/<sample_id>.jpg
  labels/{train,val,test}/<sample_id>.txt      # "cls cx cy w h", normalized
  train.txt val.txt test.txt                   # split file lists
  manifest.jsonl     {sample_id, image, camera, timestamp, split, source, verified, labels, created_at}
  build.json         build parameters + summary
```

* `names` is the **model class space**: 80 COCO entries when
  `label_space=coco80`, else `config.classes` (`subset`).
* Labels use that same index space (`coco_index(name)` in coco80 mode).
* `manifest.jsonl` carries `camera`, `timestamp`, `split`, `source`, `labels`
  — the only per-sample metadata available to the new sampler. Camera identity
  is **metadata for balancing/diagnostics only**, never an inference input.
* Background/hard negatives are train-only, empty-label images.

---

## 4. Input parameter definitions and defaults

Effective precedence (must be preserved):

```
CLI flag  >  config.yaml training.*  >  TrainingSettings dataclass default
```

`epochs = epochs or cfg.epochs` (note: `0` falls through to the default — an
existing quirk; the new pipeline reproduces it for identical behaviour and
documents it as known issue KI-002 rather than silently changing it).

---

## 5. Expected output files and paths

Canonical run directory — `data/training/<model>-<tag_or_version>/`:

| Artifact | Producer | Consumers |
|---|---|---|
| `weights/best.pt` | trainer | `benchmark.latest_trained_run` (benchmark.py:200), `webapp/queries.py:180,201`, `deploy/hailo.export_onnx`, operator |
| `weights/last.pt` | trainer | resume, operator |
| `results.csv` | trainer | `webapp/queries.py:163,187` (key `metrics/mAP50(B)`), `latest_trained_run` (mtime ordering) |
| `args.yaml` | ultralytics trainer | humans / audit |
| `results.json` | dry run only | humans |
| `before_after.json` | trainer | `webapp/queries._read_before_after` (queries.py:430) |

`before_after.json` schema (must be preserved exactly):

```json
{"before": {"name": str, "map50": float, "recall": float, "latency_ms": float},
 "after":  {"name": str, "map50": float, "recall": float, "latency_ms": float},
 "delta":  {"map50": float, "recall": float}}
```

`results.csv` header, verified from a real ultralytics 8.4.220 run:

```
epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,
metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),
val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2
```

The new pipeline adds a superset of directories inside the same run directory
(§10), never replaces the ones above.

---

## 6. Checkpoint compatibility requirements

Deployment checkpoints are **ultralytics checkpoint dicts**, verified against a
real 8.4.220 `best.pt`:

```
keys: best_fitness, date, docs, ema, epoch, git, license, model, modelopt,
      optimizer, scaler, stopper, train_args, train_metrics, train_results,
      updates, version
```

* `model` is a live `DetectionModel`; `model.args` is a `dict` on disk and is
  replaced by an `IterableSimpleNamespace` (`get_cfg`) at train time.
* Final `best.pt`/`last.pt` are optimizer-stripped (`strip_optimizer`).
* Loading contract: `ultralytics.YOLO(".../best.pt")` then `.predict(...)`
  works, and `attempt_load_one_weight(path)` returns a `DetectionModel` with the
  dataset's `nc` and `names`.
* **Architecture must not change**: same head layout (`boxes` = 4*reg_max,
  `scores` = nc), same `names` mapping, same `nc`.

Resumability state (optimizer, scheduler, AMP scaler, RNG, sampler position)
must therefore live **outside** `weights/*.pt`, in a sidecar
`checkpoints/resume_state.pt`. This is a hard requirement: putting extra keys in
`best.pt` would still load, but keeping deployment artifacts byte-conventional
is safer for the Hailo export path.

---

## 7. Downstream dependencies

| Consumer | Needs | Failure if changed |
|---|---|---|
| `evaluation/benchmark.latest_trained_run` | `<run>/weights/best.pt`, `<run>/results.csv` mtime | trained run not found for benchmark/gate |
| `webapp/queries.training_index` | `<run>/results.csv`, `weights/best.pt` | Training view empty |
| `webapp/queries.training_run` | `results.csv` column `metrics/mAP50(B)`, `before_after.json` | run detail 404 / blank charts |
| `webapp/api` `/api/training/{run}` | above | dashboard breakage |
| `deploy/hailo.export_onnx` | `YOLO(best.pt).export(format="onnx")` | deployment blocked |
| `run.py` pipeline | `TrainResult.weights_path` non-None to proceed to benchmark | nightly run stalls |
| operator CLI | `out=`/`weights=` stdout lines | scripts parsing output break |

---

## 8. Existing Ultralytics version and verified APIs

Installed and verified: **ultralytics 8.4.220**, **torch 2.15.0**, Python 3.11.12.
`pyproject.toml` declares `ultralytics>=8.2`; the new pipeline **pins behaviour
to a verified range and fails loudly outside it** rather than guessing.

Empirically verified in this environment (probe scripts, see
`07_experiment_log.md` EXP-000):

| API | Verified behaviour |
|---|---|
| `YOLO("yolov8n.yaml")` | builds `DetectionModel`, nc=80, no download |
| `YOLO("yolov8n.pt")` | downloads/loads pretrained checkpoint |
| `model.model.yaml["nc"] = N` | re-heads the model to N classes on build |
| `build_yolo_dataset(cfg, img_path, batch, data, mode, rect, stride)` | returns `YOLODataset` |
| `dataset[i]` | `{img, cls, bboxes, batch_idx, im_file, ori_shape, ratio_pad, resized_shape}` |
| `YOLODataset.collate_fn(list)` | `{img (B,3,H,W) uint8, cls, bboxes, batch_idx, …}` |
| `model.train()` then `model(img)` | returns **dict** `{boxes:(B,4*reg_max,A), scores:(B,nc,A), feats:[...]}` |
| `model.eval()` then `model(img)` | returns **tuple** `(pred:(B,4+nc,A), raw_dict)` |
| `model.init_criterion()` | `v8DetectionLoss`; needs `model.args` to be a namespace, **not** the dict from `yaml` |
| `criterion(preds, batch)` | `(loss_tensor_scaled_by_bs, loss_items_dict)` |
| `v8DetectionLoss.get_assigned_targets_and_loss` | returns `(fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor)`, `loss[box,cls,dfl]`, `{box_loss,cls_loss,dfl_loss}` |
| `Detection` head | **no objectness channel**: `scores` = nc only (v8/v11). "Objectness" is a derived quantity. |
| `DetectionValidator(args=ns)(model=...)` | returns metrics dict incl. `metrics/mAP50(B)`, `metrics/recall(B)`, `fitness` |
| `torch.save(ckpt_dict)` + `strip_optimizer` | reloadable by `YOLO(...)` |
| `build_dataloader` | supports `shuffle` or `DistributedSampler` only — **no custom sampler** |

Consequences that shape the architecture:

* **KD must be computed on raw head outputs** (`boxes`, `scores`, `feats`),
  never on `(pred, raw)` inference tuples or post-NMS boxes.
* There is **no objectness logit** to distill; the objectness term must be a
  documented, verified proxy (see `03_training_and_regularization.md`).
* A custom camera-aware sampler requires an **own `DataLoader`**, not
  `build_dataloader`.
* `model.args` must be set to a namespace before `init_criterion()`.
* Anchor grids match only when teacher and student share `imgsz` — the pipeline
  must assert this instead of assuming.

---

## 9. Constraints and risks

1. **Do not modify** `training/*`, `cli.py`'s existing `train` command,
   `run.py::_step_train`, or any consumer. New code is additive only.
2. The repo's test suite must stay green. Baseline before any change:
   **655 passed, 1 skipped, 1 failed** — the failure is
   `tests/test_config.py::test_live_config_background_block`, which requires an
   operator `config.yaml` that is not in the repo (pre-existing, environmental,
   unrelated). This baseline is recorded so regressions are attributable.
3. `label_space=coco80` (default) keeps an 80-class head with 72 frozen class
   columns. The new pipeline must preserve that semantic, including its
   class-loss masking, without importing `training/masked.py`.
4. Crop-domain invariant: training images are Frigate region crops, boxes are
   normalized to the crop. Nothing in the new pipeline may assume full-frame
   coordinates.
5. No GPU on this machine: verification runs on CPU (and MPS if available).
   CUDA-only claims must not be made.
6. `torch`/`ultralytics` are optional extras (`ml`). Any module that imports
   them at top level would break collection-only installs and the test suite.
7. CPU-only smoke training is slow; integration tests must use tiny datasets
   and 1–2 epochs.
8. Class imbalance and camera imbalance are structural (a few cameras produce
   most events), so naive uniform sampling over-represents those cameras.

---

## 10. Proposed new architecture (summary; details in `01_architecture.md`)

A new top-level package `new_training/` (not under `src/frigate_learn/`, so it
cannot be mistaken for, or accidentally import, project training internals),
plus a thin opt-in bridge command `frigate-learn train-v2` and a
`new_training/train.py` entrypoint.

* Own training lifecycle: dataset build → own `DataLoader` + sampler → own epoch
  loop (forward, native loss, KD, L2-SP, optional FN loss, backward, AMP,
  grad-accum, EMA, validation, checkpoint, early stop).
* Ultralytics used only for: model construction, dataset/label loading,
  collate, the native detection loss, the detection validator. Never for the
  training loop.
* Outputs written into the **legacy run directory layout** so every consumer in
  §7 keeps working, with the new artifacts added alongside (§11 of
  `01_architecture.md`).
* Resumability state in a sidecar file; deployment checkpoints stay
  ultralytics-conventional.

---

## 11. Compatibility matrix

| Interface | Existing behaviour | New implementation requirement | Verification |
|---|---|---|---|
| Model input | candidate name or `.pt` path (`candidates.resolve`) | accept the same names/paths | compat test `test_interface_parity.py` |
| Dataset input | `data/datasets/<version>/dataset.yaml` | identical, read-only | integration test |
| CLI positional args | `MODEL DATASET_VERSION` | identical order/names | argument-comparison test |
| CLI options | `--epochs --imgsz --batch --device --mps --freeze --dry-run/--real` | all accepted, same defaults | compat test |
| Config fields | `training.*` (§3.3) | all honoured, same precedence | config test |
| Env interpolation | `${VAR}` etc. via `load_config` | reuse `load_config`, no `.env` in webapp | config test |
| Output dir | `<project|data/training>/<model>-<tag|version>` | identical | filesystem test |
| Best checkpoint | `weights/best.pt`, ultralytics dict, optimizer stripped | identical | load + predict test |
| Last checkpoint | `weights/last.pt` | identical | load test |
| Resume | none (ultralytics `resume=True` only, unused) | new sidecar, must not alter `best.pt` | resume test |
| `results.csv` | ultralytics header (§5) | identical header + one row/epoch | schema test |
| `before_after.json` | `{before,after,delta}` (§5) | identical schema | schema test |
| `args.yaml` | ultralytics args dump | present, superset allowed | filesystem test |
| Metrics | repo `evaluation.metrics` COCO-style | reuse the same module | parity test |
| Downstream inference | `YOLO(best.pt).predict(...)` | must work unchanged | consumer test |
| Dry run | writes `results.json`, no weights | identical | test |
| stdout lines | `model=`, `out=`, `weights=` | identical | CLI test |

## 12. Unresolved questions

| ID | Question | Status |
|---|---|---|
| UQ-001 | Is `label_space=coco80` still the intended default for the new pipeline? | Resolved: keep as-is (D-005); the new pipeline supports both, defaulting to the config value. |
| UQ-002 | Should the new pipeline replace `run.py::_step_train`? | Resolved: **no** by default. Opt-in via `--trainer new` on `run` is deferred; the new entrypoint is `train-v2`. |
| UQ-003 | Is a general replay dataset available in this deployment? | Open (KI-006). Pipeline supports it; absence is documented as weaker anti-forgetting protection. |
| UQ-004 | CUDA behaviour of AMP/grad-accum paths | Open, cannot be verified on this host (CPU/MPS only). Documented as KI-004. |
