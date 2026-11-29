# MASTER HANDOFF — Independent KD + L2-SP training pipeline

**Read this file first.** It is the entry point for any agent or human picking up
this work. It states what exists, what is verified, what is not, and what to do
next. Detail lives in the numbered documents it points to.

Last updated: 2026-11-26
Repository: `frigate-learn` (Frigate NVR active-learning pipeline)
Branch base commit: `863ab7d`

---

## 1. What this work is

A new, **independent** YOLO fine-tuning pipeline for the existing `frigate-learn`
deployment. It is *interface-compatible* with the existing trainer and
*implementation-independent* of it.

Objective:

```
L = L_det + λ_KD · L_KD + λ_SP · L_SP + λ_FN · L_FN
```

| Term | Meaning | Default |
|---|---|---|
| `L_det` | native Ultralytics detection loss (box + cls + DFL) | **always on** (primary) |
| `L_KD` | knowledge distillation from a frozen teacher (cls + objectness proxy + box) | **on** |
| `L_SP` | L2-SP regularisation toward the initial weights | **on** |
| `L_FN` | false-negative-aware auxiliary loss | **off** (opt-in experiment) |

Every term is logged separately. `L_det` is the primary objective: the pipeline
never adds a term that would make the native detection loss secondary, and the
baseline (no KD, no L2-SP, no FN) is always runnable as a control.

## 2. Hard constraints (do not violate)

1. **No modification of the existing training implementation.**
   `src/frigate_learn/training/*` is untouched. So are the existing `train` CLI
   command, `run.py::_step_train`, and every downstream consumer.
2. **No import, subclass, copy or subprocess of `frigate_learn.training`.**
   Enforced mechanically by `tests/new_training_v2/compatibility/test_independence.py`
   (AST-based, per-file). This has already caught one violation.
3. **No invented APIs.** Every Ultralytics/PyTorch symbol used is listed in
   `new_training/compat.py::probe_apis()` and was imported in this environment
   first (see `07_experiment_log.md` EXP-004). The version gate fails loudly.
4. **No comments in code.** Docstrings only. Also enforced by the independence
   test suite.
5. **Never commit** `.DS_Store`, `yolov8*.pt`, `yolov9*.pt`, `yolo11*.pt`, or any
   `data/` contents.
6. **Do not claim a feature works until a test output proves it.** Every claim in
   these docs cites a command and its result.

## 3. Where the code lives

```
new_training/                     ← NEW, at the repo root (decision D-001)
  __init__.py                     audited shared-dependency allowlist
  compat.py                       version gate + verified-API probe
  config.py                       legacy fields + optional `new_training:` block
  candidates.py                   candidate registry (parity-tested, D-016)
  interfaces.py                   every cross-module contract
  seed.py                         seeding + RNG capture/restore
  train.py                        entrypoint (argparse, legacy-compatible)
  data/                           metadata, inspector, split validator, sampler, replay, loader
  models/                         student, teacher, factory
  losses/                         detection, distillation, l2_sp, fn_auxiliary, composite
  engine/                         device, state, checkpoint, resume, optimizer, trainer
  evaluation/                     validator, gt_matching, camera_metrics, false_negatives,
                                  comparison, holdout
  logging/                        artifacts, manifest, experiment_logger

tests/new_training_v2/            ← NEW tests (see D-017 for the `_v2` suffix)
  unit/ integration/ compatibility/ recovery/
```

Why `new_training/` is outside `src/frigate_learn/`: it makes independence
structural rather than a matter of review discipline (D-001). The CLI bridge adds
the repo root to `sys.path` when needed.

## 4. How to run it

```bash
# once
.venv/bin/pip install -e ".[dev,web,ml]"

# dry run (default) — resolves config, validates the dataset, writes results.json
.venv/bin/frigate-learn train-v2 yolov8n v001

# real training
.venv/bin/frigate-learn train-v2 yolov8n v001 --real --device mps

# resume an interrupted run
.venv/bin/frigate-learn train-v2 yolov8n v001 --real --resume data/training/yolov8n-v001

# evaluate a finished run without training
.venv/bin/frigate-learn train-v2 yolov8n v001 --validate-only \
    --weights data/training/yolov8n-v001/weights/best.pt
```

The existing `frigate-learn train MODEL VERSION` is **unchanged** and still uses
the old trainer. Both can coexist.

## 5. Status — what is verified right now

Run this to reproduce:

```bash
.venv/bin/python -m pytest tests/new_training_v2 -q
.venv/bin/python -m pytest -p no:warnings 2>&1 | tail -1
```

Current result: **the new suite passes**, and the combined suite is
`1 failed, 1687 passed, 1 skipped`. The single failure is pre-existing and
environmental — `tests/test_config.py::test_live_config_background_block` asserts
properties of an operator `config.yaml` that is not in this checkout (EXP-000).
Baseline before any new code was `1 failed, 655 passed, 1 skipped`, so the pass
count grew by 1032 with no new failures.

| Area | State | Evidence |
|---|---|---|
| Compatibility contract | **frozen** | `00_repository_and_interface_analysis.md` |
| Architecture | **frozen** | `01_architecture.md` |
| Foundation (compat/config/seed/interfaces/candidates/device) | **done + tested** | `unit/test_foundation.py`, `compatibility/test_{device,candidate}_parity.py` |
| Data pipeline | **done + tested** | `unit/test_data_*.py` (108), `02_data_pipeline.md` |
| Models + losses | **done + tested** | `unit/test_models.py` (43), `03_training_and_regularization.md` |
| Evaluation | **done + tested** | `unit/test_evaluation_*.py` (132), `04_evaluation_and_diagnostics.md` |
| Report wiring (per-camera, FN, comparison, holdout) | **done + tested** | `integration/test_evaluation_reports.py` (9), `unit/test_eval_reports.py` (5), EXP-034 |
| Reliability + resume | **done + tested** | `recovery/*` (81), `05_reliability_and_recovery.md` |
| Epoch loop integration | **done + tested** | `integration/test_train_run.py` (11), real CPU run (EXP-014) |
| `coco80` class masking | **done + tested twice** | `compatibility/test_mask_parity.py` (25), `integration/test_trainer_class_mask.py` (2), EXP-015/016 |
| `train-v2` CLI bridge | **done + tested** | `compatibility/test_cli_parity.py` |
| Independent review | **done — 12/12 fixed** | `06_independent_review.md` (resolution table), EXP-019…EXP-027 |
| Resume safety | **done + tested** | `recovery/test_resume_integration.py` (17), EXP-021/EXP-026 |
| Loss scaling vs native | **done + tested** | `test_mask_parity.py` all-ones ≡ native, EXP-019 |
| **Retention of teacher capability** | **solved — measured** | `11_retention_delivery.md`, EXP-038, KI-030, D-044 |

### Retention: the headline result

The pipeline's founding question — fine-tune without losing what the teacher knows —
is now answered, and the answer was not a loss weight.

`new_training.class_support.trunk: frozen` freezes every parameter outside the
per-class projection rows, pins `BatchNorm.momentum = 0.0`, and holds those modules
in `eval()` each epoch. Measured over all 826 val images at `conf >= 0.25`:

| run | epochs | classes | **lost** | mAP50-95 |
|---|---|---|---|---|
| `v2-kd` — trainable trunk | 50 | 8 | **25 of 28** | 0.4479 |
| `trunk-sup` — frozen trunk | 1 | 3 | **0** | 0.4803 |
| `trunk-sup12` — frozen trunk | 12 | 3 | **0** | **0.5141** |
| *original `yolov8s`* | — | — | — | *0.4383* |

The deliverable both **beats the teacher** on the configured classes and loses
nothing. Detail, the four refuted hypotheses, and the one operational rule
(every class in `classes` must have training samples) are in
`11_retention_delivery.md`.

`TASK_BOARD.md` is the authoritative per-task status. This table is a summary and
may lag it by one update.

## 6. Document map

| Doc | Contents |
|---|---|
| `00_repository_and_interface_analysis.md` | **The compatibility contract.** Repo map, existing flow, exact CLI/config/dataset/output/checkpoint contracts, verified API table, compatibility matrix, unresolved questions. |
| `01_architecture.md` | **The design contract.** Principles, package layout, module boundaries and interfaces, lifecycle, config schema, checkpoint contract, output layout, determinism, error policy, test strategy, ownership map. |
| `02_data_pipeline.md` | Metadata model, dataset inspection, leakage rules, the sampling algorithm with its shortcut-avoidance argument, replay mixing, loader construction. |
| `03_training_and_regularization.md` | Loss composition, verified Ultralytics integration points, KD design (incl. the objectness proxy), L2-SP, FN auxiliary, optimizer/scheduler/AMP. |
| `04_evaluation_and_diagnostics.md` | Metric taxonomy and precedence, pre- vs post-NMS stages, fixed-threshold policy, per-camera/per-class/worst-camera method, comparison verdict policy, holdout method. |
| `05_reliability_and_recovery.md` | Checkpoint contents, atomic-write algorithm, resume state machine, safe/unsafe change table, recovery procedures. |
| `06_independent_review.md` | Independent review: defects found, severity, resolution. |
| `07_experiment_log.md` | Every empirical check with the actual command and output. |
| `08_decisions.md` | Decision records with alternatives and validation. |
| `09_known_issues.md` | Open issues, limitations, and what is explicitly *not* supported. |
| `10_resume_guide.md` | Operator runbook for resuming, recovering and diagnosing a run. |
| `11_retention_delivery.md` | **How retention is actually achieved.** The four refuted loss-weight hypotheses, the BatchNorm drift measurement, the trunk freeze, the operational rule, and the measured result. |
| `TASK_BOARD.md` | Per-task status, owner, files, test requirement, evidence. |

## 7. Key decisions an agent must not silently reverse

| ID | Decision | Why it matters |
|---|---|---|
| D-001 | `new_training/` is a top-level package, not under `src/` | makes independence structural |
| D-002 | Ultralytics used as primitives, never as trainer | the mandate requires an own lifecycle |
| D-003 | Deployment checkpoints stay ultralytics-conventional; resume state is a sidecar | consumers (`YOLO()`, Hailo export) must keep working |
| D-004/016 | Device policy and candidate registry re-implemented, pinned by parity tests | no imports from `training/` |
| D-005 | `label_space=coco80` semantics preserved (80-class head, 72 frozen) | changing `nc` breaks deployment compatibility |
| D-006 | KD on raw head tensors only | post-NMS output is not differentiable |
| D-007 | "Objectness" is a documented proxy (`1 - Π(1 - p_c)`) | the Detect head has no objectness channel |
| D-008 | FN auxiliary is off by default and skips unreachable GT | avoids double-counting and fake gradient |
| D-009 | Sampling weights separate camera and class frequency | prevents a camera→class shortcut |
| D-010 | Replay ratio defaults to 0 until a dataset is configured | no silent loss of anti-forgetting |
| D-011 | Session overlap is leakage (error); camera overlap is a warning | crops legitimately share cameras across splits |
| D-012 | Own `DataLoader`; `build_dataloader` has no sampler seam | epoch order must be a pure function of (signature, seed, epoch) |
| D-013 | Validator for fitness, repo metrics for the report | keeps both contracts intact |
| D-014 | `results.csv` header pinned as a constant | the webapp reads that file |
| D-015 | Fitness matches Ultralytics detection fitness | best-checkpoint choice stays comparable to legacy runs |
| D-017 | Tests live in `tests/new_training_v2/`, no nested `conftest.py` | a nested conftest broke the existing suite |
| D-018 | A mitigation must be a failing test, not a sentence in a doc | KI-007 claimed a mask and a gradient test; neither existed (EXP-015) |
| D-019 | Class-space freezing is enforced on the *composite* objective | KD's softmax reopened the hole the detection mask closed (EXP-016) |
| D-029 | Compare public entry points, not internal helpers | the missing `* batch_size` cancelled on both sides of a helper-vs-helper test (EXP-019) |
| D-030 | Resume records the *effective* value, not the parallel config field | `new.optimizer.lr0` and `config.lr0` are different fields; a 50x LR change resumed undetected (EXP-021) |
| D-031 | A "safe on resume" classification is a claim the code must satisfy | `epochs` was called safe while tripling the LR at epoch 40 (EXP-026) |
| D-032 | A trailing accumulation group divides by its own size | dividing by `grad_accum` made the last step `n/N` of a mean (EXP-023) |
| D-033 | A conditionally-skipped test is a test that does not exist | 8 FN tests skipped forever; one asserted the opposite of the contract (EXP-024) |
| D-034 | Resume span policy is keyed on completion, not on the requested budget | "always freeze" pins an extension at `lrf`; "always rescale" rewrites already-planned epochs (EXP-029) |
| D-035 | Record the requested knob and the derived value separately | warmup is clamped from `epochs`, so one recorded value either rebuilds the wrong curve or refuses a legal budget change (EXP-030) |

D-018, D-019 and D-029 are the three most important entries in that table. All three
record the same mistake made three times: a mechanism verified in isolation while
another component bypassed it.

| Instance | The mechanism | What bypassed it |
|---|---|---|
| EXP-015 | the `coco80` mask | it was never implemented — only documented, with a test that did not exist |
| EXP-016 | the detection mask | `kd_cls`/`kd_obj` softmaxed over all 80 columns; KD is on by default |
| EXP-019 | the masked detection loss | it was compared against an *internal helper*, so a missing `* batch_size` cancelled on both sides |

Read `EXP-015` through `EXP-019` before changing any loss term. A mask that is
correct on its own is not a frozen class space, and a test that passes against a
helper is not evidence about the number the optimiser sees.

Full reasoning and alternatives: `08_decisions.md`.

## 8. Invariants that will bite you if broken

1. **Training input is the cropped region image, never a full camera frame.**
   Stored boxes are normalized to the stored crop. Nothing in this pipeline may
   assume full-frame coordinates.
2. **Camera identity is never an inference input.** It is used only by the
   sampler and by diagnostics. No camera-specific heads, thresholds or features.
3. **`nc` and `names` must not change.** The deployment detector and the Hailo
   export expect the configured class space.
4. **Teacher and student must share `imgsz`**, otherwise anchor grids differ and
   KD is meaningless. This is asserted, not assumed.
5. **One backward per step.** Loss terms return tensors; only the trainer calls
   `backward()`.
6. **`torch`/`ultralytics` are optional extras.** Any module importing them at
   top level breaks collection-only installs. Import lazily.
7. **Sampler order is a pure function of `(dataset signature, seed, epoch)`.**
   Never use the global RNG, never use `hash()` (salted per process).
8. **A config key that reaches the resolved config is not thereby applied.**
   `close_mosaic` was whitelisted, copied into the hyperparameters and written to
   `config_resolved.yaml` while nothing read it (KI-031), and
   `augment.weight_decay` resolved while `build_optimizer` used its own default
   (KI-032). Any `training.augment` key this pipeline claims to honour needs a test
   that reads the *built transform* or the *built optimizer*, not the config value.
   The audit that closed KI-031/KI-032 checked every key in `training.augment` and
   `new_training.*` against the source; repeat it when adding a key.

9. **A zero gradient is not a freeze when the optimizer is AdamW.**
   Decoupled weight decay applies to every parameter in the optimizer regardless of
   its gradient, so a masked-out row still shrinks by `lr * weight_decay` per step.
   Over a 12-epoch run that is ~1% of each weight — enough to move a rare class's
   firing count (KI-032). `_snapshot_masked_rows`/`_restore_masked_rows` make the
   freeze exact; the guarantee is verified as bit-identical logits, not as a firing
   count.

10. **Quote retention as the bit-identical logit check when the guard is on.**
    Firing counts observe that a class still fires; bit-identical logits prove it
    cannot have changed. Both are in `11_retention_delivery.md` §1 and §6, and the
    weaker one is only the right instrument when the guard is off.

## 11. Known limitations (read before promising anything)

See `09_known_issues.md` for the full list with severities. The headlines:

- No CUDA device on this host, so CUDA-specific AMP/grad-accum paths are
  **unverified** (CPU and MPS only).
- No replay dataset exists in this deployment, so the anti-forgetting benefit is
  **configured but not exercised** by default.
- No real `data/` or `config.yaml` in this checkout, so end-to-end runs use
  synthetic datasets.
- Mid-epoch resume is bounded by the last completed checkpoint; see
  `05_reliability_and_recovery.md` for exactly what is and is not restored.

## 12. Next actions for the picking-up agent

1. Read `TASK_BOARD.md`. It is the authoritative status.
2. Read `09_known_issues.md`. Do not "fix" a documented limitation without
   understanding why it exists.
3. Before changing an interface in `interfaces.py`, add a decision record.
4. Before claiming anything works, run the command and paste the output into
   `07_experiment_log.md`.
5. Never touch `src/frigate_learn/training/*` or the existing `train` command.

Verification one-liner before any handoff:

```bash
.venv/bin/python -m pytest tests/new_training_v2 -q \
  && .venv/bin/python -m pytest -p no:warnings 2>&1 | tail -1
```

Expected: new suite green; combined suite has exactly one failure, the
pre-existing `test_live_config_background_block`.
