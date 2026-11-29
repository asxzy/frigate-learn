# TASK BOARD

Statuses: `NOT_STARTED` · `IN_PROGRESS` · `BLOCKED` · `REVIEW` · `COMPLETED` · `FAILED`
Updated: 2026-11-27
This file is the **authoritative** per-task status. `MASTER_HANDOFF.md` §5 summarises it and may lag by one update.

| ID | Description | Owner | Depends on | Files | Status | Test requirement | Evidence | Next action |
|---|---|---|---|---|---|---|---|---|
| T-001 | Repository + interface analysis, compatibility contract | Master | — | `docs/new_training/00_*` | COMPLETED | probe scripts against real ultralytics | `00_*` §8 verified table; EXP-000 baseline | — |
| T-002 | Architecture, module boundaries, interfaces | Master | T-001 | `docs/new_training/01_*`, `new_training/interfaces.py` | COMPLETED | import + smoke of foundation | EXP-010 foundation smoke | — |
| T-003 | Foundation: compat gate, config, seed, interfaces, device, candidates | Master | T-002 | `compat.py`, `config.py`, `seed.py`, `interfaces.py`, `candidates.py`, `engine/device.py` | COMPLETED | unit + parity tests | 41 foundation tests; 76 device-parity cases; 12 candidate-parity tests | — |
| T-004 | Independence gate (AST-based, no legacy imports; no inline comments) | Master | T-003 | `tests/new_training_v2/compatibility/test_independence.py` | COMPLETED | catches a real violation | EXP-011: caught `config.py` importing `training.candidates` | re-run after each subagent lands |
| T-005 | CLI bridge `train-v2` (append-only) | Master | T-003 | `src/frigate_learn/cli.py` (append only) | COMPLETED | structural parity vs `train` | `compatibility/test_cli_parity.py`; `train-v2 --help` renders | — |
| T-010 | Data: metadata index, inspector, split validator, sampler, replay, loader | Subagent C | T-002 | `new_training/data/*` | COMPLETED | sampler determinism, camera cap, leakage, replay ratio | 108 data tests green; `02_data_pipeline.md`; found+fixed replay camera-cap exemption and merged-quota reporting | — |
| T-020 | Models + losses + optimizer | Subagent D | T-002 | `new_training/models/*`, `new_training/losses/*`, `engine/optimizer.py` | COMPLETED | L2-SP numerical, KD≈0, teacher frozen, grad flow | `unit/test_models.py` 43 green; KD≈0 verified at 4.19e-09 (EXP-012, EXP-013); `03_*` doc | — |
| T-030 | Evaluation + diagnostics | Subagent E | T-002 | `new_training/evaluation/*` | COMPLETED | 5-category FN taxonomy, per-camera, comparison verdict | 132 eval tests green; pre-NMS decode max abs diff 0.0; `04_*` doc | — |
| T-040 | Reliability: state, atomic checkpoint, resume, logging, manifest | Subagent F | T-002 | `engine/{state,checkpoint,resume}.py`, `logging/*` | COMPLETED | atomicity, corruption, resume equivalence, RNG restore | 81 reliability tests green; `YOLO(best.pt)` consumer contract verified; `05_*` doc | — |
| T-050 | Trainer epoch loop (integrates all of the above) | Master | T-010, T-020, T-030, T-040 | `engine/trainer.py` | COMPLETED | integration: 1–2 epoch CPU run | `integration/test_train_run.py` 11 green incl. same-seed reproducibility; found+fixed missing seeding, warmup clamp, arch_hash, run-id drift | — |
| T-060 | Pipeline orchestration + dry run + `results.json` | Master | T-050 | `engine/pipeline.py` | COMPLETED | dry run writes results.json; stdout lines | `integration/test_dry_run.py` 7 green; `--real`/`--resume`/`--evaluate`/`--validate-only` verified via real CLI (EXP-014) | — |
| T-070 | Independent review | Subagent G | T-050, T-060 | `docs/new_training/06_*` | COMPLETED | defect list + resolution | 12 findings (2 critical, 4 high, 3 medium, 3 low) all fixed with revert-tested tests; EXP-019…EXP-027 | — |
| T-080 | Final verification: full suite + smoke + comparison | Master | T-070 | — | COMPLETED | all gates | `1 failed, 1687 passed, 1 skipped`; real CLI run, `--evaluate`, `--resume` | — |
| T-085 | Wire the evaluation/diagnostics reports into a run | Master | T-080 | `evaluation/{predictions,reports}.py`, `engine/{trainer,pipeline}.py` | COMPLETED | a run writes the report files, revert-verified | EXP-034: producer built; 3 further defects found+fixed (pixel/normalized units, nested-vs-flat payload, null candidate accepted, fake holdout); 22 new tests | KI-017 closed |
| T-090 | Documentation set complete | Master | all | `docs/new_training/*` | COMPLETED | docs exist and are current | `00–10` + `MASTER_HANDOFF` + `TASK_BOARD` all current | — |

## Gate history

| Gate | Meaning | Status |
|---|---|---|
| Gate 1 | Compatibility contract frozen (`00_*`) | PASSED |
| Gate 2 | Architecture frozen (`01_*`) | PASSED |
| Gate 3 | Foundation + independence + CLI parity green | PASSED |
| Gate 4 | Data / training / evaluation / reliability green | PASSED |
| Gate 5 | Trainer integration: real 1–2 epoch run on a synthetic dataset | PASSED |
| Gate 6 | Independent review (Subagent G) resolved — 12/12 findings fixed, each with a revert-tested fix | PASSED |
| Gate 7 | Full suite + no regression vs baseline | PASSED (`1 failed, 1687 passed, 1 skipped`; only the pre-existing environmental failure) |
| Gate 8 | End-to-end on real data (coco128 → import → build → train-v2 → evaluate → resume) | PASSED — trains, evaluates, resumes, mask holds, and writes the full report set |
| Gate 9 | Reports are produced by a *run* and carry real numbers | PASSED (`integration/test_evaluation_reports.py` 9, `unit/test_eval_reports.py` 5; each fix revert-verified) |

## Verified numbers (current)

```console
$ .venv/bin/python -m pytest -p no:warnings 2>&1 | tail -1
1 failed, 1779 passed, 1 skipped
```

New-training suite alone: `1118 passed` (0 skips).
Baseline before this work: `1 failed, 655 passed, 1 skipped`.
The single failure is pre-existing and environmental
(`tests/test_config.py::test_live_config_background_block`, needs an operator
`config.yaml` absent from this checkout — EXP-000).

## Retention of teacher capability (the founding objective)

| Task | Status | Evidence |
|---|---|---|
| Diagnose why 25 of 28 classes were lost | **done** | frozen rows bit-identical (`cos 1.0000`), BatchNorm `running_var` drifted `101x` median — EXP-038 |
| Rule out every loss-weight lever | **done** | `positive_only`, class mask, `kd_cls=3.0`, `l2_sp 1e-2` all measured and refuted — EXP-037/038 |
| Prove the mechanism structurally | **done** | teacher trunk + teacher `cv3` norm + student rows reproduced 12/12 frozen classes exactly |
| Implement `class_support.trunk: frozen` | **done + tested** | `_freeze_trunk`, `_pin_batch_norm`, `_hold_frozen_batch_norm`; `unit/test_trunk_retention.py` (22) |
| Fix the latent frozen-BatchNorm bug | **done** | ultralytics `_model_train` parity; `_freeze_layers` had left frozen BN in train mode |
| Verify on real data | **done** | `trunk-fixed`: **0 of 28 classes lost**, `mAP50-95 0.5486` vs teacher `0.4383` |
| Make the freeze exact, not approximate | **done + tested** | AdamW's decoupled decay moved masked rows 2.8e-3 with zero gradient; `_snapshot_masked_rows`/`_restore_masked_rows` hold them bit-identical — KI-032 |
| Strongest available retention check | **done** | frozen-class logits `torch.equal` to the teacher over 120 crops x 77 classes x 2100 anchors; 20/20 frozen classes reproduce their firing count exactly (100.0%) |
| In-repo retention instrument | **done** | `tools/retention_eval.py`, reproduces the result |
| Document the operational rule | **done** | D-045: every class in `classes` must have training samples |

**Retention is solved.** The deliverable (`config_v2_trunk.yaml`) beats the teacher on
the configured classes and loses nothing. Full detail in `11_retention_delivery.md`.

## Augmentation correctness (found while reviewing the epoch-count question)

| Task | Status | Evidence |
|---|---|---|
| Find that `close_mosaic` was never read | **done** | one occurrence in `new_training/` (the whitelist); `mosaic` absent from config so it stayed at `1.0` — KI-031 |
| Confirm it affected the production runs | **done** | `config_resolved.yaml` recorded `close_mosaic: 15`; effective hyperparameters had `mosaic = 1.0` for all epochs |
| Implement the schedule | **done + tested** | `MosaicSchedule`, `LoaderBundle.set_epoch`, `DEFAULT_MOSAIC = 0.0` |
| Prevent the worker-fork no-op | **done** | `persistent_workers` suppressed when the schedule changes value |
| Make it verifiable from artifacts | **done** | `mosaic` event in `events.jsonl`, `LoaderReport.sampling["mosaic"]` |
| Revert-verify every test | **done** | removing the wiring / restoring `DEFAULT_MOSAIC=1.0` / dropping the event each fail a test |
| Like-for-like accuracy re-run under the fix | **done** | `trunk-nomosaic` (mosaic off only) 0.5568; `trunk-fixed` (all three fixes) 0.5486 — EXP-039 |
| Find that `augment.weight_decay` was also dropped | **done** | resolved `0.001`, optimizer used its `5e-4` default — KI-032 |

**The delivered number is `trunk-fixed`'s `0.5486`** at best epoch 9, with tail mean
`0.5356` (highest of the three runs). Mosaic off beat mosaic on in every aggregate
and at epoch 0; the fixed run is the most stable of the three. Retention went from
approximate (8/20 frozen classes exactly equal to the teacher) to exact (20/20).
