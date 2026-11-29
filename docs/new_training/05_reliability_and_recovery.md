# 05 — Reliability and Recovery

Status: **COMPLETE (T-040)**
Owner: Subagent F (reliability, testing and recovery)
Date: 2026-11-26
Read after `01_architecture.md` §3.3, §6, §7, §9. Implements the contract in
`00_repository_and_interface_analysis.md` §5 (output files) and §6 (checkpoint
compatibility). It adds no new decisions; where the frozen docs were silent, the
choice is justified inline and summarised in §10.

Modules: `new_training/engine/{state,checkpoint,resume}.py`,
`new_training/logging/{__init__,artifacts,manifest,experiment_logger}.py`.
Tests: `tests/new_training_v2/recovery/test_checkpoint_recovery.py`,
`tests/new_training_v2/unit/test_engine_state_and_artifacts.py`.

---

## 1. Two artifacts, never one

| Artifact | Path | Contents | Consumers |
|---|---|---|---|
| Deployment checkpoint | `weights/best.pt`, `weights/last.pt`, `checkpoints/periodic/epochN.pt` | ultralytics-conventional dict with a live `DetectionModel`, optimizer-stripped | `ultralytics.YOLO()`, `evaluation/benchmark.latest_trained_run`, `webapp/queries`, `deploy/hailo.export_onnx`, operator |
| Resume state | `checkpoints/resume_state.pt` | `state_dict`s + RNG + sampler position + run identity | this pipeline only |

The separation is a hard requirement from `00_...` §6: putting optimizer/RNG
state inside `best.pt` would still load, but it would stop being
byte-conventional, and the Hailo export path is the thing that would break
first.

### 1.1 Deployment checkpoint keys

Written by `save_deployment_checkpoint(...)`; the key set is asserted against
`ULTRALYTICS_CHECKPOINT_KEYS`, verified from a real 8.4.220 `best.pt`:

```
best_fitness, date, docs, ema, epoch, git, license, model, modelopt,
optimizer, scaler, stopper, train_args, train_metrics, train_results,
updates, version
```

With `strip=True` (the default, and mandatory for `weights/`), the written file
is then passed through `ultralytics.utils.torch_utils.strip_optimizer`, which
performs the conventional finalisation:

* `model` ← the EMA (if present), `.half()`, `requires_grad=False` for every
  parameter, `criterion=None`, `args` converted back to a plain `dict`;
* `optimizer`, `scaler`, `ema`, `updates`, `stopper`, `best_fitness` → `None`;
* `epoch` → `-1`;
* `train_args` restricted to `DEFAULT_CFG_KEYS`;
* `date`/`version`/`license`/`docs` refreshed.

Consequence worth knowing: a stripped checkpoint reports `epoch=-1` and
`best_fitness=None` by convention, so this pipeline preserves the real numbers
in `train_metrics` (`best_epoch`, `fitness`, plus the validation metrics).
Nothing is lost, and no consumer is surprised.

`strip=False` keeps `epoch`/`best_fitness`/the live model. It exists for an
operator who wants to inspect a mid-run `last.pt`; it is **not** what gets
copied into `weights/`.

### 1.2 Resume state keys

`RESUME_REQUIRED_KEYS`, enforced on write *and* on read:

```
format, model, ema, optimizer, scheduler, scaler, rng, sampler, state, meta
```

| Key | Type | Notes |
|---|---|---|
| `format` | `"new_training.resume/v1"` | refuses to guess at an unknown format |
| `model` | `state_dict` | never a pickled module |
| `ema` | `state_dict` \| `None` | `None` only when EMA is disabled |
| `optimizer` | `state_dict` | **may not be `None`** |
| `scheduler` | `state_dict` | **may not be `None`** |
| `scaler` | `state_dict` \| `None` | `None` means AMP off; the key still exists |
| `rng` | `new_training.seed.capture_rng()` | python/numpy/torch/cuda |
| `sampler` | `{"epoch": int, "offset": int}` | where in the epoch order to continue |
| `state` | `TrainingState.to_dict()` | counters, best/patience, history |
| `meta` | mapping | `config_hash`, `dataset_signature`, `arch_hash`, `code_revision`, `versions`, `behaviour` |

`save_resume_state` raises `CheckpointIntegrityError` rather than write a
payload missing `optimizer`/`scheduler`, because such a file would later be
"resumed" by restarting the optimiser — the exact silent corruption this layer
exists to prevent.

`meta.behaviour` is a flat, explicit record of every behavioural knob (epochs,
imgsz, batch, grad_accum, amp, seed, sampling, replay, distillation, l2_sp,
fn_auxiliary, optimizer, lr0/lrf/weight_decay/momentum/warmup_epochs, scheduler,
early_stopping, checkpointing, label_space, classes, freeze, model). A single
config hash can only say *something* changed; the per-knob record is what makes
the safe/unsafe classification in §4 possible.

---

## 2. Atomic write algorithm

`atomic_torch_save(obj, path, *, expected_keys, post_write, verify)`:

1. `mkdir -p` the parent directory.
2. `torch.save` into `.<name>.tmp-<pid>-<8 hex>` in the **same** directory. A
   rename is only atomic within a filesystem, so the temp file may not live in
   `/tmp`.
3. `flush()` + `os.fsync(fd)` on the file — contents are on disk before the
   file has a name anyone can find.
4. Optional `post_write(tmp)` hook. Used for `strip_optimizer`, which rewrites
   the file in place: doing it on the temp file keeps the expensive,
   irreversible step off the visible path.
5. Optional verification: `torch.load(..., weights_only=False)`, assert it is a
   `dict`, assert `expected_keys ⊆ keys`.
6. `os.replace(tmp, path)` — atomic replacement of the old file.
7. `fsync` the directory, so the *rename* survives a crash (fsyncing the file
   alone does not make the directory entry durable).

On any exception before step 6 the temp file is unlinked and the exception is
re-raised. The final path therefore holds either the previous valid content or
nothing — never a truncated file — and no temp file survives.

A failure in step 7 is the one case where the new file *is* in place: it is
complete and verified, only the durability of the rename is unproven. The tests
assert exactly that behaviour rather than pretending it cannot happen.

`atomic_write_text` / `atomic_write_json` / `atomic_write_yaml` in
`logging/artifacts.py` implement the same algorithm for `run.json`,
`manifest.json`, `before_after.json`, `args.yaml`, `config*.yaml`.

### 2.1 results.csv is append-only, not atomic-replaced

`append_results_row` cannot use the temp+rename pattern: the file must
accumulate. Instead:

* the header is written **only** when the file is absent or zero-length, so a
  resumed run appends to the existing table instead of re-headering it;
* one `write` per row, then `flush` + `fsync`;
* missing columns are written empty (`webapp/queries._read_csv` reads them back
  as `None`), so a partially-populated row can never shift a column.

The header is `RESULTS_HEADER`, byte-identical to a real 8.4.220 run:

```
epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2
```

`metrics/mAP50(B)` is a consumer contract (`webapp/queries.py:187`), not
cosmetics.

---

## 3. Resume state machine

```
                     ┌──────────────── run_start ────────────────┐
                     ▼                                           │
  (no resume_state.pt) ──► FRESH ──epoch──► RUNNING ──epoch──► RUNNING
                                             │  │
                        resume_state.pt ok   │  └── crash ──► INTERRUPTED
                                             ▼                   │
                                          RESUMED ───────────────┘
                                             │
                                             └── last epoch / patience / epochs ──► COMPLETED
                                             └── unhandled exception ─────────────► FAILED
```

Transitions are recorded in `run.json` via `update_run_status`:

| From | To | Trigger | `run.json` fields written |
|---|---|---|---|
| — | `running` | `prepare_run` | `run_id`, `created_at`, `started_at`, `status` |
| `running` | `running` | second `prepare_run` (resume) | `resumed_at`, `previous_status`, `resume_count+1`; `run_id`/`created_at` preserved |
| `running` | `completed` | trainer finished | `completed_at`, `error=None` |
| `running` | `failed` | exception | `failed_at`, `error=<message>` |
| `running` | `interrupted` | operator stop | `interrupted_at` |

`prepare_run` is idempotent in the safe direction: it never truncates
`logs/`, never overwrites `run_id`/`created_at`, and a second call on the same
root is precisely the resume path.

### 3.1 What resume restores, in order

`restore_into(state_payload, model=…, ema=…, optimizer=…, scheduler=…, scaler=…, expected_arch_hash=…)`:

1. verify `meta.arch_hash` matches (if given) → `ResumeMismatchError`;
2. `model.load_state_dict(..., strict=True)`, with an explicit key/shape
   comparison when `expected_model_keys` is supplied;
3. `ema.load_state_dict(..., strict=True)` — raises if EMA is enabled but the
   payload has none, instead of silently restarting it;
4. `optimizer.load_state_dict` (mandatory);
5. `scheduler.load_state_dict` (mandatory);
6. `scaler.load_state_dict` when both are present;
7. `new_training.seed.restore_rng(payload["rng"])` — mandatory, raises if the
   snapshot is missing;
8. rebuild `TrainingState` and overlay `sampler`.

Every step raises on absence. There is no "best effort" path: a resume that
skips a component is a different experiment wearing the old run's identity.

---

## 4. Safe vs unsafe changes

`validate_resume(payload, *, current_config_hash, current_dataset_signature,
current_arch_hash, safe_overrides)` returns warnings for safe changes and raises
`ResumeMismatchError` (listing **all** offending knobs) for unsafe ones.

`safe_overrides` is how per-knob values reach the check:

* **mapping** `{knob: current_value}` — recommended. Compared with the recorded
  values; unknown knob names raise `ValueError` (a typo must not silently
  disable a check).
* **sequence of names** — operator declares these changed. Every name must be in
  `SAFE_KEYS`; declaring an unsafe knob safe raises `ResumeMismatchError`.
* **`None`** — hashes only. A changed `config_hash` then raises, because "I
  cannot tell what changed" must not be treated as "nothing changed".

### 4.1 Safe

| Knob | Why it cannot corrupt the trajectory |
|---|---|
| `epochs` | only the loop bound; the scheduler has already been stepped to the current epoch |
| `workers` | the sampler is a pure function of `(signature, seed, epoch)`; workers are seeded from torch's RNG |
| `device` | weights/optimizer state are device-independent; only bitwise reproducibility is lost |
| `log_level`, `verbose`, `log_every` | output only |
| `run_dir`, `project`, `output_dir`, `tag`, `name` | where artifacts land; excluded from `config_hash` |
| `evaluation` (confidence, iou, max_det, holdout cameras) | post-training measurement; every metric payload records the settings |
| `early_stopping` (patience) | decides *when* to stop, not what the gradients are |
| `checkpointing` (`save_period`, `keep_periodic`) | write frequency/retention; a resumed run re-saves immediately |

### 4.2 Unsafe

| Knob | Why it must stop the run |
|---|---|
| `arch_hash` | different tensor names/shapes; loads into the wrong head or not at all |
| `dataset_signature` | the trajectory belongs to different data; history, sampler offset and metrics all refer to the old set |
| `imgsz` | anchor grids and assignment thresholds are imgsz-dependent (verified, `00_...` §8) |
| `batch`, `grad_accum` | gradient statistics, steps/epoch, BN/EMA dynamics, and the meaning of `global_step` |
| `loss_weights`, `box`, `cls`, `dfl`, `distillation`, `l2_sp`, `fn_auxiliary` | a different objective; earlier epochs optimised a different surface |
| `optimizer`, `optimizer_name` | determines the state_dict layout (momentum vs exp_avg/exp_avg_sq) and the update rule |
| `lr0`, `lrf`, `weight_decay`, `momentum`, `warmup_epochs` | the update rule and the schedule position |
| `scheduler`, `scheduler_name` | the restored scheduler position is meaningless under another schedule |
| `sampling`, `sampling_mode`, `max_camera_share`, `class_power`, `size_balanced` | decides which samples are seen; the offset identifies a position in the old order |
| `seed` | defines the augmentation stream and sampler order |
| `replay`, `replay_ratio`, `replay_dataset` | changes the data mixture |
| `label_space`, `classes`, `nc`, `class_names` | head width and index-to-name mapping the head was trained against |
| `amp` | changes numeric precision and whether a grad scaler exists |
| `deterministic` | changes which kernels run |
| `freeze` | decides which parameters get gradients; the optimiser's param groups were built for a different trainable set |
| `model` | selects the initial-weights lineage |

Rationale for the asymmetry: a change is *safe* only when it provably cannot
alter the sequence of gradients. Everything that touches the data, the
objective, the update rule, the schedule or the class space is unsafe, and the
"warn and continue" branch is reserved for reporting and bookkeeping.

---

## 5. Exact-mid-epoch resume: what is and is not supported

**Supported.** Resume at an **epoch boundary**. `resume_state.pt` is written
after validation/EMA/scheduler step of each epoch, so the restored position is
always a consistent boundary: `state.epoch` is the next epoch to run,
`sampler.epoch` matches it, `sampler.offset == 0`, RNG continues exactly where
the epoch-end left it.

**Also supported.** Restoring a non-zero `sampler.offset`, and the machinery is
present (`TrainingState.advance_batch`, `sampler={"epoch", "offset"}`), so a
future in-epoch checkpoint can be honoured by skipping already-consumed batches.

**Not supported, deliberately:**

* **Bit-identical replay of a partially-completed epoch.** Skipping `k` batches
  reproduces the *sample order* but not the optimiser's exposure to them: the
  restored model is already updated by those `k` steps, so re-skipping is only
  correct if the checkpoint was taken at a batch boundary with the optimiser
  state captured there too. Writing `resume_state.pt` mid-epoch on every batch
  would fsync a multi-hundred-MB file per step — unaffordable — and a
  mid-batch checkpoint (after forward, before `optimizer.step`) would restore a
  model whose gradients are gone.
* **Resuming a crashed batch.** The in-flight batch is lost; the epoch resumes
  from the last durable boundary. Losing at most one epoch of work is the
  documented trade (a crash costs ≤ 1 epoch, never corruption).
* **AMP scaler state across a dtype change.** The scaler is restored verbatim;
  changing `amp` is unsafe (§4.2), so this cannot arise silently.

Why this is acceptable: a lost epoch costs compute, not correctness. A
"resume" that silently restarted the optimiser, or that replayed a
half-finished epoch as if it were whole, would cost correctness — and the run
would still *claim* to be a continuation.

---

## 6. Integrity checks

| Check | Where | Error |
|---|---|---|
| file exists | `load_checkpoint` | `CheckpointMissingError` (also `FileNotFoundError`) |
| loadable by `torch.load(weights_only=False)` | `load_checkpoint`, `_verify_torch_file` | `CheckpointIntegrityError` naming the file and the underlying error |
| top level is a `dict` | both | `CheckpointIntegrityError` |
| required keys present | both | `CheckpointIntegrityError` listing missing + present keys |
| nested `state_dict` is a mapping | `_check_state_dict` | `CheckpointIntegrityError` |
| nested tensor keys match the target | `_check_state_dict`, `restore_into` | `CheckpointIntegrityError` ("the architecture changed") |
| tensor shapes match | `_check_state_dict` | `CheckpointIntegrityError` with both shapes |
| resume `format` recognised | `read_resume_state` | `CheckpointIntegrityError` |
| `state`/`meta` blocks usable | `read_resume_state` | `CheckpointIntegrityError` |
| `arch_hash` matches | `restore_into` | `ResumeMismatchError` |
| RNG snapshot present | `restore_into` | `CheckpointIntegrityError` |
| write-back verification | `atomic_torch_save` | `CheckpointIntegrityError`, temp removed |

A truncated or garbage file never surfaces as a bare `pickle.UnpicklingError`
or `RuntimeError`: every path funnels into `CheckpointIntegrityError`, which
inherits `Exception` (not `ValueError`), so a broad `except Exception` in a
caller cannot mistake it for something benign. `CheckpointMissingError` also
inherits `FileNotFoundError` for callers that only want stdlib semantics.

---

## 7. Run directory and logging contract

```
<run>/
  weights/best.pt  last.pt                  legacy consumer contract
  results.csv                               legacy consumer contract
  args.yaml                                 legacy / audit
  before_after.json                         legacy consumer contract
  run.json                                  run id, status, timestamps
  manifest.json                             code rev, versions, dataset identity, config hash
  config.yaml  config_resolved.yaml
  checkpoints/  best.pt last.pt resume_state.pt periodic/
  logs/         training.log metrics.jsonl events.jsonl
  evaluation/   baseline/ validation/ final/ reports/
  diagnostics/  dataset/ sampling/ false_negatives/ confidence/
  documentation/ run_notes.md decisions.md failures.md
```

`before_after.json` (exact legacy schema, `delta` recomputed from the two
segments so the three blocks cannot disagree):

```json
{"before": {"name": str, "map50": float, "recall": float, "latency_ms": float},
 "after":  {"name": str, "map50": float, "recall": float, "latency_ms": float},
 "delta":  {"map50": float, "recall": float}}
```

### 7.1 The three log streams

| Stream | Format | Written by |
|---|---|---|
| `logs/training.log` | `<iso8601> LEVEL message key=value`, mirrored through `frigate_learn.logutil` so the webapp job tail sees it | `ExperimentLogger.log` |
| `logs/metrics.jsonl` | one `EpochRecord` per line (+ `ts`) | `log_epoch` / `log_epoch_end` |
| `logs/events.jsonl` | `{ts, kind, run_id, …fields}` | `log_event` and the `log_*` helpers |

Event kinds: `run_start`, `resume`, `epoch_start`, `epoch_end`,
`checkpoint_saved`, `validation`, `error`, `run_end`. Not a closed set, but the
ones recovery procedures and tests rely on.

Append-only guarantees:

* every stream is opened `"a"` and never truncated;
* each line is one `write`, then `flush` + `fsync`;
* a crash leaves a readable partial log; the tolerant reader
  (`_read_jsonl`) skips an unparsable final line instead of failing;
* if a previous crash left a line fragment without a trailing newline, the next
  append writes a newline **first** so the new record is not glued onto the
  fragment — the fragment stays as evidence and nothing is destroyed;
* constructing `ExperimentLogger` twice for the same run appends and records a
  `resume` event (detected by a non-empty `events.jsonl`).

---

## 8. Recovery procedures

| Failure | Symptom | Expected behaviour | Operator action |
|---|---|---|---|
| Crash during checkpoint write | process died in `atomic_torch_save` | final path holds the previous valid file or nothing; no `.tmp-*` files | rerun; resume from the last good epoch |
| Crash after `os.replace`, before directory fsync | new file present, rename durability unproven | new file is complete and verifies | rerun; resume proceeds from it |
| Crash mid-epoch | no `resume_state.pt` for the current epoch | resume restarts the epoch from the last durable boundary | rerun; expect ≤ 1 epoch lost |
| Truncated `resume_state.pt` | `CheckpointIntegrityError` naming the file | resume refused; nothing silently restarted | restore from `checkpoints/periodic/epochN.pt` or restart the run; the deployment `weights/` are unaffected |
| Truncated `best.pt` | `CheckpointIntegrityError` | benchmark/gate/deploy fail loudly | retrain or restore `last.pt`; never "repair" a truncated checkpoint |
| Missing `resume_state.pt` | `CheckpointMissingError` | typed error, no fallback | start a fresh run (documented), or point at a periodic checkpoint |
| Wrong architecture | `CheckpointIntegrityError` ("architecture changed") | resume refused before any state is loaded | use the matching architecture/config |
| Unsafe config change | `ResumeMismatchError` listing every offending knob | resume refused | revert the change, or start a new run (a new run is the honest way to change the recipe) |
| Safe config change | warnings in `events.jsonl` + `training.log` | resume proceeds | none |
| `config_hash` changed, no per-knob info | `ResumeMismatchError` ("cannot be classified") | resume refused | pass `safe_overrides={knob: value}` |
| Crash mid-`results.csv` append | last line partial | next append starts on a fresh line; `webapp` reads earlier rows | none; the row can be re-appended by re-running the epoch |
| `run.json` corrupt | `read_json` returns `None` | `update_run_status` recreates a minimal record; `prepare_run` regenerates it | inspect `logs/events.jsonl` for the true history |
| Lost `metrics.jsonl` line | JSONL tail unparsable | reader skips it; history is also inside `resume_state.pt` (`state.history`) | reconstruct from `state.history` |

None of these paths mutate or delete a deployment artifact. `weights/best.pt`
is only ever replaced by a *verified* newer file.

---

## 9. Manifest

`build_manifest(config=…, dataset_signature=…, arch_hash=…, versions=…,
code_revision=…, seed_info=…, extra=…)` records:

* `manifest_version`, `run_id`, `created_at`;
* `code_revision` **and** `git` (commit, short, branch, dirty, dirty_files,
  origin, root) — `{"available": false, "reason": …}` when git is absent, the
  directory is not a repository, or the command fails;
* `versions` (torch, ultralytics, numpy, python, platform, machine; `absent`
  when not installed);
* `dataset_signature`, `arch_hash`, `config_hash`;
* `shared_dependencies` (`new_training.SHARED_DEPENDENCIES`, imported, not
  copied);
* `reproducibility` — `seed`, `deterministic_algorithms`, and
  `sampling_and_loss`: every sampling/replay/distillation/L2-SP/FN/optimizer/
  scheduler/early-stopping/checkpointing knob that affects what is seen or
  optimised;
* `run` — model, dataset version, run dir, epochs, imgsz, batch, device, label
  space, freeze, tag;
* the full resolved `config` payload.

`write_manifest` refuses to write a manifest missing any of
`REQUIRED_MANIFEST_KEYS`. Git failure is a recorded fact, never an exception:
a run from an unpacked tarball must still produce a manifest.

---

## 10. Fitness semantics (why the weights are 0.0 / 1.0)

Read from the installed library, not from memory:
`ultralytics.utils.metrics.Metric.fitness` is
`float((nan_to_num(mean_results()) * [0.0, 0.0, 0.0, 1.0]).sum())` with
`mean_results() == [mp, mr, map50, map]`. For detection, fitness is therefore
**mAP50-95 alone**; precision, recall and mAP50 carry weight 0.

Older ultralytics releases used `0.1*mAP50 + 0.9*mAP50-95`. Copying that
formula would make this pipeline select a *different* "best" checkpoint than
the legacy pipeline and than the benchmark expects. `FitnessTracker.compute`
accepts both key spellings (`metrics/mAP50(B)` / `map50`) and treats missing or
non-finite values as 0.0, matching `nan_to_num`.

Early stopping follows ultralytics semantics too: `patience=0` (or `None`)
disables it, and an epoch counts as an improvement when fitness strictly exceeds
the best so far **or** the best is still zero (so an all-zero start cannot
freeze `best_epoch`).

---

## 11. Test list and results

`tests/new_training_v2/recovery/test_checkpoint_recovery.py` (60 tests) and
`tests/new_training_v2/unit/test_engine_state_and_artifacts.py` (21 tests):
**81 passed, 0 failed** (`.venv/bin/python -m pytest tests/new_training_v2/recovery
tests/new_training_v2/unit -o addopts="" --tb=no -q`).

| # | Test | Requirement covered |
|---|---|---|
| 1 | `test_atomic_save_leaves_old_content_when_verification_fails` | crash in verification → old bytes intact, no temp files |
| 2 | `test_atomic_save_leaves_nothing_when_target_is_new` | crash before replace on a new path → path absent, directory empty |
| 3 | `test_atomic_save_crash_after_replace_keeps_new_file` | directory-fsync crash → new file complete and loadable |
| 4 | `test_atomic_save_is_deterministic_across_two_writes` | same payload twice → both loadable and equal |
| 5 | `test_truncated_checkpoint_raises_integrity_error` | half a file → `CheckpointIntegrityError` |
| 6 | `test_garbage_checkpoint_raises_integrity_error` | non-torch bytes → `CheckpointIntegrityError` naming the file |
| 7 | `test_checkpoint_with_wrong_keys_raises_integrity_error` | missing required keys → typed error |
| 8 | `test_resume_state_with_wrong_architecture_raises` | wrong width → key/shape error |
| 9 | `test_missing_resume_state_raises_typed_error` | absent file → `CheckpointMissingError` + `FileNotFoundError` |
| 10 | `test_save_resume_state_refuses_incomplete_payload` | refuses to write without optimizer/scheduler |
| 11 | `test_restore_requires_optimizer_and_scheduler` | missing optimizer → raise, not restart |
| 12 | `test_restore_requires_rng_snapshot` | missing RNG → raise |
| 13 | `test_resume_roundtrip_is_bit_exact_and_rng_continues` | model/EMA/optimizer/scheduler/scaler bit-exact; torch RNG continues |
| 14 | `test_rng_restore_continues_uninterrupted_sequence` | torch **and** python RNG continue the uninterrupted sequence |
| 15 | `test_validate_resume_warns_for_safe_change` | safe change warns and proceeds |
| 16 | `test_validate_resume_unchanged_is_quiet` | no change → no spurious warnings |
| 17 | `test_every_documented_unsafe_change_raises` (37 params) | **every** documented unsafe knob raises |
| 18 | `test_unsafe_key_cannot_be_declared_safe` | no escape hatch via `safe_overrides` |
| 19 | `test_unknown_knob_in_overrides_raises` | typo cannot disable a check |
| 20 | `test_changed_config_hash_without_overrides_raises` | unclassifiable change → raise |
| 21 | `test_payload_without_meta_cannot_be_validated` | no identity → no resume |
| 22 | `test_deployment_checkpoint_loads_and_predicts_with_yolo` | `YOLO(best.pt)` loads and predicts; all 17 keys; stripped conventions; real numbers preserved in `train_metrics` |
| 23 | `test_unstripped_deployment_checkpoint_keeps_epoch` | `strip=False` keeps epoch/fitness/model |
| 24 | `test_periodic_pruning_after_deployment_saves` | real checkpoints, keep-N by epoch |
| 25 | `test_run_directory_end_to_end` | tree + csv + status transition |
| 26 | `test_results_header_is_byte_identical_to_legacy` | exact header |
| 27 | `test_results_csv_appends_rows_without_reheader` | 3 rows → 4 lines; pre-existing header not duplicated |
| 28 | `test_results_csv_existing_header_only_file_is_appended` | header-only file appended |
| 29 | `test_before_after_schema_matches_legacy_consumers` | exact key sets, recomputed delta |
| 30 | `test_before_after_rejects_incomplete_segment` | missing metric → `ValueError` |
| 31 | `test_prepare_run_creates_full_tree` | every §7 directory, `run.json` RUNNING |
| 32 | `test_prepare_run_twice_appends_and_preserves_identity` | resume semantics, no truncation |
| 33 | `test_run_status_transitions_running_completed_failed` | status transitions + error capture |
| 34 | `test_manifest_requires_keys` | refuses incomplete manifest |
| 35 | `test_git_info_falls_back_when_git_unavailable` | monkeypatched git absent / non-repo |
| 36 | `test_git_info_reports_clean_repository` | clean repo fields |
| 37 | `test_experiment_logger_streams_and_resume` | 3 streams, 5 event kinds, resume event appended |
| 38 | `test_experiment_logger_survives_truncated_line` | truncated tail skipped, next append valid |
| 39 | `test_fitness_matches_ultralytics_detection_semantics` | equality with `Metric.fitness()` |
| 40 | `test_fitness_ignores_map50_and_nan` | weights 0/1, NaN/inf → 0 |
| 41 | `test_fitness_tracker_early_stopping_semantics` | ultralytics patience semantics |
| 42 | `test_training_state_roundtrip_is_lossless` | `to_dict`/`from_dict` |
| 43 | `test_training_state_rejects_garbage` | typed `StateError` |
| 44 | `test_state_helpers_track_epoch_step_and_patience` | counters, sampler reset |
| 45 | `test_prune_periodic_keeps_newest_by_epoch` | keep-N by `epochN`, non-`.pt` untouched |
| 46 | `test_write_args_yaml_and_manifest` | `args.yaml` + manifest roundtrip |

Full-suite position at hand-off:
`.venv/bin/python -m pytest -p no:warnings -q` →
**1 pre-existing failure** `tests/test_config.py::test_live_config_background_block`
(needs an operator `config.yaml`; expected) and
**1 failure in another owner's files**
`tests/new_training_v2/compatibility/test_independence.py::test_no_inline_comments_in_new_package`
(banner comments in `new_training/evaluation/gt_matching.py`,
`new_training/losses/distillation.py`, `new_training/models/teacher.py` — not
this task's files). Every module in this task is comment-free and imports no
`frigate_learn.training.*`.

---

## 12. Call surface for the trainer

```python
from new_training.engine.state import TrainingState, FitnessTracker
from new_training.engine.checkpoint import (
    append_results_row, atomic_torch_save, load_checkpoint, prune_periodic,
    read_results_rows, save_deployment_checkpoint, save_resume_state,
    CheckpointIntegrityError, CheckpointMissingError, RESULTS_HEADER,
    RESUME_REQUIRED_KEYS, ULTRALYTICS_CHECKPOINT_KEYS,
)
from new_training.engine.resume import (
    ResumeMismatchError, meta_from_config, read_resume_state, restore_into,
    shapes_for, validate_resume, write_resume_state, SAFE_KEYS, UNSAFE_KEYS,
)
from new_training.logging.artifacts import (
    prepare_run, update_run_status, write_args_yaml, write_before_after,
)
from new_training.logging.manifest import build_manifest, write_manifest
from new_training.logging.experiment_logger import ExperimentLogger

paths = prepare_run(run_root, config=config, resolved_config=config, manifest=manifest)
logger = ExperimentLogger(paths, run_id=manifest["run_id"])

state = TrainingState()
meta = meta_from_config(config, dataset_signature=index.signature(), arch_hash=arch_hash)
write_resume_state(
    paths.checkpoints / "resume_state.pt",
    model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
    scaler=scaler, state=state, meta=meta,
)
save_deployment_checkpoint(
    model, path=paths.weights / "best.pt", epoch=epoch,
    best_fitness=fitness, train_args=args_dict, metrics=metrics, strip=True,
)
append_results_row(paths.root / "results.csv", row)
prune_periodic(paths.periodic, keep)
update_run_status(paths, RunStatus.COMPLETED)
write_before_after(paths, before, after)
```

Resume path:

```python
payload = read_resume_state(
    paths.checkpoints / "resume_state.pt", expected_model_keys=shapes_for(model)
)
warnings = validate_resume(
    payload,
    current_config_hash=config.config_hash(),
    current_dataset_signature=index.signature(),
    current_arch_hash=arch_hash,
    safe_overrides={"epochs": config.epochs, "workers": workers},
)
state = restore_into(
    payload, model=model, ema=ema, optimizer=optimizer,
    scheduler=scheduler, scaler=scaler, expected_arch_hash=arch_hash,
)
```

Exact signatures are in the module docstrings and `__all__` of each file; the
trainer must pass `meta=` (from `meta_from_config`) to `write_resume_state`,
otherwise `validate_resume` will refuse to classify a later resume.
