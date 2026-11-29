# 10 — Resume and Recovery Guide

Operator runbook for the independent pipeline. Written to be followed without
reading the source. For *why* the design is this way, see
`05_reliability_and_recovery.md`; for the exact resume field list, see
`05_reliability_and_recovery.md` §4.

---

## 1. What a run looks like on disk

```
data/training/<model>-<tag|version>/
  weights/best.pt              deployment artifact (ultralytics-conventional, stripped)
  weights/last.pt              most recent epoch
  results.csv                  one row per epoch (webapp reads metrics/mAP50(B))
  args.yaml                    resolved training arguments
  before_after.json            legacy schema, consumed by the webapp
  run.json                     run id, status, timestamps
  manifest.json                code rev, library versions, dataset identity, config hash
  config.yaml                  config as given
  config_resolved.yaml         fully resolved config
  checkpoints/
    best.pt last.pt            mirror of weights/ for resume purposes
    resume_state.pt            the resume sidecar (state_dicts only)
    periodic/                  epoch snapshots, pruned to checkpointing.keep_periodic
  logs/
    training.log metrics.jsonl events.jsonl
  evaluation/  diagnostics/  documentation/
```

`weights/best.pt` is what the benchmark, gate, webapp and Hailo export consume.
`checkpoints/resume_state.pt` is what a resume consumes. They are deliberately
different files (D-003): the deployment artifact never carries training
machinery, and a corrupt resume sidecar never endangers a deployable model.

---

## 2. Normal resume after an interruption

Interrupt with `Ctrl-C`, a crash, or a killed host. The run directory is left in a
consistent state because every checkpoint write is atomic.

```bash
.venv/bin/frigate-learn train-v2 yolov8n v001 --real \
    --resume data/training/yolov8n-v001
```

What happens:

1. `checkpoints/resume_state.pt` is read and integrity-checked. A truncated or
   garbage file raises `CheckpointIntegrityError` with the file path and the
   reason — it is never silently ignored.
2. The payload is validated against the *current* run:
   - config hash, dataset signature, architecture hash, `imgsz`, batch size,
     sampling mode/seed, loss weights, optimizer name and schedule.
3. A **safe** change produces a warning and proceeds. An **unsafe** change raises
   `ResumeMismatchError` naming the field and both values.
4. Model, EMA, optimizer, scheduler, AMP scaler state and RNG are restored.
5. Training continues from the next epoch. Logs are **appended**, not truncated,
   and a `resume` event is written to `events.jsonl`.

### Safe vs unsafe changes

| Change | Result |
|---|---|
| `epochs` increased | safe, warns — see below |
| `workers`, verbosity, output paths | safe, warns |
| evaluation settings, `early_stopping.patience`, `save_period` | safe, warns |
| model architecture / weights | **refused** |
| dataset signature (content changed) | **refused** |
| `imgsz` | **refused** |
| loss weights (KD / L2-SP / FN) | **refused** |
| optimizer name, learning-rate schedule, batch size | **refused** |
| sampling mode or seed | **refused** |
| class space (`nc` / `names`) | **refused** |

### What `epochs` actually does (two different operations)

Changing the budget is safe, but it is two operations that need opposite treatment,
and the trainer distinguishes them by whether the checkpoint had finished its
recorded budget:

| Situation | Schedule | Why |
|---|---|---|
| **Interrupted** — resumed before the recorded budget ran out | the **recorded** span is kept; the remaining planned epochs land on the curve the run was launched with | rewriting them would change the learning rate of epochs already planned |
| **Completed** — resumed at or past the recorded budget | rescaled to the **requested** span | the recorded decay has already reached `lrf`; freezing it would train every added epoch at the floor of the schedule |

Both are logged as a `resume_schedule` event with `completed`, `recorded_epochs`,
`requested_epochs`, `schedule_epochs`, `resume_epoch`, `lr_before` and `lr_after`, so
the size of any discontinuity is visible rather than inferred.

Two consequences worth knowing before you rely on this:

* **Extending an interrupted run past its original plan** leaves the epochs beyond
  the plan at `lrf` — there is no curve left to follow. The trainer warns
  (`Start a new run if you want a fresh cycle`). If you want a fresh decay cycle,
  start a new run from `weights/last.pt` instead (§3.1).
* **Extending a completed run** raises the learning rate at the resumed epoch (for
  a 10 → 14 extension: `1e-05` → `3.07e-04`). That is deliberate — it is a new
  decay — and it is warned about because the added epochs are not on the curve the
  checkpoint was trained with.

Warmup is **not** affected by a budget change. It is clamped to `(epochs - 1) / 2`
so a short run still has a decay phase, so the effective warmup depends on the
budget: the default `3.0` is `1.5` for a 4-epoch run and `3.0` for a 10-epoch one. A
continuation rebuilds its schedule with the **recorded** effective warmup, so
finishing a 4-epoch run never inherits a 10-epoch warmup. The requested value is
what resume compares, so a pure budget extension is not reported as "you changed
warmup".

Rationale: the safe list changes only *how long* or *how noisily* the run
proceeds. The unsafe list changes the optimisation problem, so the restored
optimizer momentum and scheduler position would be attached to a different
objective — the resumed run would look valid while being silently wrong.

---

## 3. Recovering a run you cannot resume

You cannot resume if `resume_state.pt` is missing or refused. Options, in order of
preference:

### 3.1 Continue from `weights/last.pt` as a fresh fine-tune

```bash
.venv/bin/frigate-learn train-v2 yolov8n v001 --real \
    --weights data/training/yolov8n-v001/weights/last.pt \
    --epochs 10 --tag recovered
```

This starts a **new** run directory (`yolov8n-recovered`). It restores the weights
but not optimizer momentum, scheduler position or RNG, so it is not a resume: the
learning-rate schedule restarts. Appropriate when the remaining epochs are few or
the run was near its end.

### 3.2 Evaluate what you already have

```bash
.venv/bin/frigate-learn train-v2 yolov8n v001 --validate-only \
    --weights data/training/yolov8n-v001/weights/best.pt
```

Writes an evaluation report without training. Use this to decide whether the
interrupted run already produced a usable model.

### 3.3 Start over

Delete or rename the run directory and rerun. `weights/` and `results.csv` are the
only artifacts with downstream value; nothing else is required to reproduce the
run from the same dataset version and config.

---

## 4. Diagnosing a failed run

Read in this order:

```bash
cat data/training/<run>/run.json                      # status + error
tail -40 data/training/<run>/logs/training.log        # human-readable
tail -20 data/training/<run>/logs/events.jsonl        # structured events
cat data/training/<run>/manifest.json                 # versions, code rev, dataset identity
```

| Symptom | Likely cause | Action |
|---|---|---|
| `CompatError` at startup | ultralytics/torch version outside the verified range | install the verified version, or pass `--allow-untested-ultralytics` deliberately |
| `RuntimeError` mentioning `.[ml]` | torch/ultralytics not installed | `pip install -e ".[ml]"` on the training host |
| `FileNotFoundError` for `dataset.yaml` | dataset version does not exist | `frigate-learn dataset list`; build it first |
| `ConfigError` about replay | `replay.ratio > 0` with no dataset | set `replay.dataset`, or `ratio: 0` explicitly |
| `ResumeMismatchError` | config/dataset changed since the checkpoint | see §3; resume is refused on purpose |
| `CheckpointIntegrityError` | truncated/corrupt checkpoint | see §3; the deployment artifact is unaffected |
| `validation=skipped(no val samples)` | empty val split | rebuild the dataset with a val split; `best.pt` selection is meaningless without one |
| `sampling_meta=absent` | dataset has no `manifest.jsonl` | camera balancing degrades to class balancing; rebuild with the manifest for full behaviour |
| Device warning + fallback | requested accelerator unavailable | expected; the log names the resolved device |

---

## 5. Interpreting a finished run

```bash
cat data/training/<run>/results.csv
cat data/training/<run>/evaluation/reports/*.json
```

- `results.csv` — one row per epoch, Ultralytics column names. `metrics/mAP50(B)`
  is the column the dashboard reads.
- `manifest.json` — what produced the numbers: code revision, library versions,
  dataset signature, resolved config hash, sampling/replay/loss settings.
- `evaluation/reports/` — original-vs-student comparison, per-camera and
  per-class breakdown, FN taxonomy, worst-camera results.

**Never compare two numbers without their context.** Every evaluation payload
records `stage` (pre-NMS vs post-NMS), `confidence`, `iou`, `imgsz` and
`max_det`. A number without those fields is not comparable to one that has
different values, and the report includes them for exactly this reason.

---

## 6. What resume does *not* restore

Documented rather than hidden (KI-006):

- **DataLoader worker state.** Workers are re-seeded; the sampler position is
  restored from the sidecar, so the sample order for the resumed epoch is
  reproducible, but an in-flight prefetch queue is not preserved.
- **Partial-epoch optimisation.** Resume continues from the last completed
  checkpoint. Work since that checkpoint is lost.
- **Bit-exactness.** RNG state is restored, but some YOLO ops have no
  deterministic kernel, so an interrupted-and-resumed run is not guaranteed
  bit-identical to an uninterrupted one (KI-011).

---

## 7. Verification one-liner

Before trusting any handoff or deploy:

```bash
.venv/bin/python -m pytest tests/new_training_v2 -q \
  && .venv/bin/python -m pytest -p no:warnings 2>&1 | tail -1
```

Expected: the new suite passes; the combined suite has exactly one failure, the
pre-existing `tests/test_config.py::test_live_config_background_block`, which
requires an operator `config.yaml` absent from this checkout (EXP-000).
