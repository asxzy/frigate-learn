# Independent review — `new_training` YOLO fine-tuning pipeline

## Resolution status (added after the review was delivered)

All twelve findings were addressed. None was dismissed, and two were worse than
reported. Every fix carries a test that fails without it, and each was verified by
reverting the fix and watching the test fail — the standard this document's own
"vacuous / weak tests" section demanded.

| ID | Status | What was found beyond the report | Test |
|---|---|---|---|
| F-01 | **FIXED** (EXP-019) | reproduced exactly: ratio `= B` at `B ∈ {1,2,4}` | 6 new cases in `test_mask_parity.py`, incl. all-ones ≡ native |
| F-02 | **FIXED** (EXP-021) | deeper: even the full mapping recorded the wrong fields — `lr0` 0.01 → 0.5 was still accepted | 8 cases through `train_run`; reverting fails 6 |
| F-03 | **FIXED** (EXP-020) | reproduced: `mps:0 and cpu` on the default label space | 3 device tests; verified on MPS |
| F-04 | **FIXED** (EXP-022) | confirmed: 12 epochs at `0.0` with `patience=3` never stopped | 3 tests incl. the retained first-epoch allowance |
| F-05 | **FIXED** (EXP-023) | confirmed; first fix attempt produced `[3,3,2,1]`, caught by the test | `test_grad_accum_divisor.py` (7), real `_loop` |
| F-06 | **FIXED** (EXP-024) | surfaced a contradiction: `weight` doubling asserted what the code must not do | 20 tests, 0 skips; forcing the branch off fails 3 |
| F-07 | **FIXED** (EXP-025) | both `_segment` implementations refused, not just the pipeline's | `test_before_after_measurement.py` (3) |
| F-08 | **FIXED** (EXP-026) | reproduced `3.036×` at epoch 40; made the claim true instead of downgrading it | real 8→16 resume, observed `59×` jump without the fix |
| F-09 | **FIXED** | stale `-inf` wording in the summary line, not only the body | covered by the KD mask suite |
| F-10 | **FIXED** (EXP-027) | reproduced `nan` gradient at −130 | 6 tests, finite value *and* gradient |
| F-11 | **FIXED** | removed `per_image` (no call sites); its scaling note moved to `__call__` | full suite green |
| F-12 | **FIXED** | axis terminology corrected with the `(nc, hidden, 1, 1)` measurement | `class_space.py` + re-probe |

Both corrections to the earlier measurements were accepted:

* **Axis.** Re-probed: frozen rows give `0.0000e+00`, the same tensor read
  column-wise shows `142.1768` of *apparent* leak. The tests already used rows;
  the prose did not distinguish the score tensor from the weight tensor.
* **fp16.** All mask claims are now stated as in-process fp32 measurements.

Two further defects were found *while* verifying the fixes above, and both are
recorded as their own experiments because they are the same families:

* **EXP-029** — the F-08 fix was initially wrong for the other half of the problem:
  always keeping the recorded span pins an extension at `lrf` (measured: every added
  epoch at `1e-05`). The policy is now keyed on whether the checkpoint completed its
  budget (D-034).
* **EXP-030** — the F-08 fix exposed a *second instance of D-030*: warmup is clamped
  from `epochs`, but the sidecar recorded the configured value and the trainer
  restored the current clamp, so a continuation rewrote already-planned epochs.
  Both values are now recorded, separately (D-035).

Final state: **1010 tests in `tests/new_training_v2`, 0 skips**, and
`1 failed, 1665 passed, 1 skipped` for the whole repository with the single
pre-existing environmental failure.

The reviewer's headline judgement — "the same failure shape appears a third time"
— is recorded as D-029: *a mechanism verified in isolation while another component
bypassed it*. The three instances were EXP-015 (mask never implemented despite the
doc), EXP-016 (KD bypassed the mask), and EXP-019 (masked loss scaled wrong against
an internal helper instead of the public entry point).

Reviewer: Subagent G. Read-only: nothing in this report was fixed.
Snapshot under review: tree fingerprint `1af21206b047995a1db8ba7fea5f82175259c72d`
(`find new_training tests/new_training_v2 -name '*.py' | sort | xargs shasum | shasum`).
Baseline at that snapshot: `1 failed, 1610 passed, 9 skipped in 71.08s`.
The single failure is `tests/test_config.py::test_live_config_background_block`, which is
pre-existing and environmental (the local `config.yaml` has no `collection.background`
block); it is **not** reported as a defect here.

The tree is being edited concurrently. After I finished writing, `losses/distillation.py`
changed again (mtime 01:15) and the fingerprint became
`57d7de0031eae27fb58edfc88b17e6360e0c38a4`. I re-ran the KD-mask probe and the five headline
findings against that newer tree: the KD mask still gives frozen softmax mass `0.000e+00` and
frozen gradient `0.000e+00`, and F-01…F-05 are still present at the same lines
(`detection.py:326`, `trainer.py:430`, `trainer.py:893`, `state.py:217`, `trainer.py:563`).

Probes live in `/private/var/folders/wy/06f64nbx6kz8z88km48c3b3h0000gn/T/opencode/review_probes/`.
Every claim below has a command and an observed output.

---

## Verdict

The two `coco80` mask fixes are **substantially correct** — `mask_cls_loss` is bit-identical
to legacy, `_masked_loss` is a faithful line-by-line replication of the installed
`v8DetectionLoss.get_assigned_targets_and_loss`, `DistillationLoss._masked` does drive frozen
softmax mass to exactly zero, and I could not find a fourth leak path in `fn_auxiliary`,
`l2_sp`, the box/DFL branch, the optimizer, or the EMA. On a real one-epoch `coco80` run the
frozen class **rows** end at exactly `0.0000e+00` drift. The fix is real, and I verified it at
the artifact level rather than at the loss level, which is the distinction that mattered twice
already.

But the pipeline is **not production-ready**, because the same failure shape appears a third
time and this instance is worse than either mask bug: `NativeDetectionLoss._masked_loss`
returns `loss.sum()` where the native `__call__` returns `loss * batch_size`
(`new_training/losses/detection.py:326`). The entire detection objective is therefore `1/B` of
its documented value in the **default** label space, so `L_KD`, `L_SP` and `L_FN` are silently
multiplied by `B` relative to `L_det` — the objective `L = L_det + λ_KD·L_KD + λ_SP·L_SP +
λ_FN·L_FN` is not the objective that is optimised, and the effective learning rate on the
detection term falls by `B` (measured `|grad|` ratio `4.00` at `B=4`, `16.00` at `B=16`). The
parity test cannot see it because it compares against `get_assigned_targets_and_loss`, the
*unscaled* helper, on both sides.

**Single biggest risk:** the detection term is silently `1/B` in the default configuration,
which changes both the term balance of the stated objective and the effective learning rate,
and no test, log line, or manifest field would tell an operator that the run they measured is
not the run they configured.

---

## Findings

| ID | Severity | Area | File:line | What is wrong | Evidence |
|---|---|---|---|---|---|
| F-01 | **CRITICAL** | Loss scale | `new_training/losses/detection.py:326` | `_masked_loss` returns `loss.sum()`; native `__call__` returns `loss * batch_size`. Masked `coco80` runs optimise `L_det/B`. | P-01 |
| F-02 | **CRITICAL** | Resume safety | `new_training/engine/trainer.py:430` | `validate_resume` is called with `safe_overrides={"epochs": ...}` only, so every other `UNSAFE_KEYS` knob is never compared and any unsafe change is accepted. | P-02 |
| F-03 | **HIGH** | Device | `new_training/engine/trainer.py:893` | `build_mask(...)` is built on CPU and never moved; `coco80` runs crash on any non-CPU device. Both the detection and KD masks fail. | P-03 |
| F-04 | **HIGH** | Early stopping | `new_training/engine/state.py:217` | `improved = value > best or best_fitness == 0.0` means fitness `0.0` "improves" forever, so patience never expires. | P-04 |
| F-05 | **HIGH** | Grad accumulation | `new_training/engine/trainer.py:563` | Every batch is divided by the constant `accum`, including the trailing partial group, so that step is `n/accum` of a true mean. | P-05 |
| F-06 | **HIGH** | Vacuous tests | `tests/new_training_v2/unit/test_fn_auxiliary.py:124` (+7 more) | All 8 unreachable-GT tests skip unconditionally; the D-008 claim has zero executed coverage. | P-06 |
| F-07 | **MEDIUM** | Artifact honesty | `new_training/engine/pipeline.py:189` | A skipped/failed baseline validation becomes `map50: 0.0`, producing a fake delta indistinguishable from a real gain. | P-07 |
| F-08 | **MEDIUM** | Resume docs | `new_training/engine/resume.py:39` | `epochs` is documented "safe" because "the remaining schedule is unaffected"; it is not — the schedule is rebuilt from the new `epochs`. | P-08 |
| F-09 | **MEDIUM** | Silent degradation | `new_training/losses/distillation.py:371` | `_masked`'s docstring says it sets frozen columns to `-inf`; the code uses `-1.0e4`. Behaviour is right, documentation is wrong. | P-09 |
| F-10 | **LOW** | Numerical | `new_training/losses/distillation.py:400` | `objectness_proxy_logit` yields non-finite gradients when every trainable logit is below ≈ −130. Unreachable on `yolov8n` (min observed −15.7) but unguarded. | P-10 |
| F-11 | **LOW** | Dead code | `new_training/losses/detection.py:195` | `NativeDetectionLoss.per_image` has no call sites; its docstring is the only thing that mentions the batch-size division. | P-11 |
| F-12 | **LOW** | Doc drift | `docs/new_training/09_known_issues.md:126` | KI-007 says "frozen columns at exactly 0"; measured drift is `5.2e-08` (visible in fp32, masked by fp16 checkpoints). | P-12 |

Severity counts: **2 critical, 4 high, 3 medium, 3 low** — 12 findings.

---

## Detail

### F-01 — `_masked_loss` drops the `* batch_size` (CRITICAL)

**What the code does.** `NativeDetectionLoss.__call__` (`detection.py:186`) delegates to
`self.criterion(raw, batch)`, which is `v8DetectionLoss.__call__` → `.loss()`, and that
returns `loss * batch_size`. `_masked_loss` instead returns `loss.sum()` at line 326.

**What it should do.** Return `loss.sum() * batch_size`, matching `v8DetectionLoss.loss`:

```python
def loss(self, preds, batch):
    batch_size = preds["boxes"].shape[0]
    loss, loss_detach = self.get_assigned_targets_and_loss(preds, batch)[1:]
    return loss * batch_size, loss_detach
```

**Evidence (P-01).** `.venv/bin/python probe_mask_scale.py`:

```
B=1: native=11.911754  masked=11.911754  ratio=1.000000
B=2: native=34.417442  masked=17.208721  ratio=2.000000
B=4: native=69.588211  masked=17.397053  ratio=4.000000
```

The ratio equals `B` exactly. The legacy path is also `B`-scaled (`probe_mask_vs_legacy_total.py`):
`legacy=34.417442` at `B=2`, i.e. `ours/legacy = 0.500000`. So this is a regression against
legacy, not a deliberate re-definition.

**Consequence.** `probe_scale_grad.py`:

```
B=4 : native L_det=69.6911 |grad|=170.924  masked L_det=17.4228 |grad|=42.731   ratio x4.00
B=16: native L_det=277.1263 |grad|=381.826  masked L_det=17.3204 |grad|=23.864   ratio x16.00
```

`probe_balance.py` confirms the objective re-balance: with `λ_SP·L_SP = 1.58e-04` held constant,
L2-SP's share of the objective is `×4.00` larger at `B=4` and `×16.00` at `B=16`. The same
multiplier applies to `λ_KD` and `λ_FN`. The gradient ratio means the detection term also takes
steps `B` times smaller, so `lr0` no longer means what the config says.

**Why the tests miss it.** `test_mask_parity.py:187` computes the legacy side with
`criterion.get_assigned_targets_and_loss(...)` and `.sum()`, and the new side with
`NativeDetectionLoss(...)`. Both are the *unscaled* helper, so the missing `* batch_size`
cancels on both sides. The comparison is structurally blind to this defect.

**Recommended fix.** `return loss.sum() * batch_size, items` in `_masked_loss`, and add a test
that asserts `NativeDetectionLoss(model, class_mask=ones)(...)` equals
`v8DetectionLoss(model)(...)` for `B ∈ {1, 2, 4}` — an all-ones mask must be a bit-exact no-op
against the native path, which is a much stronger invariant than parity against the helper.

---

### F-02 — `validate_resume` never compares the knobs it claims to guard (CRITICAL)

**What the code does.** `trainer.py:430` passes `safe_overrides={"epochs": int(...)}`. In
`validate_resume`, only keys present in `compared` are examined (`resume.py:370`), so `imgsz`,
`batch`, `lr0`, `seed`, `freeze`, `amp`, `label_space`, `classes`, `model`, `optimizer`,
`scheduler` and every loss knob are never compared, even though all of them are in
`UNSAFE_KEYS`.

**What it should do.** Pass the full current behaviour mapping (`{knob: current_value}` for all
of `BEHAVIOUR_KEYS`) so each recorded value is compared; the function already supports exactly
this shape and already raises correctly when it is given it.

**Evidence (P-02).** `probe_resume_unsafe.py`, calling `validate_resume` exactly as the trainer
does:

```
imgsz 640 -> 320                 unsafe=True  -> ACCEPTED (no raise)
batch 16 -> 4                    unsafe=True  -> ACCEPTED (no raise)
lr0 1e-3 -> 1e-1                 unsafe=True  -> ACCEPTED (no raise)
seed 0 -> 7                      unsafe=True  -> ACCEPTED (no raise)
label_space coco80 -> subset     unsafe=True  -> ACCEPTED (no raise)
freeze None -> 10                unsafe=True  -> ACCEPTED (no raise)
```

The control (`probe_resume_control.py`) shows the check itself works when the knob is supplied:

```
recorded batch=16; safe_overrides={"epochs": 50, "batch": 4}  -> REFUSED
recorded batch=16; safe_overrides={"epochs": 50}              -> ACCEPTED
```

**Consequence.** `label_space: coco80 → subset` on resume is accepted, and since `_build()` runs
before `_restore()`, the resumed run silently rebuilds the head and trains unmasked — the exact
failure EXP-015 fixed, reachable through the resume path.

**Why the tests miss it.** `test_resume_integration.py::test_resume_refuses_a_changed_dataset`
passes because `dataset_signature` is compared unconditionally from `meta`, not from
`safe_overrides`. No test changes an unsafe knob other than the dataset.

**Recommended fix.** Build the mapping from `meta_from_config(self.config, ...)["behaviour"]`
and pass it whole. Add a parametrised test asserting each `UNSAFE_KEYS` entry is refused through
`Trainer._restore`'s call shape, not through `validate_resume` directly.

---

### F-03 — the class mask is built on CPU and never moved (HIGH)

**What the code does.** `trainer.py:893` calls `build_mask(list(spec.indices), nc)` with no
`device`, so the mask is CPU. `class_space.build_mask` accepts `device=` (`class_space.py:101`)
and defaults it to `None`. `model.to(self._device)` happens at line 338, before the mask is built.

**Evidence (P-03).** `probe_mps_e2e.py`, on this host's MPS device:

```
mask.device = cpu  model device = mps:0
RESULT: FAILS on MPS -> RuntimeError: Expected all tensors to be on the same device,
                              but found at least two devices, mps:0 and cpu!
RESULT: unmasked forward on MPS succeeded, loss = 29.135543823242188
```

The KD mask fails the same way (`probe_mps_kd.py`): `_cls_term` and `_obj_term` both raise
`expected self and mask to be on the same device, but got mask on cpu and self on mps:0`.

**Consequence.** The default `label_space: coco80` is unrunnable on MPS and on CUDA. Every
integration test uses `device: "cpu"` (`test_trainer_class_mask.py:67,79`), so the suite is green
while the default configuration cannot start on the only accelerator this host has.

**Recommended fix.** `build_mask(list(spec.indices), nc, device=self._device)` and, in
`DistillationLoss`, move the mask with the scores or validate device agreement at construction.

---

### F-04 — early stopping is dead whenever fitness stays 0 (HIGH)

**What the code does.** `state.py:217`: `improved = value > self.best_fitness or
self.best_fitness == 0.0`. While `best_fitness` is `0.0`, every epoch counts as an improvement,
so `best_epoch` is refreshed to the current epoch and `epoch - best_epoch` is always `0`.

**Evidence (P-04).** `probe_earlystop_zero.py`, `patience=3`, fitness constant `0.0`:

```
epoch  0: improved=True best_epoch=0  stop=False
epoch  1: improved=True best_epoch=1  stop=False
...
epoch 11: improved=True best_epoch=11 stop=False
RESULT: stopped=False after 12 epochs with patience=3
```

A nonzero plateau stops at epoch 3 as expected, so the tracker is not simply broken.

**Consequence.** Two real cases: (a) the first epochs of any fine-tune, where mAP is still `0`;
(b) any run with an empty val split, where `_metric_view` returns all zeros by design
(`trainer.py:597`). In both, `patience` is inert and `best.pt` is overwritten every epoch
because `improved` is always `True`.

**Recommended fix.** Initialise `best_fitness = -inf` (or use an explicit `_has_best` flag) so
the first epoch sets the baseline without the `== 0.0` escape hatch, and treat a skipped
validation as "no measurement" rather than `0.0` for early-stopping purposes.

---

### F-05 — the trailing partial accumulation group is under-weighted (HIGH)

**What the code does.** `trainer.py:563` divides every batch by the constant `accum`. The step
boundary is `pending >= accum or batches >= batches_per_epoch` (`:493`).

**Evidence (P-05).** `probe_accum_real.py`, a real trainer with `batches_per_epoch=4`,
`grad_accum=3`:

```
observed optimizer steps=2  global_step=2
groups: [3, 1]
TRAILING PARTIAL GROUP of 1 divided by 3 -> that step's gradient is 1/3 = 0.333 of a true mean
```

The step count is right (`ceil(4/3) = 2`), so this is not a dropped batch — it is a mis-weighted
one. The module docstring at `trainer.py:17-21` claims the opposite: "a trailing partial group is
still stepped (with the divisor actually used)". The divisor actually used is `accum`, not the
group size.

**Consequence.** With a dataset whose batch count is not a multiple of `accum`, every epoch ends
with one systematically small step. For `batches_per_epoch=4, accum=3` that is half the epoch's
steps at 1/3 weight.

**Recommended fix.** Divide by `min(accum, batches_per_epoch - group_start)` per batch, or
accumulate unscaled losses and divide once at the boundary by the group size.

---

### F-06 — all eight unreachable-GT tests skip (HIGH)

**What the code does.** Each test in `TestUnreachableCase` runs a forward pass with a default
`torch.randn` input and then does `if fg_mask.sum() > 0: pytest.skip(...)`. With a randomly
initialised `yolov8n`, TAL always assigns anchors, so the guard always fires.

**Evidence (P-06).** `.venv/bin/python -m pytest tests/new_training_v2/unit/test_fn_auxiliary.py -q -rs`:

```
.......ssssssss.....
SKIPPED [1] tests/new_training_v2/unit/test_fn_auxiliary.py:124: this seed produced an assigned GT
SKIPPED [1] ...:140   SKIPPED [1] ...:156   SKIPPED [1] ...:171
SKIPPED [1] ...:186   SKIPPED [1] ...:202   SKIPPED [1] ...:219   SKIPPED [1] ...:249
```

`probe_fn_reach.py` shows the branch is trivially reachable — a 1 % box gives `fg_mask=0` for 13
of 28 seed/size combinations — so the tests are not skipping because the case is impossible, but
because the fixture uses a box size that is always assignable.

**Consequence.** D-008 ("unreachable GT counted and skipped, no fake gradient") has no executed
evidence. The 8 skips are counted in the suite's `9 skipped`, so a green suite looks like
coverage.

**Recommended fix.** Use `[[0.5, 0.5, 0.002, 0.002]]` (or a `pos_iou` that no anchor can meet)
and assert `fg_mask.sum() == 0` before proceeding, failing rather than skipping if the premise
does not hold.

---

### F-07 — an unmeasurable baseline is written as a zero (MEDIUM)

**What the code does.** `pipeline.py:189` `_segment` projects any payload, including
`{"skipped": True, ...}`, through `payload.get("map50", 0.0) or 0.0`, producing
`map50: 0.0, recall: 0.0, latency_ms: 0.0`. `write_before_after` then computes a real-looking
delta from it.

**Evidence (P-07).** `probe_before_after_zero.py`:

```
segment: {'name': 'original', 'map50': 0.0, 'recall': 0.0, 'latency_ms': 0.0}
{"after": {"map50": 0.42, ...}, "before": {"map50": 0.0, ...}, "delta": {"map50": 0.42, "recall": 0.55}}
=> delta.map50 = 0.42 which is indistinguishable from a real 42-point gain
```

**Consequence.** The schema has no way to express "not measured", so an empty val split or a
missing baseline checkpoint produces a maximal, plausible delta in the artifact the webapp reads.

**Recommended fix.** Refuse to write `before_after.json` when either segment is skipped, or add
an explicit `measured: false` and have the webapp render it as unavailable.

---

### F-08 — the `epochs`-is-safe rationale is false (MEDIUM)

**What the code does.** `resume.py:39-43` documents `epochs` as safe because "the scheduler has
already been stepped to the current epoch, so the remaining schedule is unaffected." The trainer
instead rebuilds the schedule from the current `epochs` (`build_optimizer(..., epochs=...)`) and
recomputes `lr = lr_at(epoch)` every epoch (`trainer.py:475`), so `epochs` rescales the whole
remaining curve.

**Evidence (P-08).** `probe_epochs_safe.py`:

```
epoch  10: lr(epochs=50)=0.008493  lr(epochs=100)=0.009278  ratio=1.092
epoch  25: lr(epochs=50)=0.005265  lr(epochs=100)=0.007731  ratio=1.468
epoch  40: lr(epochs=50)=0.002037  lr(epochs=100)=0.006184  ratio=3.036
```

Extending 50 → 100 triples the LR at epoch 40. `_effective_warmup` also depends on `epochs`
(`trainer.py:806`).

**Recommended fix.** Either keep `epochs` safe by freezing the schedule at resume time (store
the original total and use it for `factor`), or reclassify it as unsafe. The current combination
of a "safe" label and a rebuilt schedule is the worst of both.

---

### F-09 — `_masked` docstring contradicts its code (MEDIUM)

`distillation.py:371` says "Set frozen class columns to ``-inf``"; line 387 uses `-1.0e4`. The
prose below it then explains why `-inf` is wrong, so only the first line is stale — but it is the
line a reader skims. Behaviour is correct (verified in P-09, which exercises the `-1.0e4` path
including a confident teacher). Fix the summary line.

### F-10 — `objectness_proxy_logit` gradient is non-finite at extreme negative logits (LOW)

`probe_obj_nan.py`: with every trainable logit at ≈ −130 the obj gradient has 2 non-finite
elements; at −250 it has 4. `objectness_proxy_logit` computes `log(-expm1(-s))` with `s` a sum of
`softplus`, and `s → 0` makes the inner log diverge.

**Not currently reachable:** `probe_real_logits.py` on a real `yolov8n` (init and two perturbed
states) shows `scores` in `[-15.7, -6.2]` and the masked trainable-only `s` never below `3.2e-06`
(`log ≈ -12.65`), all finite. Report as a latent hazard, not an active bug; the mask makes `s`
smaller (78 columns removed), so it moves the margin in the wrong direction.

### F-11 — `per_image` is dead code (LOW)

`grep -rn "\.per_image(" new_training/ tests/new_training_v2/` returns nothing. Its docstring is
the only place that mentions dividing by batch size, which is likely why the `* batch_size` in
F-01 was easy to lose.

### F-12 — KI-007 overstates the measured zero (LOW)

`09_known_issues.md:126` says frozen columns are "at exactly 0". Measured on the live model
before the EMA: `mean=5.2e-08, max=3.3e-07` (`probe_wd_real_rows.py`). The saved checkpoint reports
`0.0000e+00` because `save_deployment_checkpoint` writes fp16 (`probe_confirm_all.py`:
`saved weight dtype: torch.float16`) and the median fp16 ULP at these weight magnitudes is
`3.05e-05` (`probe_fp16_ulp.py`), so a `3.3e-07` drift rounds to the same representable value for
essentially every element. The claim is true of the artifact and false of the model.

This matters only for the *verification method*: an fp16 artifact check cannot distinguish
"exactly zero" from "zero to within ~3e-05", so it would not have caught a small real leak. The
fp32 in-process measurement is the one to trust, and by that measure the mask holds at `5e-08`,
which is float noise from the AdamW step, not a class signal.

---

## Audit of the two mask fixes

### EXP-015 — detection mask: **correct**

- `mask_cls_loss` (`class_space.py:126`) is right in isolation: masked numerator, masked
  denominator floored at 1. Verified bit-identical to `frigate_learn.training.masked`.
- `_masked_loss` is a faithful replication of the installed
  `v8DetectionLoss.get_assigned_targets_and_loss`. I diffed it against
  `inspect.getsource` line by line: anchor generation, `preprocess`, the `split((1, 4), 2)`,
  `mask_gt`, `bbox_decode`, the `assigner` call, `target_scores_sum.clamp_(min=1)`,
  `class_weights`, the `bbox_loss` argument list, and the three gain multiplies are all present
  and in order. **One step is dropped: the final `* batch_size` (F-01).**
- `class_weights`: present, and correctly applied only to `bce_loss` (`:307`).
- `bbox_loss` arguments: correct, and `target_scores_sum` (not the masked denominator) is used
  for box/DFL — this is right, since box regression is class-agnostic.
- Gain multiplies: `hyp.box`, `hyp.cls`, `hyp.dfl` all applied, in the native order.
- `assigner` without `**assign_kwargs`: **safe**. `v8DetectionLoss.loss` calls
  `self.get_assigned_targets_and_loss(preds, batch)` with no kwargs, so the training path never
  supplies them.
- Frozen **class rows** get exactly `0.000e+00` gradient, unmasked gets `3.989e-03`
  (`probe_axis.py`).

### EXP-016 — KD mask: **correct**

- `-1.0e4` does drive softmax mass to exactly zero: frozen mass `max = 0.000e+00`,
  `sum = 0.000e+00`, trainable mass `10.000000` (`probe_kd_mask_audit.py`).
- Holds for a confident teacher: with trainable `+30` and frozen `+20`, `kd_cls = 0.000000e+00`
  and frozen gradient `0.000e+00`; `kd_obj = 1.54e-05`, frozen gradient `0.000e+00`, all finite.
- Both `_cls_term` (`:365-366`) and `_obj_term` (`:400-401`) are masked. `kd_box` correctly is
  not — the box branch has no class axis.
- Wiring is real: `CompositeLoss.build` passes `class_mask=getattr(detection, "class_mask", None)`
  (`composite.py:115`), and I confirmed on a live trainer that
  `detection.class_mask is distillation.class_mask` is the same object.
- **No remaining class-axis path:** `fn_auxiliary` already consults
  `detection.class_mask` (`fn_auxiliary.py:195-196`); `l2_sp` matches `named_parameters()` and so
  includes frozen rows but only *pulls them back* toward the reference (gradient `1.0e-06` at a
  `1e-2` displacement), which is benign and cannot inject a class signal; the `cv2`/DFL branch is
  class-agnostic.
- Artifact-level confirmation, one real `coco80` epoch, frozen **class rows** (axis 0, the correct
  axis — see the note below): `FROZEN rows mean|d| = 0.0000e+00, max = 0.0000e+00` for all three
  `cv3.*.2.weight` (`probe_drift_axis_correct.py`), against `trained rows mean|d| ≈ 3.5e-03`.

**Axis caveat worth recording.** `Detect.cv3[i][2]` is `Conv2d(hidden, nc, 1, 1)`, so weight is
`(nc, hidden, 1, 1)` and the **class index is the row**. EXP-015/EXP-016 quote "frozen columns";
if those numbers were taken on `[:, frozen]` they measured hidden-feature columns, which
legitimately receive gradient. The conclusions still hold (the frozen *rows* are zero), but the
axis label in the docs and in `class_space.py`'s prose is wrong and should be corrected so the
next reader does not re-derive the wrong measurement.

---

## Vacuous / weak tests

| file:line | why it proves nothing | how to make it real |
|---|---|---|
| `unit/test_fn_auxiliary.py:124` | skips unconditionally on a default random forward | use a 0.2 % box; assert `fg_mask.sum()==0` instead of skipping |
| `unit/test_fn_auxiliary.py:140,156,171,186,202,219,249` | same guard, same reason | same |
| `compatibility/test_mask_parity.py:187` | compares masked vs `get_assigned_targets_and_loss` on both sides, so a global `* B` error cancels | add an all-ones-mask vs `v8DetectionLoss(model)(...)` bit-exact test |
| `integration/test_trainer_class_mask.py:67,79` | both tests force `device: "cpu"`, so F-03 is invisible | run one case on the resolved non-CPU device, or assert the mask's device matches the model's |
| `recovery/test_resume_integration.py` (`test_resume_refuses_a_changed_dataset`) | only the dataset signature is exercised, and that path does not go through `safe_overrides` | parametrise over `UNSAFE_KEYS` through the trainer's real call shape |

No `assert True`, no `except: pass`, and no mocks replacing the subject were found under
`new_training/` or `tests/new_training_v2/` (`grep -rn "assert True\|except.*: *pass"` → no
matches). The weak spots are the skip-guards and the CPU-only device choice, not stubbed subjects.

---

## Doc-vs-code drift

| doc:line | doc says | code does |
|---|---|---|
| `09_known_issues.md:126` | frozen columns at "exactly 0" | `5.2e-08` mean in fp32; reads `0` only because checkpoints are fp16 |
| `resume.py:39-43` | `epochs` safe, "remaining schedule unaffected" | schedule rebuilt from new `epochs`; LR at epoch 40 triples on 50→100 |
| `distillation.py:372` | `_masked` sets frozen columns to `-inf` | `-1.0e4` |
| `trainer.py:19-21` | trailing partial group stepped "with the divisor actually used" | divisor is always `accum` |
| `class_space.py` (module prose) | "frozen class columns" | the frozen axis is rows |
| `detection.py:179-180` | `per_image` divides by `B` so logged values are comparable | `per_image` is never called |

`01_architecture.md` §10's test-path table is **correct** — it points at `tests/new_training_v2/`
and those directories exist. I could not reproduce the previously-reported
`tests/new_training/` drift; it has been fixed.

---

## What I verified as correct

- **`coco80` mask wiring end to end.** On a live `Trainer`: `class_mask is None: False`,
  `detection.class_mask is None: False`, `distillation.class_mask is None: False`, and the mask
  indices are `[0, 15]` = `person`, `cat`. The `class_space` event is recorded.
- **`subset` applies no mask.** `spec_for("subset", ...)` returns `MaskSpec(enabled=False)`;
  `_build_class_mask` returns `None`; `NativeDetectionLoss` then takes the native path. No
  accidental multiply.
- **KD ≈ 0 on identical weights.** `probe_kd_l2sp.py`, six seeds: `kd_total` in
  `[4.7e-10, 4.7e-09]`, `kd_cls = -0.0`, `kd_box = 0.0`.
- **L2-SP is exactly zero at the reference.** `l2_sp = 0.000000e+00`, and reacts correctly to a
  perturbation.
- **Optimizer-before-EMA ordering.** `trainer.py:496-500`: `scaler.step` → `zero_grad` →
  `ema.update`. Correct.
- **Validation runs on the EMA.** `trainer.py:575`: `model = self._ema.ema if ... else ...`, and
  `_checkpoint_epoch` saves the same object. Consistent.
- **LR schedule.** Setting `group["lr"] = lr_at(epoch)` then `step_scheduler()` does not
  double-apply the factor: observed LR matches `lr_at(epoch)` at every epoch 0–9
  (`probe_lr_double.py`).
- **`advance_step` count.** Equals the number of optimizer steps, `ceil(B/accum)`; verified
  `global_step=2` for `B=4, accum=3` (`probe_accum_real.py`).
- **Early stopping on a nonzero plateau.** Stops at epoch 3 with `patience=3`.
- **AMP scaler disabled off-CUDA.** `build_scaler` returns `is_enabled() == False` for `cpu`,
  `mps`, and even `cuda` on this CUDA-less host. Genuinely disabled, not merely constructed.
- **`before_after.json` schema.** Matches the webapp consumer exactly:
  `BEFORE_AFTER_KEYS = ("before", "after", "delta")`, `SEGMENT_KEYS = ("name", "map50",
  "recall", "latency_ms")`, delta recomputed from the segments. Both halves use the same
  `config.evaluation` settings (`pipeline.py:205-225`), so the same-settings claim holds.
- **`fn_auxiliary` respects the class mask** (`fn_auxiliary.py:195-196`).
- **`arch_hash` is populated** (`trainer.py:341`), so the previously-empty-hash bug is fixed.
- **Replay ratio 0.30 default** when `replay.dataset` is set (`config.py:329`), and the sampler
  splits the epoch by integer counts (`sampler.py:412-421`).
- **Leakage validator**: same session across splits raises `ValueError` with code
  `session_leak`, and identical images raise `duplicate_content`.
- **`Teacher.assert_frozen`** is implemented and heavily unit-tested (16 call sites in tests),
  though the trainer never calls it in the loop — the `no_grad` forward and `requires_grad=False`
  hold by construction, so this is a missing belt rather than a missing brace.

---

## Recommended priority order

1. **F-01** — restore `* batch_size` in `_masked_loss`, and add the all-ones-mask-vs-native
   test. Everything downstream of the default config is currently mis-scaled.
2. **F-02** — pass the full behaviour mapping to `validate_resume`; parametrise over
   `UNSAFE_KEYS` through the trainer's real call shape.
3. **F-03** — build the mask on `self._device`; add a non-CPU integration case.
4. **F-04** — replace the `best_fitness == 0.0` clause with an explicit first-epoch baseline and
   treat skipped validation as unmeasured.
5. **F-05** — divide by the actual group size.
6. **F-06** — make the eight unreachable-GT tests run by shrinking the box; fail rather than
   skip on a false premise.
7. **F-07**, **F-08** — refuse to write an unmeasured delta; either freeze or reclassify
   `epochs`.
8. **F-09**–**F-12** — doc corrections and the latent obj-logit hazard.

The three must-fix items before this can be called production-ready are **F-01**, **F-02**, and
**F-03**.

---

## Evidence index

All probes are in `/private/var/folders/wy/06f64nbx6kz8z88km48c3b3h0000gn/T/opencode/review_probes/`
and were run with `.venv/bin/python <probe>` from the repo root.

| ID | Probe | What it shows |
|---|---|---|
| P-01 | `probe_mask_scale.py`, `probe_mask_vs_legacy_total.py`, `probe_scale_grad.py`, `probe_balance.py` | masked total is `native / B`; legacy is `B`-scaled; `\|grad\|` ratio `= B`; objective re-balance `×B` |
| P-02 | `probe_resume_unsafe.py`, `probe_resume_control.py` | 6 unsafe knob changes accepted via the trainer's call shape; refused when actually passed |
| P-03 | `probe_mps_e2e.py`, `probe_mps_kd.py` | `coco80` detection and KD masks both raise a device mismatch on MPS |
| P-04 | `probe_earlystop_zero.py` | fitness `0.0` never triggers patience; 12 epochs with `patience=3` |
| P-05 | `probe_accum_real.py` | real trainer: `groups [3, 1]`, trailing group divided by 3 not 1 |
| P-06 | `test_fn_auxiliary.py -q -rs`, `probe_fn_reach.py` | 8 skips; branch reachable with a 1 % box |
| P-07 | `probe_before_after_zero.py` | skipped baseline → `map50: 0.0` → fake `delta.map50 = 0.42` |
| P-08 | `probe_epochs_safe.py`, `probe_loop_math.py` | LR at epoch 40 triples when `epochs` 50 → 100 |
| P-09 | `probe_kd_mask_audit.py`, `probe_kd_mask_extreme.py` | frozen softmax mass exactly `0`; frozen gradient `0` incl. a confident teacher |
| P-10 | `probe_obj_nan.py`, `probe_real_logits.py` | non-finite obj gradient below ≈ −130; real logits stay above −15.7 |
| P-11 | `grep -rn "\.per_image("` | no call sites |
| P-12 | `probe_wd_real_rows.py`, `probe_confirm_all.py` | live drift `5.2e-08`; checkpoint dtype `float16` |
| — | `probe_axis.py`, `probe_drift_axis_correct.py`, `probe_drift_control.py` | class axis is the row; frozen rows `0.0000e+00` after a real epoch; init is bit-exact |
| — | `probe_lr_double.py`, `probe_kd_l2sp.py`, `probe_mask_bypass.py`, `probe_leakage.py` | the "verified as correct" section |

