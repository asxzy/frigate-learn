# 03 — Training and Regularization

Status: **COMPLETE (T-020)**
Owner: Subagent D (models, losses, optimizer)
Date: 2026-11-27
Implements: `new_training/models/{__init__,model_factory,student,teacher}.py`,
`new_training/losses/{__init__,detection,distillation,l2_sp,fn_auxiliary,composite}.py`,
`new_training/engine/{__init__,optimizer}.py`
Tests: `tests/new_training_v2/unit/test_{models,l2_sp,distillation,fn_auxiliary,fn_auxiliary_deterministic,composite,optimizer}.py`,
`tests/new_training_v2/integration/test_models_losses_optimizer.py`
Contract: `docs/new_training/00_repository_and_interface_analysis.md`,
`docs/new_training/01_architecture.md`, `new_training/interfaces.py`,
`new_training/config.py`

Read after `01_architecture.md`. This document is the learning half of the
pipeline: which module is built from what, what each loss term measures, why each
mathematical choice was made over its alternative, and what the tests prove.
Where the frozen docs were silent or wrong, the correction is stated here and
summarised in §9. Every claim of the form "measured" or "probed" was produced by
a script during this build; none is inherited from the docs.

---

## 1. Scope and layering

```
checkpoint / yaml
        │
        ▼
model_factory.build_student ──▶ (DetectionModel, Student)
        │                            │
        │                            ├──▶ student.raw_forward(x)   raw head dict, grad on
        │                            └──▶ student.set_train_mode()
        │
        └──▶ Teacher(model) ──▶ teacher.raw_forward(x)  raw head dict, grad off
                                      │
losses                                ▼
  detection.NativeDetectionLoss   assignment + box/cls/dfl
  distillation.DistillationLoss   kd_cls + kd_obj + kd_box
  l2_sp.L2SP                      weight anchor to the checkpoint
  fn_auxiliary.FnAuxiliaryLoss    missed-object recall push
        │
        ▼
losses.composite.CompositeLoss ──▶ LossOutput(total, components, weights)
        │
        ▼
engine.optimizer.build_optimizer ──▶ TrainingOptimizer(optimizer, scheduler, scaler)
```

`CompositeLoss` is the single entry point the trainer calls. Everything above it
is constructed once at `_build()` and reused per batch; nothing in this layer
allocates per step except the loss terms themselves.

**Shared dependencies** (declared in `new_training.SHARED_DEPENDENCIES`):
`frigate_learn.classes` (label space) and `frigate_learn.logutil` (structured
logging). Nothing imports `frigate_learn.training.*`, `frigate_learn.models` or
`frigate_learn.db`. The detection loss is *not* a reimplementation: it wraps
Ultralytics' own `v8DetectionLoss`, so box/cls/dfl remain bit-identical to what
the native trainer would optimise.

**Torch is required** by this whole layer, unlike `evaluation/`. The unit tests
that need it declare `pytest.importorskip("torch")` and
`pytest.importorskip("ultralytics")` at module top, so a collection-only install
skips them instead of failing.

---

## 2. Model construction

### 2.1 `build_student(weights, *, nc, names, imgsz, overrides, allow_head_rebuild, unfreeze)`

Returns `(model, Student)`. The `DetectionModel` is the trainable object; `Student`
is a thin handle carrying `nc`, `names`, `device` and the two forward helpers, so
the trainer never has to remember the raw-dict calling convention.

Three behaviours are worth naming because each one was a real failure:

* **A YAML source is not a class-space mismatch.** `yolov8n.yaml` carries no
  learned weights, so `nc` is applied at build time. Treating it as a checkpoint
  and demanding `allow_head_rebuild` was wrong: there is nothing to discard.
* **A checkpoint source with a different `nc` raises `HeadSpaceError` by default.**
  The message states the consequence, not just the condition: rebuilding the head
  discards every learned class-branch weight, which makes distillation from a
  teacher with a different label space invalid. A caller must opt in.
* **Checkpoint-loaded parameters have `requires_grad=False`.** This is the
  Ultralytics checkpoint convention, and it means a caller that forgets
  `unfreeze=True` gets a model that silently trains nothing. `build_student`
  unfreezes explicitly.

Head rebuild for `nc=5` on `yolov8n`: **319 state entries copied exactly, 36
`cv3` entries re-initialised**; the backbone and the `cv2` box branch are
bit-identical before and after (asserted in `test_models.py`).

`arch_hash(model)` digests module structure and parameter shapes only — not
values — so it identifies an architecture across runs while surviving a training
step. `cfg_namespace(model, overrides)` returns the namespace the criterion reads.

### 2.2 `Teacher(model, *, nc, names, device, copy_weights)`

A deep copy (by default) with every parameter frozen, in eval mode, plus three
invariants that are checked rather than assumed.

**The BatchNorm regime.** The KD comparison is only meaningful if student and
teacher are the *same function*. A student in `train()` mode normalises with the
current batch's statistics; a teacher in eval mode normalises with its stored
running statistics. Measured on `yolov8n` at `imgsz=160`, batch 2, identical
weights:

| student / teacher regime | `\|dscore\|` | `\|dbox\|` |
|---|---|---|
| eval / eval | 0.000e+00 | 0.000e+00 |
| train / eval | **1.63e+01 – 2.61e+01** | **9.52e+00 – 1.35e+01** |
| train / batch-statistics | 0.000e+00 | 0.000e+00 |
| train / train | 0.000e+00 | 0.000e+00 |

(The `train / eval` row is a range over six input draws: the size of the mismatch
depends on how far that batch's statistics sit from the teacher's stored ones,
which is the point — it is not a constant offset.)

That artefact turns into a `kd_obj` of `3.84e-03`–`8.21e-03` (six random batches,
`imgsz=160`, `criterion=None`) for a student and teacher that are literally the
same weights, and it is *largest* early in training, exactly when KD has the most
influence. So `raw_forward` defaults to `train_bn=True`: the teacher runs the KD
forward in the **student's** regime.

How batch statistics are obtained without moving a buffer was probed three ways:

* `momentum = None` — **rejected.** PyTorch switches to cumulative moving
  averages and still writes all three buffers; 171 buffers changed. It does not
  mean "do not update".
* snapshot the 171 buffers, forward, `copy_` back — correct, **rejected** as the
  default: a full state copy per step, ~2.4 ms on top of the forward, and correct
  only if the restore cannot be skipped.
* `track_running_stats = False` with `training = True` — **chosen.** `F.batch_norm`
  then receives `running_mean=None`/`running_var=None` with `training=True`, so it
  normalises with batch statistics and has no buffer to write; `num_batches_tracked`
  is not incremented because that update is guarded by
  `training and track_running_stats`. Probed: **bit-identical** to a plain
  train-mode BN forward, and **all 171 buffers unchanged** afterwards.

Flags are restored in a `finally` block by `batch_statistics_regime()`. Verified
after the fact by `_assert_regime_restored()`, which runs *outside* the `finally`
so it cannot mask an exception from the forward itself.

`raw_forward` flips **only the head's own `training` flag**, never `train()`.
That distinction matters: `nn.Module.train()` propagates to children, a plain
attribute write does not, so the head's 12 `BatchNorm2d` modules keep the mode
this module set. Confirmed bit-identical to the eval-mode `(pred, raw)` tuple when
`train_bn=False`, and bit-identical to a training student when `train_bn=True`
(both asserted).

**`assert_frozen()`** checks four independent failure modes, because each has a
different cause and a different fix:

| checked | cause if it fires |
|---|---|
| no `requires_grad` | a lost `requires_grad_(False)` |
| no weight moved | shared-storage alias, mis-targeted optimizer, manual edit |
| no buffer moved | a BatchNorm left in training mode |
| no gradient | KD forward not under `no_grad`, teacher wired into the graph |

The weight check fingerprints rather than clones. A clone costs 12.04 MB on
`yolov8n` — it *doubles* the teacher's footprint, since `Teacher` already
deep-copies the model — while the fingerprint table costs **8.7 KiB in total**
across 184 parameter tensors (a **1354x** reduction) and still catches a
**one-ULP** change (measured; asserted). The comparison is exact, not
tolerance-based: a tolerance would let a real bug hide under it.
`assert_frozen` costs 7.07 ms on `yolov8n`, so it is an epoch-boundary check, not
a per-batch one. `state_digest()` (7.62 ms) remains available for an exact
whole-state comparison.

---

## 3. Detection loss

`NativeDetectionLoss(model, *, criterion=None)` wraps `v8DetectionLoss` and adds
the queries the other terms need.

**The native criterion returns a 3-vector, not a scalar.** `criterion(preds, batch)`
gives `loss[box, cls, dfl]` scaled by batch size; the Ultralytics trainer reduces
it with `loss.sum()` immediately before `backward`. This adapter performs that same
reduction, so `loss` is a single scalar ready for one backward, and reports the
per-term values in `items`.

**The `items` dict is already a per-image mean.** Its denominators are
`target_scores_sum`, never `B`. So `per_image()` divides the summed scalar by `B`
and leaves the items alone; dividing the items too would double-divide and make a
logged `box_loss` a factor of `B` too small.

**`Assignment`** carries `fg_mask`, `target_gt_idx`, `target_bboxes`,
`anchor_points` and `stride_tensor` from the native assigner. Two traps, both
verified:

* `bbox_decode` returns xyxy in **anchor units**; it must be multiplied by
  `stride_tensor` to get pixels.
* `bbox_iou(..., xywh=False)` returns a trailing singleton dimension. It must be
  squeezed, or every downstream `.max()`/comparison silently broadcasts.

`as_adapter()` accepts the adapter, a raw criterion, or anything duck-typed to
the same query surface. That last case exists so the FN term is testable without a
real model, and so a caller cannot wire the wrong object and get an
`AttributeError` halfway through a batch.

---

## 4. Distillation

Three terms, each with its own masking rule. `T` is the configured temperature.

### 4.1 `kd_cls` — class-conditional KL

`log_softmax` over the `nc` class dimension of both sides at `T`, KL summed over
classes, then mean-normalised over **eligible anchors** and multiplied by `T²`.
An anchor is eligible when `teacher.sigmoid().max(dim=class) > score_threshold`
(default 0.5).

*The assumption, stated because it is an assumption:* a softmax over classes is
only meaningful where an object exists. Applying it to a background anchor would
distil "which class is the least implausible non-object", which is noise. The
mask restricts the term to anchors the teacher itself calls positive, and the
assumption is therefore "given this anchor is positive, its class distribution is
a simplex" — true by construction of the detector's head.

*Why mean over eligible anchors and not sum:* a sum makes the term scale with how
many objects the batch happens to contain, so the effective KD weight would
change from batch to batch. Measured: one confident anchor and ten confident
anchors give the same `kd_cls` to `rel=1e-4` (asserted).

*Why `T²`:* it makes the gradient roughly `T`-independent, so changing `T` changes
*which* part of the teacher's distribution is emphasised rather than how hard the
term pushes. Probed on a small perturbation: gradient norms stay within a few
percent across `T ∈ {1, 2, 4}` instead of shrinking like `1/T²`. Note the
corollary, which a naive test gets wrong: the *value* rises with `T`, only the
gradient is preserved.

### 4.2 `kd_obj` — objectness from the class logits

There is no objectness head, so the probability that *any* class fires is
`p_any = 1 - ∏_c (1 - sigmoid(z_c))`. Computing that in probability space
saturates: with `nc=80` and `z=+30`, `∏` rounds to 0 and `p_any` to 1, losing all
gradient.

Using `1 - sigmoid(z) = exp(-softplus(z))`, with `S = Σ_c softplus(z_c)`:

```
p_any  = 1 - exp(-S)
logit  = log(-expm1(-S)) + S
```

Both branches use stable primitives (`softplus`, `expm1`) and are finite for every
finite input. Probed against the naive form on logits from `-40` to `+30`:
identical to `1e-7` where the naive form is finite, finite where it returns `inf`
or rounds to `1.0`.

**The loss is `BCEWithLogits(logit_s, p_t) - H(p_t).detach()`, not plain BCE.**
Plain BCE leaves the teacher's own entropy as a nonzero floor: at student ≡ teacher
it returns `H(p_t)`, not 0, so `kd_obj` would report `5.5e-05` for an identical
model and the term could never reach zero. Subtracting the detached entropy makes
the identity case exactly 0 while keeping the gradient unchanged (the subtracted
term is constant). Measured identity: `-8.4e-09`.

### 4.3 `kd_box` — box regression to the teacher's boxes

SmoothL1 (`beta=1`) on boxes decoded to **pixel space**, masked by the teacher's
class confidence. Requires a criterion for decoding, and returns an exactly-zero
term without one rather than a silently wrong one — the anchor count is reported
alongside so a caller can see that nothing was measured.

### 4.4 Failure modes

Anchor-grid mismatch, class-space mismatch and feature-pyramid mismatch all raise
`DistillationShapeError` naming both shapes. Silent broadcasting between a student
and teacher with different anchor counts would compare unrelated anchors and
produce a plausible-looking number, which is the worst possible outcome.

`feats` is compared only when at least one side provides a pyramid; synthetic
prediction dicts legitimately omit it.

---

## 5. L2-SP

`L2SP(model, *, weight, reference, include_frozen, include, exclude, reference_device)`
penalises `(weight/2) · Σ ‖θ − θ₀‖²` over the selected parameters.

**Correspondence is by name, never by order.** `zip(model.parameters(), ref.values())`
would silently pair `fc1.weight` with `fc2.bias` in any model whose traversal order
differs between the two sides — and it would produce a small, finite, wrong number
rather than an error. Selection is a name dict, and a reference entry with no live
parameter raises `L2SPSelectionError` rather than being skipped.

**Exclusions.** Buffers are never included (they are not parameters; a BN running
mean is not something to regularise). Parameters with `requires_grad=False` are
excluded by default, because a frozen backbone is the thing L2-SP exists to anchor
and penalising it adds a constant to the loss and nothing to the gradient;
`include_frozen=True` overrides for the diagnostic case. `include`/`exclude`
regexes narrow the selection further.

**Where the reference lives.** `reference_device="cpu"` is the default: measured on
`yolov8n`, 2.40 ms for the CPU-resident reference versus 2.30 ms device-resident
and 2.64 ms for a flattened single tensor. Device-resident is marginally faster but
would double GPU memory for the anchor, and the CPU path is close enough that the
memory is the better trade. All three agree numerically.

At step 0 the penalty is exactly `0.0`, which is the cheapest available proof that
the reference was captured from the model rather than from something else.

---

## 6. FN auxiliary loss

The audit can turn a detector *hit* into a negative; it cannot teach the model to
fire on something it never fires on. This term supplies that gradient directly.

Each GT falls into exactly one of three states, and the distinction is the whole
point:

| state | condition | contribution |
|---|---|---|
| `assigned` | the assigner gave it positive anchors | none (the detection loss already covers it) |
| `eligible` | some anchor has IoU ≥ `pos_iou` but none was assigned | `-mean(log(s⁺ + eps))` over the best candidate |
| `unreachable` | no anchor reaches `pos_iou` | none, counted in `fn_unreachable` |

`unreachable` is counted rather than penalised deliberately. If no anchor is even
near the object, the score at those anchors says nothing about the miss; pushing it
down would teach "be confident about a location you cannot localise", which is
exactly how confident false positives are trained. The counts are logged so an
operator can see a camera whose objects are systematically unreachable — that is a
data or anchor-config problem, not a loss-weight problem.

The states partition the GT set: `assigned + eligible + unreachable == total_gt`
(asserted). The empty-GT batch returns `0.0` that still requires grad, so a
`backward` through it works and does not error.

---

## 7. Composite loss

`CompositeLoss.build(detection, *, student, distillation_config, l2_sp_config,
fn_config, teacher_available, l2_sp_reference)` is the constructor the trainer
uses; `CompositeLoss(detection, student=...)` is the detection-only shorthand.

Guarantees:

* **Weights live in exactly one place — each term.** The composite multiplies
  nothing; an earlier revision applied the weight twice (once when summing, once
  in the term) and silently doubled every configured value.
* **A disabled term is `None`, not a zero-weighted term.** `enabled=False`, or a
  zero weight, means the object is never constructed, its key never appears in
  `components`, and its weight reads `0.0` in `weights`. A test asserts the total
  is bit-identical to the detection-only composite, so "disabled" cannot mean
  "small".
* **`LossOutput.weights` is always complete**, with every key present and `0.0`
  for inactive terms, matching `describe()`. A caller logging weights cannot hit a
  `KeyError` just because a term was off.
* **One backward.** `total` is a single scalar; the components are detached floats
  for logging.

`build` raises when KD is enabled with `teacher_available=False` (a run that
silently trained without distillation while claiming to distil is worse than one
that fails), and when all three KD weights are zero.

---

## 8. Optimizer, schedule and AMP

### 8.1 Parameter groups

| group | members | weight decay |
|---|---|---|
| `weight` | conv/linear weights | configured `weight_decay` |
| `bias` | every `*.bias` | 0 |
| `norm` | normalization + `logit_scale` | 0 |

Decaying a BN scale toward zero shrinks the layer's signal rather than limiting its
complexity, and a bias has one parameter per channel with no interaction structure
to regularise. Both are excluded, which is what the native trainer and every
standard convnet recipe do.

Frozen parameters are **never placed in a group**. A parameter with
`requires_grad=False` accumulates no gradient, but Adam-family optimizers would
still allocate and update `exp_avg` state for it (wasted memory) and SGD with
weight decay would still decay it. Leaving them out is what makes "frozen" mean
frozen; a test asserts the grouped set equals the trainable set exactly.

Norm detection matches on the shared `_BatchNorm` base class rather than
`BatchNorm2d`, so a run converted to `SyncBatchNorm` is still classified correctly.

### 8.2 Optimizer choice

`auto → AdamW`. Ultralytics' `auto` picks between AdamW and MuSGD by iteration
count, but MuSGD rewrites the parameter groups this module builds and ties its `lr`
fit equation to the native trainer's iteration estimate — neither survives being
handed a pre-built group list. AdamW is the documented safe default for
fine-tuning a pre-trained detector; `adam` and `sgd` (Nesterov) are selectable
explicitly.

Decoupled decay (AdamW) over Adam + L2 is deliberate: L2-in-loss interacts with the
adaptive denominator and makes the effective decay learning-rate dependent, which
is the wrong property for a short fine-tune.

### 8.3 Schedule

`auto → linear`, matching the native trainer's `lrf` semantics:
`lr(e) = lr0 · (1 − progress·(1 − lrf))`, `progress` running 0→1. `cosine`
interpolates the same endpoints with `(1 + cos(π·progress))/2`; `constant` holds
`lr0`.

`progress` reaches exactly `1.0` at `epoch == epochs − 1`, so the denominator is
`epochs − 1 − warmup_epochs`. With `epochs − warmup_epochs` the final value would
be `lrf + (1 − lrf)/(epochs − warmup)` and the configured `lrf` would never be
reached — measured: `lrf=0.01` landed at `0.109`.

Warmup is a separate earlier phase: `lr` rises linearly to `lr0` over the first
`warmup_epochs`, because a freshly initialised head produces large, poorly directed
gradients and AdamW's second-moment estimate is meaningless at step 1. Warmup and
the main phase compose into one `LambdaLR`, so the trainer calls `scheduler.step()`
once per epoch and the lambda is a pure function of the epoch index — which is what
makes the schedule reproducible after a resume without storing the scheduler's
internals as the source of truth.

`warmup_epochs >= epochs` is rejected: a schedule that never leaves warmup is not a
schedule. Note the interaction with the default `warmup_epochs=3.0` — a run of
fewer than 4 epochs must set it explicitly. That is deliberate (a silent clamp
would hide a mis-specified run), but it is the one default that will bite a smoke
test.

### 8.4 AMP

`GradScaler` is enabled **only on CUDA**. On MPS it is constructed with
`enabled=False`: autocast on MPS is not exercised by this pipeline and MPS fp16
numerics were not verified here, so claiming AMP support would be an untested
claim. On CPU it is also disabled — bf16 autocast on CPU is a throughput
optimisation with no memory benefit at this size, and the scaler is meaningless
without fp16 gradients. No GPU was available on this host, so **no CUDA claim in
this document is measured**; the CUDA branch is code-inspected only.

### 8.5 Resumability

`TrainingOptimizer` exposes `state_dict()`/`load_state_dict()` covering optimizer,
scheduler and scaler together, so the trainer has one call site per direction. The
schedule itself is reconstructed from config, not stored. `TrainingOptimizer` also
unpacks as `(optimizer, scheduler, scaler)` for callers that prefer the tuple form;
both spellings are the same objects.

---

## 9. Contract corrections found in this build

Ultralytics **8.4.220**. These contradict the frozen docs and are recorded here
because a reader following `00_*` would hit them.

| # | Documented / assumed | Measured reality |
|---|---|---|
| C-1 | `get_cfg({"imgsz": 160})` returns a config | it *replaces* the config: no `box`/`cls`/`dfl`, so the criterion raises `AttributeError`. Use `get_cfg(overrides={...})` |
| C-2 | the Detect head has no BatchNorm | it has **12 `BatchNorm2d`** in `yolov8n` at `imgsz=160`. Safety comes from `head.training = True` being a plain attribute write, not from the head having no BN |
| C-3 | eval-mode forward returns predictions only | it returns `(pred, raw_dict)`, and `raw_dict` is bit-identical to the toggled-head dict |
| C-4 | checkpoint parameters are trainable | they have `requires_grad=False`; `unfreeze=True` is mandatory |
| C-5 | a `DetectionModel` has `.nc` | only the head does: use `model.model[-1].nc` |
| C-6 | `attempt_load_one_weight` exists | it does not; use `ultralytics.nn.tasks.load_checkpoint` |
| C-7 | `v8DetectionLoss.__call__` returns a scalar | it returns a 3-vector scaled by `B`; the trainer sums it |
| C-8 | `bbox_decode` returns pixels | it returns **anchor units**; multiply by `stride_tensor` |
| C-9 | `bbox_iou` returns `(B, A, G)` | it returns `(B, A, G, 1)`; squeeze |
| C-10 | the Detect head has no BatchNorm, so eval mode is safe | eval mode is *not* the right KD regime regardless — see §2.2 |

---

## 10. Test list and results

```
.venv/bin/python -m pytest tests/new_training_v2/unit/test_models.py \
  tests/new_training_v2/unit/test_l2_sp.py \
  tests/new_training_v2/unit/test_distillation.py \
  tests/new_training_v2/unit/test_fn_auxiliary.py \
  tests/new_training_v2/unit/test_fn_auxiliary_deterministic.py \
  tests/new_training_v2/unit/test_composite.py \
  tests/new_training_v2/unit/test_optimizer.py \
  tests/new_training_v2/unit/test_losses_distillation.py \
  tests/new_training_v2/integration/test_models_losses_optimizer.py -p no:warnings
```
→ **216 passed, 8 skipped** in ~7 s.

### 10.1 `unit/test_models.py` (43)

`resolve_source` (5) · `cfg_namespace` incl. the C-1 trap (3) · `build_student`
(6) · `HeadSpace` (3) · `arch_hash` (3) · `Teacher` (18) · a student optimizer
step leaving the teacher bit-identical (1) · the two `train_bn` regime assertions
(2) · the frozen-invariant additions (2).

The load-bearing ones: `test_default_forward_matches_a_train_mode_student`
(bit-identical, not a tolerance) and
`test_eval_regime_forward_does_not_match_a_train_mode_student` (guards against the
default silently reverting).

### 10.2 `unit/test_l2_sp.py` (26)

Hand-computed value `0.5·w·32.5625` (1) · hand-computed nonzero reference (1) ·
zero at reference (1) · linear in `weight` (1) · gradient `= w·(θ−θ₀)` (1) ·
selection rules (12) · memory strategy (5) · call interface (2).

### 10.3 `unit/test_distillation.py` (33)

Identity (2) · anchor mismatch (5) · gradient flow (4) · cls masking (5) ·
temperature (3) · objectness proxy (5) · obj term (3) · weights (4) · KL
formulation (2).

`test_zero_loss_for_identical_outputs` is the most important test in the file: a
distillation implementation that does not score ~0 when student and teacher are
the same function is measuring something other than their difference, and every
other number it produces is meaningless.

### 10.3a `unit/test_losses_distillation.py` (11)

The dedicated BN-regime invariant suite, because the property above is *not*
satisfied by the naive implementation and needs its own tests:

| test | asserts |
|---|---|
| `test_identical_student_and_teacher_gives_zero_kd[imgsz160-random]` | all four KD values `< 1e-5` on real `yolov8n.pt` |
| `test_identical_student_and_teacher_gives_zero_kd[imgsz320-photo]` | same, **plus** `kd_cls_anchors > 0`, so it cannot pass vacuously |
| `test_teacher_buffers_unchanged_by_kd_forward[160/320]` | every buffer, counters included, bit-identical after two forwards |
| `test_eval_regime_teacher_would_break_the_invariant` | `train_bn=False` gives `kd_obj > 1e-3` — pins the reason for the default |
| `test_kd_gradients_reach_student_only` | student gets non-zero grads, every teacher grad is `None` |
| `test_anchor_count_mismatch_raises` | error names **both** shapes |
| `test_identical_student_and_teacher_gives_zero_kd_synthetic` | the invariant with a hand-built BN-in-head module, no checkpoint needed |
| `test_synthetic_buffers_unchanged_by_kd_forward` | buffers untouched on the synthetic module |
| `test_synthetic_eval_regime_breaks_the_invariant` | the artefact reproduces on the synthetic module |
| `test_synthetic_anchor_count_mismatch_raises` | shape error on the synthetic module |

**Why `imgsz=320` for the photo case.** At `imgsz=160` a real photo of a bus fires
**no** anchor above 0.5 (max probability 0.0029), so `kd_cls`/`kd_box` would be
`0.0` because the mask selected nothing — the assertion would pass without
testing anything. At `imgsz=320` it fires 20. Both sizes are kept: the small one
is fast, the large one is meaningful.

**Mutation-tested.** The suite was run against two deliberately broken
implementations:

1. default flipped to `train_bn=False` → 3 tests fail
   (`assert 0.0387... < 1e-05`).
2. naive `training = True` without `track_running_stats = False` → the regime
   guard raises `BatchNormRegimeError`; with the guard also disabled, the buffer
   test fails on `model.4.branches.0.0.running_mean`
   (`tensor([-0.0154, ...])` vs `tensor([0., 0., ...])`).

### 10.4 `unit/test_fn_auxiliary.py` (12 passed, 8 skipped)

Constructor (4) · assignment behaviour (3) · unreachable (3) · eligible (3) ·
numerical form (5) · failure modes (3). The 8 skips are the cases where the real
task-aligned assigner happened to assign the GT — that path is covered
deterministically in 10.5, so the skip is informative rather than a gap.

### 10.5 `unit/test_fn_auxiliary_deterministic.py` (14)

Builds the `Assignment` by hand over geometry with known IoU (anchor 0 = GT exactly,
anchor 1 = disjoint, anchors 2–3 partial), so all three GT states are exercised on
purpose rather than depending on a random initialisation: assigned (2), eligible
(6), unreachable (4), contract agreement with the real adapter (2).

### 10.6 `unit/test_composite.py` (22)

Detection-only (4) · disabled terms (5) · teacher requirement (4) · full
composition (6) · component tensor access (2). `test_disabled_terms_do_not_change_the_total`
is the one that makes "disabled" mean *bit-identical to absent*.

### 10.7 `unit/test_optimizer.py` (39)

Parameter groups (5) · weight decay (3) · optimizer choice (6) · schedule (13) ·
scaler (6) · resumability (6).

### 10.8 `integration/test_models_losses_optimizer.py` (16)

A real `yolov8n.pt`, `imgsz=160`, 2 images, hand-written labels, the full composite
with every term enabled, one backward and one optimizer step:

* forward shapes agree between student and teacher;
* loss finite, differentiable, positive; every term logged and finite;
* detection dominates the auxiliary terms on a fresh head (L2-SP exactly `0.0`);
* **backward reaches backbone, box branch and class branch** — a term that dropped
  the class branch would still give a finite loss, so this is the assertion that
  catches it;
* no non-finite gradient anywhere;
* the teacher is bit-identical afterwards, digest unchanged, `assert_frozen` passes;
* the student's weights actually moved, including `model.0.*`;
* the grouped parameter set equals the trainable set; BN and biases are undecayed;
* the scaler is disabled on CPU; the schedule reaches every param group; resume
  state round-trips.

Accuracy is deliberately not asserted. Two images and one step cannot demonstrate
learning; a test claiming "the loss went down" would be measuring noise.

---

## 11. Call surface for the trainer

```python
from new_training.models import build_student, Teacher, arch_hash, cfg_namespace
from new_training.losses import (
    NativeDetectionLoss, DistillationLoss, L2SP, FnAuxiliaryLoss, CompositeLoss,
)
from new_training.engine.optimizer import build_optimizer

model, student = build_student(
    config.weights,                 # "yolov8n", "yolov8n.pt" or a path
    nc=len(names),
    names=names,
    imgsz=config.imgsz,
    overrides={"imgsz": config.imgsz},   # never get_cfg({"imgsz": ...}) — C-1
    allow_head_rebuild=False,
    unfreeze=True,
)
teacher = Teacher(model, nc=len(names), names=names) if config.new.distillation.enabled else None

detection = NativeDetectionLoss(model)
loss = CompositeLoss.build(
    detection,
    student=student,
    distillation_config=config.new.distillation,
    l2_sp_config=config.new.l2_sp,
    fn_config=config.new.fn_auxiliary,
    teacher_available=teacher is not None,
)

student.set_train_mode()
preds = student.raw_forward(images)
teacher_preds = teacher.raw_forward(images) if teacher else None

ctx = LossContext(
    batch=batch, preds=preds, teacher_preds=teacher_preds, criterion=detection,
    student=student, teacher=teacher, epoch=epoch, step=step, imgsz=config.imgsz,
)
output = loss(ctx)
output.total.backward()             # one backward, one scalar
# output.components -> {str: float}, output.weights -> {str: float}

built = build_optimizer(
    model,
    config.new.optimizer,
    epochs=config.epochs,
    scheduler_cfg=config.new.scheduler,
    lr0=config.lr0,
    lrf=config.lrf,
    device=resolved_device,
    amp=bool(config.new.amp),
)
built.zero_grad()
built.scaler.scale(output.total).backward()
built.scaler.step(built.optimizer)
built.scaler.update()
built.step_scheduler()              # once per epoch
```

Constructor signatures, for reference:

```python
build_student(weights, *, nc, names, imgsz, overrides=None,
              allow_head_rebuild=False, unfreeze=True) -> (model, Student)
Teacher(model, *, nc, names=None, device=None, copy_weights=True)
Teacher.raw_forward(images, *, train_bn=True) -> dict
NativeDetectionLoss(model, *, criterion=None)
DistillationLoss(config, *, score_threshold=0.5, box_threshold=0.5, criterion=None)
L2SP(model, *, weight, reference=None, include_frozen=False,
     include=None, exclude=None, reference_device="cpu")
FnAuxiliaryLoss(*, weight, pos_iou, detection=None)
CompositeLoss.build(detection, *, student, distillation_config=None,
                    l2_sp_config=None, fn_config=None,
                    teacher_available=True, l2_sp_reference=None)
build_optimizer(model, cfg, *, epochs, scheduler_cfg=None, lr0=None, lrf=None,
                weight_decay=None, warmup_epochs=None, momentum=None,
                device=None, amp=True) -> TrainingOptimizer
```

---

## 12. Known limitations

* **No GPU was available on this host.** Every timing in this document is CPU.
  The CUDA `GradScaler` branch and CUDA autocast are code-inspected, not measured;
  no throughput or convergence claim is made for CUDA.
* **MPS AMP is deliberately unsupported.** The scaler is constructed disabled
  rather than omitted, so the interface is uniform, but `amp=True` on MPS is a
  no-op. MPS fp16 numerics were not verified.
* **`kd_box` needs a criterion.** Without one it is an exactly-zero term with a
  zero anchor count. That is visible in the logs but is not an error, by design:
  the box term is the one optional part of KD.
* **`assert_frozen` is 7.07 ms on `yolov8n`.** It is an epoch-boundary check, not
  a per-batch one. Calling it per step would cost more than the teacher forward.
* **The FN term cannot help an unreachable GT.** By design (§6). A camera whose
  objects never reach `pos_iou` needs data or anchor-config attention, and the
  `fn_unreachable` count is the signal, not a loss value.
* **Distillation requires identical label spaces.** A rebuilt head makes KD from a
  different-space teacher invalid; `build_student` says so rather than letting the
  run proceed.
* **`warmup_epochs=3.0` default vs short runs.** A run under 4 epochs must set it.
  Intentional, documented in §8.3.
