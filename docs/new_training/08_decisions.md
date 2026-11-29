# 08 — Decision Log

Every material technical decision, with alternatives and validation. New entries
are appended; nothing is deleted, including decisions later reversed (mark them
`SUPERSEDED`).

---

## D-001 — New top-level package `new_training/`, not a subpackage of `frigate_learn`

**Date:** 2026-11-26
**Context:** The pipeline must be independent of `frigate_learn.training` while
sharing generic utilities (config, metrics, label IO).
**Alternatives:**
1. `src/frigate_learn/new_training/` — shares the install namespace.
2. Top-level `new_training/` at the repo root.
3. A separate distribution/package.
**Chosen:** (2) top-level package.
**Reasoning:** A sibling package makes the independence structural rather than
conventional: `new_training` cannot accidentally import `frigate_learn.training`
without the import being obvious in review, and the import-linter test
(`tests/new_training_v2/compatibility/test_independence.py`) can assert it
mechanically. Option (1) would put new and old training code under the same
namespace and invite drift; option (3) adds packaging overhead with no benefit
for a single-repo pipeline.
**Tradeoffs:** `new_training` is not installed by `pip install -e .`, so the
test conftest and the CLI bridge must add the repo root to `sys.path`. Accepted:
it keeps `new_training` out of the distribution surface until it is proven.
**Affected:** whole package, `tests/new_training_v2/conftest.py`, CLI bridge.
**Validation:** `test_independence.py` asserts no `frigate_learn.training`
import appears anywhere under `new_training/`.

---

## D-002 — Ultralytics used as a library of primitives, never as a trainer

**Date:** 2026-11-26
**Context:** The task requires an independent lifecycle; ultralytics' own
`DetectionTrainer` would satisfy "works" but not "independent".
**Alternatives:**
1. Subclass `DetectionTrainer` and override the loss (what the old trainer does).
2. Own epoch loop + ultralytics primitives (model, dataset, native loss,
   validator, EMA, strip_optimizer).
3. Reimplement everything from scratch, including the detection loss.
**Chosen:** (2).
**Reasoning:** (1) is explicitly forbidden and also fragile across ultralytics
releases (the old code carries a verbatim copy of a loss body for exactly this
reason). (3) would mean re-deriving TAL assignment and DFL loss, which is both
risky and pointless: the native loss *is* the primary objective. (2) keeps the
verified, correct loss while owning optimizer/scheduler/checkpoint/loop, which
is where the actual requirements live (KD, L2-SP, resume, sampling).
**Tradeoffs:** We must replicate ultralytics' preprocessing (`img/255`, dtype,
device) and EMA semantics ourselves; both are small and explicitly verified.
**Affected:** `engine/trainer.py`, `models/*`, `losses/detection.py`.
**Validation:** the native loss is called through the installed
`v8DetectionLoss`, and an integration test trains a real yolov8n for one epoch.

---

## D-003 — Deployment checkpoints stay ultralytics-conventional; resume state is a sidecar

**Date:** 2026-11-26
**Context:** Full resume needs optimizer/scheduler/AMP/RNG/sampler state. The
existing consumers load `weights/best.pt` with `YOLO()` and the Hailo export path
converts it to ONNX.
**Alternatives:**
1. Add extra keys to `best.pt` (it would still load).
2. Sidecar `checkpoints/resume_state.pt` with `state_dict`s only.
3. Save resume state inside `last.pt` only.
**Chosen:** (2).
**Reasoning:** (1) works today but makes the deployment artifact carry training
machinery, and any future strict loader (or the Hailo export toolchain) sees a
non-conventional file. (3) loses the ability to resume after `last.pt` is
rotated or partially written, and mixes concerns. A sidecar keeps
`weights/best.pt` byte-conventional and makes "corrupt resume state" a
recoverable failure instead of a corrupt deployment artifact.
**Tradeoffs:** two files to keep in sync; the sidecar must be validated against
the deployment checkpoint (arch hash) to avoid resuming into the wrong weights.
**Affected:** `engine/checkpoint.py`, `engine/resume.py`.
**Validation:** consumer test loads `best.pt` with `YOLO()`; resume test asserts
bit-exact optimizer/scheduler/RNG restoration from the sidecar.

---

## D-004 — Device resolution is re-implemented, not imported from `training/device.py`

**Date:** 2026-11-26
**Context:** The legacy `resolve_device()` encodes real deployment knowledge
(MPS fallback env var, `auto` sentinel, benchmark exclusion).
**Alternatives:**
1. Import `frigate_learn.training.device.resolve_device`.
2. Re-implement the same policy in `new_training`.
**Chosen:** (2), re-implemented with identical semantics.
**Reasoning:** The independence rule forbids importing project-specific training
helpers. `training/device.py` is training-specific (its docstring explicitly
scopes it to training vs benchmark). The policy is ~40 lines and fully
documented, so re-implementation is cheap; behaviour parity is verified by a
table-driven test.
**Tradeoffs:** two copies of the same policy can drift. Mitigated by a parity
test asserting the same request -> same resolution for a matrix of probe states,
and by documenting the duplication in `09_known_issues.md` (KI-001).
**Affected:** `new_training/engine/device.py` (added to the engine row).
**Validation:** `test_device_parity.py` compares against the legacy resolver for
every documented request under simulated probe states.

---

## D-005 — `label_space=coco80` semantics preserved exactly

**Date:** 2026-11-26
**Context:** The deployment detector keeps an 80-class head with 72 frozen class
columns, so a fine-tune cannot destroy classes Frigate may still report.
**Alternatives:**
1. Compact head over configured classes only (`subset`).
2. Preserve the 80-class head with masked class loss.
**Chosen:** (2) as the default, matching `training.label_space`.
**Reasoning:** Changing the head size changes the checkpoint's `nc`, which
breaks `best.pt` compatibility with the running deployment and invalidates the
frozen-class protection. The new pipeline therefore supports both modes but
defaults to whatever the config says, and reproduces the masking semantics
*without* importing `training/masked.py`.
**Tradeoffs:** class-loss masking must be re-implemented; a mistake silently
trains frozen columns. Mitigated by a unit test asserting the masked columns
receive exactly zero gradient.
**Affected:** `models/model_factory.py`, `losses/detection.py`.
**Validation:** gradient test on a synthetic 4-class model with 2 masked columns.

---

## D-006 — Knowledge distillation operates on raw head tensors only

**Date:** 2026-11-26
**Context:** Ultralytics returns different structures in train vs eval mode
(dict vs `(pred, raw)` tuple), and post-NMS boxes are not differentiable.
**Alternatives:**
1. Distill from `model.predict()` outputs.
2. Distill from the raw head dict, with the teacher's head forced into train mode.
**Chosen:** (2).
**Reasoning:** (1) destroys gradient flow and mixes NMS into the objective. The
raw dict is the only representation where student and teacher are directly
comparable anchor-by-anchor.

The mechanism was probed, and the first explanation of *why* it is safe was
wrong, so the corrected version is recorded here (EXP-012). Setting
`head.training = True` while the body stays in eval mode does yield the raw dict.
The tempting justification — "the Detect head has no BatchNorm" — is **false**:
the 8.4.220 `Detect` head contains 12 `BatchNorm2d` modules (six in the box
branch `cv2`, six in the class branch `cv3`). It is safe for a different reason:
`head.training = True` is a plain attribute assignment, and `nn.Module` only
propagates a mode change through `train()`. Every child module — and therefore
every BN — stays in eval mode and keeps using its running statistics.
`num_batches_tracked` does not move.

Verified bit-identically on `yolov8n` at `imgsz=160`: the raw dict produced with
the head flag flipped is `torch.equal` to the dict embedded in the eval-mode
tuple (max abs difference 0.0 for both `boxes` and `scores`), and all 12 BN
modules remain in eval mode with unchanged counters.
**Tradeoffs:** teacher and student must share `imgsz` and anchor grid; asserted
explicitly rather than assumed. `models/teacher.py` re-checks the
"children stay in eval" property on every forward rather than trusting this
finding, because a future Ultralytics release could implement `Detect.forward`
differently.
**Affected:** `models/teacher.py`, `losses/distillation.py`.
**Validation:** identical student/teacher => KD loss < 1e-4; teacher grads are
all `None`; BN counters unchanged across a teacher forward (EXP-012).

---

## D-007 — "Objectness" distillation uses a documented proxy

**Date:** 2026-11-26
**Context:** The task specifies an objectness term, but the YOLOv8/v11 `Detect`
head has **no objectness channel** — `scores` is nc-wide class logits.
**Alternatives:**
1. Invent an objectness head (architecture change — forbidden).
2. Use `max_c sigmoid(z_c)` as the objectness proxy.
3. Use `1 - prod_c (1 - sigmoid(z_c))` ("probability that any class fires").
**Chosen:** (3), configurable.
**Reasoning:** (1) changes the architecture and breaks checkpoint compatibility.
(3) is the correct probabilistic reading of "does this anchor contain something",
is monotone in every class logit, saturates correctly for many classes, and is
numerically stable when computed in log space. (2) is simpler but ignores
multi-class evidence and saturates earlier.
**Tradeoffs:** it is a proxy, not a trained quantity; the docstring states this
and the term's weight is configurable and logged separately so its contribution
is auditable.
**Affected:** `losses/distillation.py`.
**Validation:** numerical stability test with extreme logits; KD≈0 test for
identical outputs.

---

## D-008 — FN auxiliary loss is disabled by default and skips unreachable GT

**Date:** 2026-11-26
**Context:** The task requires an optional FN-aware term that must not
double-count the native positive-target loss, and must not pretend a missing
candidate is a low-confidence one.
**Alternatives:**
1. Penalise all unmatched GT (double counts and is not computable pre-NMS).
2. Penalise only GT whose best anchor IoU is below the assignment floor but
   above a reachability floor (candidate exists, confidence suppressed).
3. Also penalise GT with no reachable anchor at all.
**Chosen:** (2), with (3) *counted and reported but not differentiated through*.
**Reasoning:** (1) is the trap the task explicitly warns about. (3) has no
gradient path (no anchor is close enough for the score to matter), so adding a
term there would be noise, not learning; recording the count keeps the
diagnostic honest.
**Tradeoffs:** the term can only act where a candidate exists; it is therefore
an auxiliary nudge, not a cure for missing capacity. Enabled only by experiment.
**Affected:** `losses/fn_auxiliary.py`.
**Validation:** gradient test; explicit test that an unreachable GT increments
the skipped counter and contributes 0 gradient.

---

## D-009 — Sampling weights separate camera frequency from class frequency

**Date:** 2026-11-26
**Context:** A camera-aware sampler can trivially create a camera↔class shortcut
(e.g. oversampling camera A because it is rare, where camera A only ever sees
cats).
**Alternatives:**
1. Weight by joint (camera, class) frequency.
2. Weight by camera frequency and class frequency independently, combined
   multiplicatively, with a hard per-camera share cap.
**Chosen:** (2).
**Reasoning:** (1) is precisely the shortcut: it boosts exactly the
camera-class pairs that are over-represented in the corpus, teaching "this
background implies this class". (2) corrects two independent biases and the cap
prevents any single camera from dominating. The proof obligation is documented
and tested: a sample's weight is a function of `count(camera)` and
`count(class)` only, never of `count(camera, class)`.
**Tradeoffs:** joint-rare pairs may still be under-sampled; the cap makes the
correction conservative, which is the right direction for generalization.
**Affected:** `data/sampler.py`.
**Validation:** determinism, cap enforcement, infeasible-cap error, and a
shortcut test asserting weights are invariant to the joint distribution.

---

## D-010 — Replay ratio defaults to 0, not 0.30

**Date:** 2026-11-26
**Context:** The brief suggests 70/30 adaptation/replay as a starting point, but
this deployment has no general replay dataset.
**Alternatives:**
1. Default 0.30 and fail without a replay dataset.
2. Default 0.30 and silently fall back to 100% adaptation data.
3. Default 0.0; 0.30 becomes the default *once a dataset is configured*.
**Chosen:** (3).
**Reasoning:** (1) makes the pipeline unusable out of the box. (2) is the
failure mode the task explicitly forbids — silent degradation of anti-forgetting
protection. (3) keeps the documented recommendation and makes its absence
explicit in the manifest and the log (`replay=disabled`).
**Tradeoffs:** operators who add a replay dataset get 0.30 by default without
asking; that is the documented recommended starting point.
**Affected:** `config.py`, `data/replay.py`, run manifest.
**Validation:** config test asserts ratio>0 without a dataset raises; manifest
records `replay_ratio` and `replay_enabled`.

---

## D-011 — Camera-in-all-splits is a warning, session overlap is an error

**Date:** 2026-11-26
**Context:** Training data is Frigate region crops. The same physical camera
legitimately appears in train and val: that is the deployment distribution, and
excluding it would make validation unrepresentative.
**Alternatives:**
1. Treat any camera overlap between splits as leakage (error).
2. Treat session (camera + time bucket) overlap as leakage (error); camera
   overlap as a warning.
**Chosen:** (2).
**Reasoning:** (1) would force camera-disjoint splits for every run, which
measures cross-camera generalization — a different question, already covered by
the explicit holdout mode. The real leakage risk is the same *session* (near-
duplicate frames minutes apart) landing in both splits, which inflates
validation. (2) targets exactly that while keeping validation representative.
**Tradeoffs:** near-duplicate leakage across sessions is not detected; the
project's phash dedup runs upstream at collection time and is the right layer
for that.
**Affected:** `data/split_validator.py`.
**Validation:** fixture with a shared session is flagged as an error; a shared
camera with distinct sessions yields only a warning.

---

## D-012 — Own `DataLoader`; `build_dataloader` is not used

**Date:** 2026-11-26
**Context:** `ultralytics.data.build.build_dataloader` accepts only `shuffle` or
a `DistributedSampler` — there is no injection point for a custom sampler.
**Alternatives:**
1. Patch/monkeypatch `build_dataloader`.
2. Build the `YOLODataset` with `build_yolo_dataset`, then wrap it in our own
   `torch.utils.data.DataLoader` with our sampler and ultralytics' `collate_fn`.
**Chosen:** (2).
**Reasoning:** (1) is fragile and global. (2) reuses the verified dataset and
collate (including letterboxing and label transforms) while keeping sampler
control. `YOLODataset.collate_fn` is a public static method.
**Tradeoffs:** we lose `InfiniteDataLoader`'s restart-on-exhaustion behaviour;
the trainer therefore iterates a finite loader and handles a short last batch.
**Affected:** `data/loader.py`, `engine/trainer.py`.
**Validation:** integration test loads a real dataset through the new loader and
asserts batch keys/shapes match what the native loss expects.

---

## D-013 — Validation uses `DetectionValidator`, not a hand-rolled mAP

**Date:** 2026-11-26
**Context:** The repo already has `evaluation/metrics.py`, but training-time
fitness must match what the deployment gate will later compare.
**Alternatives:**
1. Use `frigate_learn.evaluation.metrics.evaluate` for training fitness.
2. Use ultralytics `DetectionValidator`.
3. Both: validator for fitness, repo metrics for the acceptance report.
**Chosen:** (3).
**Reasoning:** (1) risks a fitness signal that disagrees with the ultralytics
numbers the operator sees in `results.csv` and the webapp. (2) alone would
ignore the repo's own FP accounting schema (which counts background false
positives differently). Using the validator for the training loop and the repo
metrics for the final report keeps both contracts intact and makes any
disagreement visible.
**Tradeoffs:** two metric implementations must be kept conceptually aligned;
documented in `09_known_issues.md` and checked by a parity test on the same
predictions.
**Affected:** `evaluation/validator.py`, `evaluation/comparison.py`.
**Validation:** parity test asserting both agree on mAP50 within tolerance for
identical inputs.

---

## D-014 — `results.csv` written by us, byte-compatible with ultralytics

**Date:** 2026-11-26
**Context:** The webapp reads `results.csv` and keys on `metrics/mAP50(B)`.
**Alternatives:**
1. Let ultralytics write it (impossible — we own the loop).
2. Emit the exact same header/column order ourselves.
**Chosen:** (2), with the header pinned as a constant and asserted in a test.
**Reasoning:** the consumer contract is the *file*, not the producer.
**Tradeoffs:** if a future ultralytics changes its header, ours will not follow
automatically. Acceptable: the consumer is our own webapp, and the pinned header
is the contract.
**Affected:** `engine/checkpoint.py` (`RESULTS_HEADER`), `logging/*`.
**Validation:** byte-identical header test.

---

## D-015 — Fitness formula matches ultralytics detection fitness

**Date:** 2026-11-26
**Context:** "Best" checkpoint selection must be defensible and comparable to
the legacy runs shown in the dashboard.
**Alternatives:**
1. mAP50 only.
2. ultralytics' detection fitness (weighted mAP50 + mAP50-95).
3. A recall-weighted custom fitness.
**Chosen:** (2).
**Reasoning:** (1) ignores localization quality, which matters for a crop
detector feeding Frigate's tracker. (3) would silently prefer recall and could
select a hallucinating model; the acceptance report handles the recall/precision
tradeoff explicitly instead of hiding it in checkpoint selection.
**Tradeoffs:** a model with better recall but slightly worse mAP50-95 may not be
selected; the comparison report surfaces it so a human can override.
**Affected:** `engine/state.py` (`FitnessTracker`).
**Validation:** unit test against the formula read from the installed
ultralytics source.

---

## D-016 — Candidate registry and device policy re-implemented, pinned by parity tests

**Date:** 2026-11-26
**Context:** The new pipeline needs the candidate name → weights mapping
(`yolov8n` → `yolov8n.pt`) and the training-device policy. Both live under
`frigate_learn/training/`, which the independence rule forbids importing.
**Alternatives:**
1. Import them from `frigate_learn.training` (forbidden).
2. Duplicate them and rely on review to keep them in sync.
3. Duplicate them and pin each duplicate to its original with a parity test.
**Chosen:** (3).
**Reasoning:** Both are small, stable *data/policy* surfaces rather than training
algorithms: a nine-entry dict and a ~40-line device policy. Duplication is
cheap; the real risk is drift, and a parity test converts that risk into a
failing build. This is the same treatment D-004 gives the device resolver.
**Tradeoffs:** when a candidate is added upstream, two places must change. The
parity test fails loudly with the missing name, so the change cannot be
forgotten silently.
**Affected:** `new_training/candidates.py`, `new_training/engine/device.py`,
`tests/new_training_v2/compatibility/test_candidate_parity.py`,
`tests/new_training_v2/compatibility/test_device_parity.py`.
**Validation:** `test_candidate_parity.py` compares both registries name-for-name
and weight-for-weight; `test_device_parity.py` compares 76 request × probe-state
combinations against the legacy resolver.

---

## D-017 — Test package named `tests/new_training_v2/`, with no nested `conftest.py`

**Date:** 2026-11-26
**Context:** pytest imports every `conftest.py` by module basename. A nested
`tests/new_training_v2/conftest.py` shadowed `tests/conftest.py`, and the existing
suite does `from conftest import make_config_file`, so collection of
`tests/test_cli.py` and `tests/test_config.py` broke.
**Alternatives:**
1. Keep the nested `conftest.py` and edit the existing tests to import by
   package path.
2. Keep the nested `conftest.py` and rename the root one.
3. Rename the directory and export fixtures from a normal module instead.
**Chosen:** (3) — `tests/new_training_v2/`, fixtures in
`tests/new_training_v2/plugin.py`, re-exported by the package `__init__.py`.
**Reasoning:** The mandate is additive-only: not modifying existing tests is part
of "do not modify existing files". Options (1) and (2) both edit the existing
suite to work around a naming collision introduced by the new code, which is
backwards. A normal module cannot shadow anything, because pytest never imports
it implicitly.
**Tradeoffs:** the directory name carries a `_v2` suffix that will look odd once
the pipeline is the default. Documented here so it is understood as a
compatibility workaround, not a versioning statement.
**Affected:** `tests/new_training_v2/**`.
**Validation:** the full suite collects and runs; `tests/test_cli.py` and
`tests/test_config.py` are untouched and pass.

---

## D-018 — A mitigation must be a failing test, not a sentence in a doc

**Context.** KI-007 stated that `coco80` class-loss masking was re-implemented
here and that "a gradient test asserts the masked columns receive exactly zero
gradient". Both statements were false. There was no mask and no test, and an
ordinary fine-tune leaked 5 053 of gradient into the 78 unconfigured columns
(EXP-015).

**Decision.** Any behaviour claimed in the docs must be backed by a test that
*fails* when the behaviour is removed. Where the behaviour protects against
silent damage — a frozen class space, a leakage refusal, a resume check — the
test must additionally assert the *unprotected* case produces the damage, because
a test that only checks the guarded path passes trivially when the guard is never
invoked.

**Why this is a decision and not a platitude.** The failure was not a coding
mistake; it was a documentation mistake that hid a coding omission. The
known-issues entry was written from the design intent, and once written it acted
as evidence that the work was done — it was cited in `MASTER_HANDOFF.md` as an
existing mitigation. A document that describes intent as fact is worse than no
document, because it stops the next person from looking.

**Consequences.**

* `test_mask_parity.py` carries both halves: bit-exact parity with the legacy
  implementation, and a leak test proving unmasked training *does* receive
  gradient on frozen columns. Removing the mask fails the second.
* Where a mitigation is proposed but not yet built, the doc says so in the same
  sentence — "planned", "not implemented", "unverified" — rather than describing
  the intended end state.
* The independent review (T-070) is explicitly tasked with checking doc-vs-code
  drift, which is the failure mode this decision addresses.

---

## D-019 — Class-space freezing is a property of the composite objective

**Context.** EXP-015 implemented and verified `coco80` class masking in the
detection loss: bit-identical to the legacy implementation, and proven to put
exactly zero gradient into frozen columns. A real epoch then moved those columns
anyway (`1.065e-03`), because the distillation term — enabled by default — has
two sub-terms with independent access to the same class axis: `kd_cls` softmaxes
over all `nc` columns and `kd_obj` sums `softplus` over all of them (EXP-016).

**Decision.** A frozen class space is enforced across *every* term that touches
the class axis, and it is verified on the deployed artifact rather than on any
single loss term.

**Consequences.**

* Every loss term that reads the class axis takes the mask: `NativeDetectionLoss`
  masks the BCE, `DistillationLoss._masked` masks `kd_cls` and `kd_obj`.
  `kd_box` needs none — box regression is class-agnostic.
* The acceptance test compares the trained `best.pt` against the pretrained
  weights per class row. A per-term gradient probe would have passed throughout
  EXP-016 while the shipped model degraded.
* Masking uses a large finite negative (`-1.0e4`), never `-inf`: `0 * -inf` inside
  `F.kl_div` yields `nan` and poisons the whole objective.
* A mask must be paired with a liveness assertion, so it cannot pass by
  accidentally disabling the term it masks.

---

## D-029 — Compare public entry points, not internal helpers

**Date:** 2026-11-27
**Context:** EXP-019 was a `* batch_size` missing from the masked detection loss.
The parity test did not see it, and could not have: it computed the legacy side
with `get_assigned_targets_and_loss(...)` and the new side with
`NativeDetectionLoss(...)`. Both are the *unscaled helper*, so a global scaling
error cancelled on both sides of the comparison.
**Alternatives:**
1. Keep comparing helpers, and add the batch-size factor as a review checklist
   item.
2. Compare the helpers *and* assert the public path equals the native public path
   for a case where masking is a no-op.
**Chosen:** (2), with the all-ones-mask invariant as the specific form.
**Reasoning:** A helper comparison inherits the helper's contract. When the defect
lives in the two lines *between* the helper and the caller — which is exactly where
it was — the comparison is structurally blind, no matter how many batch sizes it is
parametrised over. An all-ones mask has nothing to freeze, so it must reproduce the
native public `__call__` **bit-exactly**. That single invariant catches scaling,
gains, denominators and reductions at once, because there is no correct reason for
the masked path to differ when it has nothing to mask.
**Tradeoffs:** the invariant only constrains the no-op case; it says nothing about
whether the mask masks the *right* columns. That is covered separately by the leak
pair (masked gives `0.0`, unmasked must give `> 0`).
**Affected:** `tests/new_training_v2/compatibility/test_mask_parity.py`
(`TestAnAllOnesMaskIsABitExactNoOp`).
**Validation:** reverting `* batch_size` fails 6 tests; the reviewer's independent
probe reported the ratio as exactly `B`.

---

## D-030 — Record the effective value, not the parallel config field

**Date:** 2026-11-27
**Context:** EXP-021. `meta_from_config` recorded `new.optimizer.lr0` and
`new.seed`, while the trainer passes `config.lr0` to `build_optimizer` as an
explicit keyword and seeds from `config.seed`. Those are different fields with
different precedence, so the recorded value could be `None` while the run used
`0.01`, and a fifty-fold learning-rate change compared equal on resume.
**Alternatives:**
1. Record both fields and compare both.
2. Record the single value the trainer resolves, using the same precedence the
   trainer uses.
**Chosen:** (2).
**Reasoning:** (1) would let two knobs disagree with each other while both
"matched", and a resume check that passes on a pair of values one of which is
unused is not a check. What has to be guarded is *the number the run will
optimise with*. Recording it from the same precedence chain that produces it makes
disagreement impossible rather than merely detectable.
**Tradeoffs:** the record now describes a *run*, not a *file*. Reading the sidecar
no longer tells you what `new_training.optimizer.lr0` was — it tells you what the
optimiser used. That is the more useful fact and the one the check needs.
**Affected:** `new_training/engine/resume.py` (`_effective_seed`,
`_effective_optimizer_value`), `new_training/engine/trainer.py`
(`_current_behaviour`).
**Validation:** `lr0 0.01 -> 0.5`, `seed 11 -> 999`, `lrf` all refused;
`recovery/test_resume_integration.py` (17 tests) green, 6 of which fail on revert.

---

## D-031 — A "safe on resume" classification is a claim the code must satisfy

**Date:** 2026-11-27
**Context:** EXP-026. `epochs` was classified safe because "the scheduler has
already been stepped to the current epoch, so the remaining schedule is
unaffected". The implementation rebuilt the schedule from the new `epochs`, so
extending 50 → 100 tripled the LR at epoch 40.
**Alternatives:**
1. Reclassify `epochs` as unsafe — accurate, but makes extending a run impossible.
2. Make the implementation satisfy the documented claim: restore the recorded span
   into the scheduler before the first resumed epoch.
**Chosen:** (2).
**Reasoning:** Extending a stalled run is a normal and desirable operation, and
"you cannot continue past your original budget without a 3× learning-rate jolt" is
a bad product. The documentation was describing the *right* behaviour; the
implementation was wrong. When those two disagree it is tempting to downgrade the
document, but here the document was correct about what an operator needs.
**Tradeoffs:** the schedule span and the loop bound now come from different
sources on resume (recorded and current respectively). That is deliberate and
logged as `resume_schedule`, but it is a second thing to keep straight.
**Affected:** `new_training/engine/trainer.py` (`_restore_schedule_span`,
`_rescaled_schedule`), `new_training/engine/resume.py` (`SAFE_KEYS["epochs"]`).
**Validation:** real 8 → 16 resume uses `1e-05` (the original curve); without the
restore it uses `0.0005875`, a 59× jump.

---

## D-032 — A trailing partial accumulation group divides by its own size

**Date:** 2026-11-27
**Context:** EXP-023. Every batch was divided by the constant `grad_accum`, so the
last group of an epoch — `[3, 1]` for 4 batches and `grad_accum=3` — was `1/3` of
a true mean in its final step.
**Alternatives:**
1. Drop the trailing partial group (always clean, at the cost of discarding up to
   `accum-1` batches of data every epoch).
2. Divide each batch by its own group's size, computing the size when the group
   starts.
**Chosen:** (2).
**Reasoning:** (1) silently discards data proportional to `accum`, which is worse
the more accumulation you use — exactly backwards. (2) keeps every batch and makes
the mean exact, at the cost of the divisor varying within an epoch.
**Tradeoffs:** the divisor is a per-batch quantity now, not a constant, so it must
be computed in the loop rather than passed once. Getting it wrong is subtle: my
first attempt used `per_epoch - batches`, which shrinks mid-group and produced
`[3, 3, 2, 1]`. The test caught it because it asserts the whole sequence.
**Affected:** `new_training/engine/trainer.py` (`_loop`, `_step`).
**Validation:** `test_grad_accum_divisor.py`, including a real `Trainer._loop`
driven with a stub loader that records every divisor; restoring the constant fails.

---

## D-033 — A conditionally-skipped test is a test that does not exist

**Date:** 2026-11-27
**Context:** EXP-024. Eight FN-auxiliary tests guarded on
`if fg_mask.sum() > 0: pytest.skip(...)` with a fixture that always triggered the
skip. D-008 had zero executed coverage for its entire life, and the eight skips
were counted in the suite total so a green run looked like evidence.
**Alternatives:**
1. Keep the skip as a safety hatch for flaky premises.
2. Convert the guard to an assertion and choose a fixture that provably constructs
   the case.
**Chosen:** (2).
**Reasoning:** A skip is indistinguishable from a pass in every summary anyone
reads. If the fixture cannot reliably build the case the test claims to cover, that
is a defect in the test, and failing loudly is the only way it gets fixed. The
`0.01` box at `IMGSZ=128` leaves `fg_mask=0` deterministically, so there is no
flakiness to accommodate.
**Tradeoffs:** the tests are now coupled to a specific fixture geometry. If TAL's
assignment changes enough that a 1% box becomes assignable, these fail rather than
skip — which is the intended outcome, because at that point the test premise needs
re-examination.
**Affected:** `tests/new_training_v2/unit/test_fn_auxiliary.py` (`_fixed_input`,
`UNREACHABLE_SIZE`, `ELIGIBLE_IOU`).
**Validation:** 20 tests, 0 skips; forcing `counts.eligible += 0` fails 3.

The change immediately surfaced a contradiction: one test asserted that `weight`
doubles `compute()`'s return, which would double-apply it against `CompositeLoss`.
It had asserted the opposite of the documented contract for its whole life, and
nobody noticed, because it never ran.

---

## D-034 — Resume span policy is keyed on completion, not on the requested budget

**Date:** 2026-11-27
**Context:** EXP-026 and EXP-029. `epochs` was classified safe on the claim that
extending training "continues the same trajectory". Making that true required a
decision about which span the schedule should have, and the two operations that
look alike need opposite answers: finishing an interrupted run must keep the
recorded curve, while extending a completed one cannot, because that curve has
already reached `lrf`.
**Alternatives:**
1. Always keep the recorded span. Correct for a continuation; pins every added
   epoch of an extension at `lrf` (measured: epochs 2 and 3 both at `1e-05`).
2. Always rescale to the requested span. Correct for an extension; rewrites epochs
   the interrupted run had already planned.
3. Key on whether the checkpoint completed its recorded budget.
**Chosen:** (3).
**Reasoning:** The two cases differ in something the payload knows — the resume
epoch versus the recorded budget — rather than in what the operator asked for. Keying
on `requested > recorded` looks equivalent and is not: an interrupted 8-epoch run
resumed with a 12-epoch budget is both a continuation *and* an extension, and the
first seven epochs still belong to the original plan. Whichever case is not chosen
is logged with the LR it would have had, so the decision is auditable rather than
implicit.
**Tradeoffs:** two rules instead of one, and the loop bound now comes from the
current config while the span may come from the record. Both are logged in a
`resume_schedule` event carrying `completed`, both spans and `lr_before`/`lr_after`.
**Affected:** `new_training/engine/trainer.py` (`_restore_schedule_span`),
`new_training/engine/resume.py` (`SAFE_KEYS["epochs"]`).
**Validation:** 20 tests in `recovery/test_resume_integration.py`; each branch
reverted separately fails its own test, and deleting the `lrf`-tail warning fails a
third.

---

## D-035 — Record the requested knob and the derived value separately

**Date:** 2026-11-27
**Context:** EXP-030. `warmup_epochs` is clamped to `(epochs - 1) / 2` (D-024), so
the value the run uses depends on the budget. Recording only the configured value
meant the trainer rebuilt a continuation's warmup from the *new* clamp and rewrote
already-planned epochs. Recording only the clamped value meant an ordinary budget
extension presented as an operator changing warmup, and resume refused.
**Alternatives:**
1. Record the configured value only, and derive the clamp at restore time.
2. Record the clamped value only, and compare it.
3. Record both: the requested value as the compared knob, the effective value under
   `meta.derived` for rebuilding.
**Chosen:** (3).
**Reasoning:** They answer different questions. "Did the operator change this
knob?" is about the requested value, which is stable across a budget change. "What
curve was this checkpoint trained on?" is about the effective value, which is not.
Comparing the derived value would make `epochs` unusable as a safe knob, since the
derived value *must* change when `epochs` does — a check that refuses a documented
safe change is a check on the wrong quantity, and the temptation then is to widen
the exception rather than fix the record.
**Tradeoffs:** `meta.derived` is a second block to keep in step with `behaviour`,
and it is deliberately excluded from `BEHAVIOUR_KEYS` so it is never compared.
**Affected:** `new_training/engine/resume.py` (`_requested_warmup_epochs`,
`_effective_warmup_epochs`, `meta_from_config`), `new_training/engine/trainer.py`
(`_effective_warmup`, `_rescaled_schedule`).
**Validation:** reverting to the clamped value as the knob fails three tests;
rebuilding with the current warmup fails the continuation test.

---

## D-036 — Reports are produced by a producer + renderer pair, not by the report modules

**Context:** `camera_metrics`/`false_negatives` are pure functions over a
`(detections, ground_truth)` pairing, and nothing in the pipeline produced that
pairing. The validator returns aggregates; `candidates_from_raw` returns pre-NMS
while the report modules default to post-NMS and refuse a mixed population.
**Alternatives:**
1. Teach `camera_metrics` to call the model itself.
2. Extend `validate()` to also return per-image detections.
3. A separate producer (`evaluation/predictions.py`) plus a renderer/persistence
   layer (`evaluation/reports.py`), with the report modules unchanged.
**Chosen:** (3).
**Reasoning:** (1) turns a pure function into a torch-dependent one and destroys
its testability. (2) changes the contract of the one module every other caller
depends on, to serve a caller it does not know about. (3) keeps the arithmetic
pure and puts the only inference call in one place, so "what population was
measured" has a single definition.
**Tradeoffs:** three hops (producer → `measure` → `write_evaluation`) instead of
one, and the producer must get the coordinate frame exactly right — which is
where EXP-034.1 lived.
**Affected:** `evaluation/predictions.py`, `evaluation/reports.py`,
`engine/trainer.py`, `engine/pipeline.py`.
**Validation:** `tests/new_training_v2/unit/test_eval_reports.py` builds the
population by hand, so a perfect detector is expressible and the producer's
arithmetic is checked exactly.

---

## D-037 — A comparison needs an absolute floor, not only delta floors

**Context:** `ComparisonPolicy` compared `candidate - baseline` against floors.
A student scoring `recall 0.0` against a baseline scoring `recall 0.0` met every
floor and was **accepted** (EXP-034.3). Reachable by any operator who stops a
run early, since a one-epoch model on four images genuinely scores zero.
**Alternatives:**
1. Reject only on negative deltas, and document the gap.
2. Treat an all-zero measurement as `incomparable`.
3. Add absolute floors on the candidate's own `recall` and `map50`.
**Chosen:** (3).
**Reasoning:** (2) confuses "not measured" with "measured as zero" — the first
is a missing measurement, the second is a real (bad) result, and collapsing them
would let a broken run report as "could not compare" instead of "rejected". (1)
certifies exactly the candidate no operator would deploy.
**Tradeoffs:** two more policy fields, and a deliberately tiny dataset with a
legitimately low score is now rejected rather than accepted. That is the correct
direction: an operator who wants to accept a low absolute score should say so
explicitly.
**Affected:** `new_training/evaluation/comparison.py` (`ComparisonPolicy`,
`compare_evaluations`).
**Validation:** removing the floors makes
`test_a_candidate_that_detects_nothing_is_never_accepted` fail with `accept`.

---

## D-038 — A holdout camera is removed from *training*, and the manifest records it

**Context:** `--holdout-cameras` was stored on the trainer and never used, and
the first wiring only changed which samples were *scored*. The model had already
trained on that camera, so the report's claim ("generalization to an unseen
camera") was false. `materialize_holdout` also copies images and labels but no
camera metadata, so re-indexing the copy put every sample under `unknown`.
**Alternatives:**
1. Keep training on everything and label the report "evaluated on a held-out
   split" (which is just the val split).
2. Materialise the holdout dataset, then train on it.
3. Filter the sample set before the loaders are built, and evaluate
   `selection.evaluation` directly.
**Chosen:** (3).
**Reasoning:** (1) is the `split` mode under a misleading name. (2) would work
but makes the *training* dataset a derived artifact, so a resume would have to
reproduce the materialisation byte-for-byte. (3) keeps one sample set, one
signature, and an auditable exclusion in `manifest.json`.
**Tradeoffs:** the training sample set is no longer literally the dataset on
disk, so the dataset signature records the filtered content. That is correct —
the run trained on fewer samples and the signature should say so — but it means
a resume must be given the same `--holdout-cameras`.
**Affected:** `new_training/engine/trainer.py` (`_apply_holdout`,
`_clone_sample_set`, `_write_holdout_reports`).
**Validation:** `test_holdout_excludes_the_camera_from_training` asserts the
manifest exclusion and that the held-out camera has a measured recall.

---

## D-039 — a dataset with session-leaked splits is refused, not silently re-split

**Context:** EXP-036. The first real attempt to train on the main checkout's
`v022` (11,036 images) failed at the split validator:

```console
ERROR training failed reason=ValueError: split validation failed
  (duplicate_content, session_leak): 1 group(s) of identical images appear in
  more than one split; ... session 'back@82891' has samples in train and in
  ['test', 'val']; ...
```

The legacy builder assigns each sample independently from a hash of its
`sample_id` (`frigate_learn.dataset.splits.assign_split`), so crops of one
Frigate event land on both sides of a split. `v022` has **259 of 512 sessions
spanning more than one split**.

**Alternatives:**
1. Downgrade `session_leak` to a warning so the run proceeds.
2. Add a "trust the dataset" flag that skips validation.
3. Rebuild the dataset version with session-grouped splits and train on that.

**Chosen:** (3), via `tools/session_resplit.py`, which writes a new version
(`v022s`) and never mutates its input.
**Reasoning:** (1) and (2) both mean measuring memorisation and calling it
generalisation. The validator is doing the job it exists for. The fix belongs in
the data, not in the check.
**Tradeoffs:** the resplit changes the split composition, so numbers on `v022s`
are not directly comparable with the legacy `v022` `results.csv`. Sessions are
grouped whole, so exact 80/10/10 is not achievable — the assignment is greedy on
the largest remaining deficit, which produced 9609/826/601 on `v022`.
**Affected:** `tools/session_resplit.py`.
**Validation:** the validator reports `ok=True`, `0` errors, `0` sessions
spanning more than one split. Negative (background) samples are pinned to
`train`, because the builder emits them train-only and the validator rejects
them elsewhere.

**Measured consequence — a clean split is not a clean baseline.** Removing
session leakage makes a *measurement* trustworthy; it does not make a legacy
checkpoint a valid *reference*, because the resplit draws from the same image
pool the checkpoint trained on. Measured overlap: **660 of `v022s`'s 826 val
images (79.9%) are in `v022`'s train split.** The legacy checkpoint's
`mAP50 0.9188` on `v022s` val is therefore a train-set number.

The valid reference is the model that saw none of these images: the original
`yolov8s.pt` scores **`mAP50 0.5742 / mAP50-95 0.4383 / P 0.6498 / R 0.6491`**
on `v022s` val. That is the bar, and the bar KD is meant to protect.

---

## D-039b — KD is a forgetting penalty against the original YOLO, so the teacher is the original YOLO

**Context:** a run was launched with the teacher pointed at the legacy `v022`
checkpoint (mAP50 0.9188 on this split) on the reasoning that a *stronger*
teacher transfers more knowledge. That reasoning is wrong for this project and
the change was reverted after 12 epochs.

**The goal, stated plainly:** train an out-of-the-box YOLO iteration on the
dataset we collected and audited, so the model fits our data distribution
*without losing the original YOLO's capability* — with KD as the penalty that
enforces the second half. KD here is not knowledge transfer from a better model.
It is an **elastic anchor in function space**: as the student drifts towards our
distribution, the KL term pulls its raw outputs back towards what the pretrained
model would have said.

**Why the original weights are the correct teacher and a better model is not:**

| teacher | what KD does |
|---|---|
| original `yolov8s.pt` | penalises drift from pretrained behaviour — exactly "don't forget" |
| legacy `v022` best.pt | pulls the student towards a model *already overfitted to this same dataset* |

The second case destroys the property the term exists for. A teacher that has
already forgotten the original distribution cannot penalise forgetting it; it
rewards the student for converging on our data faster, which the detection loss
is already doing. It also collapses the "original-vs-student" comparison the
reports exist to make, because the reference would no longer be the original.

**Why the teacher being the student's own initialisation is not a defect.**
At step 1 the two forwards are identical and `kd_total` is exactly `0.0` — that
is the invariant the KD tests assert. The term is *supposed* to be zero while the
student is still the original, and to grow only as it drifts. A KD term that is
large from step 1 would mean the anchor is pulling against nothing.

**Relationship to L2-SP.** Both anchor to the pretrained init, in different
spaces: L2-SP constrains *parameters*, KD constrains *outputs on our data*. They
are complementary, not redundant — L2-SP covers parameters our data never
exercises, KD covers behaviour our data does exercise. Both are on by default.

**Consequence for the class mask.** The head is `coco80` with 8 of 80 classes
trainable. The 72 unconfigured columns are frozen by the loss mask, so they stay
bit-identical to pretrained and KD over them would be a no-op; the KD class term
masks them to `-1e4` for the same reason the detection loss does (D-028). The
"original capability" that KD defends is therefore the 8 configured classes —
the only ones this deployment predicts.

**Do not change the teacher to a previous run's checkpoint.** If a stronger
reference is ever wanted for comparison, that is the `original-vs-student`
report, not the teacher slot.
**Affected:** `config_v2.yaml` (`new_training.distillation.teacher: yolov8s`).
**Validation:** `kd_total == 0.0` at the first step of an untrained-student run,
and `config_resolved.yaml` records `teacher: yolov8s`.

---

## D-040 — `auto` resolves to AdamW, which is *not* what the legacy baseline ran

**Context:** the legacy `v022` run used `optimizer: auto, lr0: 0.01`. Reading
`BaseTrainer.build_optimizer` shows what that means in Ultralytics 8.4.220:

```python
name, lr, momentum = ("MuSGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9)
```

`iterations = 30,000 > 10,000`, so the legacy baseline trained with **MuSGD** at
`lr0=0.01`. The new pipeline's `auto` resolves to **AdamW** (D-002's own
choice), and Ultralytics' own AdamW fit for 8 classes is
`0.002 * 5 / (4 + 8) = 0.00083`. So "reproduce the legacy run's settings" and
"run AdamW at 0.01" are not the same thing, and the latter is ~12x the rate
Ultralytics would pick for this optimizer.

**Alternatives:**
1. Add MuSGD to `VALID_OPTIMIZERS` and default `auto` to it, matching legacy.
2. Keep `auto -> AdamW` and carry the legacy `lr0=0.01` across.
3. Keep `auto -> AdamW` and use the pipeline's own default (`DEFAULT_LR0`).

**Chosen:** (3) for the production run; (1) is left open as a follow-up.
**Reasoning:** (2) is the dangerous one — it silently transplants a rate tuned
for a different optimizer. AdamW at `1e-3` is the pipeline's documented default
and is stable on the small datasets where the legacy default diverged (EXP-033).
Matching the legacy *optimizer* is a larger change than a config edit and should
be its own decision with its own experiment, not smuggled in to make one run's
number comparable.
**Tradeoffs:** the new run is not a like-for-like replacement for the legacy
`v022` baseline. Any comparison must say which optimizer each side used.
**Affected:** `config_v2.yaml` (`new_training.optimizer.lr0: 0.001`).
**Validation:** `build_optimizer` logs `name=adamw lr0=0.001`; the probe run
records the resolved value in `args.yaml` (KI-023).

---

## D-041 — the production run is not a like-for-like replacement for the legacy baseline

**Context:** EXP-036. Three differences separate the new run from the legacy
`yolov8s-v022` run whose `results.csv` reports `mAP50 0.8539`:

| | legacy `v022` | new `v022s` |
|---|---|---|
| splits | session-leaked (259/512 sessions) | session-grouped, 0 leaks |
| optimizer | MuSGD (Ultralytics `auto`) | AdamW (`auto` → AdamW, D-002) |
| base LR | `0.01` | `0.001` |
| loss | native detection only | `L_det + λ_KD L_KD + λ_SP L_SP` |
| teacher | — | **original `yolov8s.pt`** (pretrained COCO) |
| reference to beat | original `yolov8s.pt`, mAP50 **0.5742** on `v022s` val |

**Chosen:** run it anyway, and state the differences wherever the two numbers are
compared.
**Reasoning:** the goal is a *workable* model, not a controlled A/B of the legacy
trainer. But a number without its provenance is worse than no number, and the
optimizer difference alone (MuSGD vs AdamW) makes a raw `mAP50` comparison
meaningless.
**Tradeoffs:** establishing whether the new objective actually helps requires a
matched control — same splits, same optimizer, same LR, KD off. That is a
separate run, not a by-product of this one.
**Affected:** `docs/new_training/07_experiment_log.md` (EXP-036).
**Validation:** both runs' `args.yaml` and `config_resolved.yaml` are on disk and
record the differing settings.

---

## D-042 — a class is trained only by the samples that contain it

**Context:** KI-026. `bicycle` had zero training instances and collapsed to the
neutral logit (`0.0000`, sigmoid `0.5000`, zero detections at any threshold),
while the original emitted 522. KD and L2-SP both failed to hold it.

**The mechanism, stated precisely.** The classification term is BCE over
`(batch, anchors, nc)` against a target that is zero for every class absent from
the image. On a bicycle-free image, all 2 100 anchors carry a "bicycle: 0" target.
For a class that appears nowhere in the dataset, *that is the only signal the
column ever receives* — an unbounded push towards the neutral point, from every
image, forever. The model is not failing to learn bicycles; it is being taught,
with full supervision and overwhelming weight, that bicycles are never present.

**Alternatives considered:**

1. **Increase `kd_cls_weight`** so the teacher outvotes the negatives.
2. **Freeze unsupported columns** (extend the mask to them).
3. **Restrict each sample's class gradient to the classes it contains.**

**Chosen: (3)**, exposed as `new_training.class_support.positive_only`, default
off.

**Reasoning:** (1) is a fight the primary term should win by design (D-002) and
measurably cannot — KD's gradient is 0.41x native and its class term is itself
masked to the same columns. Turning it up enough to hold a dead column would
distort the classes that are working. (2) is strictly weaker than (3): freezing
`bicycle` makes it *never* predictable, while (3) leaves the column untouched by
negatives and still learns it the moment a bicycle appears in the data — the
column starts at the pretrained value and stays there until there is something
to learn from. That is the difference between "cannot detect bicycles" and
"detects bicycles exactly as well as the original, and improves when you give it
data."

**What (3) does and does not claim.** It does not make a class learnable without
data — nothing can. It removes the *false* supervision that destroys it. The
backbone still drifts, so a dead column's logit is no longer guaranteed
bit-identical to pretrained; it is merely no longer actively driven to zero.
Whether the drift alone is enough to lose the class is an empirical question,
answered by the probe in EXP-037 rather than assumed here.

**Tradeoffs:** the class term's denominator now varies per sample, so its
reported magnitude is not directly comparable to a `positive_only: false` run.
Background-only images (mined negatives) contribute no class gradient at all,
which weakens their intended effect — they exist to teach "nothing here", and
that is exactly the signal this disables. Off by default for that reason: it is
the right setting when the class set is wider than the data, and the wrong one
when the data covers every configured class and background negatives are doing
real work.

**Affected:** `new_training/losses/class_space.py`
(`mask_cls_loss_supported`), `new_training/losses/detection.py`
(`positive_only`, `sample_support`), `new_training/config.py`
(`ClassSupportConfig`), `new_training/engine/trainer.py`
(`_report_class_support`).

**Validation:** `tests/new_training_v2/unit/test_class_support.py` (13 tests,
including "a column absent from every sample receives no gradient" and its
control), plus `TestPositiveOnlyIsAnOptInThatChangesNothingByDefault` pinning
`torch.equal` parity when the flag is off.

---

## D-043 — retention is a whole-network problem; calibrate L2-SP, do not chase the class term

**Status:** final. Supersedes an earlier draft of this entry that recommended
excluding unsupported classes as a retention guarantee. That recommendation was
**refuted by measurement** (see KI-027 corrected).

**What was measured on the real 50-epoch `v022s` run**, all 826 val images,
`conf >= 0.25`: only 3 classes retained (`person`, `car`, `cat`). **25 lost.**
Most of the lost classes were **frozen by the class mask** — `fire hydrant`
(111 firing images → 0), `suitcase` (23 → 0), `potted plant` (25 → 0), `boat`
(28 → 0) — and their output rows verifiably did not move (`boat` row drift
exactly `0.000000e+00`).

**Therefore the class mask is not a retention mechanism.** Freezing a column
preserves the row; it does not preserve the features the row reads. Once
`model.0-21` and the `cv3` shared convs drift, a frozen row is a fixed projection
of a feature space that no longer exists.

**Component ablation** (restore one group to pretrained, re-measure, 250 images):

* class rows `cv3.*.2` alone → no class revived
* `cv3` convs alone → nothing revived
* `cv3` BatchNorm alone → every class "revived", including `refrigerator` firing
  on 225/250 images where the original fires on 1 (saturation, not recovery)
* whole upstream `model.0-21` → `person` 80, `car` 17, all rare classes still 0

No single group restores retention. The failure is distributed.

**Decision.** Stop treating this as a class-term problem and calibrate the term
that actually exists for it:

1. **`l2_sp.weight` default is `100x` too weak.** Measured L2-SP value at the end
   of the real run: `1.21` at `1e-4` (the default used in production) against a
   native detection gradient norm of `172.96` — `0.7%` of the objective. Use
   `1e-2` for retention-critical runs (`120` vs `173`).
2. **`l2_sp.include`/`exclude` are now reachable from YAML**, so the anchor can be
   narrowed to the backbone rather than diluting across the head that must adapt.
3. **Data remains the only thing that makes a class learnable.** KD cannot
   transfer a class the teacher does not predict (`bicycle`: 6 of 600 training
   crops; `dog`, `cat`: 0 of 600).

**Rejected:** raising KD weight (measured: `kd_cls=3.0` collapsed `person` to
`0.0036`); freezing all BatchNorm (measured: `person` → `0.0000`); excluding
unsupported classes as a retention guarantee (measured: `bicycle` still `0.0000`
in every variant).

**Caveat on the synthetic probes.** The 150-200 step probes that ranked
interventions degraded `car` in every variant, so they are not faithful
reproductions of the pipeline and were not used to select a setting. Every number
cited above comes from the finished checkpoint or the shipped loss code.

**Affected:** `new_training/config.py` (`L2SpConfig.include`/`exclude`, regex
validation), `new_training/losses/composite.py` (forwards the selection),
`new_training/engine/trainer.py` (`_report_class_support`,
`_teacher_silent_classes`).

**Validation:** `tests/new_training_v2/unit/test_class_support.py` (17 tests),
`tests/new_training_v2/unit/test_l2_sp_selection.py` (10 tests),
`TestPositiveOnlyIsAnOptInThatChangesNothingByDefault` (`torch.equal` parity when
the flag is off). Suite: **1070 passed**.

---

## D-044 — retention is enforced by freezing the trunk, not by a loss weight

**Decision.** `new_training.class_support.trunk: frozen` freezes every parameter
outside the per-class projection rows (`cv3.<level>.2.{weight,bias}`), pins
`BatchNorm.momentum = 0.0` on the whole network, and holds those modules in `eval()`
after each `model.train()`. Default is `train`, so existing configs are unchanged.

**Why a freeze rather than a penalty.** Every scalar lever was measured and refuted:

| lever | measurement | outcome |
|---|---|---|
| `positive_only` | class-projection gradient exactly `0.000000e+00` | class still died |
| class mask | `boat` row drift exactly `0.0` | class still died |
| `kd_cls = 3.0` | collapsed `person` to `0.0036` | worse |
| `l2_sp 1e-2` + backbone-only | 26x stronger anchor (`5.21` vs `0.199`) | identical 25 losses |
| restore rows / convs / upstream | component ablation | revived nothing |
| restore `cv3` BatchNorm only | `refrigerator` on 225/250 where original fires on 1 | saturation artifact |

The reason a weight cannot work: it trades against the detection loss on every
step and the detection loss wins on the ~96% of anchors that are background. A
freeze does not trade — it removes the parameter from the optimisation entirely.

**Consequence for what the student can learn.** With the trunk frozen, the only
learnable parameters are the class rows, so the model can re-weight which pretrained
features vote for which class but cannot invent new features. That is the correct
trade for a small, biased, crop-domain dataset: it cannot relearn detection, and it
does not need to.

**Consequence for `classes`.** A configured class with **zero training samples must
be removed from `classes`**, not merely left unrepresented. It stays trainable
otherwise, receives only "not this class" gradient, and collapses (measured:
`bicycle` 23→0, `bus` 11→0, `truck` 223→0). Removing it freezes the column and the
class survives intact. `positive_only: true` also keeps the class alive but lets the
row drift *upward* unchecked (`bus` 11→172, `dog` 28→214 firing images), which is
worse than losing it for an NVR — so the recommendation is to fix `classes`, not to
enable `positive_only`.

**Evidence.** EXP-038, KI-030. 1 epoch / 826 val images: 0 of 28 classes lost with
`trunk: frozen`, versus 25 of 28 lost with a trainable trunk.

---

## D-045 — `classes` must contain only classes the training split supports

**Decision.** A configured class with zero training samples is an operator error, not
a supported configuration. The launch diagnostic already names them; this record
makes the consequence explicit and forbids the workaround.

**Measured consequence of getting it wrong.** With `trunk: frozen` and all 8 classes
configured (4 of them at zero support), 1 epoch produced `mAP50-95 0.2727` and lost
`bicycle` (23→0), `motorcycle` (9→0), `bus` (11→0), `truck` (223→0), `dog` (28→3).
The same policy with `classes: [person, car, cat]` produced `0.4803` and lost nothing.

**Why the class cannot simply be left trainable.** With no positive anywhere, the
classification term only ever pushes its logit down. `positive_only: true` removes
that gradient and keeps the class alive, but the row then drifts *upward* with
nothing to bound it — measured `bus` 11→172, `dog` 28→214 firing images on the same
826 val images. For an NVR, a class that fires on 15x too many images is worse than
one that fires on none, because it produces alerts a human must dismiss.

**Therefore:** removing the class from `classes` is the correct action. It freezes
the column, and the class survives exactly (`bicycle` 23→23, `bus` 11→11,
`truck` 223→221). If the class matters operationally, collect training data for it
first; there is no configuration that substitutes for samples.

---

## D-046 — mosaic is off by default, and `close_mosaic` is a schedule the loader owns

**Decision.** `DEFAULT_MOSAIC = 0.0` in `new_training/data/loader.py`. Mosaic is
opt-in via `training.augment.mosaic`. When it is on, `close_mosaic` is executed as
a real epoch-indexed schedule by `MosaicSchedule`/`LoaderBundle.set_epoch`, and the
effective value is recorded in `events.jsonl` and `LoaderReport.sampling`.

**Why off by default.** Mosaic pastes four images into one. Frigate's detector is
handed a single cropped region at inference, and this repository's training-domain
invariant is that training input matches inference 100%. A default of `1.0`
inherited from ultralytics silently violates that invariant on every run. A
default that contradicts the deployment's own contract is not a safe default, even
when it is the upstream one.

**Why the schedule belongs to the loader, not to ultralytics.** This pipeline
owns its `DataLoader` construction and does not call `BaseTrainer`, so
`_close_dataloader_mosaic` never runs. Ultralytics' `close_mosaic` is therefore
inert here by construction; passing the key through and assuming it works is what
produced KI-031. The loader is the only layer that can rebuild the transforms, so
it is the layer that owns the schedule.

**Why `persistent_workers` follows the schedule.** A worker process holds a fork
of the dataset. Rebuilding `dataset.transforms` in the main process does not reach
it. Leaving persistent workers on would make the schedule silently ineffective at
exactly the moment it matters, which is the KI-031 failure mode one layer down.

**Cost.** Mosaic is a strong augmentation for a small dataset, and turning it off
may reduce the effective variety seen per epoch. That is a real trade, and it is
the right side of it: the pipeline's stated constraint is input-distribution
fidelity, and augmentation that changes the input distribution is in tension with
it. If mosaic turns out to help on `v022s`, it can be enabled explicitly with
`mosaic: 1.0` and the schedule will still close it correctly.

**This changes behaviour for every existing config.** A config that never mentions
`mosaic` — including both production configs — used to run with mosaic at `1.0`
and now runs with it at `0.0`. That is deliberate and it is a real change, not a
default nobody will notice: for `v022s` it removes the one augmentation that most
alters the input distribution. It is recorded here, asserted in
`test_a_config_silent_about_mosaic_gets_it_off`, and must be stated in any release
note rather than discovered by a metric moving.

## D-047 — The optimizer is configured from the resolved config, explicitly

`training.augment.weight_decay` resolved, was written into
`config_resolved.yaml`, and was never read by `build_optimizer`, which fell back
to `DEFAULT_WEIGHT_DECAY = 5e-4`. Every run trained at half its documented weight
decay. `build_optimizer` is now passed `self.config.augment.get("weight_decay")`
explicitly.

This is the third instance of one defect shape (KI-030, KI-031, KI-032): a value
that survives parsing and resolution and then stops. The shape is not accidental
— `filter_augment` deliberately carries keys that the *loader* consumes rather
than ultralytics, so "it resolved" and "it was applied" are genuinely different
questions in this pipeline.

**Rule.** A config key is not implemented because it appears in
`config_resolved.yaml`. It is implemented when a test fails if the consumer stops
reading it. Every key in `training.augment` and `new_training.*` was audited
against the source for this change; all are now consumed.

**Weight decay is `training.augment.weight_decay`, not
`new_training.optimizer.weight_decay`.** The latter exists and is `None` by
default; `build_optimizer` prefers it when set, otherwise the augment value,
otherwise `DEFAULT_WEIGHT_DECAY`. The legacy key is the one the configs set.
