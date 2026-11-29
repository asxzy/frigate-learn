# 04 — Evaluation and Diagnostics

Status: **COMPLETE (T-030)**
Owner: Subagent E (evaluation and diagnostics)
Date: 2026-11-27
Implements: `new_training/evaluation/{__init__,validator,gt_matching,camera_metrics,false_negatives,comparison,holdout}.py`
Tests: `tests/new_training_v2/unit/test_eval_{gt_matching,camera_metrics,false_negatives,comparison,holdout}.py`,
`tests/new_training_v2/integration/test_eval_validator.py`,
`tests/new_training_v2/integration/test_eval_gt_matching_decode.py`
Contract: `docs/new_training/00_repository_and_interface_analysis.md` §7–§8,
`docs/new_training/01_architecture.md` §2–§3, `new_training/interfaces.py`

Read after `01_architecture.md`. This document is the evaluation half of the
pipeline: what is measured, at which stage, against which population, how the
numbers are grouped, how a candidate is accepted or rejected, and what the
tests prove. Where the frozen docs were silent, the choice is justified here
and summarised in §10.

---

## 1. Scope and layering

```
weights + frozen dataset version
        │
        ▼
validator.py       DetectionValidator → normalised P/R/mAP payload   (stage: post_nms)
        │
        ▼
gt_matching.py     GT-centric matching → 5-category FN taxonomy      (stage: pre_nms | post_nms)
        │            + pre-NMS decoding from raw head outputs
        ├──▶ camera_metrics.py       per-camera / per-class / per-size + worst camera
        ├──▶ false_negatives.py      category counts, histograms, recall-vs-conf curve
        └──▶ comparison.py           original-vs-student verdict
                    │
                    ▼
              holdout.py           leave-one-camera-out selection + report
```

`gt_matching.py` is the only module that defines "detected". Everything else
either slices its output or compares two of its outputs. That is deliberate: two
different definitions of "detected" in one report is how contradictory
dashboards happen, and the repo already has one (the legacy gate's COCO-based
counts), so a third would be indefensible.

**Torch is never needed to read or test the matching logic.** `validator.py`
imports `torch`/`ultralytics` lazily inside `_require_ml()`; `gt_matching`'s
`decode_boxes`/`candidates_from_raw` import them inside the function body. The
remaining four modules are pure Python. `import new_training.evaluation` and the
whole unit suite work on a collection-only install.

**Shared dependency (declared in `new_training.SHARED_DEPENDENCIES`):**
`frigate_learn.evaluation.metrics` — `evaluate`, `iou`, `box_area`,
`Prediction`, `GroundTruth`. COCO AP is *not* reimplemented: the deployment gate
already consumes that module, and a second implementation would drift from it.
`iou` is used for the greedy assignment (it is the repo's audited
implementation, including its degenerate-box handling) and `box_area` for the
size buckets. Nothing here imports `frigate_learn.training.*`,
`frigate_learn.models` or `frigate_learn.db`.

---

## 2. The five-category taxonomy and its precedence

A detector-centric count answers precision. It cannot answer the question this
pipeline exists for: **for each object a human labelled, what did the model do
with it?** A silent miss contributes nothing to a detection-centric count, so
the dominant failure mode of a small student would be invisible. `match` walks
the ground truth instead: every `GTRecord` receives exactly one `FnCategory`.

Let `T` = deployment confidence, `I` = matching IoU (0.5), `F` = localization
floor (0.1). **First rule that fires wins:**

| # | Category | Fires when |
|---|---|---|
| 1 | `detected` | an unclaimed same-class detection with `IoU >= I` **and** `conf >= T` |
| 2 | `wrong_class` | an unclaimed different-class detection with `IoU >= I` **and** `conf >= T` |
| 3 | `poor_localization` | an unclaimed detection of any class with `conf >= T` and `IoU >= F` |
| 4 | `low_confidence` | an unclaimed same-class detection with `IoU >= I`, all below `T` |
| 5 | `no_candidate` | nothing else — no unclaimed detection of any class reaches `F` |

### 2.1 Why this order

One principle: *did the model commit, then was the label right, then was the box
right.*

* Confidence-passing evidence outranks confidence-failing evidence, so a
  confident wrong-class box (2) beats a weak same-class box (4) — the model
  clearly found the object.
* Within committed evidence, class correctness outranks geometry (1 beats 2).
* A confident but badly placed box (3) beats a weak but well placed one (4).
* A confident wrong-class box that is *also* badly localized is still (3):
  `IoU >= I` fails, so rule 2 cannot fire, and the box being wrong is the first
  fact worth reporting.

Each category names a different fix, which is what makes the report actionable:
(2) label mapping / head, (3) regression / anchors, (4) calibration / threshold,
(5) representation / recall.

### 2.2 One-to-one assignment

Candidate `(GT, detection)` pairs are sorted by descending IoU (ties: descending
confidence, then index) and assigned greedily so no detection is evidence for
two GTs and no GT is matched twice. Consequences that must be understood when
reading counts:

* Two GT rows on the *same* physical object with one model box → exactly one row
  is `detected`; the other becomes `no_candidate` with `duplicate_evidence=True`
  in the per-GT detail (`MatchDetails.duplicates`). The taxonomy has no
  "duplicate annotation" bucket, so the flag is the escape hatch. **Look at the
  detail list before blaming the model.**
* One GT with two overlapping detections → one `detected`, the other counted in
  `false_positives`.

### 2.3 Threshold boundaries

The comparisons are inclusive: `conf == T` is `detected`, `IoU == I` is
`detected`. Tests pin both boundaries and the just-below cases
(`test_confidence_exactly_at_threshold_is_detected`,
`test_iou_exactly_at_threshold_is_detected`,
`test_confidence_just_below_threshold_is_low_confidence`,
`test_iou_just_below_threshold_is_not_detected`).

---

## 3. Which stage every metric is measured at

`Stage` is not optional: a number without its stage is not comparable to
anything. Every payload therefore carries `stage` plus the `EvaluationSettings`
that produced it, and `match` **raises** on a mixed input population rather than
guessing.

| Module | Stage | Population |
|---|---|---|
| `validator.validate` | `post_nms` | what `predict()` returns: thresholded, NMS-deduplicated |
| `gt_matching.match` | caller-declared; uniform or raises | whatever the caller passes |
| `gt_matching.candidates_from_raw` | `pre_nms` (always stamps it) | one candidate per anchor (best class) or per `(anchor, class)` |
| `camera_metrics` | taken from the detections; empty list ⇒ `post_nms` + note | as passed |
| `false_negatives` | taken from the detections; empty list ⇒ `post_nms` + note | as passed |
| `comparison` | must match on both sides, else `incomparable` | as passed |
| `holdout` | whatever the injected evaluator reports | as reported |

`STAGE_NOTES` records the reading rules in the payload itself:

* **post-NMS** — precision, false-positive counts and per-class AP are
  meaningful. A miss may be caused by the box never surviving NMS.
* **pre-NMS** — isolates *representation* from *post-processing*: a GT that is
  `detected` here but missed post-NMS was suppressed or thresholded, not
  unlearned. False-positive counts are meaningless (nearly every candidate is
  one) and are marked `not_meaningful` rather than printed as a quality signal.

The pair is the diagnostic: `pre_nms` FN category X + `post_nms` FN category Y
splits "the head never proposed it" from "the pipeline threw it away".

---

## 4. Pre-NMS decoding (the part that must not be a reinvention)

`decode_boxes(raw, criterion_or_model, *, imgsz)` reconstructs the model's own
decode from `raw = {"boxes", "scores", "feats"}` using
`make_anchors` + `dist2bbox(..., xywh=False)`. It returns **xyxy in network
input pixels**. `decode_spec` reads `reg_max`, `nc`, `stride` and class names
from either a model or a loss criterion (so training-time and eval-time
decoding cannot diverge).

This is verified numerically, not by inspection, in
`integration/test_eval_gt_matching_decode.py`:

| Check | Result |
|---|---|
| boxes vs the model's own eval-mode `pred[:, :4]` (xywh→xyxy) | max abs diff **0.0** at `imgsz=160` |
| scores vs `pred[:, 4:]` | max abs diff **0.0** |
| decode from `v8DetectionLoss` vs from the model | identical to `1e-4` |
| decode with `feats` vs from the head's anchor grid | identical to `1e-4` |
| batch of 2 | per-image boxes match |

`candidates_from_raw` normalises by `imgsz`, optionally undoes the letterbox
(`ratio_pads`/`ori_shapes`) into the same normalized-original space as
`GTRecord.box`, clamps to `[0, 1]`, and stamps `Stage.PRE_NMS`. It supports
`conf_floor`, `top_k`, `max_det`, `per_class`, `image_ids`, `names`. The last
test class proves the two populations really differ: the pre-NMS candidate count
equals the number of `(anchor, class)` pairs above the floor, and the post-NMS
count is `<=` it.

`DECODE_NOTES` states the two traps in the payload: the coordinate space, and
the fact that this is *not* the population `predict()` returns.

---

## 5. The fixed-threshold policy

The deployment confidence threshold is an **input** everywhere. It is never
tuned, never optimised over, and never silently replaced by the best point on a
curve.

* `EvaluationSettings.confidence` is the threshold; it is echoed in every
  payload (`conf_threshold`) and never mutated.
* `false_negative_report` *does* produce a recall-vs-confidence curve — as
  information only. Every row is marked, and exactly one row is
  `is_deployment_threshold=True`. The headline `recall` is the one measured at
  the deployment threshold by the real one-to-one assignment, never the curve
  maximum.
* The curve reports **coverage** recall (how many GT rows have at least one
  same-class detection at/above that threshold with `IoU >= I`), not assigned
  recall. Greedy assignment is not monotone in the detection set: dropping a
  low-confidence box can free a high-confidence box for a different GT, so
  *assigned* recall can rise as the threshold rises. A curve with that artefact
  is unreadable. Coverage is monotone by construction — tested
  (`test_curve_is_monotone_decreasing_in_threshold`).
* Consequence, tested: coverage recall at the deployment threshold is an upper
  bound on assigned recall and they are equal unless one detection must serve
  two GT rows, i.e. duplicate annotations
  (`test_coverage_curve_is_an_upper_bound_on_assigned_recall`).

Sweeping to find a better operating point is a deployment decision that must be
made explicitly, with the false-positive cost, not an artefact of a report.

---

## 6. Per-camera, per-class and worst-camera methodology

Camera imbalance is structural here: a few cameras produce most events, so a
student can raise the global mean while destroying one camera and look
identical to a genuine improvement. `camera_metrics` is what makes a *localized*
regression visible.

* Overall and per-group P/R/F1/AP50/AP50-95 come from
  `frigate_learn.evaluation.metrics.evaluate`, called **once per subgroup** with
  that subgroup's predictions and ground truth. Pooling all cameras and slicing
  afterwards is a different number and would let one camera's easy positives
  inflate another's AP.
* Size-stratified recall and the detected/undetected split come from
  `gt_matching.match`, so "detected" means the same thing in both reports.
* `conf_threshold` is used only for that detected/undetected split. It is
  **not** used to re-filter the detections handed to `evaluate`: those are
  whatever population the caller produced, and filtering again would hide the
  model's own thresholding.
* Size buckets are the COCO convention as a fraction of the crop area (these
  images are Frigate region crops, not full frames): `small < 0.0025`,
  `medium < 0.02`, `large >= 0.02`, matching the metrics module's
  `small_object_max_area` default.

**Worst camera.** `worst_criterion` selects the metric (`recall` default, `f1`,
`map50`); an unknown value raises rather than defaulting silently. The report
exposes `worst_camera` (name), `worst_camera_report()` (that camera's numbers
plus `delta_vs_overall`), and `camera_table()` (worst-first rows with
`recall_delta`, ready to paste into a report). Ties are broken deterministically.

**Missing metadata.** Camera identity is optional. When every GT lacks it the
report contains exactly one group named `unknown`, sets
`camera_metadata_available=False`, and adds a note saying so; it never invents
groups or drops samples. When *some* records have a camera, both the known
groups and `unknown` appear and the flag is `True`.

**Orphan detections** (a detection whose `image_id` has no GT) are counted and
noted, never silently dropped.

---

## 7. False-negative diagnostics

`false_negative_report` turns the taxonomy into four things an operator reads:

1. **Counts** per category, overall and sliced by camera and by class.
   "Recall is 0.71" is not actionable; "12 of 29 misses are `low_confidence` on
   cam-b" is.
2. **Confidence histograms** of TP vs FP vs all detections, with explicit bin
   edges (`CONFIDENCE_BIN_EDGES`) so two runs are comparable. Counts sum to the
   number of values (out-of-range values are clamped into the end bins, never
   dropped) — tested.
3. **Matched-IoU histogram** (`IOU_BIN_EDGES`): how tight the accepted boxes
   are.
4. **Recall-vs-confidence curve** around the fixed threshold (§5).

`worst_false_negatives` is the actionable tail: only non-`detected` rows, sorted
by category severity (`CATEGORY_SEVERITY`), each carrying `best_iou`,
`best_confidence`, `best_same_class_iou`/`_confidence`, `wrong_class_label`,
`camera`, `area` and `duplicate_evidence`, capped by `worst_limit`. This is the
list a human looks at to decide whether the next dataset batch needs more of a
specific failure mode.

---

## 8. Comparison verdict policy

The question is not "is the student better on average?" but "may I replace the
model running today?". `compare_evaluations(baseline, candidate, *, policy)`
encodes three things:

1. **Comparability first.** Two payloads are compared only when they were
   produced on the same examples with the same `EvaluationSettings` and the same
   stage. Different `confidence`, different `iou`/`imgsz`/`max_det`, mixed
   stage, a missing stage, or a different `dataset` identity ⇒ verdict
   `incomparable`, with the reason listed. No delta is fabricated. The checks
   are individually relaxable via `ComparisonPolicy` for a deliberate
   cross-configuration comparison.
2. **The tradeoff is always reported.** Every comparison contains an explicit
   `tradeoffs` list. A material recall gain bought with a material precision
   loss is never absorbed into an "accept".
3. **A localized regression is a regression.** The worst-camera recall delta is
   a first-class acceptance criterion, not a footnote.

Verdict policy (all thresholds on `ComparisonPolicy`, defaults shown):

```python
max_recall_drop = 0.02          max_precision_drop = 0.03
max_map50_drop = 0.02           max_per_camera_recall_drop = 0.10
material_recall_gain = 0.03     material_precision_drop = 0.02
allow_material_tradeoff = False require_same_stage = True
require_same_settings = True
```

`accept` requires **all** of: comparable inputs; `recall_delta >=
-max_recall_drop`; `map50_delta >= -max_map50_drop`; `precision_delta >=
-max_precision_drop`; worst-camera recall delta `>= -max_per_camera_recall_drop`.

Then, separately: if recall improved by `>= material_recall_gain` **and**
precision fell by `>= material_precision_drop`, that is a *material tradeoff*.
With `allow_material_tradeoff=False` (default) the verdict is `reject` and the
reason names the tradeoff explicitly; with `True` it is `tradeoff`, an explicit
"a human must decide" — never a silent accept. There is no fourth, softer
verdict: `accept` is the only outcome needing no human.

### 8.1 The tradeoff rule in practice

Measured on a hand-built payload pair (baseline P=0.80 R=0.60, candidate
P=0.70 R=0.70):

```
verdict: reject
reasons: [..., 'precision regressed -0.1000 below floor -0.0300']
tradeoffs: ['material precision/recall tradeoff: recall +0.1000 (>= +0.0300)
            bought with precision -0.1000 (<= -0.0200); at conf=0.25 this means
            more objects found and more false alarms on the same cameras']
```

A recall gain with a sub-floor precision dip (`-0.005`) is accepted and produces
no tradeoff entry — the rule is materiality, not direction. A recall gain with
no precision loss is accepted. One camera collapsing while the mean improves is
rejected with the camera named, even when every global metric improved
(`test_one_camera_collapsing_rejects_even_when_the_mean_improves`).

### 8.2 Rendering

`ComparisonReport.to_dict()` / `to_json(path=None)` / `to_markdown()`:
`to_json` writes atomically (`indent=2`, sorted keys) or returns the text;
`to_markdown` renders the verdict, reasons, tradeoffs, overall/per-camera/
per-class delta tables, FN-category deltas and a worst-camera **table** (not a
dict dump — pinned by
`test_markdown_worst_camera_is_a_table_not_a_dump`). `build_payload` merges the
validator, camera and FN payloads into one comparable document and refuses to
mix stages.

---

## 9. Holdout methodology vs the split distinction

Three questions, three protocols. Presenting one as another is the most common
reporting error this module exists to prevent. `MODE_DESCRIPTIONS` ships the
wording with the payload so a downstream report cannot paraphrase it away.

| Mode | What it measures | Claim allowed |
|---|---|---|
| `split` | val/test split of the dataset the model trained on, **same cameras** | fit to the known distribution. **NOT** generalization to a new camera |
| `leave_one_camera_out` | every sample of the held-out camera removed from training, all original splits, then used as the evaluation set | generalization to an **unseen camera**. Systematically lower than the split number; the gap is the point |
| `full_data` | trains on everything, including previously held-out cameras | the deployment estimate. **Must not** be quoted as generalization |

`select_holdout(samples, held_out_cameras, *, mode=...)` returns a
`HoldoutSelection` with `train`/`evaluation` lists, `training_cameras`,
`missing_cameras` (unknown names are *recorded*, not silently ignored),
`split_counts()` and a JSON-safe `to_dict()`. It refuses an empty holdout, an
unknown-only holdout, a holdout that leaves no training samples, and an unknown
mode. Samples with `camera=None` always stay in `train` (they cannot be proven
to belong to the held-out camera).

`materialize_holdout(selection, destination, *, classes=None, link=False)`
writes a YOLO layout and returns its `dataset.yaml`. Training samples keep their
original split so a trainer still has a val set for early stopping — **except**
a training sample originally in the source `test` split, which is written to
`val`, because the materialised dataset's `test` directory *is* the held-out
camera set and letting a training sample land there would silently put it back
into the evaluation set. Held-out samples all go to `test`. The source dataset
is never modified. `classes` only *names* the label space; label rows are copied
verbatim, so it must be in the source dataset's own class-id order.

`evaluate_holdout(selection, evaluator, *, destination, ...)` injects the
evaluator (`Evaluator = Callable[[Path, str], Mapping[str, Any]]`) so this
module stays torch-free. It returns a `HoldoutReport` whose `camera_table` marks
each camera `held_out`/`trained_on` and `measured_on`
(`holdout_eval` vs `training_set`), and whose `notes` state the generalization
gap numerically (e.g. `mean recall trained-on cameras 0.8500 vs held-out
cameras 0.4000 (generalization gap +0.4500)`). The gap is read directly instead
of inferred.

---

## 10. Decisions and alternatives

| # | Decision | Alternative rejected | Why |
|---|---|---|---|
| D-1 | GT-centric taxonomy with a strict precedence | detection-centric counts; or 5 independent (possibly overlapping) flags | a silent miss must be visible; and "exactly one category per GT" is what makes the counts sum to `total_gt` and the percentages meaningful |
| D-2 | `wrong_class` outranks `low_confidence` | treat weak same-class as the primary signal | a confident wrong label is stronger evidence that the object was found than a weak correct one; it also names a different fix |
| D-3 | Localization floor `F = 0.1` | `F = 0` (any overlap) | with `F = 0` any stray box near the object becomes `poor_localization` and hides genuine `no_candidate` misses |
| D-4 | Greedy one-to-one by IoU | Hungarian/optimal assignment | optimal assignment changes the *pairing* but not the counts for this taxonomy in practice, and greedy is what the operator can explain; determinism is easier to guarantee |
| D-5 | Duplicate annotations flagged in the detail, not a 6th category | add `duplicate` to `FnCategory` | `interfaces.py` is frozen and a 6th bucket would break the `total_gt` arithmetic every consumer relies on |
| D-6 | `decode_boxes` returns xyxy pixels | xywh (what the raw head natively produces) | callers reason in boxes, not centre/wh; the test proves the conversion matches the model bit-for-bit |
| D-7 | Curve uses coverage recall | assigned recall | assigned recall is non-monotone in the threshold, making the curve misleading |
| D-8 | Deployment threshold never tuned | report the argmax of the curve | that would silently move the operating point and its false-positive cost |
| D-9 | Per-camera AP from a per-subgroup `evaluate` call | pool then slice | not the same number; lets easy cameras inflate hard ones |
| D-10 | `allow_material_tradeoff=False` default | accept any recall gain | a precision loss is a false-alarm cost on real cameras; it needs a human |
| D-11 | `incomparable` is its own verdict | compute deltas anyway with a warning | a delta between different thresholds is not a measurement, and a warning is ignored |
| D-12 | Holdout evaluator is injected | import the validator in `holdout` | keeps the module torch-free and lets the caller reuse one loaded model |
| D-13 | Training sample from source `test` → `val` in the materialised layout | keep it in `test` | the materialised `test` is the holdout; anything else there leaks |
| D-14 | Empty val split ⇒ `{"skipped": True, "reason": ...}` | let Ultralytics raise `FileNotFoundError` | matches the frozen error-handling table (`val split empty` → `validation=skipped`) and keeps the trainer's stage loop uniform |
| D-15 | `validator` restores the caller's model mode | leave it in eval | being called mid-training must not silently disable dropout/BN updates |

---

## 11. Test list and results

`.venv/bin/python -m pytest tests/new_training_v2/unit/test_eval_gt_matching.py
tests/new_training_v2/unit/test_eval_camera_metrics.py
tests/new_training_v2/unit/test_eval_false_negatives.py
tests/new_training_v2/unit/test_eval_comparison.py
tests/new_training_v2/unit/test_eval_holdout.py
tests/new_training_v2/integration/test_eval_validator.py
tests/new_training_v2/integration/test_eval_gt_matching_decode.py -p no:warnings`
→ **132 passed, 0 failed** in ~4 s.

### 11.1 `unit/test_eval_gt_matching.py` (27)

| Group | Tests | Requirement |
|---|---|---|
| Five categories | `test_detected`, `test_no_candidate_when_nothing_is_near`, `test_no_candidate_when_there_are_no_detections_at_all`, `test_low_confidence`, `test_poor_localization`, `test_wrong_class` | every category reachable; **no detections ⇒ `no_candidate`** |
| Precedence | `test_wrong_class_beats_low_confidence_same_class`, `test_detected_beats_wrong_class`, `test_confident_poor_box_beats_weak_good_box`, `test_low_confidence_wins_over_far_noise` | the explicit wrong-class-vs-low-confidence-same-class precedence |
| One-to-one | `test_two_gt_one_detection`, `test_duplicate_annotation_of_one_object_is_flagged`, `test_one_gt_two_detections_counts_one_false_positive`, `test_best_iou_wins_the_assignment`, `test_assignment_is_independent_per_image` | one-to-one assignment, no detection reused, duplicate flag |
| Boundaries | `test_confidence_exactly_at_threshold_is_detected`, `test_confidence_just_below_threshold_is_low_confidence`, `test_iou_exactly_at_threshold_is_detected`, `test_iou_just_below_threshold_is_not_detected`, `test_invalid_thresholds_raise` | exact-threshold boundary behaviour |
| Grouping | `test_per_camera_and_per_class_breakdown`, `test_missing_camera_groups_under_unknown`, `test_counts_always_sum_to_total_gt` | per-camera/class slicing; counts sum |
| Stage | `test_stage_is_recorded`, `test_mixed_stages_raise`, `test_declared_stage_must_agree`, `test_empty_inputs_are_fine` | stage discipline |

### 11.2 `unit/test_eval_camera_metrics.py` (12)

Hand-computed per-camera numbers (P, R, TP, `total_gt`), worst camera by lowest
recall and by a requested criterion, per-class breakdown, missing-metadata
(`unknown` group + flag + note), size-bucket boundaries and size-stratified
recall, payload `stage`/`settings`/threshold echo, worst-first camera table,
orphan-detection note, invalid criterion raises.

### 11.3 `unit/test_eval_false_negatives.py` (19)

Histogram sums to the number of values, out-of-range values clamped not dropped,
edges echoed, single-edge rejected; category counts match the taxonomy; per
camera/class present; **TP+FP histograms partition the all-detections histogram
and sum to the detection count**; matched-IoU histogram; **recall-vs-confidence
monotone decreasing**; deployment threshold marked and untouched; coverage is an
upper bound on assigned recall; worst list only failures sorted by severity,
limit respected, best-IoU/confidence and wrong-class label carried; payload
stage/settings echo, pre-NMS note, declared-stage mismatch raises, category
shares sum to 1, empty report serialisable.

### 11.4 `unit/test_eval_comparison.py` (26)

Identical payloads ⇒ **all-zero deltas + `accept`** (overall, per-camera,
FN categories, no tradeoffs); recall-gain/precision-loss ⇒ `reject` **with
explicit tradeoff text**; tradeoff visible in markdown; opt-in ⇒ `tradeoff`;
sub-floor precision dip accepted with no tradeoff; hard rejects (recall, mAP50,
precision, one-camera collapse); configurable policy thresholds;
`incomparable` for confidence/stage/missing-stage/dataset differences and the
relaxation switch; `to_json` round-trip (file and string), markdown tables,
worst-camera table; `build_payload` merge + mixed-stage refusal.

### 11.5 `unit/test_eval_holdout.py` (21)

Held-out camera absent from `train` and present in `evaluation` across *all*
original splits; remaining cameras keep their splits; multiple cameras;
`training_cameras`; no-camera samples always train; unknown camera recorded;
refusals (empty, unknown-only, everything, unknown mode); JSON-safe payload;
three modes distinct and described; materialise writes the YOLO layout, holds
the camera out, routes a source-`test` training sample to `val`, leaves the
source untouched, symlink mode; report distinguishes `trained_on` from
`held_out`, reports the generalization gap numerically, records mode +
description, markdown shows roles.

### 11.6 `integration/test_eval_validator.py` (11)

Tiny real dataset (`imgsz=128`, 3 val images, 2 train), `yolov8n.yaml` built
in-memory (no download) or the repo's `yolov8n.pt` when present: payload has
every documented key, `stage=post_nms`, `settings` echoed, `map50` a float in
`[0, 1]`, `images` correct; per-class covers every dataset class and the table
is sorted; weights path accepted; `YOLO` wrapper accepted; model mode restored
in both directions; **empty val split ⇒ `skipped` with a reason** (plus missing
split key and missing yaml); split introspection helpers.

### 11.7 `integration/test_eval_gt_matching_decode.py` (16)

Pre-NMS decoding vs the model's own decode (§4), decode from the criterion vs
from the model, decode with/without `feats`, `decode_spec` reads the head;
candidates stamped `pre_nms`, one per anchor, `per_class` emits `anchors*nc`,
boxes normalized, best-class candidate matches the decoded argmax (label,
confidence, clamped box), per-image `image_ids`, letterbox round-trip,
`image_ids` length refused, train-mode dict refused; pre-NMS vs post-NMS
populations provably differ.

### 11.8 Full suite position at hand-off

`.venv/bin/python -m pytest -p no:warnings` → **1 failed, 1558 passed,
9 skipped**. The single failure is pre-existing and environmental:

* `tests/test_config.py::test_live_config_background_block` — needs an operator
  `config.yaml` that is absent from this checkout (EXP-000).

The baseline before this workstream was `655 passed, 1 skipped, 1 failed`; this
workstream adds 132 tests, none of which touch an existing file. Earlier runs
also flagged `compatibility/test_independence.py::test_no_inline_comments_in_new_package`
and `unit/test_models.py::TestTeacher::*`; those belonged to other owners and
are green now. `new_training/evaluation/*` is comment-free and passes the
independence gate (`ruff check` clean as well).

---

## 12. Call surface for the trainer

### 12.1 What a run actually writes

The trainer does not call the report modules directly. It calls two layers, so
that "which population was measured" has exactly one definition:

```python
from new_training.evaluation.reports import evaluate_checkpoint

measurement = evaluate_checkpoint(
    run_paths, checkpoint, samples,          # samples: Sequence[SampleMeta]
    names=dataset_names(dataset_yaml),
    settings=config.evaluation,
    name="student",
)
measurement["written"]        # {artifact_key: path}
measurement["payload"]        # the merged comparison-ready payload
```

Artifact layout, written on **every** completed run (not only `--evaluate`):

```console
evaluation/reports/
    evaluation.json     overall, per_class, per_camera, worst_camera, size_recall
    evaluation.md
    comparison.json     original-vs-student verdict + deltas   (--evaluate only)
    comparison.md
    holdout.json        leave-one-camera-out                   (--holdout-cameras only)
    holdout.md
diagnostics/
    false_negatives/false_negatives.{json,md}
    confidence/confidence.json
    dataset/population.json
```

`evaluation.json` carries `stage`, `settings` and `counts` alongside the
tables, because a report that omits its confidence threshold cannot be compared
with another one — and `comparison` refuses exactly that pairing.

### 12.2 The layers

```python
from new_training.evaluation.predictions import infer_population, read_ground_truth
from new_training.evaluation.reports import (
    measure, evaluate_checkpoint, write_evaluation, write_comparison,
    write_holdout, write_population,
)

population = infer_population(
    model,                       # a bare DetectionModel in eval mode
    samples,                     # Sequence[SampleMeta]
    settings=settings,
    names=names,                 # {class_id: name}
)
population.detections            # list[Detection], Stage.POST_NMS, normalized
population.ground_truth          # list[GTRecord], normalized, camera-labelled
population.counts()              # {"images": .., "detections": .., "ground_truth": ..}
population.skipped, population.reason
```

`infer_population` letterboxes with Ultralytics' own `LetterBox`, runs
`non_max_suppression`, and undoes the letterbox with `scale_boxes` using the
recorded `ratio_pad`. Boxes come back **normalized to the stored image**, which
is the frame `GTRecord.box` and `size_bucket` live in. Returning pixels is the
defect in EXP-034.1: it compared a 320-pixel coordinate against a 0.5 fraction
and scored every detection as a false positive.

### 12.3 The modules themselves

```python
from pathlib import Path
from new_training.evaluation import (
    validate, per_class_table,
    match, match_detailed, candidates_from_raw, decode_boxes,
    camera_metrics, camera_table,
    false_negative_report, category_table,
    compare_evaluations, build_payload, ComparisonPolicy,
    select_holdout, materialize_holdout, evaluate_holdout, mode_summary,
)
from new_training.interfaces import Detection, GTRecord, EvaluationSettings, Stage

payload = validate(
    model,                        # nn.Module | YOLO | weights Path
    dataset_yaml=Path(".../dataset.yaml"),
    settings=EvaluationSettings(confidence=0.25, iou=0.7, imgsz=640),
    split="val",                  # default
    save_dir=None,
)
if payload["skipped"]:
    ...                           # no val images: record validation=skipped

summary = match(
    detections, gt,               # Sequence[Detection], Sequence[GTRecord]
    conf_threshold=0.25,
    iou_threshold=0.5,
    localization_floor=0.1,
    stage=None,                   # None -> take from the detections; mixed raises
)

cameras = camera_metrics(
    detections, gt, settings=settings,
    conf_threshold=None,          # None -> settings.confidence
    iou_threshold=0.5,
    worst_criterion="recall",     # recall | f1 | map50
    stage=None,
)

fns = false_negative_report(
    detections, gt, settings=settings,
    conf_threshold=None, iou_threshold=0.5,
    sweep_thresholds=None,        # None -> DEFAULT_SWEEP_STEPS
    worst_limit=25,
    stage=None,
)

report = compare_evaluations(
    baseline_payload, candidate_payload,
    policy=ComparisonPolicy(),
    baseline_name=None, candidate_name=None,
)
report.verdict in {"accept", "reject", "tradeoff", "incomparable"}
report.to_json(path)              # or to_json() -> str
report.to_markdown()

selection = select_holdout(samples, holdout_cameras, mode="leave_one_camera_out")
dataset_yaml = materialize_holdout(selection, destination, classes=names, link=False)
holdout = evaluate_holdout(
    selection,
    evaluator=lambda yaml_path, split: validate(model, dataset_yaml=yaml_path, settings=settings),
    destination=destination,
)
```

Pre-NMS diagnostic path (optional, per batch, inside the epoch loop):

```python
candidates = candidates_from_raw(
    raw,                          # model output dict {"boxes","scores","feats"}
    model,                        # model or v8DetectionLoss criterion
    imgsz=settings.imgsz,
    image_ids=[...],              # one per batch entry
    conf_floor=0.0,
    per_class=False,
    ratio_pads=[(gain, pad_w, pad_h), ...],
    ori_shapes=[(h, w), ...],
)                                 # -> list[Detection] with stage=PRE_NMS
```

Exact signatures are in each module's `__all__` and docstrings. Three contracts
the trainer must respect:

1. **Never mix stages** in one `match`/`camera_metrics`/`false_negative_report`
   call — declare `stage=` or leave it `None` and let the detections decide.
2. **Pass the same `EvaluationSettings`** to the baseline and the candidate, or
   `compare_evaluations` will (correctly) return `incomparable`.
3. **Do not re-filter** the detections handed to `camera_metrics` by
   `conf_threshold`; the module applies it only to the detected/undetected split.

---

## 13. Known limitations

* **Duplicate annotations** are flagged (`duplicate_evidence`) but still count
  as `no_candidate`, so a heavily duplicated dataset reads as lower recall. The
  detail list is the place to look; the taxonomy is frozen.
* **`unknown` camera group**: a dataset without camera metadata gets one group,
  so "worst camera" degenerates to "the whole set". The report says so rather
  than inventing a split.
* **Greedy, not optimal, assignment.** The pairing can differ from a Hungarian
  solution; the counts are unaffected in the cases this pipeline produces
  (single detection per GT), and greedy is deterministic and explainable.
* **Pre-NMS false positives are meaningless** by construction; the payload marks
  them `not_meaningful` rather than omitting the key, so a consumer that ignores
  the note still sees why the number is odd.
* **`validator` needs a real Ultralytics model and dataset.** It cannot be
  exercised on a collection-only install; the unit suite covers everything else
  torch-free and the integration tests `importorskip`.
* **`holdout` does not train.** It selects, materialises and reports; the caller
  trains on the materialised dataset and injects the evaluator.
