# 11 — Delivering retention: freeze the trunk, tune the class rows

This document is the answer to the question the pipeline was built around: how to
fine-tune on a small, biased, crop-domain dataset **without losing what the
pretrained teacher already knows** about classes the local data never shows.

The short version: retention is not a loss-weight problem, and four separate
experiments proved it. It is a *freezing* problem. Freeze the trunk and the
capability survives by arithmetic. Everything below is the evidence.

## 1. The problem, measured

Fine-tuning `yolov8s` on `v022s` for 50 epochs, evaluated on all 826 val images at
`conf >= 0.25`, comparing how many images each class fires on:

| class | teacher | student | verdict |
|---|---|---|---|
| person | 413 | 400 | retained |
| car | 386 | 398 | retained |
| cat | 3 | 5 | retained |
| fire hydrant | 111 | **0** | lost |
| backpack | 41 | **0** | lost |
| boat | 28 | **0** | lost |
| potted plant | 25 | **0** | lost |
| suitcase | 23 | **0** | lost |
| *(20 more)* | | **0** | lost |

**25 of 28 classes destroyed.** The aggregate mAP hid it completely, because
`person` and `car` are 96% of the split.

## 2. What was *not* the cause

Each of these was tested and refuted by measurement, not argument:

| hypothesis | experiment | result |
|---|---|---|
| the class mask isn't applied | compare `cv3` rows directly | every frozen row bit-identical: `cos = 1.0000`, `Δbias = 0.0000` |
| the class term teaches "not this class" | `positive_only: true` | class-projection gradient exactly `0.000000e+00`; class still died |
| the KD teacher anchor is too weak | `kd_cls = 3.0` | collapsed `person` to `0.0036` — worse |
| the L2-SP anchor is too weak | `l2_sp 1e-2` + backbone-only regex | anchor 26x stronger (`5.21` vs `0.199`); **identical 25 losses** |
| it's slow drift over 8 hours | 5-epoch probe | lost the same 25 classes in **5 epochs** |
| the class rows were overwritten | restore rows from teacher | nothing revived |
| the head features were repurposed | restore `cv3` convs | nothing revived |
| the trunk was repurposed | restore `model.0-21` | `person`/`car` revived, rares still 0 |

The ablation that *seemed* to work — restoring `cv3` BatchNorm — was a saturation
artifact: `refrigerator` fired on 225/250 images where the original fires on 1.

## 3. What the cause actually is

Two facts, both measured.

**The rows were never the problem.** After 50 epochs of training, every unconfigured
class row in `cv3` was still bit-identical to the teacher's. The mask worked.

**The normalisation under them moved enormously.** BatchNorm running statistics,
teacher vs student:

| statistic | drift |
|---|---|
| median `running_mean`, relative | **6.5x** |
| median `running_var`, relative | **101x** |
| `model.22.cv3.2.1.bn` variance | **1553x** |
| `model.22.cv3.0.1.bn` variance | **1077x** |

The classification branch's BatchNorm is **shared by all 80 class rows**. Training 8
of them re-scaled the operating point of the other 72. A frozen row reading
differently-normalised features produces a different logit — which is exactly what
was observed.

This is also why restoring only one half of the network failed. Cross-swapping
confirms it: teacher trunk + student head revives nothing, and student trunk +
teacher head revives nothing. The capability lives in the *composition*.

## 4. The fix

Freeze everything except the per-class projection rows:

```
new_training:
  class_support:
    trunk: frozen
```

Implementation (`new_training/engine/trainer.py`):

- `_freeze_trunk` sets `requires_grad_(True)` on exactly the 6 tensors matching
  `\.cv3\.\d+\.2\.(weight|bias)$` and `False` on the other 178.
- `_pin_batch_norm` sets `momentum = 0.0` on all 57 BatchNorm modules, so running
  statistics cannot move.
- `_hold_frozen_batch_norm` re-applies `eval()` to those modules after every
  `model.train()`, because in training mode BatchNorm normalises with *batch*
  statistics regardless of momentum. Without this the frozen trunk would behave
  differently in training than at inference.

That is 30,960 trainable values out of 11,166,560 — 0.28%.

**Why freezing rather than penalising.** A loss weight trades against the detection
loss on every step, and the detection loss wins on the ~96% of anchors that are
background. A freeze does not trade at all: the parameter is removed from the
optimisation. A frozen row over a frozen feature is a frozen logit — retention
becomes arithmetic instead of a tug-of-war.

**Verified by construction.** Teacher trunk + teacher `cv3` normalisation + the
student's own rows reproduced **all 12 measurable frozen classes exactly** on 250
val images — zero deviation on every one.

## 5. Result

| run | epochs | classes | lost | mAP50-95 |
|---|---|---|---|---|
| `v2-kd` (trainable trunk, old) | 50 | 8 | **25** | 0.4479 |
| `trunk-smoke` (frozen trunk) | 1 | 8 | **5** | 0.2727 |
| `trunk-sup` (frozen trunk) | 1 | 3 | **0** | 0.4803 |
| `trunk-sup12` (frozen trunk) | 12 | 3 | **0** | **0.5141** (ep 2) |
| *original `yolov8s`* | — | — | — | *0.4383* |

`trunk-sup12` is the deliverable: 12/12 epochs, `best_epoch = 2`, and it **beats the
original teacher** (0.5141 vs 0.4383) on the configured classes *and* loses nothing,
in 12 epochs instead of 50. The full 12-epoch curve:

| epoch | mAP50 | mAP50-95 |
|---|---|---|
| 0 | 0.6419 | 0.4803 |
| 1 | 0.5691 | 0.4484 |
| **2** | **0.6666** | **0.5141** |
| 3 | 0.6240 | 0.4693 |
| 4 | 0.4846 | 0.3749 |
| 5 | 0.6204 | 0.4987 |
| 6 | 0.6212 | 0.4884 |
| 7 | 0.6252 | 0.4769 |
| 8 | 0.5794 | 0.4624 |
| 9 | 0.6430 | 0.4962 |
| 10 | 0.6271 | 0.4899 |
| 11 | 0.6303 | 0.4866 |

The curve oscillates because `lr0 = 0.01` is high for 1,161 trainable values; every
epoch from 5 onward lands between 0.4624 and 0.4987, i.e. still above the teacher.
Retention held at **every** epoch, not only at the best one.

Per-class at the best epoch, from `events.jsonl`:

| class | mAP50 | mAP50-95 | precision | recall |
|---|---|---|---|---|
| person | 0.8539 | 0.6279 | 0.7545 | 0.9229 |
| car | 0.8310 | 0.6919 | 0.7593 | 0.9260 |
| cat | 0.2409 | 0.1211 | 0.6525 | 0.2705 |

`cat` is the one weak class (108 training samples). Its firing count rose 3→16,
so it detects more cats than the teacher did, at lower box quality.

Full retention table for `trunk-sup`, 826 val images:

```
class          kind         teacher   student
person         configured       413       401
car            configured       386       459
cat            configured         3         5
bicycle        configured        23        23
motorcycle     configured         9         9
bus            configured        11        11
truck          configured       223       221
dog            configured        28        28
fire hydrant   frozen           111       109
backpack       frozen            41        40
boat           frozen            28        28
potted plant   frozen            25        25
suitcase       frozen            23        22
handbag        frozen            14        14
kite           frozen            13        13
bench          frozen            12        12
parking meter  frozen            11        10
skateboard     frozen             9         9
chair          frozen             9         8
train          frozen             6         6
airplane       frozen             4         3
traffic light  frozen             3         3
umbrella       frozen             3         3
surfboard      frozen             3         3
bowl           frozen             4         4
tv             frozen             3         3
book           frozen             3         3
bird           frozen            17        15
```

**Zero classes lost.** The small deficits (`fire hydrant` 111→109, `backpack` 41→40)
are the EMA and the box branch's own sensitivity, not class-row drift.

## 6. The one rule you must follow

**Every class in `classes` must have training samples.** A configured class with
zero support stays trainable, receives only "not this class" gradient, and collapses.
Measured on the 8-class run: `bicycle` 23→0, `bus` 11→0, `truck` 223→0, `dog` 28→3.

The class is *not* lost from the model — removing it from `classes` freezes its
column and it survives perfectly (`bicycle` 23→23, `bus` 11→11, `truck` 223→221).
The launch diagnostic prints exactly which classes to remove.

`positive_only: true` also keeps the class alive but lets the row drift **upward**
unchecked (`bus` 11→172, `dog` 28→214 firing images). That is worse than losing it
for an NVR, so the recommendation is to fix `classes`, not to enable
`positive_only`.

## 7. What this trades away

With the trunk frozen the model can re-weight which pretrained features vote for
which class, but cannot invent new features. It cannot learn a genuinely novel
appearance the teacher never encoded. For a biased crop-domain dataset that is the
correct trade: there is not enough data to relearn detection, and the teacher's
features are already better than anything 9,609 crops would produce.

**The cost of the freeze, measured.** `trunk-smoke` — the same policy with all 8
classes configured, including the 4 with zero training data — reached only
`mAP50-95 0.2727` at 1 epoch against `trunk-sup`'s `0.4803`. The difference is not
the freeze; it is that the unsupported classes were still in the val metric and
their rows were being pushed to zero. Removing them is what makes the number
meaningful, and it is the rule in section 6.

**Learning rate.** With only 1,161 effective trainable values (3 classes x 3 levels
x (128 weights + 1 bias)), the production `lr0: 0.001` is too slow and `0.01` is
borderline: `trunk-sup12` swung between `0.3749` and `0.5141` across epochs. The
best checkpoint is reliable (fitness-tracked, EMA-smoothed), but a longer run at
`lr0 ~ 0.003` would give a smoother curve. This is a tuning matter, not a
correctness one — retention held at every epoch tested.

## 8. Reproducing

```bash
# 1. The deliverable config: new_training/config_v2_trunk.yaml
#    classes: [person, car, cat]        # every one has training samples
#    new_training.class_support.trunk: frozen

# 2. Train
frigate-learn --config config_v2_trunk.yaml train-v2 yolov8s v022s --tag trunk --real

# 3. Verify retention against the teacher
python tools/retention_eval.py --dataset data/datasets/v022s --project-root . \
    --weights data/training/yolov8s-trunk/weights/best.pt
```

The run log records the policy in `events.jsonl`:

```json
{"kind": "trunk", "policy": "frozen", "trainable_rows": 6,
 "frozen_tensors": 178, "pinned_batch_norm": 57}
```

If that line is missing, the policy did not apply and retention is not guaranteed.

---

## 5b. The delivered numbers (final, under the fixed pipeline)

The checkpoint to quote is `data/training/yolov8s-trunk-fixed/weights/best.pt`.
It is the only run that has all three fixes: mosaic off by default (KI-031), the
configured `weight_decay: 1e-3` actually reaching the optimizer (KI-032), and the
masked class rows held exactly fixed against AdamW's decoupled decay (KI-032).

| run | mosaic | weight decay used | row guard | best `mAP50-95` | @ep | tail mean |
|---|---|---|---|---|---|---|
| `trunk-sup12` | 1.0 (bug) | 5e-4 (bug) | no | 0.5141 | 2 | 0.4715 |
| `trunk-nomosaic` | 0.0 | 5e-4 (bug) | no | 0.5568 | 4 | 0.5176 |
| **`trunk-fixed`** | **0.0** | **1e-3** | **yes** | **0.5486** | **9** | **0.5356** |

Teacher baseline on the same val split, measured with the same
`DetectionValidator` at the same `imgsz`: **`mAP50 0.5742 / mAP50-95 0.4383`**
(re-verified for this table, not quoted from memory). Note that the
`evaluation/reports/evaluation.json` file in each run directory reports a *lower*
`mAP50-95` (0.3354 for `trunk-fixed`) because it uses the audit evaluator's
matching, not ultralytics' validator. Every number in this table is the validator's,
so the comparison is internally consistent; do not mix the two instruments.

**All three beat the teacher, and the fixed run is the most stable of them.** Its
best epoch is 9 rather than 2 or 4, and its tail mean — the mean of every epoch
after the best — is the highest of the three. An early best epoch with a declining
tail is the signature of a run that peaks and then overfits; the fixed run is the
only one whose later epochs are better than its early ones.

**Retention, on 826 val images at `conf >= 0.25`:**

| run | frozen classes exactly equal to teacher | frozen-class firing aggregate |
|---|---|---|
| `trunk-sup12` | 8 / 20 | 317 / 342 (92.7%) |
| `trunk-nomosaic` | 7 / 20 | 304 / 342 (88.9%) |
| **`trunk-fixed`** | **20 / 20** | **342 / 342 (100.0%)** |

0 classes lost in all three. The difference is not whether classes survive but
whether they are *unchanged*: the unfixed runs kept 20 frozen classes alive while
letting 12–13 of them drift in firing count, and the fixed run reproduces every one
exactly.

**Configured classes, fixed run vs teacher:**

```
bicycle     23 ->  23      person   413 -> 422
bus         11 ->  11      car      386 -> 431
motorcycle   9 ->   9      cat        3 ->  12
dog         28 ->  28      truck    223 -> 223
```

`truck`, `dog`, `bus`, `motorcycle` and `bicycle` are untouched to the count;
`person`, `car` and `cat` moved, which is what training was for. `cat` going 3 → 12
is the one to watch — the training set has 108 cat samples and the teacher is
nearly silent on them, so this is the model learning a class the teacher barely
had. It is an improvement on a class the deployment config explicitly gates
(`background_fp_by_class: {cat: 0}`), and that gate exists precisely because cat
false positives are the failure mode to avoid.

## 6. The stronger guarantee (added after KI-032)

The firing-count table in §1 is an *observation*: it says a frozen class still
fires on roughly as many val images as the teacher does. It cannot say the class
is unchanged, only that its behaviour is close, and the 50%-of-teacher threshold
tolerates real drift.

With the row guard in place there is a *guarantee* available instead. If the trunk
is frozen and the masked class rows are held exactly fixed, then the raw class
logits for every unconfigured class must equal the teacher's bit for bit — same
parameters, same input, same arithmetic. That is checkable directly:

```python
teacher = logits("yolov8s.pt")
student = logits("data/training/yolov8s-trunk-fixed/weights/best.pt")
torch.equal(student[:, frozen, :], teacher[:, frozen, :])
```

Measured on 120 val crops, 77 frozen classes, all 2 100 anchors:

```
max |logit delta| over ALL frozen classes and anchors: 0.000e+00
bit-identical (torch.equal): True

configured classes (expected to differ):
  person     max|d| 26.2939
  car        max|d| 26.8622
  cat        max|d| 38.6198
```

This is stronger than "0 of 28 classes lost" because it holds at every confidence
threshold, for every anchor, on every input — a frozen class cannot have degraded,
because its outputs are the teacher's outputs. The firing-count table remains the
right instrument for a run *without* the guard, where the property does not hold
and has to be measured.

**Both checks agree, which is the point.** The bit-identical result explains why
the firing counts were stable; the firing counts were the earlier, weaker evidence
that motivated building the guarantee. A claim that only one of them supports would
be worth distrusting.
