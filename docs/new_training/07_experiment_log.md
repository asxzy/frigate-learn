# 07 — Experiment Log

Every empirical check that informs a design decision. Entries are append-only and
record the *actual* command and output, not a summary of intent. Anything not
listed here is unverified and must not be described as working.

Environment for all entries unless stated otherwise:

```
ultralytics 8.4.220
torch 2.15.0
python 3.11.12
host: macOS arm64 (Apple Silicon), no CUDA device
repo: /Users/asxzy/.local/share/opencode/worktree/a0af10/jolly-mountain @ 863ab7d
venv: .venv (uv venv --python 3.11; uv pip install -e ".[dev,web,ml]")
```

---

## EXP-000 — Baseline test suite before any new code

**Why:** every later regression claim needs a baseline that is attributable.

```console
$ .venv/bin/python -m pytest -p no:warnings 2>&1 | tail -1
1 failed, 655 passed, 1 skipped
```

The single failure is `tests/test_config.py::test_live_config_background_block`,
which asserts properties of an operator `config.yaml` that does not exist in this
checkout:

```console
$ .venv/bin/python -m pytest tests/test_config.py::test_live_config_background_block -q
>       assert cfg.collection.background.enabled is True
E       AssertionError: assert False is True
```

**Conclusion:** pre-existing and environmental. It is excluded from regression
accounting, and its continued presence is expected.

---

## EXP-001 — Ultralytics raw head output differs between train and eval mode

**Why:** knowledge distillation needs raw, anchor-aligned tensors. If train-mode
and eval-mode outputs are structurally different, the KD implementation must pick
one deliberately.

```console
$ .venv/bin/python probe3.py
=== raw pre-NMS output of eval model
type <class 'tuple'> len 2
pred torch.Size([1, 6, 2100]) min/max 2.0111101548536686e-05 57.73711395263672
scores range 5.350328687037109e-12 0.18978430330753326
raw keys ['boxes', 'scores', 'feats'] boxes torch.Size([1, 64, 2100]) scores torch.Size([1, 2, 2100])
```

and in train mode (earlier probe, same checkpoint):

```
train-mode forward -> dict keys ['boxes', 'scores', 'feats']
boxes  (1, 64, 2100)     scores (1, 2, 2100)
```

**Findings:**

1. Train mode returns a **dict**; eval mode returns a **tuple**
   `(pred, raw_dict)`. `pred` is `(B, 4+nc, A)` already decoded to input-image
   pixels with sigmoided class scores.
2. `boxes` is `4 * reg_max` channels (64 = 4 × 16), i.e. DFL distances, not
   coordinates. `scores` is `nc` channels — **there is no objectness channel**.
3. Anchor count 2100 for a 320×320 input: 40² + 20² + 10² = 2100.

**Consequences:** KD must read the raw dict (decision D-006); the objectness
term must be a documented proxy (D-007); KD on `pred` would be non-differentiable
because it is post-decode and (in the full pipeline) post-NMS.

---

## EXP-002 — `model.args` must be a namespace before `init_criterion()`

**Why:** the first probe attempt at building a criterion failed.

```
$ .venv/bin/python probe_ul.py
... crit(preds, batch) ...
AttributeError / TypeError raised from v8DetectionLoss.__call__
```

Root cause: a model built from `yolov8n.yaml` (or loaded from a checkpoint)
carries `model.args` as a plain `dict`, while `v8DetectionLoss` reads attributes
(`self.hyp.box`, `self.hyp.cls`, …) off an `IterableSimpleNamespace`.

**Verified fix:**

```python
from ultralytics.cfg import get_cfg
model.args = get_cfg({"imgsz": imgsz, "box": 7.5, "cls": 0.5, "dfl": 1.5})
criterion = model.init_criterion()   # v8DetectionLoss, works
```

Confirmed working by EXP-003.

---

## EXP-003 — A real `YOLO.train()` run, and what its artifacts contain

**Why:** the output contract (EXP-006) and checkpoint contract (EXP-005) must be
copied from a real run, not from documentation.

```console
$ .venv/bin/python probe2.py
...
100%|██████████| 2/2 [00:0x<00:00, ...]
results saved to .../probe_runs/probe
```

Produced `weights/best.pt`, `weights/last.pt`, `results.csv`, `args.yaml`.

`results.csv` header, byte-for-byte:

```
epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2
```

**Consequence:** `RESULTS_HEADER` in `engine/checkpoint.py` is pinned to this
exact string and asserted in a test (decision D-014).

---

## EXP-004 — Verified API surface (the allowlist)

**Why:** the mandate forbids invented APIs. Every symbol the pipeline imports was
imported here first.

```console
$ .venv/bin/python -c "from new_training import compat; print(compat.probe_apis())"
{'YOLO': 'ultralytics.YOLO', 'DetectionModel': 'ultralytics.nn.tasks.DetectionModel',
 'load_checkpoint': 'ultralytics.nn.tasks.load_checkpoint',
 'v8DetectionLoss': 'ultralytics.utils.loss.v8DetectionLoss',
 'TaskAlignedAssigner': 'ultralytics.utils.tal.TaskAlignedAssigner',
 'make_anchors': 'ultralytics.utils.tal.make_anchors',
 'dist2bbox': 'ultralytics.utils.tal.dist2bbox',
 'bbox_iou': 'ultralytics.utils.metrics.bbox_iou',
 'build_yolo_dataset': 'ultralytics.data.build.build_yolo_dataset',
 'YOLODataset': 'ultralytics.data.dataset.YOLODataset',
 'check_det_dataset': 'ultralytics.data.utils.check_det_dataset',
 'DetectionValidator': 'ultralytics.models.yolo.detect.DetectionValidator',
 'ModelEMA': 'ultralytics.utils.torch_utils.ModelEMA',
 'strip_optimizer': 'ultralytics.utils.torch_utils.strip_optimizer',
 'get_cfg': 'ultralytics.cfg.get_cfg',
 'torch': 'torch 2.15.0'}
```

Note the correction this probe forced: `attempt_load_one_weight` **does not
exist** in 8.4.220 (it was removed); the current symbol is
`ultralytics.nn.tasks.load_checkpoint(weight, device=None, inplace=True,
fuse=False) -> (model, ckpt)`. The compat gate caught this at startup, which is
exactly what it is for.

Other signatures read from the installed package:

```
ModelEMA.__init__(self, model, decay=0.9999, tau=2000, updates=0)
ModelEMA.update(self, model)
make_anchors(feats, strides, grid_cell_offset=0.5)
dist2bbox(distance, anchor_points, xywh=True, dim=-1)
DetectionValidator.__init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None)
DetectionValidator.__call__(self, trainer=None, model=None, **kwargs)
check_det_dataset(yaml) -> {'channels','names','nc','path','train','val','yaml_file'}
get_cfg() -> namespace with task='detect', imgsz=640, rect=False, fraction=1.0
```

---

## EXP-005 — Real checkpoint key set

**Why:** the deployment checkpoint must be loadable by `YOLO(path)` and by the
Hailo export path. The resume state must not pollute it.

```python
ckpt = torch.load(".../probe_runs/probe/weights/best.pt", weights_only=False)
sorted(ckpt)
```

```
['best_fitness', 'date', 'docs', 'ema', 'epoch', 'git', 'license', 'model',
 'modelopt', 'optimizer', 'scaler', 'stopper', 'train_args', 'train_metrics',
 'train_results', 'updates', 'version']
```

`strip_optimizer` then sets `optimizer=None`, `ema=None`,
`best_fitness=None` on the final artifact.

**Consequence:** resumability state cannot live in `best.pt` without either
polluting the deployment artifact or being erased by `strip_optimizer`. It lives
in `checkpoints/resume_state.pt` (decision D-003).

---

## EXP-006 — `YOLO(path).predict()` works on a stripped checkpoint

**Why:** this is the downstream consumer contract (benchmark, gate, webapp,
Hailo export).

```console
$ .venv/bin/python -c "
from ultralytics import YOLO
m = YOLO('.../probe_runs/probe/weights/best.pt')
print(m.names, sum(p.numel() for p in m.model.parameters()))
print(m.predict('.../probe_ds/images/val/x.jpg', verbose=False)[0].boxes.shape)
"
{0: 'person', 1: 'cat'} 3138246
torch.Size([0, 6])
```

**Conclusion:** an ultralytics-conventional stripped checkpoint with a
dataset-sized head loads and predicts. 3,138,246 parameters for a 2-class
YOLOv8n (vs 3,157,200 for 80 classes), consistent with `nc`-dependent head
channels.

---

## EXP-007 — `build_yolo_dataset` vs an explicit path list

**Why:** the sampler needs control over order, and `build_dataloader` has no
sampler seam.

`build_yolo_dataset(cfg, img_path, batch, data, mode, rect, stride)` works and
returns a `YOLODataset`, but it derives the image list itself (walking a
directory or reading a `.txt`), and `build_dataloader` accepts only `shuffle` or
a `DistributedSampler` (verified by reading the installed source).

`YOLODataset(img_path=[...])` was therefore probed directly: it accepts an
explicit list, keeps label resolution working via `img2label_paths` (which maps
`images/<split>/x.jpg` → `labels/<split>/x.txt`), and `YOLODataset.collate_fn`
is a usable `staticmethod`.

**Consequence:** own `DataLoader` over `YOLODataset` (decision D-012). One
non-obvious detail discovered while probing: `BaseDataset.get_img_files` *sorts*
the collected paths, so dataset index `i` is the `i`-th path of the **sorted**
list — the loader must sort its own path list and build the index→`SampleMeta`
mapping in that same sorted order, or sampler indices and dataset indices
disagree. This is documented in `data/loader.py` and covered by an integration
test.

---

## EXP-008 — `DetectionValidator` end-to-end

**Why:** training-time fitness must come from the same machinery the operator
sees in `results.csv`.

```python
from types import SimpleNamespace
from ultralytics.models.yolo.detect import DetectionValidator
validator = DetectionValidator(args=SimpleNamespace(data=str(yaml), imgsz=160, ...))
metrics = validator(model=loaded_model)
```

Returns a dict containing `metrics/precision(B)`, `metrics/recall(B)`,
`metrics/mAP50(B)`, `metrics/mAP50-95(B)` and `fitness`.

**Consequence:** `evaluation/validator.py` wraps this instead of hand-rolling
mAP (decision D-013), while the repo's own `evaluation.metrics` remains the
source for the acceptance report.

---

## EXP-009 — Device parity: 76 combinations agree with the legacy resolver

**Why:** `new_training.engine.device` is a re-implementation (D-004/D-016), so it
must not drift.

```console
$ .venv/bin/python -m pytest tests/new_training_v2/compatibility/test_device_parity.py -q
........................................................................ [ 94%]
....                                                                     [100%]
```

76 tests: 17 requests × 4 probe states (no-cuda/no-mps, no-cuda/mps, cuda×1,
cuda×2), each compared against `frigate_learn.training.device.resolve_device`,
plus MPS-fallback-env behaviour and the torch-absent paths.

---

## EXP-010 — Foundation + compatibility suite state

```console
$ .venv/bin/python -m pytest tests/new_training_v2 -q
........................................................................ [ 40%]
........................................................................ [ 80%]
....................................                                     [100%]

$ .venv/bin/python -m pytest -p no:warnings 2>&1 | tail -1
1 failed, 835 passed, 1 skipped
```

**Conclusion:** the new suite passes, and the only failure in the combined run is
the pre-existing EXP-000 environmental one. Pass count grew from 655 to 835 with
no new failures.

---

## EXP-011 — The independence gate found a real violation in my own code

**Why:** recorded because it demonstrates the gate works and because the
violation was mine, not a subagent's.

`new_training/config.py` initially did
`from frigate_learn.training.candidates import resolve as resolve_candidate`,
which violates the mandate. `test_independence.py` (AST-based, not grep-based)
failed with:

```
new_training/config.py imports legacy training: ['frigate_learn.training.candidates']
```

The same run flagged inline `# ---` section banners, which the repo's
no-comments convention forbids. Both were fixed: the registry was re-implemented
with a parity test (D-016) and the banners removed.

**Conclusion:** the independence property is enforced mechanically, not by
review discipline. A future import added by anyone fails the build.

---

## EXP-012 — The `Detect` head *does* contain BatchNorm; the KD raw-forward is still safe

**Why:** D-006 originally justified the teacher's raw-forward by claiming the
`Detect` head has no BatchNorm, so flipping its `training` flag could not change
numerics. Subagent D's implementation notes contradicted that claim, so it was
checked directly rather than left as an unverified assertion in a decision record.

```console
$ .venv/bin/python - <<'PY'
import torch
from torch import nn
from ultralytics import YOLO

m = YOLO("yolov8n.pt").model
head = m.model[-1]
bns = [(n, mod.training) for n, mod in head.named_modules() if isinstance(mod, nn.BatchNorm2d)]
print("BN modules inside Detect head:", len(bns))
print("head type:", type(head).__name__)

m.eval()
x = torch.rand(1, 3, 160, 160)
with torch.no_grad():
    pred, raw = m(x)
nbt_before = {n: int(mod.num_batches_tracked) for n, mod in head.named_modules()
              if isinstance(mod, nn.BatchNorm2d)}
head.training = True
with torch.no_grad():
    raw2 = m(x)
after = {n: mod.training for n, mod in head.named_modules()}
nbt_after = {n: int(mod.num_batches_tracked) for n, mod in head.named_modules()
             if isinstance(mod, nn.BatchNorm2d)}
print("children still in eval:", all(not v for k, v in after.items() if k))
print("num_batches_tracked unchanged:", nbt_before == nbt_after)
print("boxes bit-identical:", torch.equal(raw["boxes"], raw2["boxes"]))
print("scores bit-identical:", torch.equal(raw["scores"], raw2["scores"]))
print("max abs diff boxes:", float((raw["boxes"] - raw2["boxes"]).abs().max()))
PY
```

```
BN modules inside Detect head: 12
head type: Detect
children still in eval: True
num_batches_tracked unchanged: True
boxes bit-identical: True
scores bit-identical: True
max abs diff boxes: 0.0
```

**Findings:**

1. The claim "the Detect head has no BatchNorm" is **false**. There are 12
   `BatchNorm2d` modules: six in the box branch `cv2`, six in the class branch
   `cv3`.
2. Flipping `head.training = True` is still safe, but for a different reason:
   it is a plain attribute assignment, and `nn.Module` propagates mode changes
   only through `train()`. Every child module — hence every BN — stays in eval
   mode and keeps using running statistics.
3. The raw dict obtained this way is bit-identical (`torch.equal`, max abs diff
   `0.0`) to the dict embedded in the eval-mode `(pred, raw)` tuple, and no
   `num_batches_tracked` counter moves.

**Consequence:** D-006 was corrected, and `models/teacher.py` re-checks the
"children stay in eval" property on every forward instead of trusting this
result — a future Ultralytics release could implement `Detect.forward`
differently. This entry exists because an unverified justification in a decision
record is worse than no justification: it would have been cited as proof.

---

## EXP-013 — The KD confidence gate can silence two of three terms, silently

**Question.** After the BN fix (EXP-012), is the distillation loss actually
contributing anything to a real run?

**Method.** Build `yolov8n` with the pipeline's own `build_student`, put a
`Teacher` on identical weights, and read the raw pre-NMS `scores` tensor. Count
anchors whose teacher confidence clears the default `score_threshold = 0.5`.
Then run `DistillationLoss` on identical weights, and again after perturbing the
student by `N(0, 0.05)`.

**Results.**

Identical weights, batch of 2 at `imgsz=160`, rebuilt 2-class head:

```console
kd_total = 4.19e-09   kd_cls = -0.0   kd_obj = 8.38e-09   kd_box = 0.0
```

The `kd≈0` invariant from EXP-012 now **passes** (it was `3.29e-03` before the
teacher BN fix). But `kd_cls` and `kd_box` are exactly zero in *both* the
identical and the perturbed case:

```console
identical  : total=0.000000 cls=-0.000000 obj=0.000000 box=0.000000
perturbed  : total=0.000053 cls=-0.000000 obj=0.000107 box=0.000000
```

Anchor census on real images (`bus.jpg`, train-mode BN, batch statistics):

| `imgsz` | batch | max pre-NMS score | anchors > 0.5 | of |
|---|---|---|---|---|
| 160 | 16 | 0.33 | **0** | 8 400 |
| 320 | 16 | 0.66 | 64 | 33 600 |
| 640 | 8 | 0.87 | 116 | 67 200 |

With the thresholds forced to `0.001` the same perturbed pair gives
`kd_cls = 5.5e-02`, `kd_box = 1.39e+02` over 250 anchors — the terms are
implemented correctly, they are simply gated out.

**Finding.** The class and box KD terms score only *pre-NMS* anchors above 0.5
teacher confidence. A detection at 0.5 after NMS is routine; the same object's
individual anchors sit far below it, so at small `imgsz` the gate can select
**zero** anchors. The objectness term is unmasked, so it keeps reporting a
healthy non-zero value. The result is a run whose loss table shows
`kd_obj ≈ 1e-4` while `kd_cls` and `kd_box` are dead — it looks like it is
distilling three terms and is distilling one.

**Why this is not an error.** The right gate is dataset- and resolution-
dependent, and a small anchor count is legitimate. Zero is the case that means
the term is not doing anything.

**Action.** `DistillationLoss._warn_if_starved` now logs once per loss object
when either gate selects no anchors, naming the thresholds in force and the
remedy (`raise imgsz`, lower the thresholds, or accept objectness-only
distillation). Pinned by `tests/new_training_v2/unit/test_kd_starvation_warning.py`
(5 tests: warns once, names thresholds, catches partial starvation, stays silent
on healthy counts, does not perturb numerics).

**Open.** This is observability, not a fix. The default 0.5 gate is inherited
from the original design; whether it is the right operating point at the
deployment `imgsz` is unmeasured on real Frigate crops (KI-004).

---

## EXP-014 — End-to-end CLI verification found three real defects

**Question.** Do `train-v2 --real`, `--resume`, `--evaluate` and
`--validate-only` work as documented, through the actual `frigate-learn`
entry point rather than a test harness?

**Method.** Build a throwaway config plus a synthetic 2-class dataset
(8 train / 4 val), then run the real CLI against it on CPU.

**Results, and what each run exposed.**

`train-v2 yolov8n v001 --real` — works. Produced `weights/{best,last}.pt`,
`results.csv`, `args.yaml`, `manifest.json`, `run.json`,
`checkpoints/resume_state.pt` and both log streams. The KD starvation warning
from EXP-013 fired exactly once, as designed.

`--resume <run-dir>` — **failed**: `CheckpointMissingError: checkpoint
training/yolov8n-v001 does not exist`. The CLI declares `--resume` as
`click.Path(file_okay=False)` and documents "Resume from a run directory", but
`Trainer` expects the sidecar *file*. The value was passed straight through.

`--validate-only` — **silently dry-ran**. `--dry-run` is the CLI default and
`run()` checked it *before* `validate_only`, so the explicit action was swallowed
by the default. Exit code 0, plausible summary, nothing measured.

`--validate-only` (after fixing precedence) — **scored the wrong network**. It
fell back to `config.weights` (the pretrained start) even though the run
directory contained a `weights/best.pt` from the training run that had just
finished. The CLI's own help says the default is "the run's best.pt".

**Fixes.**

1. `engine/pipeline.py::resolve_resume_path` translates `--resume` into the
   sidecar: a run directory → `checkpoints/resume_state.pt`, a sidecar used as
   given, `<run>/resume_state.pt` → `<run>/checkpoints/resume_state.pt`. A
   missing state raises with every candidate path listed, because a resume that
   silently becomes a fresh run is the expensive failure.
2. `pipeline.run` checks `validate_only` before `dry_run`: an explicit action
   outranks a default.
3. `validate_run` prefers explicit `--weights`, then this run's
   `weights/best.pt`, then `config.weights` — and records the chosen path in
   `metrics["checkpoint"]` so the numbers are attributable.

**Verified after the fixes.** `--resume <run-dir> --epochs 2` appended epoch 1
to the existing `results.csv` (`0`, then `1`) and preserved `run_id` and
`created_at`. `--evaluate` wrote `before_after.json` in the exact schema
`webapp/queries.py::_read_before_after` parses. `--validate-only` reported
`weights=<run>/weights/best.pt`.

**Regression tests.** `unit/test_resume_path_resolution.py` (8) and
`integration/test_validate_only.py` (3).

**One thing deliberately not changed.** `--evaluate` without `--real` still
dry-runs, because it is a training modifier rather than a standalone action. I
tried improving the dry-run stdout message and the byte-exact legacy-parity test
caught it: `train-v2` must print exactly what `train` prints. The wording stays
as it is and the constraint is documented in `01_architecture.md`.

---

## EXP-015 — `label_space=coco80` masking was documented but never implemented

**Severity: CRITICAL.** This is the finding that would have shipped a broken
deployment.

**How it was found.** KI-007 claims the `coco80` mask is re-implemented in this
package and "a gradient test asserts the masked columns receive exactly zero
gradient". I went looking for that test in order to verify the mitigation. There
was no test, and there was no implementation: `grep -rn "coco80" new_training/`
matched only `data/metadata.py`, `engine/resume.py` and `engine/trainer.py`, none
of which touch the loss.

**Measured consequence.** `yolov8n`, 80-class head, a two-class dataset
(`person`, `cat`), one backward pass, no mask:

```console
model.22.cv3.0.0.conv.weight   trained cols grad    67.56   frozen cols grad  7432.93
model.22.cv3.2.0.conv.weight   trained cols grad   216.65   frozen cols grad  5053.37
```

The 78 unconfigured columns absorbed **5 053** of gradient against the 217 that
reached the two configured ones. The classification term is a per-anchor BCE
against an all-zero target for every unconfigured class, so an ordinary fine-tune
was actively teaching the model that a bus is not a bus. That is exactly the
outcome D-005 exists to prevent, and it would not have shown up in mAP on
`person`/`cat` — the run would have looked like a success.

**Fix.** New `new_training/losses/class_space.py` plus a masked path in
`NativeDetectionLoss`:

* `mask_cls_loss` multiplies the BCE by a `(1,1,nc)` mask and divides by the
  **trainable** target sum (not the full sum — using the full sum would scale the
  class term down by the frozen fraction, roughly 1/40 for an 80-class head with
  2 classes).
* `_masked_loss` replicates `v8DetectionLoss.get_assigned_targets_and_loss`
  step for step with only the class term changed, so box and DFL stay numerically
  identical to an unmasked run. Post-editing the native result cannot work: the
  frozen columns' BCE is already inside the native sum, so the gradient is already
  in the graph by then.
* `trainer._build_class_mask` applies it in `coco80` mode, records
  `class_space` in the event log, and skips it entirely for `subset` (where the
  head was built at the dataset's own `nc`, so a mask would be a no-op that
  falsely suggests the path ran).

**Verification — bit-identical to the legacy implementation.**

```console
legacy cls=7.32964516  ours cls=7.32964516  diff=0.000e+00
model.22.cv3.2.2.weight grad max abs diff: 0.0
```

And the mask demonstrably does what it claims:

```console
final class-logit conv, frozen columns:
  UNMASKED  model.22.cv3.2.2.weight  frozen grad = 4.0743
  MASKED    model.22.cv3.2.2.weight  frozen grad = 0.0000
```

**End-to-end.** A real `coco80` run now keeps `head nc = 80` and logs
`{"enabled": true, "indices": [0, 15], "trainable": 2, "reason": "coco80 head with 2 of 80 trainable"}`.

**Tests.** `compatibility/test_mask_parity.py` (21): index normalisation,
mask construction, denominator semantics, **bit-exact legacy parity for both loss
and gradient**, and — critically — the leak tests, which assert that unmasked
training *does* leak and masked training puts exactly zero into frozen columns.
Without that pair the parity tests could pass on a mask that is never applied.

**Secondary finding.** `data/metadata.py` flattened a `names` mapping into a
positional tuple, so a dataset whose `dataset.yaml` listed non-contiguous class
keys would have every annotation mislabelled (or silently dropped as
out-of-range). The real builder always emits contiguous `0..79`, so this was
latent rather than live, but it is now a hard error naming the offending keys.

**Why KI-007 did not catch this.** KI-007 described the masking as implemented
and cited a gradient test as the mitigation. Both statements were false, and the
known-issues entry was written from the design rather than from the code. The
lesson is recorded in `08_decisions.md` (D-018): a mitigation that is asserted in
a doc but has no failing test is not a mitigation.

---

## EXP-016 — The KD term silently defeated the `coco80` class mask

**Severity: CRITICAL.** EXP-015 fixed the detection loss; this is the second
half of the same defect, and it is the half that would have survived the fix.

**How it was found.** After implementing the mask (EXP-015) I did what the mask
is *for*: ran one real epoch and compared the deployed `best.pt` against the
pretrained `yolov8n.pt`, measuring per-row drift on the final class-logit conv.

```console
model.22.cv3.2.2.weight   trained cols mean|d| = 3.538e-03
                          frozen  cols mean|d| = 1.065e-03   (all 78 rows moved)
```

The gradient probe had said frozen columns receive exactly zero. They still
moved. Weight decay does not explain it — at `lr0=0.01`, `weight_decay=5e-4` the
per-step relative decay is `5e-06`, three orders of magnitude too small.

**Isolation.** Re-ran the same epoch with distillation disabled:

```console
KD ON : trained mean|d| = 3.538e-03   FROZEN mean|d| = 1.065e-03
KD OFF: trained mean|d| = 3.539e-03   FROZEN mean|d| = 0.000e+00
```

Exactly zero with KD off. **Distillation was the leak**, and distillation is on
by default (D-006), so *every* `coco80` run was affected even after EXP-015.

**Why.** Two KD terms touch the whole class axis:

* `kd_cls` is a **softmax over all `nc` columns**. Masking the detection BCE does
  nothing to it — the softmax normaliser and every column's log-prob still
  depend on the frozen logits, so gradient flows into them.
* `kd_obj` computes `p_any = 1 - prod_c(1 - sigmoid(z_c))`, a sum of `softplus`
  over **every** column. Same problem, smaller magnitude.

Both are documented as operating on raw head tensors (D-006), which is correct —
raw is where the class axis lives.

**Fix.** `DistillationLoss(..., class_mask=...)` plus `_masked(scores)`, which
fills frozen columns with `-1.0e4` before the softmax / softplus. Applied in
`_cls_term` and `_obj_term`; `kd_box` needs no mask because box regression is
class-agnostic.

`-1.0e4` rather than `-inf` is deliberate and was learned the hard way: the first
attempt used `-inf`, and `0 * -inf` inside `F.kl_div` produced `kd_cls = nan`,
poisoning the entire loss. A large finite negative drives the frozen columns'
softmax mass below float32 epsilon while keeping every product finite.

**Verified.**

```console
final class-logit conv, frozen-column gradient
  kd_cls: FROZEN=0.000e+00   trained=1.575e-06
  kd_obj: FROZEN=0.000e+00   trained=3.654e-05

one real coco80 epoch, deployed best.pt vs pretrained yolov8n.pt
  KD ON : trained=3.512e-03   FROZEN=0.000e+00
  KD OFF: trained=3.539e-03   FROZEN=0.000e+00
```

Trained columns still move, so KD is not silently disabled — only its access to
frozen columns is removed.

**Tests.** `test_mask_parity.py::TestDistillationRespectsTheMask` (4): zero
gradient for `kd_cls` and `kd_obj`, a leak test proving unmasked KD *does* leak,
and a liveness test proving trainable columns still receive KD gradient. Verified
non-vacuous by reverting `_masked` to the identity: both zero-gradient tests fail
(`assert 3.695e-07 == 0.0`), and pass again when restored.

**The general lesson.** EXP-015's mask was correct and tested, and the pipeline
was still broken, because a *different* loss term had independent access to the
same parameters. Freezing a class space is not a property of one loss term; it is
a property of the composite objective, and it has to be verified on the deployed
artifact rather than on any single term. That is why the regression test measures
`best.pt` against the pretrained weights instead of probing a loss function.

---

## EXP-017 — `fn_auxiliary` could push a frozen class column up

**Severity: MEDIUM** (the term is off by default, so this was latent rather than
live).

**How it was found.** EXP-016 established that class-space freezing is a property
of the *composite* objective, so every remaining term had to be audited for
class-axis access. `fn_auxiliary` reads exactly one column — the GT's own class —
which makes it look safe. It is safe only when that column is trainable.

**The failure case.** A dataset whose labels use a class the mask freezes (a
label-space mismatch, easy to produce when `label_space=coco80` and a dataset was
built with a different class mapping) would have the FN term raising the score of
that frozen column. Small, but it is the same direction of damage as EXP-016 and
it would be invisible in mAP on the configured classes.

**Fix.** `FnAuxiliaryLoss.compute` now refuses, naming the class and the reason,
when the GT's class column is masked out. The refusal is loud because the
underlying situation is always a misconfiguration — the dataset and the label
space disagree — and silently dropping the GT would hide it.

**Tests.** `unit/test_fn_auxiliary_mask.py` (3), using a four-method stub adapter
so the situation can be named exactly rather than hoped for from a random batch:
a trainable GT class is accepted and produces one eligible GT, a frozen GT class
is refused with the class id in the message, and `subset` mode (no mask) accepts
every class. Verified non-vacuous by disabling the guard: `DID NOT RAISE
FnAuxShapeError`.

The first test asserts `counts.eligible == 1` deliberately. Without it, the
refusal test could pass because the code path never ran at all — which is exactly
the vacuity that made EXP-015's "gradient test" claim meaningless.

**`l2_sp` audited and cleared.** It *does* apply gradient to frozen columns —
measured directly by perturbing one frozen class row by `+0.5` and reading the
gradient: `value = 1.0e-03`, `grad row 5 mean = +5.0e-05` (positive, so gradient
descent moves the weight back toward the reference), `grad rows 0-1 = 0.0` because
they were not perturbed. So the term is a *restoring* force that can only undo
drift, never teach the model a new association. Unlike EXP-016 it cannot damage a
frozen column, and it partially counteracts the weight-decay drift. Recorded with
numbers rather than an argument so the next audit does not have to redo it.

---

## EXP-018 — A run with an empty validation split completed and wrote a `best.pt`

**Severity: HIGH.** Not a training bug — a silent pass, which the repository
forbids in as many words.

**How it was found.** Auditing `_metric_view`, which projects a skipped validation
onto zeros:

```python
if payload.get("skipped"):
    return {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}
```

The question was whether that branch was reachable. It is. A dataset with a
`val` entry pointing at an empty directory produced:

```console
RUN COMPLETED with EMPTY val split
best.pt exists: True
run.json status: completed | validation: None | metrics: {}
```

**Why it matters.** Everything downstream reads validation. `best.pt` is the
epoch with the highest fitness; with every epoch at `0.0`, `best.pt` is whichever
epoch happened to win the `>` comparison first. Early stopping can never fire.
`run.json` records `status: completed` and *no field at all* saying validation was
skipped — so the deployment gate would compare a real baseline against zeros, and
an operator reading the run directory would see a successful run.

The repo's own rule is "a missing measurement fails loudly, never passes
silently". This was the missing-measurement case passing silently.

**Fix.** `Trainer._assert_validation_is_measurable` runs in `_prepare`, before any
model is built, and raises `TrainerError` when the val split is empty. The message
says what becomes meaningless, not just that a list was empty.

**Verified.**

```console
REFUSED: TrainerError
  the validation split is empty, so no metric in this run would mean anything:
  best.pt would be chosen arbitrarily among epochs that all score 0.0 and the
  deployment gate would compare against zeros.
```

**Tests.** `integration/test_validation_required.py` (2): the empty split is
refused, and a populated split still trains. The second test is not padding — a
guard that refused everything would pass the first test alone. Verified
non-vacuous by removing the call: the refusal test then fails because the run
completes.

**Note on the general shape.** This is the third defect of the same family
(EXP-015, EXP-016, EXP-018): a code path that produces a plausible-looking
artifact when its precondition is unmet. The first two were losses bypassing a
mask; this one is a metric defaulting to zero. The common fix is the same — make
the precondition explicit and fail at launch.

**Semantic note on `kd_obj` under a mask.** The objectness proxy is
`1 - prod_c(1 - sigmoid(z_c))`. Masking restricts the product to *trainable*
classes, so under `coco80` "objectness" means "one of the configured classes
fires" rather than "any COCO class fires". That is the correct target for a masked
fine-tune — distilling an anchor toward firing for `bus` when the head is
forbidden to learn `bus` pushes the student somewhere it cannot represent — but it
is a real change in meaning, not just a gradient filter. Measured on identical
weights with a perturbed teacher: masked `kd_obj = 0.0004`, unmasked `0.0008`.

---

## EXP-019 — masked `L_det` was `1/B` of the native value (CRITICAL)

**Found by** the independent reviewer (F-01), then reproduced here before fixing.

**The defect.** `NativeDetectionLoss._masked_loss` returned `loss.sum()`, while the
native public path returns `loss * batch_size`:

```python
def loss(self, preds, batch):
    batch_size = preds["boxes"].shape[0]
    loss = self.get_assigned_targets_and_loss(preds, batch)[1]
    return loss * batch_size, ...
```

So in the **default** label space the detection term was `1/B` of its documented
value while `λ_KD·L_KD`, `λ_SP·L_SP` and `λ_FN·L_FN` stayed at full scale. The
objective that was optimised was not `L = L_det + λ_KD·L_KD + λ_SP·L_SP + λ_FN·L_FN`.
The effective learning rate on detection also fell by `B`.

**Measurement (mine, before the fix).**

```console
B=1: native=9.551836  masked=9.551836  ratio=1.0000
B=2: native=29.455563 masked=14.727781 ratio=2.0000
B=4: native=52.722988 masked=13.180747 ratio=4.0000
```

The ratio is exactly `B`.

**Why the parity test missed it — and this is the important part.**
`test_mask_parity.py` computed the legacy side with
`get_assigned_targets_and_loss(...)` and the new side with
`NativeDetectionLoss(...)`. Both are the *unscaled helper*, so the missing
`* batch_size` cancelled on both sides. The comparison was structurally incapable
of seeing a global scaling error. This is D-018's failure shape a third time: the
mechanism was verified against the wrong reference.

**Fix.** `return loss.sum() * batch_size, items`, plus the invariant that should
have existed from the start: an **all-ones mask must be bit-identical to the native
public path** at every batch size. Masking nothing must change nothing, so any
scaling, gain or denominator error shows up immediately.

```console
B=1: native=9.551836   masked=9.551836   ratio=1.000000
B=2: native=29.455563  masked=29.455563  ratio=1.000000
B=4: native=52.722988  masked=52.722988  ratio=1.000000
B=8: native=113.472786 masked=113.472786 ratio=1.000000
```

**Tests.** Six new cases in `compatibility/test_mask_parity.py`: the all-ones mask
matches native at `B ∈ {1,2,4}`, scales like native at `B ∈ {2,4}`, and the legacy
comparison now runs through both sides' **public** `__call__` with a separate
total-loss test. Verified non-vacuous: reverting to `loss.sum()` fails 6 tests.

**Lesson recorded as a rule.** Compare public entry points, not internal helpers.
A helper comparison inherits the helper's contract, and the defect lived in the
two lines *between* the helper and the caller.

---

## EXP-020 — `coco80` could not run off CPU (HIGH)

**Found by** the reviewer (F-03). `build_mask(...)` defaults to CPU and the trainer
never moved it, so the default label space raised a device mismatch at the first
forward on MPS or CUDA. Probed directly: `RuntimeError: ... mps:0 and cpu`.

Every integration test pinned `device: "cpu"`, so the default configuration was
unrunnable on the only accelerator this host has while the suite stayed green.

**Fix.** `build_mask(..., device=self._device)` in `_build_class_mask`, plus a
device-move inside `DistillationLoss._masked` so a separately constructed loss
cannot fail at the first forward either.

**Verified on MPS.** Detection: `masked loss on MPS: 29.32229995727539`. KD with a
trainable mask: `kd_cls=0.0, kd_obj=0.0`. KD with a deliberately CPU-resident mask
and MPS scores: also `0.0` — the fallback path works.

**Tests.** Three in `compatibility/test_mask_parity.py::TestMaskFollowsTheDevice`:
`build_mask` honours its device argument; the masked detection loss runs off-CPU
and stays finite; a CPU mask with off-CPU scores is accepted. The first version of
the third asserted exact `0.0` and failed on MPS with `-2.98e-08` — my assertion was
wrong, not the code, and it is now a `1e-6` tolerance, which is the same fp16/ULP
lesson the reviewer raised about artifact checks.

---

## EXP-021 — resume compared almost none of the knobs it claimed to guard (CRITICAL)

**Found by** the reviewer (F-02), and it was worse than reported.

The trainer called `validate_resume(..., safe_overrides={"epochs": ...})`, and
`validate_resume` compares exactly the knobs it is handed. So `imgsz`, `batch`,
`lr0`, `seed`, `freeze` and `label_space: coco80 -> subset` were all accepted on
resume — the last rebuilding the head and training **unmasked**, which is EXP-015's
failure reachable through the resume path.

**Deeper defect found while fixing it.** Passing the full behaviour mapping was not
enough. `meta_from_config` recorded `new.optimizer.lr0` and `new.seed`, but the
trainer uses `config.lr0` (passed as an explicit keyword to `build_optimizer`) and
`config.seed`. Those are *different fields*:

```console
config.lr0 (what build_optimizer gets): 0.01
new.optimizer.lr0 (what resume RECORDS): None
after changing training.lr0 to 0.5 -> recorded still: None
RESULT: ACCEPTED  <-- a 50x LR change on resume is allowed
```

and the same for seed: `training.seed=11` and `training.seed=999` both recorded
`1234`.

**Fix.** `Trainer._current_behaviour()` derives the mapping from the same function
that *wrote* the payload, so the two sides cannot drift in naming or nesting.
`meta_from_config` now records the **effective** values via `_effective_seed` and
`_effective_optimizer_value`, whose precedence deliberately mirrors
`build_optimizer`'s (run-level config, then the block, then the default). The
record describes the run, not the config file.

**Verified.** `lr0 0.01 -> 0.5` REFUSED, `seed 11 -> 999` REFUSED, `lrf` REFUSED,
`imgsz`, `batch`, `freeze`, `label_space` all REFUSED, unchanged ACCEPTED.

**Tests.** Seven parametrised cases through `train_run` (the trainer's real call
shape, not `validate_resume` directly) plus `test_resume_accepts_an_unchanged_config`
so a pipeline that refused everything could not pass. Verified non-vacuous:
restoring `{"epochs": ...}` fails 6 of the 7.

One case needed a different assertion: `label_space` is refused by the
**head-rebuild guard** (`nc=80 does not match nc=2`), not by resume. That is still
a refusal, but relying on it means the resume layer itself does not protect a
label-space change — pinned separately by
`test_the_label_space_refusal_is_specific_to_the_head_not_the_resume`, which
exercises `validate_resume` directly and shows it refuses on its own terms.

---

## EXP-022 — early stopping could never fire during a zero-fitness plateau (HIGH)

The rule was `improved = value > best_fitness or best_fitness == 0.0`, copied from
ultralytics. It reads like a first-epoch allowance but is not: while fitness stays
zero the second clause is *permanently* true.

```console
epoch=0 best_epoch=0 improved=True stop=False
epoch=1 best_epoch=1 improved=True stop=False
...
epoch=11 best_epoch=11 improved=True stop=False
```

`best_epoch` follows the current epoch, so `epoch - best_epoch` is always 0 and
patience is unreachable. A run that genuinely cannot learn — mislabelled data, a
frozen backbone, an unlearnable class space — would burn its whole epoch budget
with early stopping silently off. Same family as EXP-018: a configured safeguard
that cannot fire.

**Fix.** The exception is narrowed to the first epoch only
(`value > best_fitness or (best_fitness == 0 and best_epoch == 0 and epoch == 0)`).
`value > best_fitness` already handles the 0 → positive transition, so the wider
clause bought nothing there; its only effect was suppressing patience on a
plateau. Default patience is `0` (disabled), so only opted-in runs change.

**Verified.** `patience=3` at fitness `0.0` stops at epoch 3. A normal run
(`0.0, 0.0, 0.3, 0.35, 0.35, 0.35`) still improves at epoch 0 (as the first epoch
must, to have a `best.pt`), then again at 2 and 3, and stops on schedule.

**Tests.** Three in `unit/test_engine_state_and_artifacts.py`, including
`test_the_first_epoch_is_still_always_an_improvement` so the remaining leniency is
asserted rather than left to be removed by accident.

---

## EXP-023 — the trailing accumulation group was divided by `grad_accum` (HIGH)

Every batch was divided by the constant `grad_accum`, including the trailing
partial group. With `batches_per_epoch=4, grad_accum=3` the groups are `[3, 1]` and
the single-batch step carried `1/3` of its batches' mean gradient — so half that
epoch's steps were mis-weighted, and every epoch of a dataset whose batch count is
not a multiple of `grad_accum` ended with one systematically small step.

The module docstring claimed the opposite ("with the divisor actually used"), which
is how the claim survived review.

**Fix.** `divisor = min(accum, per_epoch - (batches - pending))`, computed before
the batch is processed. The first version I wrote used `per_epoch - batches`, which
under-divides mid-group and produced `[3, 3, 2, 1]`; the test caught it. The
subtraction of `pending` is the whole fix: the group's size is fixed at its start.

**Tests.** `integration/test_grad_accum_divisor.py` (7). Five parametrised
arithmetic cases plus a real `Trainer._loop` driven with a stub loader that records
the divisor of every step, asserting `[3, 3, 3, 1]`. Verified non-vacuous:
restoring the constant divisor fails with `[3, 3, 3, 3]`.

---

## EXP-024 — eight FN-auxiliary tests skipped unconditionally (HIGH)

All eight `TestUnreachableCase` / `TestEligibleCase` / `TestNumericalForm` tests
guarded on `if assignment.fg_mask.sum() > 0: pytest.skip(...)` with a `0.2` box on
an unseeded random input. TAL always assigns a 20%-of-image box, so the guard always
fired.

```console
SKIPPED [1] ...:124 ...:140 ...:156 ...:171 ...:186 ...:202 ...:219 ...:249
```

D-008 ("unreachable GT counted and skipped, no fake gradient") therefore had **zero
executed coverage**, and the eight skips were counted in the suite's skip total so a
green run looked like evidence.

**Fix.** A `0.01` box, which leaves `fg_mask=0` deterministically at `IMGSZ=128`,
and the guard became an **assertion**:

```python
assert int(assignment.fg_mask.sum()) == 0, "the fixture failed to construct the case under test: ..."
```

`pos_iou` was also split from `0.01` to `0.0001`: at `0.01` the tiny box is
*unreachable* (no anchor clears that IoU), which is the correct fixture for the
unreachable tests but the wrong one for the eligible tests. Both branches now
execute: `unreachable=1` and `eligible=1, value=6.4486`.

**A contradiction surfaced immediately.** `test_weight_multiplies_the_value`
asserted that `weight=2.0` doubles what `compute()` returns. It does not — and
should not: `CompositeLoss` applies the weight, so doing it here too would square
it. The test had asserted the opposite of the code's documented contract for its
whole life and no one noticed, because it never ran. It now pins the real contract
(`compute()` returns the unweighted term) with a liveness assertion
(`counts.eligible == 1`, `value > 0`) so an empty penalty list cannot satisfy it.

**Verified.** 20 tests, zero skips. Forcing `counts.eligible += 0` fails 3 of them.

Inputs are now drawn from a seeded generator (`FIXTURE_SEED`), because assignment
depends on decoded predictions and an unseeded `randn` made "is this GT
assignable" depend on how many random numbers earlier tests happened to draw —
the same fragility, in the fixture rather than the code.

---

## EXP-025 — a skipped baseline was written as a zero delta (MEDIUM)

`_segment` projected any payload onto the four `before_after.json` keys, including
`{"skipped": True}`, producing `map50: 0.0`. `write_before_after` then recomputed
the delta from that.

```console
segment: {'name': 'original', 'map50': 0.0, 'recall': 0.0, 'latency_ms': 0.0}
=> delta.map50 = 0.42 which is indistinguishable from a real 42-point gain
```

An empty val split or a missing baseline checkpoint would have advertised the
**maximal** possible improvement in the artifact the webapp reads.

**Fix.** Both `_segment` implementations (the pipeline's and `artifacts`', which
are separate functions on the same path) refuse a skipped segment, naming which
half was unmeasured and carrying the validator's reason forward. A new
`MeasurementError` distinguishes "the report would be a lie" from "the run failed".

**Tests.** `unit/test_before_after_measurement.py` (3): a skipped segment is
refused with its reason, a **real** `0.0` is still writable (bad news is a
measurement, and refusing it would hide the most important run there is), and the
artifact is not created when a segment is skipped.

---

## EXP-026 — `epochs` was documented safe on a false premise (MEDIUM)

`SAFE_KEYS` said extending training "continues the same trajectory; the scheduler
has already been stepped to the current epoch, so the remaining schedule is
unaffected." The trainer rebuilds the schedule from the *current* `epochs` and
recomputes `lr = lr_at(epoch)` every epoch.

```console
epoch 10: lr(epochs=50)=0.008493  lr(epochs=100)=0.009278  ratio=1.092
epoch 25: lr(epochs=50)=0.005265  lr(epochs=100)=0.007731  ratio=1.468
epoch 40: lr(epochs=50)=0.002037  lr(epochs=100)=0.006184  ratio=3.036
```

Extending a stalled run would have jolted it with a 3× learning rate exactly at
resume. The classification was either wrong or the implementation was; making it
true is better than downgrading it, because extending a run is a normal operation.

**Fix.** `Trainer._restore_schedule_span` rebuilds the schedule with the **recorded**
span before the first resumed epoch, so the remaining curve is the curve the
checkpoint was trained on. The loop bound still comes from the current config,
which is the part that is genuinely safe. The event log records
`resume_schedule` with both spans and the LR at the resumed epoch.

**Verified** on the real path. Run 8 epochs, resume with 16: the resumed epoch used
`lr=1e-05`, the original curve; without the restore it used `0.0005875`, a **59×**
jump. `SAFE_KEYS` now describes what the code does and points at the test that
keeps it true.

---

## EXP-027 — `objectness_proxy_logit` returned `nan` gradients below −120 (LOW)

`S = sum_c softplus(z_c)` rounds to `0.0` once every logit is below about `-120`.
Then `expm1(-S) = -0.0`, `log(-0.0) = -inf`, and the backward pass yields `nan`.

```console
logit=  -50.0 out=-1.5000e+02 grad|sum|=3.0000e+00 finite=True
logit= -130.0 out=-inf        grad|sum|=nan       finite=False
logit= -200.0 out=-inf        grad|sum|=nan       finite=False
```

`yolov8n` never reaches that region (minimum observed `-15.7`), so this was latent.
But the head is fine-tunable and a diverged run can get there, and one `nan`
gradient destroys every parameter from that step onward.

**Fix.** Floor `S` at `OBJECTNESS_S_FLOOR = 1e-30`. The saturated case becomes a
finite `-69.08` with zero gradient, which is the correct limit: a class
configuration that confident should not receive an objectness push. The ordinary
range is unchanged (asserted against the unfloored formula at `-15, 0, +30, +100`).

**Tests.** Six in `unit/test_losses_distillation.py`: finite value **and** finite
gradient at `-15, -50, -120, -130, -200, -10000`; the ordinary range unchanged; the
saturated limit contributes exactly zero gradient.

---

## Corrections to my own earlier measurements

Two things the reviewer caught that were wrong in the *recorded evidence*, not the
code:

1. **Axis.** The final class conv is `(nc, hidden, 1, 1)`, so a class is an output
   **row** of the weight tensor, while it is a **column** of the `scores` tensor
   `(B, nc, anchors)` that the loss sees. EXP-015/EXP-016 measured the weight with
   `weight[class]` (correct), but the prose said "columns" without distinguishing
   the two tensors. Re-probed to be certain: row-wise frozen gradient is exactly
   `0.0000e+00` while the same tensor read column-wise would show
   `142.1768` of apparent leak — measuring hidden-feature columns, which
   legitimately receive gradient from every class. `class_space.py` now carries
   this distinction, because it is exactly the kind of thing that turns a correct
   test into a false alarm later.
2. **fp16 artifacts.** Checkpoints are saved as `float16`, whose median ULP at
   these magnitudes is `3.05e-05`. An artifact-level check reporting "exactly 0"
   cannot distinguish zero from zero-within-`3e-5`. All mask claims above are
   in-process fp32 measurements, which is what makes "exactly" defensible.

---

## EXP-028 — artifact-level verification of the mask through the real CLI

The loss-level tests prove the mask; they do not prove that a *run* applies it.
This is the check that matters, because EXP-016 happened precisely in the gap
between "the mask unit works" and "the shipped checkpoint is masked".

**Run.** `frigate-learn --config ... train-v2 yolov8n v002 --real --evaluate`,
`label_space: coco80`, 2 epochs, CPU, `imgsz=160`, on a synthetic dataset whose
`names` is the full 80-class COCO space with two configured classes.

**What the run recorded.**

```json
{"kind": "class_space", "enabled": true, "frozen_classes": 78,
 "indices": [0, 15], "trainable": 2, "total_classes": 80,
 "reason": "coco80 head with 2 of 80 trainable"}
```

**Deployed artifact** (`weights/best.pt`, fp32, compared against `yolov8n.pt`,
per-class rows of every `cv3.<level>.2.weight`):

```console
convs=3  TRAINABLE rows (0,15) max drift: 6.107065e-01
convs=3  FROZEN rows (78) max drift  : 0.000000e+00
```

Exactly zero on the 78 frozen rows, real movement on the two trainable ones. The
mask survives the whole path: config → `_build_class_mask` → `NativeDetectionLoss`
→ `DistillationLoss` → EMA → `strip_optimizer` → the file Hailo would export.

**A measurement error worth recording.** My first version of this probe checked
rows `2..79` against `0..1` and reported a leak of `6.1e-01`. The mask was fine —
`cat` is COCO index **15**, not `1`, so the probe was reading trainable row 15 as
frozen. The run's own `class_space` event carries the indices, which is why it is
logged: the correct check is "the complement of `indices`", never a hardcoded
range. Two of this project's three real defects were found by artifact-level
checks and one false alarm was created by one, so the rule is: check the artifact,
and read the indices from the run rather than from the class list's order.

---

## EXP-029 — a continuation rescaled the curve the run was launched with (HIGH)

My first fix for EXP-026 restored the recorded span unconditionally, which is
correct for finishing an interrupted run. It then turned out that a *completed*
run extended past its budget has no curve left: the recorded decay has already
reached `lrf`, so freezing the span put every added epoch at `1e-05`. Observed on
the real CLI:

```console
epoch,lr/pg0
0,0.0019
1,1e-05
2,1e-05      <- "extension" that trains at the floor of the schedule
3,1e-05
```

So the rule cannot be "always freeze" or "always rescale". It is keyed on whether
the checkpoint had already **finished** its recorded budget:

* **Interrupted** (`resume_epoch < recorded`) — keep the recorded span. The
  remaining planned epochs land on the curve the run was launched with.
* **Completed** (`resume_epoch >= recorded`) — rescale to the requested span,
  because the decay has nothing left to continue and added epochs are genuinely new
  work. The LR change is recorded in a `resume_schedule` event and warned about.

The first version of this fix was still wrong in a way the test did not catch,
because the fixture used the same `epochs` for the original and resumed runs. The
CLI showed it immediately:

```console
fresh 4-epoch run : 0.0007 0.0013 0.00067 1e-05
continued to 10   : 0.0007 0.0013 0.001   0.001   1e-05 ...   <- wrong
```

Epochs 2 and 3 of the original plan had been rewritten. Cause: EXP-030.

**Tests.** `test_continuing_a_run_keeps_the_original_lr_curve` (interrupt at epoch
2 of 8, resume with 12, require epochs 3–7 to match the original curve exactly and
the tail to sit at `lrf` with a warning) and
`test_extending_a_completed_run_does_not_pin_the_lr_at_lrf`. Verified non-vacuous
by reverting each branch: "always rescale" fails the first, "always freeze" fails
the second, and deleting the `lrf`-tail warning fails the first.

---

## EXP-030 — warmup was recorded configured but used clamped (HIGH)

`warmup_epochs` is clamped to `(epochs - 1) / 2` so a short run still has a decay
phase (D-024), which makes the **effective** warmup a function of the budget: the
default `3.0` is `1.5` for a 4-epoch run and `3.0` for a 10-epoch one.

`meta_from_config` recorded `new.optimizer.warmup_epochs` — the *configured* value —
while `_rescaled_schedule` carried the *current* schedule's warmup. So rebuilding a
4-epoch run's curve from a 10-epoch config moved warmup from `1.5` to `4.5` and
rewrote the learning rate of epochs the original run had already planned:

```console
recorded: epochs=4 warmup_requested=3.0
continued to 10: 0.0007 0.0013 0.001 0.001 1e-05 ...   (recorded curve: 0.00067 1e-05)
```

This is D-030 exactly — record the effective value, not the parallel config field —
repeated for a second knob after `lr0`/`seed`.

**Fix, in two parts, because one value cannot serve both jobs.**

1. `meta_from_config` records the **requested** warmup under `behaviour`, because
   that is the knob an operator sets and the one resume should compare. It also
   records the **effective** value under `meta.derived`.
2. `_rescaled_schedule(..., warmup_epochs=...)` takes an explicit warmup, and a
   continuation passes the recorded effective value. Only the extension branch uses
   the current schedule's warmup, because it is building a genuinely new curve.

**A second defect surfaced while fixing the first.** Recording the *clamped* value
as the compared knob made every extension look like an operator change — 4 epochs
clamps to `1.5`, 10 clamps to `3.0` — so resume refused with "warmup_epochs
changed" for a config nobody had touched:

```console
warmup_epochs changed: recorded 1.5, current 3.0 — a resumed step would land
elsewhere on the curve.
```

That refusal was the check working correctly on the wrong quantity. The knob is what
the operator asked for; the clamp is derived from it plus `epochs`, and `epochs` is
allowed to change.

**Tests.** `test_a_continuation_keeps_the_recorded_warmup` (asserts both recorded
values, then requires epochs 2–3 of the original plan to keep their LR) and
`test_a_longer_budget_does_not_count_as_a_warmup_change` (a pure extension must not
be reported as a warmup change). Verified non-vacuous: rebuilding with the current
warmup fails the first; recording the clamped value as the knob fails three,
including the refusal case.

---

## EXP-031 — `metrics.jsonl` wrote every epoch twice (MEDIUM)

Found by running the pipeline end-to-end on real data. `ExperimentLogger.log_epoch_end`
already writes the `metrics.jsonl` row, and `Trainer._loop` *also* called
`log_epoch(record)` for the same epoch, so every row appeared twice:

```console
$ wc -l logs/metrics.jsonl
12                       # for a 6-epoch run
$ python3 -c "...distinct epochs..."
total lines: 12 distinct epochs: 6
```

`results.csv` was correct (6 rows), which is why this survived: the CSV is written
by a different path. The duplicate is invisible in a log tail and corrupts any
consumer that treats the file as a sequence — a loss chart draws each epoch twice,
and `len(rows)` or a mean over the rows is wrong by a factor of two.

**Fix.** The trainer calls only `log_epoch_end`, which owns the row;
`log_epoch_end`'s docstring now states that a caller must not also call
`log_epoch`. **Test:** `test_metrics_jsonl_has_exactly_one_row_per_epoch` asserts
`[0, 1, 2]` for a 3-epoch run. Verified non-vacuous: restoring the extra call
produces `[0, 0, 1, 1, 2, 2]`.

---

## EXP-032 — the evaluation and diagnostics tree is never written (HIGH)

Found by inspecting the artifacts of a real run, not the logs. Every directory
under `evaluation/` and `diagnostics/` is created and left **empty**:

```console
$ find training/yolov8n-eval/evaluation training/yolov8n-eval/diagnostics -type f
$                                     # no output: zero files
```

`RunPaths.create()` makes `evaluation/{baseline,validation,final,reports}` and
`diagnostics/{confidence,dataset,false_negatives,sampling}`; nothing writes into
them. `validate()` returns its metrics in-process and only passes
`project`/`name` to Ultralytics so its *plots* could land there — and plotting is
disabled (`plots: False`), so nothing is produced at all.

**What this means.** Four deliverables in `04_evaluation_and_diagnostics.md` do not
reach disk on any run:

| Module | Deliverable | Called by the trainer? |
|---|---|---|
| `evaluation/camera_metrics.py` | per-camera table, worst camera | no |
| `evaluation/false_negatives.py` | the 5 GT-centric FN categories | no |
| `evaluation/comparison.py` | original-vs-student comparison | no |
| `evaluation/holdout.py` | holdout-camera evaluation | no |

The modules are correct and unit-tested in isolation (132 tests), and
`before_after.json` does work — but the per-class/per-camera report and the FN
taxonomy are only reachable by importing the modules by hand.

**Why the tests did not catch it.** They assert the *directories* exist
(`test_foundation.py`, `test_engine_state_and_artifacts.py`) and exercise the
evaluation modules directly. No test asserts that a *run* produces a report file,
so the wiring between the trainer and the evaluation package was never checked.
This is D-029 for the fourth time: a mechanism verified in isolation while nothing
called it.

**Status: CLOSED (EXP-034).** This is a wiring gap, not a numerical defect, and
closing it properly meant deciding where each report goes and what its schema
is. Recorded here rather than patched silently, because the honest state is that
the pipeline trains and evaluates but does not emit the diagnostics its
documentation describes.

---

## EXP-034 — wiring the reports exposed three more defects (HIGH, fixed)

Closing EXP-032 meant building the missing link, and the link turned out to be
where the bugs lived. None of the four report modules was wrong; every defect
was in the code that connected them.

### 34.1 No producer existed

`camera_metrics` and `false_negative_report` are pure functions over
`(Sequence[Detection], Sequence[GTRecord])`. The Ultralytics validator returns
aggregate metrics only, and `gt_matching.candidates_from_raw` returns *pre-NMS*
candidates while both report modules default to `post_nms` and refuse a mixed
population. Nothing in the pipeline produced a post-NMS pairing, which is why
the modules could be correct and unused at the same time.

`evaluation/predictions.py` is now that producer: letterbox with Ultralytics'
own `LetterBox` (so the decode ratio cannot drift from what the model saw),
forward in eval mode, `non_max_suppression`, then `scale_boxes` with the
recorded `ratio_pad`.

**Measured defect:** `scale_boxes` returns **pixels** in the original frame,
while `GTRecord.box` and `size_bucket` are normalized to the stored image.
Returning pixels compared a 320-pixel coordinate against a 0.5 fraction:

```console
first det: person [246.968, 239.4218, 361.605, 409.7952]   # pixels
box in [0,1]: False
first gt:  person [0.3958, 0.5708, 0.5727, 0.9483]         # normalized
```

Every detection scored as a false positive. After dividing by the original
`(width, height)`: `[0.3859, 0.5607, 0.5650, 0.9597]`, inside the unit square.

### 34.2 The comparison read five zeros and accepted

`build_payload` looks for `precision`/`recall`/`map50`/`map50_95` at the **top
level** of a payload; `CameraReport.to_dict()` nests them under `overall`.
Passing the report alone therefore produced:

```console
precision 0.0000 -> 0.0000 (+0.0000)
...
- all floors met with no material precision/recall tradeoff
Verdict: **accept**
```

while the true per-camera recall deltas were `+0.1538` (camA) and `+0.1795`
(camB). A student that destroyed every metric would have been accepted. Fixed by
flattening `CameraReport.overall` into the `validation` argument
(`_overall_block`).

### 34.3 A model that detects nothing was accepted

With 34.2 fixed, the null-model case surfaced: a student scoring
`recall 0.0000` against an original scoring `recall 0.0000` still returned
`accept`, because the policy only compared **deltas** and nothing had regressed.
A one-epoch model on four images legitimately produces this, so it is reachable
by any operator who stops a run early.

`ComparisonPolicy` gained two absolute floors on the candidate
(`min_candidate_recall=0.01`, `min_candidate_map50=0.01`). The delta floors
cannot catch a null detector: it is not a regression, it is the absence of a
detector, and the comparison must not certify it.

### 34.4 The holdout was not a holdout

The first wiring scored the held-out camera while the model had **trained on
it**, and `materialize_holdout` copies images and labels but no camera metadata,
so re-indexing the copy put every sample under `unknown`:

```console
Held out: camB; trained on: camA
| camera  | role       | samples | measured on  | recall |
| camA    | trained on | 29/0    | training_set | n/a    |
| camB    | held out   | 0/42    | holdout_eval | n/a    |
| unknown | trained on | 0/0     | training_set | 0.8605 |
```

A report headed "held out: camB" with no measured camB row. Two fixes:
`_apply_holdout` removes the held-out cameras from the sample set *before* the
loaders are built (so the claim "unseen camera" is true), and the evaluator
scores `selection.evaluation` rather than the materialised copy. The manifest
now records `extra.holdout` so the exclusion is auditable:

```json
{"held_out_cameras": ["camB"], "training_cameras": ["camA"],
 "train_samples": 29, "eval_samples": 42, "missing_cameras": []}
```

and the report attributes real numbers:

```console
| camA | trained on | 29/0 | training_set | 0.5000 | ... |
| camB | held out   | 0/42 | holdout_eval | 0.5813 | ... |
- mean recall trained-on cameras 0.5000 vs held-out cameras 0.5813 (gap -0.0813)
```

### Artifacts now written

```console
evaluation/reports/{evaluation,comparison,holdout}.{json,md}
diagnostics/false_negatives/false_negatives.{json,md}
diagnostics/confidence/confidence.json
diagnostics/dataset/population.json
```

Reports are written on **every** completed run, not only under `--evaluate`:
the diagnostics are a property of the run, and `--evaluate` only adds the
original-vs-student comparison.

### Revert verification (D-027)

Each fix was reverted and the new tests watched fail:

| Revert | Failing test | Observed |
|---|---|---|
| drop `validation=_overall_block(camera)` | `test_measure_flattens_overall...` | `assert 0.0 == 1.0` |
| drop `validation=_overall_block(camera)` | `test_a_perfect_student_beats...` | `assert 0.0 == 1.0` |
| drop the absolute floors | `test_a_candidate_that_detects_nothing...` | `accept` on a null candidate |

**Tests:** 22 new (`unit/test_eval_reports.py` 5, `integration/test_evaluation_reports.py` 9,
plus the `--validate-only` precedence test now stubs the report writer instead of
letting it load a stub checkpoint). `tests/new_training_v2`: **1032 passed, 0
skipped**. Full repo: **1 failed, 1687 passed, 1 skipped** (the failure is the
pre-existing environmental `test_live_config_background_block`).

---

## EXP-033 — the default `lr0` collapses a small dataset (informational)

Both the KD and KD-off runs on 54 real training images peaked at **epoch 0** and
degraded:

```console
run        best_mAP50  best_ep  per-epoch mAP50
v003 (KD)      0.1702        0  0.170 0.044 0.042 0.033 0.021 0.039
nokd           0.1826        0  0.183 0.029 0.022 0.020 0.034 0.056
```

KD was not the cause — the two curves are nearly identical. Lowering `lr0` fixed
it:

```console
lr0=0.0002     0.2829        1  0.275 0.283 0.212 0.219 0.219 0.212
lr0=0.001      0.1826        0  0.183 0.029 0.022 0.020 0.034 0.056
```

`lr0=0.001` is the Ultralytics default and is tuned for ~1000s of images; on 54
images it steps straight past the minimum. This is a **dataset-size/config**
observation, not a pipeline defect: the pipeline did what it was told, and
`best.pt` is correctly epoch 0. Worth noting because a first end-to-end run on a
small version will look like "the pipeline is broken" when the learning rate is
simply too high.

**Related, and a real scale observation:** `kd_box` reported `12 → 66` against a
`box_loss` of `1.7 → 2.0`, so at `box_weight=0.5` the KD box term contributed
~4.6x the detection box term. The term itself is correct — identical student and
teacher give exactly `0.0` at every `imgsz` (measured 160/320/640) — but it is a
per-anchor mean of `smooth_l1` over decoded pixel offsets, while `box_loss` is
normalised by `target_scores_sum`. They are not in the same units, so the
defaults `box_weight=0.5` / `cls_weight=1.0` do not mean "half as much as the
detection loss". Worth calibrating before trusting KD on a real run.

---

## EXP-035 — training the latest dataset: the pipeline works, the config does not suit the data (HIGH)

Question asked: *does the new training pipeline actually work on the current
dataset?* Answered by training `v003` (71 images: 54 train / 7 val / 10 test,
cameras camA 29 / camB 42, classes person/car/chair) four ways.

All four runs completed, wrote every artifact, and resumed cleanly. No crash,
no refusal, no silent skip.

### 35.1 The repo's configured defaults diverge

`config.yaml` carries no `lr0`, so `optimizer.lr0: null` reaches Ultralytics and
becomes its default `0.001`. On 54 training images that diverges:

```console
ep    box     cls     dfl      P      R  mAP50  mAP50-95
 0 1.6838  1.8210  1.3894  0.716  0.156  0.170    0.075   <- best
 1 1.9676  1.9675  1.5428  0.568  0.071  0.044    0.018
 2 2.3029  2.3079  1.7217  0.021  0.116  0.042    0.015   <- losses climbing
 3 2.2256  2.1338  1.6738  0.051  0.125  0.033    0.009
 4 2.1198  2.0535  1.6488  0.035  0.098  0.021    0.010
 5 1.9825  2.0329  1.5973  0.069  0.116  0.039    0.013
```

`best.pt` is epoch 0, i.e. essentially the pretrained weights. This reproduces
EXP-033 exactly and is a **dataset-size/config** observation, not a pipeline
defect: the trainer did what it was told and correctly kept the best epoch.

### 35.2 The corrected rate learns

Same data, `lr0=2e-4`, 12 epochs — losses fall, mAP rises to a real peak:

```console
 0 1.4481  1.7516  1.3061  0.312  0.312  0.275   0.156
 1 1.4756  1.3103  1.3140  0.366  0.377  0.294   0.157   <- best
 2 1.4612  1.2317  1.2400  0.862  0.223  0.220   0.118
 ...
11 1.3716  1.2245  1.2268  0.368  0.377  0.294   0.155
```

### 35.3 KD is more than half the objective

`total = detection_loss + kd_total`, and the KD term is not on the same scale:

```console
ep   native  kd_total   ratio
 0    4.506     0.554    0.12
 4    3.585     5.109    1.42
11    3.137     3.228    1.03
```

By epoch 4 the distillation term is **1.4x the native detection loss**. KD is
documented as an auxiliary that is "on by default" and L_det as primary; the
weights say otherwise. This is EXP-033's uncalibrated-`kd_box` observation
measured on a full run rather than a single epoch.

A controlled no-KD run (same seed, same data, same rate, same budget) scores
better than the KD run:

| run | mAP50 | mAP50-95 | P | R |
|---|---|---|---|---|
| baseline (pretrained, unscored) | 0.3335 | 0.2034 | 0.3908 | 0.4058 |
| KD+SP `lr0=1e-3` 6ep | 0.1696 | 0.0798 | 0.6953 | 0.1431 |
| KD+SP `lr0=2e-4` 12ep | 0.2848 | 0.1592 | 0.8469 | 0.2589 |
| no-KD `lr0=2e-4` 12ep | **0.3278** | **0.1780** | 0.3251 | 0.3036 |

All four scored by Ultralytics' validator, `conf=0.001`, `imgsz=320`, same val
split, because `KI-018`/`KI-019` make the repo's own AP unusable for comparison.

**No student beat the pretrained baseline.** With 54 images and 12 epochs that
is expected, and it is the honest headline: the pipeline is functional, the
current defaults are not producing a better model.

### 35.4 Artifacts and resume

Every run wrote `evaluation/reports/{evaluation,comparison}.{json,md}`,
`diagnostics/{confidence,dataset,false_negatives}` and
`checkpoints/resume_state.pt`. Verdict in every comparison: `reject`, with
`precision` and `mAP50` below floor. That verdict is correct even though the AP
feeding it is inflated (KI-018) — the failing reasons are precision and mAP
together, and precision is computed correctly.

### What this run does and does not establish

* **Does:** the pipeline trains, evaluates, reports, resumes, enforces the
  camera cap, logs all four loss terms separately, and writes every documented
  artifact on a real 71-image dataset.
* **Does not:** produce a deployable model, or measure anything on real camera
  data — the images are coco128 with synthetic camera labels.
* **Blocks the answer:** KI-018 must be fixed before any report number can be
  compared against `results.csv`.

---

## EXP-036 — training on the main checkout's real dataset (11,036 images): four defects found before the model could be trusted (HIGH)

Question asked: *can the new pipeline train a workable detector on the real
camera data the deployment already uses?* Target: the main checkout's `v022`
(11,036 images, 14 cameras, classes person/car/bicycle/motorcycle/bus/truck/
dog/cat, `image_domain: detector_region`), 50 epochs, `yolov8s`, `imgsz=320`,
`batch=16`, `device=mps` — the same shape as the legacy `yolov8s-v022` run whose
`results.csv` reports `mAP50 0.8539 / mAP50-95 0.7069`.

No model was produced by this experiment. It produced four fixes that had to
land first, each with a failing test (D-027), and one measurement that
contradicts a claim made earlier in this log.

### 36.1 The split validator refused the dataset — correctly

The first launch failed in 4 seconds:

```console
ERROR training failed reason=ValueError: split validation failed
  (duplicate_content, session_leak): 1 group(s) of identical images appear in
  more than one split; ... session 'back@82891' has samples in train and in
  ['test', 'val']; crops of one event are near-duplicates, so val would measure
  memorisation; ...
```

Quantified: **259 of 512 sessions span more than one split.** The legacy builder
hashes each `sample_id` independently, so crops of one event land on both sides
of a split.

`tools/session_resplit.py` writes `v022s` with whole sessions grouped per split.
Two constraints had to be honoured, both caught by the validator rather than by
reasoning: background (negative) samples must be **train-only** (the builder
emits them that way and the validator rejects them elsewhere), and a session
containing a negative must therefore be pinned to train. Result:

```console
sessions    : 512
samples     : {'train': 9609, 'test': 601, 'val': 826}
sessions spanning >1 split: 0
```

`validate_splits(...) -> ok=True, errors=0`.

### 36.2 The leakage-free split does not give a clean *baseline* — it gives a clean *measurement*

`tools/session_resplit.py` removes session leakage between the splits of the new
dataset. It does **not** make the legacy `v022` checkpoint a valid baseline,
because that checkpoint was trained on `v022`'s train split, and `v022s` was
built by re-splitting the *same pool of images*:

```console
v022 train split             : 9630
v022s val split              :  826
v022s val ALSO in v022 train :  660  (79.9%)
```

So re-scoring the legacy checkpoint on `v022s` val measures it on data it
trained on. The number it returns (`mAP50 0.9188`) is a **train-set number**, not
a baseline. An earlier version of this entry reported it as "the honest
baseline" and concluded leakage had not inflated anything; that conclusion was
wrong because it ignored this overlap.

The valid reference is the model that has never seen any of these images —
**the original pretrained `yolov8s.pt`**:

| model | evaluated on | seen in training | mAP50 | mAP50-95 | P | R |
|---|---|---|---|---|---|---|
| original `yolov8s.pt` | `v022s` val (826) | 0 | **0.5742** | **0.4383** | 0.6498 | 0.6491 |
| legacy `v022` best.pt | `v022s` val (826) | 660 (79.9%) | 0.9188 | 0.7441 | 0.8823 | 0.8614 |
| legacy `v022` best.pt | `v022` val (643) | leaked sessions | 0.8539 | 0.7069 | 0.7853 | 0.8642 |

`0.5742` is the number the student has to beat to show the training helped, and
the number KD is supposed to stop it from falling below. `0.9188` is what
overfitting to this data looks like, not what generalisation looks like.

**Consequence for a clean baseline:** a legacy checkpoint can only serve as a
baseline on a split whose images are in *none* of its training data. That needs
either a version built after the checkpoint's training window, or a holdout set
excluded from `v022`'s train split — neither exists today.

### 36.3 KD was 3.4x the primary objective (KI-021)

One epoch on the real train split:

```console
native loss (box+cls+dfl) = 9.867
kd_total                  = 33.211    ratio 3.37   <- before the fix
kd_total                  =  3.332    ratio 0.338  <- after
```

`_box_term` decoded anchors to **pixels** (`bbox_decode(...) * stride_tensor`)
while native `box_loss` is CIoU on image-normalised boxes, so the term scaled
with `imgsz`. `smooth_l1` `beta` was `1.0`, also a pixel-scale constant; now
`0.01`. With KD 3.4x native, the "L_det is primary" contract was false and the
student was being steered by the auxiliary term.

### 36.4 Warmup could exceed `lr0` (KI-022)

The 2-epoch probe logged `lr=0.019` at epoch 0 against a configured `lr0=0.01`.
Warmup progress is `(epoch + 1) / warmup_epochs`; the trainer clamps warmup to
`(epochs - 1) / 2` (D-024), which for a 2-epoch run is `0.5`, so progress hit
`2.0` and `lr = 1.9 * lr0`. Clamped with `min(..., 1.0)`.

### 36.5 `auto` is not the optimizer the legacy baseline used (D-040)

The legacy `v022` `args.yaml` says `optimizer: auto, lr0: 0.01`. In Ultralytics
8.4.220 that means **MuSGD** at 0.01 for runs over 10,000 iterations:

```python
name, lr, momentum = ("MuSGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9)
```

The new pipeline's `auto` resolves to **AdamW**, whose Ultralytics fit for 8
classes is `0.002 * 5 / (4 + 8) = 0.00083`. Carrying `lr0=0.01` across would be
~12x that. The production run therefore uses `lr0=0.001` (the pipeline default)
and is **not** a like-for-like replacement for the legacy baseline; comparing
the two numbers without saying so would be wrong.

### 36.6 Metric defects fixed on the way

* **KI-018** — AP denominator was the matched-prediction count, not the GT
  count. Any model missing objects reported AP inflated, up to 1.0.
* **KI-019** — AP was measured at the deployment confidence, truncating the PR
  curve. Now a second population at conf 0.001; P/R/FP/FN stay at deployment
  confidence.
* **KI-020** — matching was image-blind: a false positive in one image could
  cancel a missed detection in another. Reachable in crop-mode data because
  every object is centred. Measured impact on `v003` val was **zero** (TP +0,
  FP +0), so it is real but data-dependent.
* **KI-023** — `args.yaml` recorded the unresolved `lr0` (`null`).

### 36.7 What this experiment does and does not establish

* **Does:** the pipeline reads the main checkout's real 11k dataset; the split
  validator catches genuine leakage; the KD scale is now subordinate to the
  native loss; the LR schedule never exceeds its configured peak; the metrics
  consumers (gate, webapp, benchmark) still pass with the AP fixes.
* **Does not:** produce a trained model. Every one of the four defects above was
  found *because* the run was attempted on real data at real scale — none of
  them was visible on the 71-image `v003` dataset.

---

## EXP-037 — L2-SP calibration probe: stronger anchor does not change retention

**Question.** KI-028 measured that `l2_sp.weight: 1e-4` contributes `0.7%` of the
objective against a native detection gradient norm of `172.96`. Does raising it to
`1e-2` and narrowing it to the backbone+neck (`^model\.([0-9]|1[0-9]|2[01])\.`)
retain the classes the 50-epoch run lost?

**Design.** Two 5-epoch runs on `v022s`, identical except for `l2_sp`:

| | control | test |
|---|---|---|
| `l2_sp.weight` | `1e-4` (current default) | `1e-2` |
| `l2_sp.include` | none (all params) | `^model\.([0-9]|1[0-9]|2[01])\.` |

Everything else from `config_v2.yaml`: `yolov8s`, 320px, batch 16, MPS, AdamW
`lr0=0.001`, KD on, `label_space: coco80`, 8 configured classes.

**The setting did apply.** Logged `l2_sp` per epoch, and the term was `26x`
stronger exactly as configured:

| epoch | control `l2_sp` | test `l2_sp` |
|---|---|---|
| 0 | 0.0229 | 1.5403 |
| 1 | 0.0725 | 3.7373 |
| 2 | 0.1418 | 5.5008 |
| 3 | 0.1902 | 5.4951 |
| 4 | 0.1993 | 5.2077 |

**Result: retention is identical.** Over all 826 val images at `conf >= 0.25`,
both runs lost **the same 25 classes**:

```
both lost: bicycle motorcycle airplane bus train truck boat traffic light
           fire hydrant parking meter bench bird dog backpack umbrella
           handbag suitcase kite skateboard surfboard bowl chair potted
           plant tv book
```

Only `person`, `car`, `cat` retained in both. Not one class was saved.

**Aggregates** (final epoch, 826 val images):

| run | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| control (`1e-4`) | 0.4858 | 0.4443 | 0.4297 | **0.2871** |
| test (`1e-2` + backbone) | 0.4482 | 0.4119 | 0.3946 | 0.2783 |
| original `yolov8s` | 0.6498 | 0.6491 | 0.5742 | 0.4383 |

The stronger anchor was marginally *worse* on every aggregate.

**Interpretation.** Raising L2-SP from `0.7%` to `~3%` of the objective is still
three orders of magnitude short of what retention would require, and narrowing it
to the backbone removes the anchor from the head where the classes actually live.
Neither direction helps. Combined with KI-027 (restoring class rows, `cv3` convs,
or the whole upstream revives nothing; restoring `cv3` BatchNorm "revives"
everything including `refrigerator` on 225/250 images), the conclusion is that
retention is not addressable by a scalar weight on this objective.

**What 5 epochs already shows.** The control lost all 25 classes in **5 epochs**,
not 50. The collapse is immediate, which rules out "slow drift" as the mechanism
and means no schedule or warmup tuning will help.

**Caveat.** 5 epochs is not 50; the test run's `mAP50-95` (`0.2783`) is close to
the 50-epoch run's (`0.4677` at epoch 32) only in the sense that both are far
below the original. This experiment answers the retention question, not the
"does it train well" question.

**Conclusion: do not adopt `l2_sp.weight: 1e-2`.** It costs aggregate accuracy and
buys nothing measurable. The default stays.

---

## EXP-038 — Retention is a trunk problem, not a loss-weight problem

**Question.** EXP-037 showed a 26x stronger L2-SP anchor changed retention by
nothing. If no scalar weight works, is the loss of capability even *in* the
weights the mask was protecting?

**Measurement 1 — are the frozen class rows actually intact?**

Compared the `cv3.<level>.2` projection rows of `yolov8s-v2-kd/weights/best.pt`
against the original `yolov8s.pt`, per class:

| class | kind | ‖w_teacher‖ | ‖w_student‖ | ratio | cos(w_t, w_s) | Δbias |
|---|---|---|---|---|---|---|
| person | configured | 0.7241 | 0.6707 | 0.93 | 0.8028 | -0.0234 |
| car | configured | 0.4917 | 0.7889 | 1.60 | 0.7337 | 0.0078 |
| boat | frozen | 0.4695 | 0.4695 | 1.00 | **1.0000** | **0.0000** |
| fire hydrant | frozen | 0.3813 | 0.3813 | 1.00 | **1.0000** | **0.0000** |
| potted plant | frozen | 0.4497 | 0.4497 | 1.00 | **1.0000** | **0.0000** |
| (all 72 unconfigured rows) | frozen | — | — | 1.00 | **1.0000** | **0.0000** |

The class mask worked perfectly. Every unconfigured row is bit-identical to the
teacher's, and the 8 configured rows moved as intended. **The rows were never the
problem.**

**Measurement 2 — so what moved?** The BatchNorm running statistics, catastrophically:

| statistic | value |
|---|---|
| median relative drift, `running_mean` | **6.5x** |
| median relative drift, `running_var` | **101x** |
| `model.22.cv3.2.1.bn` variance drift | **1553x** |
| `model.22.cv3.0.1.bn` variance drift | **1077x** |

The class head's BatchNorm is **shared across all 80 class rows**. Training 8 rows
still rewrote that shared normalisation, which re-scaled the 72 frozen rows into a
different operating point. That is why freezing a row preserved it and the class
still died (KI-027).

**Measurement 3 — the decisive decomposition.** 250 val images, firing counts at
`conf >= 0.25`:

| class | teacher | student | teacher trunk + student head | student trunk + teacher head |
|---|---|---|---|---|
| person | 206 | 218 | 223 | 80 |
| car | 45 | 14 | 11 | 17 |
| fire hydrant | 3 | 0 | 0 | 0 |
| backpack | 7 | 0 | 0 | 0 |
| potted plant | 25 | 0 | 0 | 0 |

Restoring *either* half alone revives nothing. The capability is not stored in the
head or in the trunk; it is stored in the **composition** of trunk features and the
normalisation the rows read through. Both must be held.

**Measurement 4 — hold both, and the teacher returns exactly.** Teacher trunk +
teacher `cv3` normalisation + the student's own class rows:

```
frozen classes reproduced EXACTLY: 12
frozen classes changed:            0
```

All 12 measurable frozen classes matched the teacher's firing count exactly —
`potted plant` 25→25, `handbag` 11→11, `suitcase` 12→12, `boat` 4→4,
`fire hydrant` 3→3, `bench` 7→7, `backpack` 7→7, `skateboard` 4→4, `bowl` 4→4,
`chair` 6→6, `book` 3→3, `train` 3→3. Zero deviation on every one.

**The mechanism, stated plainly.** A frozen row multiplied by a frozen feature is a
frozen logit. Retention becomes an arithmetic consequence of what is frozen, not a
tug-of-war between loss terms. Scalar weights cannot achieve this because they
trade against the detection loss on every step; freezing does not trade at all.

**Implemented** as `new_training.class_support.trunk: frozen` (D-044).

---

## EXP-039 — the augmentation the runs actually used was not the one configured

**Question.** Raised while answering "should the default training parameters
change?": what augmentation did the production runs really apply?

**Measurement.** `close_mosaic` appears exactly once in `new_training/` outside
bytecode: in `LEGACY_AUGMENT_TYPES`, the `filter_augment` whitelist. Nothing reads
it. `mosaic` was absent from `training.augment` entirely. Resolving the production
config through the real code path:

```
config training.augment : {cutmix: 0.3, scale: 0.7, ..., close_mosaic: 15}
after filter_augment    : unchanged
effective hyperparameters:
  mosaic       = 1.0     <-- active for every epoch, never scheduled
  close_mosaic = 15      <-- dead
```

**Finding.** Every run in this document — including the 50-epoch `v2-kd` baseline
and the 12-epoch `trunk-sup12` deliverable — trained with mosaic at `1.0` for its
entire duration, while its resolved config recorded `close_mosaic: 15`.

**What this does and does not invalidate.**

| claim | status |
|---|---|
| Retention is structural, and `trunk: frozen` achieves it | **unaffected** — measured by per-class firing counts against the teacher, which do not depend on augmentation |
| The 50-epoch run lost 25 of 28 classes | **unaffected** — the loss is measured on val, and augmentation cannot hide a class collapse |
| `mAP50-95 0.4479` (old) vs `0.5141` (deliverable) | **directionally sound, not a clean comparison** — both ran under mosaic-always-on, so they are comparable to each other, but neither represents the fixed pipeline |
| "12 epochs beats 50 epochs" | **holds as measured**, but both arms were mis-augmented, so the margin is not attributable to epoch count alone |

The retention result stands because it never depended on the aggregate metric. The
accuracy comparison needs a re-run under the corrected augmentation before any
number is quoted as the pipeline's capability.

**Fix and verification.** `MosaicSchedule` + `DEFAULT_MOSAIC = 0.0`, 16 tests, each
revert-verified (KI-031, D-046). Confirmed on a real build that the built `Mosaic`
transform goes `p = 1.0` → `0.0` at the computed boundary, not merely that the
hyperparameter changed.

**Open.** A like-for-like run of the deliverable config under the fixed
augmentation. Until then, the honest statement is that retention is proven and the
accuracy numbers predate the fix.

**Addendum — making the comparison honest.** The first attempt at this run
inherited a bug I introduced: `MosaicSchedule.apply()` cleared
`mixup`/`cutmix`/`copy_paste` unconditionally, so with mosaic off it also
discarded the config's explicit `cutmix: 0.3`. That would have compared
"mosaic on + cutmix on" against "mosaic off + cutmix off" — two variables, not
one. The run was killed at epoch 1 and restarted after the fix (commit
`eb4211c`).

The restarted run is single-variable by construction. Diffing the resolved
configs of the baseline and the comparison:

```
augment.mosaic: None -> 0.0
run_dir/tag:    (run names only)
```

Nothing else differs, so the result isolates mosaic.

**Addendum 2 — the "single-variable" comparison was still two variables.** The
mosaic-off run finished (`yolov8s-trunk-nomosaic`, best `mAP50-95 0.5568` at
epoch 4 vs the mosaic-on baseline's `0.5141` at epoch 2), and the resolved-config
diff above really was only `augment.mosaic`. But that diff compares two configs,
not two runs: chasing a frozen-class drift difference between them found KI-032,
and KI-032 means **both** runs trained at `weight_decay = 5e-4` when their configs
said `0.001`. The mosaic comparison is therefore valid as a comparison of two
equally-wrong-weight-decay runs, and neither is the fixed pipeline's number.

| run | mosaic | `weight_decay` used | row guard | best `mAP50-95` |
|---|---|---|---|---|
| `trunk-sup12` | 1.0 (bug) | 5e-4 (bug) | none | 0.5141 (ep 2) |
| `trunk-nomosaic` | 0.0 (fixed) | 5e-4 (bug) | none | 0.5568 (ep 4) |
| `trunk-fixed` | 0.0 (fixed) | **1e-3 (fixed)** | **yes** | running |

**Mosaic off is better, and the margin is large enough to survive the caveats.**
It won on every aggregate: best 0.5568 vs 0.5141, mean over 12 epochs 0.5025 vs
0.4738, mean of the tail after the best epoch 0.5176 vs 0.4715. It also won at
epoch 0 (0.4870 vs 0.4803), which is before any close_mosaic boundary could act,
so this is not an artifact of the schedule. The plausible reason is the same one
D-046 gives for the default: four crops pasted into one image is not the single
cropped region the detector is deployed on, so mosaic spends capacity on a
distribution the val set does not contain.

**Retention held in both.** 0 of 28 classes lost at `conf >= 0.25` on 826 val
images for both checkpoints. Frozen-class firing counts differ (92.7% of the
teacher for mosaic-on, 88.9% for mosaic-off), which is what prompted the
investigation that found KI-032 — the rows were drifting by up to 2.8e-3 from
AdamW's decoupled weight decay while their gradients were identically zero.

**`trunk-fixed` is the number to quote once it finishes.** It is the first run
under mosaic-off, the configured weight decay, and an exact frozen-row guard. Its
epoch 0 (`0.4359`) is below the unfixed runs' epoch 0 (`0.4870`).

**Why, and what it does not mean.** Two things changed at once relative to
`trunk-nomosaic`, so this is not an attributable comparison and is not presented
as one: weight decay doubled (`5e-4` → `1e-3`), and 77 of 80 class rows are now
held exactly fixed instead of shrinking slightly. Either could explain a lower
first epoch. A doubled weight decay is the more likely single cause — it acts on
every step, while the row drift was ~1% of each weight over the whole run — but
that is reasoning, not measurement, and the two were not separated. Separating
them would need a third run at the fixed guard with the old weight decay, which is
not worth 70 minutes for a question the final number does not depend on.
