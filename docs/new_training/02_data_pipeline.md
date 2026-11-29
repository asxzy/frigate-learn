# 02 — Data Pipeline

Status: **COMPLETE**
Owner: Subagent C (dataset and sampling)
Date: 2026-11-26
Implements: `new_training/data/{__init__,metadata,dataset_inspector,split_validator,sampler,replay,loader}.py`
Contract: `docs/new_training/00_repository_and_interface_analysis.md`,
`docs/new_training/01_architecture.md`, `new_training/interfaces.py`

This document describes the data half of the pipeline: how a frozen dataset
version becomes an epoch of batches. It records the metadata model, the
statistics, the leakage rules, the sampling algorithm with its weight
definition and shortcut-avoidance argument, replay mixing, loader construction,
determinism guarantees, and the tests that prove all of it.

---

## 1. Scope and layering

```
dataset version on disk           (frigate_learn.dataset.builder, read-only)
        │
        ▼
metadata.py        SampleSet of SampleMeta   ← the only reader of the layout
        │
        ├──▶ dataset_inspector.py    statistics (JSON dicts)
        ├──▶ split_validator.py      leakage + coverage report
        ├──▶ replay.py               mix a general dataset in, train-only
        └──▶ sampler.py              epoch order (deterministic)
                    │
                    ▼
              loader.py         YOLODataset + own DataLoader → LoaderBundle
```

Only `loader.py` imports `torch`/`ultralytics`, and it does so inside
`_torch_stack()` rather than at module top. `new_training.data` re-exports
`build_loaders` through a module `__getattr__`, so `import new_training.data`
works on a collection-only install. The other five modules are pure Python and
are unit-tested without torch.

**Shared dependencies used** (all already in
`new_training.SHARED_DEPENDENCIES`): `frigate_learn.dataset.manifest`
(`iter_manifest`), `frigate_learn.dataset.yolo` (`parse_yolo_line`),
`frigate_learn.logutil` (`warning`), plus `new_training.config`
(`ConfigError`, `SamplingConfig`) inside the package. Nothing imports
`frigate_learn.training.*`, `frigate_learn.models`, or `frigate_learn.db`, so
the data pipeline never needs a database handle.

---

## 2. The metadata model

`build_sample_index(dataset_dir, *, replay_dir=None, replay_ratio=0.0)` returns
a `DatasetSampleSet` (a `SampleSet` subclass, so everything typed against
`SampleSet` accepts it unchanged). One `SampleMeta` per image:

| Field | Source | Notes |
|---|---|---|
| `sample_id` | image stem | stable, used by the builder for both files |
| `image_path` | `images/<split>/<id>.<ext>` | resolved absolute |
| `label_path` | derived | last `images` component → `labels`, `.txt` |
| `split` | manifest `split`, else directory | manifest wins |
| `source` | manifest `source`, else `frigate` | `replay` forces `replay` |
| `camera` | manifest `camera` | `None` when absent — never guessed |
| `timestamp` | manifest `timestamp` | float seconds; `None` when absent |
| `session` | derived | `<camera>@<floor(ts / 6h)>`, only when both exist |
| `labels` | label file | class **names** through `dataset.yaml: names` |
| `box_areas` | label file | normalized `w*h`, same order as `labels` |

### 2.1 Layout sources, in order of authority

1. `dataset.yaml` — `names` (the model class space) and the split entry points.
   A split entry may be a directory or a `.txt` file list; both shapes occur in
   this repository, and a `train.txt` of `images/train/x.jpg` lines is followed.
   `names` may be a `{index: name}` mapping (what the builder writes) or a list.
2. `manifest.jsonl` — `camera`, `timestamp`, `split`, `source`. **Optional.**
3. `labels/<split>/<stem>.txt` — parsed tolerantly.

### 2.2 Tolerated absences (each one is a documented degradation, not a silent one)

| Condition | Behaviour |
|---|---|
| `manifest.jsonl` missing | walk `images/<split>/`; `camera`/`timestamp`/`session` are `None`; one structured warning |
| image has no label file | treated as a background sample (`has_objects is False`), warning with a count |
| label file empty | background sample, no warning (this is normal) |
| malformed label line | line skipped, counted in a warning |
| manifest record with no image on disk | warning with up to 5 examples |
| duplicate `sample_id` inside one split | second occurrence dropped, warning |
| version dir / `dataset.yaml` missing | `FileNotFoundError` (legacy parity) |
| `replay_ratio > 0` without `replay_dir` | `ValueError` — dropping replay silently would hide the anti-forgetting risk |

Class names are resolved through `names`, so a caller never needs to know
whether the version was built in `coco80` or `subset` label space, and a class
id out of range is a skipped line rather than a crash.

### 2.3 `session` — why 6 hours

A session is `camera + floor(timestamp / 21600)`. It is the unit the leakage
check cares about: several crops of one Frigate event land seconds or minutes
apart, so a per-sample random split puts near-identical images on both sides of
a split. A finer bucket would flag unrelated activity; a coarser one (e.g. a
day) would miss two recordings of the same event. 6h is coarse enough that two
distinct daytime events on one camera are usually separate sessions and fine
enough that an event duplicated by a collection retry is not.

### 2.4 `dataset_dir_for(project_root, version)`

An absolute `version` is used as-is. Otherwise `<root>/data/datasets/<v>`,
`<root>/datasets/<v>`, `<root>/<v>` are tried in order, falling back to the
canonical `<root>/data/datasets/<v>` so the caller's own `FileNotFoundError`
names the path an operator expects.

---

## 3. What the inspector reports

`inspect_dataset(sample_set, *, classes)` returns a plain dict (round-trips
through `json.dumps` unchanged) with:

| Key | Contents |
|---|---|
| `totals` | `images`, `objects`, `background`, `classes_present`, `cameras`, `sessions` |
| `classes` | the reported class space (argument order, extended by anything unexpected in the data) |
| `per_split` | per split: `images`, `objects`, `background`, `cameras`, `sessions`, `classes`, `class_counts`, `mean_boxes_per_image` |
| `per_camera` | per camera: `images`, `objects`, `background`, `splits`, `classes` |
| `per_class` | per class: `images` (samples containing it), `objects` (boxes), `splits` |
| `per_camera_class` | `{camera: {class: boxes}}` — the co-occurrence table, reported but **never** used for sampling |
| `size_histogram` | boxes per `small`/`medium`/`large` |
| `background` | `total`, `by_split`, `by_source` |
| `sources` | sample counts per `source` |
| `splits` | `present`, `empty`, `empty_count`, `has_val` |
| `camera_metadata` | `present`, `unknown_images`, `session_bucket_seconds` |

Image counts and object counts are reported separately everywhere, because one
multi-object crop is one image and several boxes: a camera with many objects
per crop must not look like a camera with many crops.

**Size thresholds** are shared with the sampler (defined once in
`metadata.py`): `small` when `area < 0.0025`, `medium` when
`0.0025 <= area <= 0.02`, `large` above. Areas are normalized `w*h` in the
stored crop, i.e. crop-relative — consistent with the training-domain invariant
(boxes are normalized to the stored region crop). A sample with boxes in
several buckets contributes to each bucket; a background sample contributes
none.

`summarize_for_log(report)` gives the compact subset for a log line or the run
manifest.

---

## 4. Leakage rules

`validate_splits(sample_set, *, deep=False)` returns
`{"ok", "errors", "warnings", "holdout_candidates", "summary"}`, each finding
`{"code", "severity", "message", "details"}`. `assert_no_leakage` raises
`ValueError` naming the codes when an error exists.

### 4.1 Errors — the validation number is a lie

| Code | Check | Rationale |
|---|---|---|
| `duplicate_sample_id` | the same image stem in two splits | two files named alike in `images/train` and `images/val` are the same sample |
| `duplicate_content` | same image identity in two splits: image size **plus** SHA-256 of the first 4 KiB; `deep=True` uses a full-file SHA-256 | a re-copied or re-linked sample under a new stem. Cheap and decode-free by design; it does not catch a re-encode, and a different crop of the same scene has different pixels — that is the session check's job |
| `session_leak` | the same session in train and in val/test | crops of one event are near-duplicates; val would measure memorisation |
| `negative_outside_train` | a background sample in val/test | the builder emits negatives train-only; a val split containing empties changes what its precision means |

`duplicate_content` reports one finding with up to 20 offending groups so a
degenerate dataset cannot flood the report. `labels_match` is reported for
context — a label mismatch is still leakage, just a more confusing one.

### 4.2 Warnings — worth a look, not a defect

| Code | Why it is a warning |
|---|---|
| `camera_in_all_splits` | **expected and correct here** — see §4.3 |
| `class_missing_in_train` | a class annotated in val/test but never in train measures nothing; a coverage bug, not leakage |
| `empty_split` | training without validation is worth stating out loud |
| `camera_holdout` | cameras appear only in val/test: legitimate leave-one-camera-out candidates, reported as `holdout_candidates` |

### 4.3 Why "same camera in train and val" is a warning, not an error

Collection is **crop-domain**: every training image is a Frigate region crop
from a fixed set of cameras, and the deployment task is "classify what is
inside this crop". Withholding whole cameras from training would make val
measure a viewpoint the model never saw — a *different* task than deployment —
and with 3 cameras it would leave a val split of one camera, i.e. a number with
no variance to interpret.

The deeper reason is that camera identity is **metadata for balancing and
diagnostics only; it never reaches the model**. Two crops from `cam-a` are not
"the same input" in the way two crops of the same event are: the model sees
pixels, not a camera id. So a shared camera is not a shared input, and the
leakage risk is carried entirely by the session (same camera *and* same 6h
bucket), which is an error. The warning message says exactly this, so an
operator who sees it does not "fix" it by deleting a camera from val.

The `holdout_candidates` list is the escape hatch for the other design: a
camera that already appears only in val/test is a ready-made
leave-one-camera-out holdout for `evaluation/holdout.py`.

---

## 5. The sampler

`CameraAwareSampler(data_source, *, sampling, signature, seed, epoch_length=None,
replay_ratio=None, size_power=None, notes=())` implements
`torch.utils.data.Sampler[int]` **semantics** (`data_source` in `__init__`,
`__len__`, `__iter__`, plus `set_epoch`) without subclassing it, so the module
stays importable without torch. A `DataLoader` accepts a duck-typed sampler —
verified with `num_workers` 0 and 2.

Only `split == "train"` samples are eligible. A sample set handed straight from
`build_sample_index` still contains val/test rows; those are filtered once in
`__init__`, and `epoch_length` defaults to the number of eligible samples. An
explicit longer length cycles with replacement.

### 5.1 Weight definition (mathematical)

For `N` eligible samples, let `n_c` be the number of samples whose label set
contains class `c`, `n_b` the number of boxes in size bucket `b`, `p =
class_power`, `q = size_power`.

```
u_c = (n_c / N)^(-p)                    rescaled so mean_i(u) = 1
v_b = (n_b / B)^(-q)                    rescaled so mean_b(v) = 1

w_i = mean_{c in labels(i)} u_c  ·  v_bucket(i)        if labels(i) non-empty
w_i = median_j(w_j)                                    otherwise (background)
```

Properties, each tested:

* `p = 0` ⇒ every `u_c = 1` ⇒ all weights equal (uniform).
* `p = 1` ⇒ full inverse frequency: with 3 samples of `person` and 1 of `cat`,
  the `cat` sample's weight is 3× a `person` sample's, and the mean weight is 1.
* A multi-label sample takes the **mean** of its class weights, so an image with
  a rare and a common object is not treated as if it were the rare class alone.
* Background samples get the **median labelled weight**: not zero (they would be
  dropped) and not the maximum (they would be over-sampled).
* `size_power` defaults to `class_power`, and to `1` when `size_balanced=True`
  but `class_power = 0` — an explicit request to balance sizes must not silently
  do nothing.

### 5.2 Epoch composition (camera quotas)

With epoch length `L` and `K` cameras, `cap = floor(max_camera_share · L)`.
Quotas are assigned by **water-filling**: each camera first receives a share
proportional to its total sample weight; cameras that would exceed the cap are
pinned at the cap and the freed mass is redistributed among the rest until all
are under it. Largest-remainder rounding makes the counts integral, with two
repairs: every camera gets at least one sample when the cap leaves room, and the
total is exact. Both repairs move single units, so the cap and total stay
satisfied by construction.

**Infeasible caps raise `ValueError`** rather than being silently violated:

* `cap < 1` — an epoch too short to give each camera even one sample;
* `K · cap < L` — `K` cameras cannot fill the epoch. Two cameras with
  `max_camera_share=0.25` is the textbook case (`2 · 0.25 · L = 0.5 L`).

The message names the smallest feasible share (`ceil(L/K)/L`) and what to change.
A group with a **single** camera is the one exception: capping it would only
drop samples, so the plan records the constraint as vacuous in `notes` instead
of raising, which keeps a one-camera deployment from being blocked by a config
written for many.

`camera_balanced`/`hybrid` with **no camera metadata** degrade to
`class_balanced` and say so: `mode_requested`, `mode_used` and
`metadata_absent` are all in the report, plus a note.

### 5.3 The four modes

| Mode | Class weights | Size weights | Camera quotas |
|---|---|---|---|
| `uniform` | no | no | no |
| `class_balanced` | yes (`class_power`) | only if `size_balanced` | no |
| `camera_balanced` | yes | only if `size_balanced` | yes |
| `hybrid` | yes | yes | yes |

### 5.4 Shortcut avoidance (the argument)

A sample's sampling probability factorises as

```
P(i) ∝ χ(camera_i) · φ(class_i) · ψ(size_i) / |camera_i|
```

where `χ` comes from the camera quota (a function of camera **marginals** only),
`φ` from global class frequencies, `ψ` from global bucket frequencies.

A product of marginal factors cannot represent an interaction term
`χ(camera, class)`. Concretely, two datasets with identical camera marginals,
identical class marginals, and **different** co-occurrence structure produce
identical per-sample weights and identical quotas — asserted in
`test_weights_ignore_camera_class_cooccurrence` and
`test_camera_quotas_depend_only_on_camera_marginals`. And the relative weight of
two samples inside one camera does not depend on which camera they are in
(`test_same_camera_relative_weights_are_camera_independent`).

Consequence: camera identity changes only *how many* samples a camera
contributes, never *which kind* of sample is favoured inside it, and it never
reaches the model. `per_camera_class` exists in the inspector to *detect* a
shortcut the data might teach by itself, not to be sampled on.

### 5.5 Determinism

The order is a pure function of `(dataset signature, seed, epoch)`:

* RNG is a local `random.Random(sha256("<signature>|<seed>|<epoch>")[:16])` —
  never the global RNG (asserted: `random.getstate()` is unchanged), never
  `hash()` (salted per process).
* Weighted permutation is Efraimidis–Spirakis (`key = u ** (1/w)`, descending),
  deterministic given the RNG, and a fresh pass per camera quota overflow.
* Verified **across processes** in `test_data_sampler_process.py`: two
  subprocesses and the in-process sampler produce the same order.

### 5.6 Reporting

`sampling_report(...)` and `CameraAwareSampler.report(epoch)` return the
effective distribution for one epoch: the whole plan (`mode_requested`,
`mode_used`, `epoch_length`, `camera_quotas`, `camera_samples_available`,
`camera_cap`, `max_camera_share`, powers, `metadata_absent`, `group_lengths`,
`notes`) plus the observed `per_camera`, `per_camera_share`, `per_class`,
`per_source`, `per_size`, `max_camera_share_observed`,
`max_base_camera_share_observed`, `camera_cap_respected`,
`replay_fraction_observed`, `unique_samples`, `dataset_signature`, `seed`.
All JSON-serialisable.

---

## 6. Replay mixing

`mix_replay(base, replay, ratio, *, model_classes=None)` unions the sets under
three rules:

1. **Train-only.** Every replay sample is `split="train"`. A replay image in val
   would be scored by a validator whose domain it does not belong to.
2. **Identifiable.** `source="replay"` and a `replay:` sample-id prefix (base and
   replay datasets are both keyed by image stem and stems do collide). The
   sampler can therefore quota replay separately and the inspector/manifest can
   prove how much was in the epoch.
3. **Class-space compatible.** The check is **positional**, not set-based,
   because a label file stores ids: replay id `i` must name the same class as
   model id `i`. Unknown names, a reordered space, or more replay classes than
   model classes all raise `ConfigError` naming both mappings. A replay set that
   is a *prefix* of the model space is allowed (a general dataset often has a
   subset of classes).

The mix is deterministic (base order preserved, replay appended). Composition is
decided by the sampler from `replay_ratio`: `round(ratio · L)` replay samples,
the rest base, each group quota-balanced internally. The camera cap is applied to
the base group **only** — the replay group's cap is its own length, so a replay
camera may legitimately exceed `max_camera_share`, and the exemption is recorded
in `notes`. The report therefore distinguishes
`max_camera_share_observed` (all draws, may exceed the cap by design) from
`max_base_camera_share_observed` (base draws only, always within the cap);
`camera_cap_respected` is computed from the base counter, so an exempt replay
group cannot make a correct epoch look violated.
`replay_counts` and `replay_fraction` use the same integer rule as the sampler so
a caller's expectation cannot drift from behaviour.

`ratio == 0` returns the base samples unchanged (a configured-but-disabled
replay cannot alter an epoch) but records the ratio.

---

## 7. Loader construction

`build_loaders(sample_set, *, data_yaml, imgsz, batch, workers, seed, sampling,
augment_hyp=None, mode="train", epoch_length=None, drop_last=False, cache=None,
pin_memory=None, device=None, replay_ratio=None) -> LoaderBundle`

### 7.1 Why not `build_yolo_dataset` / `build_dataloader`

`build_yolo_dataset` discovers images by walking a directory (or a `.txt` list)
and sorts them, and `build_dataloader` supports only `shuffle` or a
`DistributedSampler` — there is no seam for a custom sampler (verified against
8.4.220). Our epoch order is a function of `(signature, seed, epoch)`, so we own
both halves.

### 7.2 The verified call

`YOLODataset.__init__` (read from the installed 8.4.220) forwards `img_path` to
`BaseDataset`, whose `get_img_files` accepts a **list of image paths** — each
entry treated as a file — then **sorts** the collected paths. That sort is why
`build_loaders` sorts the sample list itself (`_sort_samples`, by image path
string) before building the path list: index `i` in the dataset and index `i` in
the sampler then refer to the same sample. The mapping is asserted in
`test_dataset_order_matches_sampler_indices`.

```python
YOLODataset(
    img_path=[str(p) for p in sorted_paths],
    imgsz=imgsz, batch_size=batch, augment=..., hyp=hyp, rect=False,
    cache=cache or None, single_cls=False, stride=32,
    pad=0.0 if augment else 0.5, prefix=..., task="detect",
    classes=None, data=data, fraction=1.0, tile=False,
)
```

Labels need no wiring: `img2label_paths` replaces the last `images` path
component with `labels` and the extension with `.txt`, which is exactly the
builder's `labels/<split>/<stem>.txt`. Verified empirically (a tiny synthetic
dataset, `test_labels_found_next_to_images`).

`collate_fn=YOLODataset.collate_fn` (a `staticmethod`) yields
`{img: (B,3,H,W) uint8, cls, bboxes, batch_idx, im_file, ori_shape, resized_shape,
ratio_pad}`.

### 7.3 Train vs val

| | train | val |
|---|---|---|
| `augment` | `True` | `False` (ultralytics' `LetterBox(scaleup=False)` + `Format`) |
| `rect` | `False` | `False` (square batches) |
| `pad` | `0.0` | `0.5` |
| sampler | `CameraAwareSampler` | `SequentialSampler` over the same sorted order |
| hyp | `DEFAULT_CFG` + `augment_hyp` | same, then mosaic/mixup/cutmix/scale/flips/HSV forced to 0 |

`augment_hyp` may be a plain `dict` (what `config.filter_augment` produces), so
callers never construct an `IterableSimpleNamespace`.

### 7.3.1 Mosaic is scheduled, not inherited

Mosaic pastes four images into one, which is not the single cropped region the
deployed detector receives, so `DEFAULT_MOSAIC` is **`0.0`** here rather than
ultralytics' `1.0`. It is opt-in through `training.augment.mosaic`.

When it is on, `training.augment.close_mosaic` is honoured: `MosaicSchedule`
computes the first epoch that runs without mosaic (`total_epochs - close_mosaic`)
and `LoaderBundle.set_epoch` rebuilds the train transforms at that boundary,
which is ultralytics' own `_close_dataloader_mosaic` behaviour. The boundary
closes `mixup`/`cutmix`/`copy_paste` with it unless they were set explicitly,
because those compose on the mosaic pipeline.

Two consequences worth knowing:

* **`persistent_workers` is disabled when the schedule actually changes value.**
  Workers fork a copy of the dataset, so a transform rebuilt in the main process
  would never reach them and mosaic would stay on while the log said otherwise.
  A run that never closes mosaic keeps persistent workers.
* **The schedule is logged** as a `mosaic` event in `events.jsonl` and into
  `LoaderReport.sampling["mosaic"]`, so a run's artifacts state what it actually
  did. If the event is missing, the schedule is not wired.

Before this existed, `close_mosaic` was whitelisted by `filter_augment`, copied
into the hyperparameters and the resolved config, and read by nothing (KI-031).
Every run trained on composites for its whole duration.

### 7.4 Workers, generator, seeding

`torch.Generator` seeded with `seed` is passed to every loader.
`worker_init_fn=new_training.seed.seed_worker` and `persistent_workers=True` +
`prefetch_factor=2` are set only when `workers > 0`; at `workers == 0` no worker
kwargs are passed at all, because torch rejects `persistent_workers` without
workers. `persistent_workers` is also suppressed when the mosaic schedule changes
value mid-run (§7.3.1). The sampler's `__iter__` runs in the **main** process
either way, so `set_epoch` before iterating is what makes the epoch order
effective — the
worker seed only affects augmentation RNGs. Equivalence of
`workers=0` and `workers=2` batch order is asserted.

`pin_memory` defaults to true only for an explicit `cuda` device.

### 7.5 Empty val split

`LoaderBundle.val` is `None` and `len_val == 0`; the trainer records
`validation=skipped(no val samples)` (architecture §9). An empty **train** split
raises `ValueError`, because a training run with nothing to train on is a
configuration bug.

The returned `LoaderBundle` is the frozen interface object, with the additive
attributes `sampler`, `train_dataset`, `val_dataset` and `report`
(`LoaderReport`: counts, the exact path lists, the plan, the dataset dict) for
the run manifest.

---

## 8. Determinism guarantees

| Guarantee | Mechanism | Test |
|---|---|---|
| same `(signature, seed, epoch)` ⇒ same order, any process | local RNG from `sha256`, no `hash()`, no global RNG | `test_same_inputs_give_identical_order`, `test_order_is_identical_across_processes` |
| different epoch ⇒ different order | epoch is part of the hash input | `test_different_epoch_gives_different_order` |
| different seed / signature ⇒ different order | idem | `test_different_seed_gives_different_order`, `test_different_signature_gives_different_order` |
| global RNG untouched | `random.Random` instance | `test_global_rng_is_not_consumed` |
| replay mix deterministic | stable concatenation + same signature | `test_replay_mix_is_deterministic` |
| loader order reproducible across builds | sorted paths + deterministic sampler | `test_epoch_order_is_reproducible_across_builds` |
| `workers=0` == `workers>0` order | sampler iterates in the main process | `test_workers_gt_zero_produces_equivalent_batches` |

`dataset.signature()` (from `interfaces.compute_signature`) is the input, so a
label edit or a re-copied dataset changes the order — which is correct: it is a
different dataset, and a resume against it must be rejected upstream.

---

## 9. Tests and results

Run with `.venv/bin/python -m pytest tests/new_training_v2 -q`.

| File | Tests | Covers |
|---|---|---|
| `unit/test_data_metadata.py` | 15 | labels/areas/session/split, missing manifest fallback, background sample, missing label file, manifest-split precedence, malformed lines, `.txt` split lists, list-form `names`, missing dataset, `dataset_dir_for`, label path derivation, size/session helpers, replay-without-dir error, duplicate ids |
| `unit/test_data_inspector.py` | 7 | every report section, JSON round-trip, per-camera/per-class agreement, size histogram, background by split/source, empty splits, unexpected classes, log summary |
| `unit/test_data_split_validator.py` | 11 | **same session train/val ⇒ error**, **same camera different sessions ⇒ warning only** (+ message content), duplicate id, duplicate content (cheap + deep), negative outside train, class missing in train, holdout cameras, empty split, shared-fixture true positive, clean dataset |
| `unit/test_data_sampler.py` | 38 | **determinism (same/different epoch/seed/signature, global RNG untouched)**, **cap respected**, **infeasible cap raises (+ message)**, single-camera vacuity, coverage, **`class_power=0` uniform**, **`class_power=1` upweights rare**, **rare sample drawn more often**, mean-of-inverse-frequency weights, background median weight + not dropped, size balancing, **shortcut avoidance ×3**, **replay group exempt from the camera cap**, degradation without metadata, all four modes, report fields, empty dataset, cycling |
| `unit/test_data_replay.py` | 15 | train-only + identifiable, ratio 0, **ratio honoured within tolerance**, determinism, **class-space mismatch raises `ConfigError`** (unknown/reordered/larger), prefix allowed, invalid ratio, no-manifest replay, count helpers, replay never in val |
| `integration/test_data_loader.py` | 12 | explicit path list, sampler index ↔ dataset index, labels beside images, val has no augmentation + sequential, reproducible epoch order, `set_epoch` effect, empty val ⇒ `val=None`, empty train raises, `augment_hyp` dict, `workers` equivalence, JSON report, replay reaches the loader |
| `integration/test_data_sampler_process.py` | 3 | order identical across **subprocesses**, epochs differ across processes, cap holds on a real epoch |

Result: **108 passed, 0 failed**, 0 skipped in this environment, from
`.venv/bin/python -m pytest tests/new_training_v2/unit/test_data_*.py
tests/new_training_v2/integration/test_data_*.py`. That is the 101 tests in the
seven files above plus the 7 data-facing assertions in the master's
`integration/test_data_pipeline.py` (Gate 5), which also pass against these
modules.

Without the `ml` extra only the 12 `test_data_loader.py` tests skip (via
`pytest.importorskip`); the other 89, including the cross-process sampler tests
and the pure-Python Gate 5 checks, still run.

Full repository suite:
`.venv/bin/python -m pytest -p no:warnings` → `3 failed, 1536 passed, 9 skipped`.
None of the three is from the data pipeline:

| Failure | Owner | Why |
|---|---|---|
| `tests/test_config.py::test_live_config_background_block` | pre-existing | needs an operator `config.yaml` that is not in the repo |
| `tests/new_training_v2/compatibility/test_independence.py::test_no_inline_comments_in_new_package` | other subagents | `# ---` banners in `new_training/{engine,evaluation,models}`; zero offenders in `new_training/data/` |
| `tests/new_training_v2/recovery/test_resume_integration.py::test_resume_refuses_a_changed_dataset` | other subagent | raises inside `new_training/config.py:444` before the data layer is reached |

`new_training/data/` contains **no inline comments** (checked explicitly) and
`tests/test_cli.py` still collects and passes, so the nested `conftest.py` that
another subagent added under `tests/new_training_v2/` (safe because that
directory is a package, so pytest imports it as
`tests.new_training_v2.conftest`) has not shadowed `tests/conftest.py`.

**No failure comes from the data pipeline.**

---

## 10. Decisions and alternatives

| Decision | Chosen | Alternative rejected and why |
|---|---|---|
| Extra facts on the index | `DatasetSampleSet(SampleSet)` subclass with `dataset_dir`, `classes`, `replay_ratio`, `notes` | changing `SampleSet` itself — frozen contract; a plain dict side-channel — untyped and easy to lose |
| Session bucket | 6 h | 1 h (misses retried events spread over an hour), 24 h (merges unrelated days) |
| Duplicate-content identity | image size + first-4KiB SHA-256, `deep=` for full file | perceptual hash — needs PIL/decoding and duplicates the builder's phash dedup; label-only — two different crops with the same box look identical |
| Camera sharing severity | warning | error — would force deleting a camera from val, destroying the deployment-matched split |
| Cap infeasibility | `ValueError` with the feasible share | clamp silently (violates the contract), drop samples silently (silent epoch shortening) |
| Single-camera cap | vacuous + note | raise — a one-camera deployment is legitimate |
| Weight normalisation | separable marginals, mean-of-classes | a `(camera, class)` joint table — that *is* the shortcut |
| Background weight | median labelled weight | 0 (dropped), 1.0 (fixed but arbitrary against the weight scale), max (over-sampled) |
| Sampler base class | duck-typed, no `torch` import | subclassing `Sampler` — would make five pure modules torch-dependent |
| Replay class check | positional ids | set membership — replay id `1` would silently mean a different class |
| Replay camera cap | base group only, exemption noted | capping replay too — would fight the operator's explicit ratio |
| Loader | own `DataLoader` | `build_dataloader` — no custom-sampler seam |

## 11. Known limitations

1. `duplicate_content` cannot see a re-encode of the same image (different bytes,
   same pixels) or a different crop of the same scene. The session check and the
   builder's perceptual-hash dedup cover those; a pixel-level near-duplicate
   detector would need image decoding and is deliberately not in the default
   path.
2. `deep=True` hashes every image fully — correct but I/O-bound on a large
   version; it is opt-in.
3. The camera cap is per *epoch*, not per *batch*. A single batch can be
   dominated by one camera even when the epoch is balanced.
4. Replay samples are exempt from the camera cap (documented in `notes`, and
   visible as `max_camera_share_observed` exceeding `camera_cap` while
   `max_base_camera_share_observed` does not).
5. `session` needs both camera and timestamp; a manifest-less dataset therefore
   cannot be session-checked, and the validator reports only what it can see.
