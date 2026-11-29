# Proposal — make the detector camera-invariant (cat case study)

Status: proposal, not implemented. Evidence base: `data/cat-fp-investigation/FINDINGS.md`.

## 0. The requirement

The classifier must decide "cat / not cat" from the pixels, independent of which
camera produced the crop. The current model cannot: it is a *"large very dark
blob on the cat-food camera"* detector, and the per-camera config fixes I
proposed earlier are the wrong layer — they hide the symptom per camera instead
of producing a model that generalizes.

Two structural causes, both in the data pipeline, neither in Frigate config:

1. **The model is trained on a different tensor than it is evaluated on.**
2. **Nothing in training or evaluation ever says "this input contains no cat".**

## 1. Cause 1 — the training input is not the detector input

`AGENTS.md` states the invariant ("training input must match what Frigate's
detector sends to its model 100%"), but the collector implements the
**snapshot** path, not the **detector** path. Verified against Frigate v0.18.0:

| | training input (collector) | inference input (Frigate detector) |
| --- | --- | --- |
| region geometry | `calculate_region(frame, box, model_size=300, multiplier=1.1)` — `frigate/util/image.py` snapshot path | `calculate_region(frame, box, region_min_size=320, multiplier=1.35)` for track clusters, **`2.0`** for standalone motion, `1.0` for startup scan |
| out-of-frame area | numpy slice → **clipped, never padded** | `yuv_crop_and_resize` → **square canvas, padded black** (`Y=16`) |
| pad colour | ultralytics letterbox to square → **grey 114** | **black 0** (the Hailo plugin's own 114 letterbox is a no-op on an already-square region) |
| resize | `INTER_AREA` to height 320, aspect preserved → non-square | `cv2.resize` to 320x320, `INTER_CUBIC` |
| centring | centred on the object's box | centred on a motion / track cluster — may contain **zero or many** objects |

So four independent divergences: pad presence, pad colour, region scale, and
resampling. The code paths are:

- `collection/collector.py` → `client.download_region_crop()` (`?crop=1&height=320`)
  and `frigate/region.py: region_crop_geometry()` (300/1.1, clip-only).
- `collection/background.py` tiles the frame with the same `region_crop_geometry`.

The "black = cat" failure is a direct consequence: training crops *always* have
content edge-to-edge (clipped) or a grey bar; inference regions can be 57% black,
and nothing in training ever showed the model a black-padded region.

**Fix: collect the detector-domain region.**

`GET /api/events` already returns `data.region` — the exact region the detector
ran on for that object (confirmed: `frigate/events/maintainer.py` stores
`to_relative_box(..., snapshot["region"])`, whose value is the raw detection
tuple element 5). There is no region-growth re-detection in 0.18, so the stored
region is authoritative. Therefore:

1. Store `data.region` per sample (new field on `Event` / columns on `samples`).
   This is **mandatory, not an optimisation**: source verification shows the
   region is sized from the tracker's velocity-extrapolated `estimate` box
   unioned across the cluster (`frigate/video/detect.py:327-337`,
   `frigate/track/norfair_tracker.py:605-612`), so it is **not** recoverable from
   the returned `data.box` (exact-match rate 0/40 on deck, 20/40 on camera2).
   Recomputing a crop from the detection box produces a different tensor than the
   model saw.
2. At collect time, fetch the **full frame** at the event's `snapshot_frame_time`
   (`client.download_clean_snapshot` already does this with `crop=0`), build the
   square region canvas, paste the frame at the region offset, leave the
   out-of-frame area **black** — i.e. reproduce `yuv_crop_and_resize` exactly.
3. Emit the label in **region** coordinates: `(box_frame_px - region_origin) / region_side`.
4. Add a new `frigate/detector_input.py` and a **conformance test** asserting the
   harness reproduces the detector tensor for recorded `(frame, region)` pairs.

This subsumes the padding problem and the scale problem in one change, and it
makes multi-object frames natural: one stored frame + region yields every box the
detector saw, which the builder already supports.

Storing the frame rather than the server crop is not a violation of the training
invariant — the region is materialised deterministically from the frame *before*
it reaches the model, so the tensor stays 1:1. It also lets the crop geometry be
tuned/re-derived later without re-collecting.

## 2. Cause 2 — no negative evidence for degenerate inputs

The cat head has 45 boxes, all close-ups of dark cats on a dark mat from one
camera. Six of the eight trainable classes have ≤3 boxes. With a masked 8-class
head the model *must* map every input onto one of eight classes, and no training
example ever represented "large uniform dark area" as *not a cat*. So it did the
only thing it could.

**Fix: negatives that cover the input space, in the detector domain.**

- **Padding negatives.** Region-shaped canvases where part of the frame is
  pasted onto black — all four corners/edges, random scales, including
  all-pad (fully out-of-frame) regions. Object-free by construction.
- **Degenerate negatives.** Pure black, uniform grey, blank/corrupt frames,
  blown-out frames, flat low-texture regions.
- **Production hard negatives.** There are **3380 real false-positive cat events
  already in the production API**, 504 of them on outdoor cameras that have no
  cats at all. Harvest them as `source="frigate_fp"` negatives in the detector
  domain — the existing negative channel. This is free, on-distribution
  supervision for exactly the failure mode.

  *Correctness caveat*: a production FP event is not automatically a valid empty
  negative. On camera2 the frame often contains a **real cat elsewhere in the
  region** while the box sits on the padding — labelling that region empty would
  teach a false negative, which is worse than the FP. Only ingest a region as a
  negative after an object-free check (the miner already has `verify_presence`
  for exactly this; the live pass always verifies). Restrict the bulk harvest to
  the outdoor cameras and verify the rest. The synthetic padding tiles have no
  such risk — an all-pad region cannot contain an object.
- Generalise the background miner: it currently only cuts content tiles from the
  frame (`region_crop_geometry`, clip-only), so it *structurally cannot* produce
  a padded region. Add a region-domain mode that emits the real detector input.

`dataset.background_ratio: 0.25` caps negatives at 25% of positives. That cap
exists to stop the model becoming trigger-shy on *content* crops. Padding/blank
tiles are unambiguous (no object can exist in an all-pad region), so they should
have their own, much higher cap rather than competing with content negatives.

## 3. Cause 3 — nothing measures camera invariance

`dataset/splits.py: make_splits()` buckets by a hash of `sample_id`, with no
camera awareness: **the same camera appears in train, val and test.** Golden is
built from those same cameras. So the pipeline's headline numbers (cat mAP50
0.998, precision 0.96) are measured on cameras the model trained on, while the
production failures are on cameras and geometry it never saw. This is why the
model looked excellent and behaved badly.

**Fixes:**

- **Camera-holdout splits and a camera-holdout golden slice**: hold whole cameras
  out of training, rotate, and gate on the held-out cameras. This is the metric
  that makes "regardless of which camera" a *tested* property instead of a hope.
- **Random-pad augmentation**: during training, randomly paste the sample onto a
  black canvas at a random offset and scale. This forces invariance to padding
  position/size instead of letting the model key on it, and is the single most
  targeted augmentation for this failure. `mosaic`/`mixup`/`cutmix` remain useful
  for breaking camera-specific background correlation (`copy_paste`/`erasing` are
  inert for detection in ultralytics 8.4.x — see `training/trainer.py:
  AUGMENT_NO_OPS`, so don't rely on them).
- **Cat data diversity.** 45 boxes from one camera cannot support an
  appearance-based cat classifier. Options, in order of value: import external
  cat data (`frigate-learn import-coco` already exists), collect from camera1/3/4,
  and only then consider architecture changes. Capacity is not the bottleneck —
  a bigger backbone on 45 one-camera examples would make the shortcut worse.
- **Class-space hygiene.** bicycle/motorcycle/bus/truck have zero boxes and
  dog has three. Either import data for them or drop them from the trainable
  mask until they do; they currently contribute only instability, and they give
  degenerate inputs more places to land.

## 4. Make the gate able to see the failure

The current gate passed v007 because its only object-free evidence was 23 tiles
mined from the snapshot path. Additions, all absolute like
`background_fp_by_class`:

- **Degenerate-input check**: pure black, uniform grey, all-pad region, blurred
  frame → zero detections, any class. Cheap, deterministic, and would have
  failed v007 on the first run.
- **Production-FP regression set**: score the collected 3380 FP regions; require
  ~0 cat detections. A real, free, on-distribution acceptance test.
- **Background set coverage rules**: every camera, at least N tiles per camera,
  both padding colours, and detector-domain padding — otherwise a per-class limit
  of 0 is not a meaningful claim.
- **Per-camera background reporting**: report FPs per camera as well as per
  class; a model that is clean on 5 cameras and broken on the 6th is not passing.
- **Calibration alignment**: `hailo.calib_images` currently points at
  `data/images` (snapshot crops). Quantisation should be calibrated on the
  detector-domain distribution, padding included, or the HEF's behaviour on
  padded regions is calibrated on a distribution that excludes them.

## 5. Sequencing

| phase | change | effort | blocks |
| --- | --- | --- | --- |
| 0 | Degenerate-input gate + padding tiles in `data/background` | hours | re-shipping v007-class models — **implemented**, see below |
| 1 | Harvest 3380 production FPs as `frigate_fp` detector-domain negatives; retrain | days | the padding FP itself |
| 2 | Detector-domain collection (`data.region` + frame) + conformance test | days | the whole class of domain mismatches — **implemented**, see below |
| 3 | Camera-holdout splits + golden slice; random-pad augmentation; cat data diversity | week | camera-specific shortcuts generally |
| 4 | Class-space cleanup; HEF calibration alignment | days | residual instability |

Phase 0 alone converts "we hope it generalizes" into "the gate rejects it if it
doesn't". Phase 2 is the actual invariant fix.

### Phase 0 is implemented

- `evaluation/degenerate.py` materialises the probe family and scores it: pure
  black, flat dark, grey 114, white, a canvas at the measured padding geometry
  (68.8% black), plus every object-free background tile pasted into an oversized
  region carrying the detection path's black remainder.
- `frigate/region.py` now mirrors the **detector** path next to the snapshot path
  (`detector_region`, `detector_region_min_size`, `region_black_fraction`,
  `materialize_detector_region`), keeping the geometry in `frigate/` per the repo
  convention and unit-testing it against numbers measured on the live deployment
  (a 640x360 frame with a full-width box yields an 860x860 region, 68.8% black).
- `deployment.max_degenerate_detections` (`0` in `config.yaml`, unset in
  `config.example.yaml`) gates on it. A missing measurement is a failure, never a
  silent pass. `benchmark` writes `degenerate-results.json`; `gate` reads it and
  records it in the `deployments` ledger beside the background metrics.
- The probe family has an **identity**. It is rebuilt at evaluation time from the
  append-only background set, so a tile mined later would silently join the probe
  pool and change the measurement underneath an already-scored candidate. Every
  result now records `probe_set_id` (a hash of the probe membership: solid names
  plus the padded tiles' sample ids) and `gate` refuses a result whose id does not
  match the family in use. This was a real defect: 17 tiles were appended on
  2026-10-07, 11 of them landed in the probe pool, and the recorded
  `0 detections` for v012/v015/v017 stopped being reproducible — the same
  checkpoints score 20/12/3 today, firing on exactly the late-added tiles.
- Training runs a **degenerate preflight** on the uniform solids immediately after
  `best.pt` is written (`training/trainer.py:degenerate_preflight`), so an
  optimisation defect shows up in minutes rather than after a full benchmark pass.
  A `--low-resource` batch-4 run also logs a `small batch size` warning
  (`MIN_BATCH_FOR_GATE = 8`): the only batch-4 run in the ledger is the only model
  that fires on the uniform solids, which are byte-identical in every dataset
  version, so it is a property of the step size rather than the data.

Result on the real candidates:

| model | degenerate detections | cat | peak cat conf | gate |
| --- | --- | --- | --- | --- |
| v007 (deployed) | 81 | 77 | 0.836 | FAIL |
| v008 | 27 | 22 | 0.512 | FAIL |
| v009 | 81 | 77 | 0.836 | FAIL |

Control, the same 23 object-free tiles **unpadded**: v007 scores 2 detections (no
cat), v008 scores **0**. Padded, they score 81 and 27. The content is not the
trigger — the padding is. This also kills the "just deploy v008" option.

### Phase 2 is implemented

The collector now defaults to `collection.image_domain: detector_region`: it
takes the detect-resolution frame, uses the stored `data.region` verbatim
(`region_source` records whether it came from the API or was derived), builds the
square black-padded canvas, and labels in region-normalised coordinates.
`samples.image_domain` records the coordinate space, and the dataset builder
**refuses** to build a version that mixes domains or contains rows collected
before the alignment — a snapshot crop and a detector region are different
images, and training on both is the original defect.

The item that made it safe to ship is the conformance gate.
`tests/frigate_reference.py` transcribes Frigate v0.18's own detector-input
functions verbatim, and `tests/test_detector_conformance.py` measures the
collector against them. Region, canvas size, paste offset, pad colour and label
mapping match **bit for bit**; pixels match bit for bit on neutral-chroma content
and within 16 levels on colour (a 4:2:0 upsampling difference, bounded in the
test). The end-to-end replay runs the recorded camera2 cat event through the
collector and asserts the stored PNG is `np.array_equal` to Frigate's own output
for the same frame and region. See
`docs/frigate-detector-preprocessing.md#conformance-implemented-and-gated`.

## 6. Bounded proof of concept (run, not shipped)

`scripts/poc_padding_negatives.py` — 10-epoch fine-tune from the deployed v007
weights on a 1350-image subset of the v007 train split plus **450 synthetic
object-free detector-domain negatives** (frame content pasted onto a black square
canvas at every corner/edge and random scales, plus pure black), then probe.
This is a mechanism check, not a candidate model.

| probe | v007 (deployed) | PoC fine-tune |
| --- | --- | --- |
| pure black 320x320 | `cat 0.754` | **(none)** |
| deck padded region (the real production case) | `cat 0.822`, person 0.305 | **(no cat)**, person 0.197 |
| val cat detections | 4 / 4 GT | 4 / 4 GT |
| pure grey 320x320 | (none) | `cat 0.322` |

Two conclusions:

1. **The mechanism is confirmed in the fix direction**: detector-domain padding
   negatives remove the black-padding cat response (0.75/0.82 → nothing) with no
   loss of val cat detection in this run.
2. **A partial negative set just moves the hole.** The fine-tune traded a black
   response for a weaker grey one, because 450 tiles covered black padding but
   not grey/uniform/low-texture inputs. This is exactly why §2 asks for a
   *covering* negative set and §4 asks for a degenerate-input gate rather than a
   single hand-made black tile — the gate must enumerate the whole degenerate
   family (black, grey, all-pad, blurred, blown-out) so the next hole is caught
   before deployment instead of after.

## 7. Alternatives rejected

- **Per-camera track/mask/threshold config.** Camera-specific, hides the defect,
  and needs re-tuning for every new camera. (Rejected by the maintainer.)
- **Bigger backbone / more epochs.** 45 one-camera cat examples; extra capacity
  fits the shortcut harder.
- **Swap the Hailo pad to grey so it matches training.** Frigate's region padding
  is not ours to change, and it would still leave the model with no negative for
  object-free regions.
- **Train on full frames.** Frigate feeds regions; full-frame training would be a
  *larger* mismatch, and `AGENTS.md` correctly forbids it. The fix is to match the
  region tensor, padding included.
- **Just deploy v008.** It does not fire on *pure black*, which made it look like
  a safe fallback. The padded-tile probe refutes that: unpadded it scores 0
  detections, padded it scores 22 `cat` at peak 0.512 — above Frigate's 0.25
  `min_score` for cat on camera1-4. It has the same defect, weaker. Nothing in the
  pipeline prevents the next run from reintroducing it either.
