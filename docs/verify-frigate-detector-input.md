# Task brief: verify (or falsify) the Frigate detector-input hypothesis

**Read-only investigation. Do not modify any file, config, container, or Frigate
instance. GET requests only.**

## Why this matters

We are diagnosing "cat" false positives on a Frigate 0.18 deployment. Our
working hypothesis is that the image Frigate's detector actually classifies is
**not** the image the UI/training pipeline uses, and that a large part of it is
black padding. If that is true, our training data is from the wrong domain and
the fix is to change what we collect. If it is false, the fix is somewhere else
entirely — so a wrong answer here is expensive. **A refutation is as valuable as
a confirmation. Report it loudly.**

This is a *code-reading* task. Do not trust the summary in this brief; it is the
thing under test. Every verdict must come from source you read yourself.

## Ground rules

1. **Evidence over assertion.** Every claim gets `path:line` plus a 1–5 line
   verbatim quote plus the URL you fetched. No verdict of CONFIRMED without a
   quote.
2. **Three-valued verdicts only:** `CONFIRMED` / `REFUTED` / `UNCLEAR`. "UNCLEAR"
   plus what is missing is a correct and expected answer.
3. **No speculation.** If a function is called dynamically, if a file is absent,
   or if you cannot trace a value, say so.
4. **Hunt for contradictions.** If you find code that breaks the hypothesis,
   that is the headline of your report, not a footnote.
5. **Do not assume file layout.** Two paths a previous pass asserted do not exist
   at this tag: `frigate/object_detection.py` and
   `frigate/detectors/plugins/hailo.py`. Confirm the real layout first and report
   it.

## Source

- Repo: `github.com/blakeblackshear/frigate`
- The running instance reports `0.18.0-77a66e7`. Prefer a commit/tag matching
  `77a66e7`; if unavailable, use tag `v0.18.0` and **state clearly which you
  used and that it may differ from the deployed build**.
- Raw fetches work, e.g.
  `https://raw.githubusercontent.com/blakeblackshear/frigate/v0.18.0/frigate/util/image.py`
- Start by listing the tree you actually find under `frigate/`, `frigate/video/`,
  `frigate/util/`, `frigate/track/`, `frigate/object_detection/`,
  `frigate/detectors/plugins/`.

## The hypothesis (single falsifiable statement)

> For an object reported by the Hailo detector, the tensor the model classifies
> is a **square** crop of side `max(box_width, box_height) × multiplier`
> (multiplier `1.35` for tracked/untracked-object clusters, `2.0` default for
> standalone-motion clusters, `1.0` for the startup scan; floor `region_min_size`
> = `min(max(model.width, model.height), 320)`), whose origin is clamped inside
> the frame but whose **size is not**. When that square is larger than the frame,
> the out-of-frame area is filled **black (Y=16, U=V=128)** and the frame is
> pasted at the top-left; the result is then resized to
> `model.width × model.height` (320×320). `GET /api/events`'s `data.region` is
> exactly that region, normalized against the **detect** frame.

## Claims to confirm — answer each one

For each: verdict, evidence (`file:line` + quote), and what would have refuted it.

**C1 — `data.region` is the detector's region, not a thumbnail/preview crop.**
Trace the full chain from "a region is chosen for detection" to
"`Event.data["region"]` is written". Candidates to read: the event maintainer
(the `to_relative_box(...)` call that writes `region`), the tracked-object
snapshot dict, and the tracker that populates it. Identify where the region
enters the per-object tuple (is it index 5? verify, do not assume) and quote it.

**C2 — `data.region` is normalized against the DETECT frame.** At the
`to_relative_box(width, height, ...)` call site, what exactly are `width` and
`height`? Trace them back to their assignment. If they are the record/main
stream dimensions rather than the detect dimensions, say so — the pixel math in
our analysis would then be wrong. (Note: this instance's detect frames are 16:9
on every camera, so an aspect-preserving mistake here would be hard to see from
geometry alone. Find the assignment.)

**C3 — the region-size function and its constants.** Find `calculate_region` and
`get_min_region_size`. Quote the size computation and the origin clamping. Then
find **every** call site that produces a region used for object detection and
quote the `model_size`/`min_region` and `multiplier` argument at each, with the
condition that selects it. Report if any path uses different constants.

**C4 — the region can exceed the frame.** From the clamping code, show what
happens when `size > frame_width` or `size > frame_height`. Specifically: can the
returned region extend past the frame edge? Quote the branches.

**C5 — the out-of-frame area is BLACK padding, and it is not clipped instead.**
Find the function that turns a region plus a frame into the array handed to the
detector. Confirm: (a) the output canvas is `size × size`; (b) what the canvas is
initialised to; (c) where the frame content is pasted and with what offset;
(d) whether the region origin is guaranteed non-negative (which decides whether
padding lands bottom/right or top/left); (e) that it is **padding**, not a clamp
of the crop to the frame. Quote the allocation, the fill, and the paste. State
the resulting RGB value of the padded pixels given the colour conversion used.

**C6 — the resize chain and whether more padding is added.** Confirm how the
output of C5 reaches the detector: is there a resize to
`model.width × model.height`? Then confirm whether the Hailo plugin adds its own
letterbox on top, and whether that is a no-op given the already-matching shape.
Quote both.

**C7 — the snapshot/UI path is a DIFFERENT function with different constants and
opposite out-of-frame behaviour.** Find the path behind `GET
/api/events/{id}/snapshot.jpg?crop=1`. Quote its `calculate_region` call
(constants) and show that the crop is a plain slice which **clips** at the frame
edge and **never pads**. This is the load-bearing asymmetry: the operator's
review image and the model's input would be different crops. Confirm or refute.

**C8 — no region-growth / re-detection changes the stored region.** Is there any
step that recomputes a larger region when a detection touches the region edge and
re-runs the detector? Find the helper that tests "object is clipped" and quote
**every** caller. If a stored `data.region` could be a re-run region rather than
the region that produced the box, say so.

**C9 — negative control.** Search for any other code that could crop, letterbox,
or pad between the frame and the detector. Confirm there is no second
padding/clipping stage, and no place where the padded region is re-cropped back
to the frame before inference.

## Alternative hypotheses you must explicitly rule in or out

- **H1** `data.region` is normalized against the record/main stream, not the
  detect frame (would invalidate the pixel math).
- **H2** the detector input is the region **clipped** to the frame and resized
  non-uniformly (no black at all).
- **H3** the out-of-frame fill is **grey (≈114)** or mirrored/edge-replicated,
  not black — this would materially change the diagnosis, because grey matches
  what the training pipeline's letterbox produces.
- **H4** `data.region` is a thumbnail/preview region rather than the detection
  region.
- **H5** some later stage re-crops or masks the padded area before the model
  sees it.

## Corroborate against the live instance (optional but strongly preferred)

The deployment is reachable at `http://192.168.1.210:5000` with plain `curl`
(no auth needed from this host). This lets you test the source reading against
observations. **GET only.**

Known facts to reproduce:

- `GET /api/config` → `cameras.camera2.detect` is `width: 640, height: 360`.
- Event `1790857794.518031-g6a6xz` (camera2, 2026-10-01T06:29:54) has
  `data.box = [0.0, 0.9611, 0.9984, 0.0361]` and
  `data.region = [0.0, 0.0, 1.3438, 2.3889]`.
- `GET /api/events/1790857794.518031-g6a6xz/snapshot.jpg?bbox=1&timestamp=0&crop=1&height=320`
  returns a **568 × 320** image.
- `GET /api/events/1790857794.518031-g6a6xz/snapshot.jpg?bbox=1&timestamp=0`
  returns a **640 × 360** image.

Two arithmetic predictions to test:

| prediction | expected if hypothesis holds |
| --- | --- |
| `calculate_region((360,640), box_px, 320, 1.35)` | `(0, 0, 860, 860)`, and `data.region × (640, 360)` = 860 × 860 |
| `calculate_region((360,640), box_px, 300, 1.1)` → clip to the 640×360 frame → resize to height 320 keeping aspect | width `= int(320 × 640 / 360)` = **568**, i.e. 568 × 320 |

Repeat the two checks on at least two cameras with **different** detect
resolutions (e.g. `camera2` 640×360 and `deck` 1280×720) so a coincidence in one
resolution cannot explain both. If the predictions do not hold, say exactly how
they differ — that difference is the finding.

## Deliverable

1. **Verdict table**: one row per C1–C9, plus H1–H5 — verdict, `file:line`, one-line
   reason.
2. **Evidence appendix**: the verbatim quotes and URLs backing each row.
3. **Contradictions & surprises**: anything that conflicts with the hypothesis or
   with this brief's framing (including wrong paths/line numbers in the brief).
4. **Residual uncertainty**: what you could not establish and what would settle it.
5. **One-paragraph answer** to: *"What tensor does the Hailo detector actually
   receive for a detected object? Is any of it padding? If so, what value, and
   what fraction of the input for a box spanning ~100% of a 640×360 frame?"*
6. **A yes/no**: is `data.region` provably the exact detector input region? If
   not provably, what is the strongest statement the code supports?

Keep the report under ~1200 words, quotes excluded.
