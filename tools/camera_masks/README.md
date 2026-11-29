# Camera motion-mask generator

Generates Frigate motion-mask polygons from a snapshot of every camera using
SAM 3.1 text grounding. The tool targets three static/no-motion classes:

- burned-in date/time text (top-left on Reolink cameras, top-right on doorbell)
- burned-in camera name text (bottom corners)
- roofs of houses (holiday lights, soffits, eaves)

It never writes to Frigate. It produces a review bundle under
`data/camera-masks/` containing one annotated PNG per camera, a combined HTML
review page, and a YAML fragment with the generated `motion.mask` entries.

## Run

```bash
cd /Users/asxzy/src/frigate-learn
.venv/bin/python tools/camera_masks/generate.py \
  --base-url http://192.168.1.210:5000 \
  --output-dir data/camera-masks \
  --resolution 686
```

Optional flags:

- `--cameras front,back` — restrict to specific cameras.
- `--confidence 0.25` — SAM grounding score floor (default 0.25).
- `--merge-distance 0.05` — max normalized gap for merging roof fragments.
- `--epsilon 0.004` — polygon simplification tolerance (normalized).
- `--skip-existing` — reuse snapshots/results from a previous run.

## Applying masks

Review `review.html` first. The YAML fragment is `generated_masks.yaml`; its
entries are the full `motion.mask:` dictionaries per camera. Merge them into
`/service/frigate/config.yml`, keeping all non-mask config intact. Because
Frigate 0.18 uses named mask dicts, merge by mask name (generated names are
prefixed `sam_`) rather than replacing the whole `mask:` node, so existing
hand-drawn masks are preserved. Back up the config before restarting Frigate.

## How it works

1. Find a recent recording frame per camera via `/api/{cam}/recordings`; fall
   back to the newest event snapshot for cameras without recordings.
2. Run SAM 3.1 (MLX) on the frame, prompting for the three target classes.
3. Convert each returned full-resolution binary mask to contours with OpenCV
   (`cv2.findContours`), simplify with `cv2.approxPolyDP`, and normalize to
   `[0,1]` relative coordinates.
4. Save annotated overlays plus a YAML fragment and an HTML review page.

SAM is a proposal generator, not an authority: a human must review the overlay
before any polygon is added to a live config. A few cameras may have no
available snapshot; they are reported and skipped.
