# Brief: `hailo8l_siglip` detector — confirm three things, read-only first

## Context (why you're being asked)

We are diagnosing "cat" false positives on a Frigate 0.18 deployment. The root
cause is established and source-confirmed at upstream `77a66e75`: the detector is
fed a 320x320 tensor that is square-cropped to `1.35 x max(box_w, box_h)`, may be
larger than the frame, and has the out-of-frame area filled **black (Y=16)** by
`frigate/util/image.py::yuv_crop_and_resize`. Training data is collected from a
different code path (the snapshot crop, `300`/`1.1`, clipped, grey letterbox), so
the model has never seen that padding.

Your plugin has been described as a 63-line subclass of stock `HaloDetector` that
inherits `preprocess`, `preprocess_tensor`, `detect_raw` and `input_shape`. If
that is exactly true, the plugin is not part of the problem. **Your job is to
make that provable rather than asserted, and to resolve one thing that could
invalidate the whole reconstruction.**

## Rules

- **The box is production.** Every item in Parts 1-4 is **read-only**: no
  restarts, no config edits, no writes under `/config` or `/data`, no rebuilds.
- **Exact commands and raw output.** Every answer = the command you ran plus its
  verbatim output. No paraphrase, no summaries of output you did not paste.
- If something is impossible or you are unsure, say so. "Could not determine" is
  a valid and useful answer.

---

## Part 1 — bind mounts (highest value, completely read-only)

An earlier pass reported all `frigate/**/*.py` "byte-identical to upstream" and
relied on `docker diff` showing zero `C` entries. **`docker diff` compares the
container's writable layer to the image, so it cannot see a bind mount at all** —
a clean `docker diff` is not evidence that a file is unpatched. This matters
because the same report mentions bind-mounting over `frigate/events/maintainer.py`
for a "maintainer poll fix", and `maintainer.py` is precisely the file that
normalizes and persists `data.region`.

1. List every bind mount in the container, authoritative from the runtime:
   `docker inspect <container> -f '{{json .Mounts}}'`
   Report every mount whose `Destination` is under the Frigate package
   (`/opt/frigate/frigate/**` or similar), with source and destination.
2. For **each** such mount: `sha256sum` the file **read through the container**
   (e.g. `docker exec <c> sha256sum /opt/frigate/frigate/events/maintainer.py`)
   and hash the host-side source. Report both.
3. Redo the "byte-identical" check by hashing **inside the running container**,
   not from the image, for at least:
   `video/detect.py`, `util/object.py`, `util/image.py`, `events/maintainer.py`,
   `track/norfair_tracker.py`, `track/tracked_object.py`,
   `detectors/plugins/hailo8l.py`.
   Compare against upstream `77a66e75` and report any that differ.
4. **The specific question:** is `frigate/events/maintainer.py` bind-mounted, and
   does the effective copy differ from upstream? If it differs, paste the unified
   diff, and state explicitly whether it touches any of:
   - the `width`/`height` assignment used for `to_relative_box`
   - the `Event.data["region"]` write
   - `should_update_db`
   These three decide whether the stored `data.region` we rely on is stock.

---

## Part 2 — the plugin's effective behaviour (read-only)

1. Exact absolute path **and filename** of the plugin. (A previous message wrote
   `hailoo8l_siglip.py` with a double "o" — confirm whether that is real or a
   typo, since a filename mismatch matters for imports.)
2. Paste the full source of the plugin file.
3. Prove which methods it actually defines rather than inherits. Inside the
   container, print the class `__dict__` keys and the MRO, e.g.
   `docker exec <c> python -c "from frigate.detectors.plugins.<module> import <Class> as C; print(sorted(C.__dict__)); print([k.__name__ for k in C.__mro__])"`
   — and note which of `preprocess`, `preprocess_tensor`, `detect_raw`,
   `_transform_input`, `postprocess`, and the `input_shape` attribute appear in
   `C.__dict__` (a local definition) versus coming from the base class.
4. State whether the plugin modifies `model_config` at init (width, height,
   `input_tensor`, `input_pixel_format`, `input_dtype`).
5. Confirm where `input_shape` comes from at runtime and its resolved value. If
   constructing the detector would claim the exclusive VDevice, do **not** do it —
   just report the code path and, if available, the value from the HEF.

---

## Part 3 — provenance (read-only)

1. `sha256sum /config/model_cache/yolov8s-v007.hef`. Expected from the artifact
   that built it: `ace2cf94177f983a360882984387bb97390286a755cbdd4a923c61b37696c137`.
   A match proves the deployed HEF came from the tree that built it.
2. `hailortcli parse-hef /config/model_cache/yolov8s-v007.hef` — paste the input
   vstream line verbatim (we expect `UINT8, NHWC(320x320x3)`).
3. **Which frigate-learn checkout is the deployment's?** We have conflicting
   facts: one tree shows `region_crop: true`, `config.py` default `True`, and all
   collected images at height 320 (i.e. region crops); another report says
   `region_crop: false` and "every collected image is a full frame". Report for
   the deployment's checkout:
   - absolute path, `git rev-parse HEAD`, `git status --porcelain`
   - `grep -n region_crop <config>.yaml` and the `collection:` block verbatim
   - `ls data/datasets/`
   - the actual config file the service reads (from the compose file / env), and
     the `collection:` section from **that** file.

---

## Part 4 — the numbers that did not arrive (just report them)

Two tables were sent earlier with their values missing. Please re-send:

1. The tensor comparison from the in-container replay of event
   `1790857794.518031-g6a6xz`:
   for **both** `core_tensor.npy` and `plugin_tensor.npy` report —
   fraction of exact RGB(0,0,0) pixels, fraction of pixels with all channels < 16,
   the content extent in pixels, and the mean.
2. The `frigate/**/*.py` comparison counts: only-in-image / content-differs /
   byte-identical.

---

## Part 5 — optional, needs explicit approval and a restart

**Prefer not to do this**; there is now a better route. We verified that
`GET /api/{camera}/latest.jpg` returns the **exact detect-resolution frame**
(camera2 640x360, deck 1280x720 — matching the detect config, not the record
stream). So exact detector-domain pixels are available live without a restart.

Only if that route proves insufficient: add a temporary, env-gated dump inside
`preprocess()` writing the array handed to inference for at most N frames on one
camera, with an explicit size cap, then revert the file and restart. Requires
approval, a stated maintenance window, and a cleanup step.

---

## Not needed

Upstream Frigate source (we have it pinned), the HEF (we have a copy), API access
(we have it), model weights, or any change to the plugin's behaviour.
