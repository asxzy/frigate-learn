# Task: audit the customized `hailo8l_siglip` Hailo detector plugin

You own a customized Frigate detector plugin (`hailo8l_siglip`) on a production
Frigate 0.18.0 box — stock image `ghcr.io/blakeblackshear/frigate:0.18.0`,
upstream commit `77a66e75c61862b048a07c1295877f4b31343504`. The customization is
bind-mounted over the stock tree; there is no fork.

## Context: why you are being asked

We are diagnosing "cat" false positives. The root cause is already established at
the Frigate **core** level and source-confirmed: `create_tensor_input` feeds the
detector a 320x320 tensor built from a square region of side
`1.35 x max(box_w, box_h)` (2.0 for standalone motion, 1.0 for the startup scan,
floor 320). The region origin is clamped inside the frame but its size is not, so
the region can be larger than the frame; `util/image.py::yuv_crop_and_resize`
then fills the out-of-frame area with **black (Y=16, RGB 0,0,0)** and pastes the
frame at the top-left. For a box spanning the frame width that is ~69% of the
model input. Our training data comes from a different path (the snapshot crop,
`300`/`1.1`, clipped, grey-letterboxed), so the model has never seen it.

The plugin was described as a ~63-line subclass of the stock `HailoDetector` that
inherits `preprocess`, `preprocess_tensor`, `detect_raw` and `input_shape`. **If
that is exactly true, the plugin is not part of the problem.** Your job is to make
that provable rather than asserted, and — because this is a customization — to
audit it for defects.

## Hard constraints — do not violate these

1. **Never break a stock Frigate feature.** The customization must stay purely
   additive: a subclass that overrides only what it must. When your plugin is not
   the selected detector, stock behaviour must be unchanged.
2. **Never modify a stock `frigate/**` file.** Not one line, not temporarily.
3. **Read-only by default.** No restart, no config edit, no writes under
   `/config` or `/data`, no rebuild — unless explicitly approved below.
4. **Prove, don't assert.** Every answer is the exact command plus its raw
   verbatim output. If you cannot determine something, say so; that is a useful
   answer.
5. **If you find a defect, report it and propose a fix. Do not apply it.** State
   clearly that it is not yet applied.

---

## Part A — facts we need (entirely read-only)

### A1. Bind mounts — the highest-value item

A previous pass reported all `frigate/**/*.py` "byte-identical to upstream" and
relied on `docker diff` showing zero `C` entries. **`docker diff` compares the
container's writable layer to the image, so it cannot see a bind mount at all** —
a clean `docker diff` is not evidence that a file is unpatched. This matters
because `frigate/events/maintainer.py` — bind-mounted for a "maintainer poll
fix" — is precisely the file that normalizes and persists `data.region`.

1. `docker inspect <container> -f '{{json .Mounts}}'` — list every mount whose
   destination is under the Frigate package, with source and destination.
2. For each: `sha256sum` the file **read through the running container**
   (`docker exec <c> sha256sum <path>`) and hash the host-side source. Report both.
3. Redo the byte-identical check by hashing **inside the running container**, not
   from the image, for at least: `video/detect.py`, `util/object.py`,
   `util/image.py`, `events/maintainer.py`, `track/norfair_tracker.py`,
   `track/tracked_object.py`, `detectors/plugins/hailo8l.py`. Report any that
   differ from upstream.
4. Is `frigate/events/maintainer.py` bind-mounted, and does the effective copy
   differ from upstream? If it differs, paste the unified diff and state whether
   it touches any of: the `width`/`height` assignment feeding `to_relative_box`;
   the `Event.data["region"]` write; `should_update_db`. Those three decide
   whether the stored `data.region` we rely on is stock.

### A2. Prove what the plugin actually defines

1. Exact absolute path **and filename**. (An earlier message wrote
   `hailoo8l_siglip.py` with a double "o" — confirm whether that is real or a typo.)
2. Paste the full source of the plugin file.
3. Prove which methods it defines versus inherits. Something like:
   `docker exec <c> python -c "from <module> import <Class> as C; print(sorted(C.__dict__)); print([k.__name__ for k in C.__mro__])"`
   — and state which of `preprocess`, `preprocess_tensor`, `detect_raw`,
   `_transform_input`, `postprocess`, `input_shape` appear in `C.__dict__`.
4. Does it modify `model_config` at init (width, height, `input_tensor`,
   `input_pixel_format`, `input_dtype`)?
5. Where does `input_shape` come from at runtime and what is its resolved value?
   Do **not** construct the detector if that would claim the exclusive VDevice —
   report the code path and the value from the HEF instead.

### A3. Provenance

1. `sha256sum /config/model_cache/yolov8s-v007.hef`. Expected from the artifact
   that built it: `ace2cf94177f983a360882984387bb97390286a755cbdd4a923c61b37696c137`.
2. `hailortcli parse-hef /config/model_cache/yolov8s-v007.hef` — paste the input
   vstream line verbatim (expected `UINT8, NHWC(320x320x3)`).
3. **Which frigate-learn checkout is the deployment's?** We have conflicting
   facts: one tree shows `region_crop: true`, `config.py` default `True`, and all
   collected images at height 320 (region crops); another report says
   `region_crop: false` and "every collected image is a full frame". Report for
   the deployment's checkout: absolute path, `git rev-parse HEAD`,
   `git status --porcelain`, `grep -n region_crop <config>.yaml`, the
   `collection:` block verbatim, `ls data/datasets/`, and which config file the
   service actually reads.

### A4. Two tables that arrived with their values missing

1. From the in-container replay of event `1790857794.518031-g6a6xz`, for **both**
   `core_tensor.npy` and `plugin_tensor.npy`: fraction of exact RGB(0,0,0)
   pixels; fraction with all channels < 16; content extent in pixels; mean.
2. The `frigate/**/*.py` comparison counts: only-in-image / content-differs /
   byte-identical.

---

## Part B — audit the customization for defects (read-only)

Compare the plugin against stock `frigate/detectors/plugins/hailo8l.py` and
report, with evidence, for each:

- **B1. Overrides.** Every method or attribute it overrides, and the behavioural
  delta versus stock. Does each override preserve the stock contract — same input
  shape expectations, same dtype, same return shape and format, same timeout and
  error behaviour?
- **B2. Shared/global state.** Anything module-level or global it touches (caches,
  the VDevice, `input_shape`, `model_config`, HEF handles). Anything global is a
  risk to other detectors and to siglip.
- **B3. Failure behaviour.** Stock `detect_raw` returns zeros on a 1 s timeout.
  Does the customization preserve that? A detector that raises, blocks, or
  returns a wrong shape can break Frigate's detection loop.
- **B4. Embeddings / siglip isolation.** Does it touch or share anything with the
  siglip path (VDevice, model cache, config parsing, the 127.0.0.1:8089 service)?
- **B5. Graceful degradation.** With the HEF missing or incompatible, does Frigate
  still start and report the error the way stock does?
- **B6. Registration.** Is it registered in a way that could shadow or conflict
  with the stock `hailo8l` key, or with any other detector key?
- **B7. Model-config handling.** Does it take width/height/`input_pixel_format`
  from config or from the HEF? Can a mismatch cause a silent wrong-shape input —
  which would activate the stock grey-114 letterbox and change the tensor?
- **B8. The one we care about most.** Enumerate every place where this
  customization could produce a **different tensor** than stock for the same
  frame + region. If there are none, say so explicitly and show why.

---

## Part C — regression guarantee for any proposed change

For anything you propose, state precisely how you verified (or will verify) that
stock behaviour is unchanged: the stock path is still selected by its config key;
no stock file is touched; other detector types are unaffected; siglip/embeddings
unaffected; and the exact test or command that demonstrates it. Include a
rollback (the customization is bind-mounted, so removing the mount must restore
stock behaviour exactly).

---

## Deliverable

1. Answer per item (A1-A4, B1-B8) with command + raw output.
2. A one-line verdict: **is this plugin part of the cat false-positive problem —
   yes or no, and why?**
3. A list of defects found, each with severity, the evidence, and a proposed fix,
   explicitly marked **not applied**.
4. Anything that contradicts the framing above — especially if something in the
   customization *does* change the tensor.

## Not needed

Upstream Frigate source (we have it pinned), the HEF (we have a copy), the
Frigate HTTP API (we have access), model weights, or any behavioural change to
the plugin right now.
