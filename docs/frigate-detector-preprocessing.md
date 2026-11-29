# What Frigate actually sends the detector

Source: `blakeblackshear/frigate`, commit `77a66e75c61862b048a07c1295877f4b31343504`
(the release the running instance reports as `0.18.0-77a66e7`). Verified against
the local checkout at `~/src/frigate`.

**Short answer: not the full frame.** It is a square *region* crop, sized from
the object's box, padded with black when that square does not fit inside the
frame, then resized to the model input size.

## The chain

### 1. The frame is the detect stream

`frigate/video/detect.py:284`

```python
frame = frame_manager.get(frame_name, (frame_shape[0] * 3 // 2, frame_shape[1]))
```

`frame_shape` is `self.config.frame_shape` — the **detect** resolution
(`detect.width x detect.height`), YUV420. Not the record stream, not the main
stream.

### 2. A square region is sized from the box

`frigate/util/image.py:506-529`

```python
def calculate_region(frame_shape, xmin, ymin, xmax, ymax, model_size, multiplier=2):
    size = int((max(xmax - xmin, ymax - ymin) * multiplier) // 4 * 4)
    if size < model_size:
        size = model_size
    x_offset = int((xmax - xmin) / 2.0 + xmin - size / 2.0)
    if x_offset < 0:
        x_offset = 0
    elif x_offset > (frame_shape[1] - size):
        x_offset = max(0, (frame_shape[1] - size))
    ...
    return (x_offset, y_offset, x_offset + size, y_offset + size)
```

* side = `max(box_w, box_h) * multiplier`, floored to a multiple of 4
* `model_size` is `region_min_size` = `min(max(model.width, model.height), 320)`
  -> **320** here (`frigate/util/object.py:271-285`, `video/detect.py:212`)
* multipliers: **1.35** tracked/untracked clusters (`util/object.py:452-454`),
  **2.0** standalone motion (function default), **1.0** startup scan
* the **origin** is clamped inside the frame, the **size is not** — so the region
  can extend past the frame on both axes

### 3. The tensor is the region, black-padded, resized

`frigate/video/detect.py:148`

```python
tensor_input = create_tensor_input(frame, model_config, region)
```

`frigate/util/object.py:288-305`

```python
def create_tensor_input(frame, model_config: ModelConfig, region):
    if model_config.input_pixel_format == PixelFormatEnum.rgb:
        cropped_frame = yuv_region_2_rgb(frame, region)
    ...
    if cropped_frame.shape != (model_config.height, model_config.width, 3):
        cropped_frame = cv2.resize(
            cropped_frame,
            dsize=(model_config.width, model_config.height),
            interpolation=cv2.INTER_LINEAR,
        )
    return np.expand_dims(cropped_frame, axis=0)
```

`frigate/util/image.py:631-667` — this is the padding:

```python
    # get the crop box if the region extends beyond the frame
    crop_x1 = max(0, region[0]); crop_y1 = max(0, region[1])
    crop_x2 = min(width, region[2]); crop_y2 = min(height, region[3])
    ...
    # if the region starts outside the frame, indent the start point in the cropped frame
    y_channel_x_offset = abs(min(0, region[0]))
    y_channel_y_offset = abs(min(0, region[1]))
    ...
    size = (region[3] - region[1]) // 4 * 4
    yuv_cropped_frame = np.zeros((size + size // 2, size), np.uint8)
    # fill in black
    yuv_cropped_frame[:] = 128
    yuv_cropped_frame[0:size, 0:size] = 16
```

So: a `size x size` canvas filled **black** (Y=16, U=V=128), with the frame's
in-region part pasted in at offset 0 (`calculate_region` never returns a negative
origin, so the padding always lands **bottom and right**), then resized to
`model.width x model.height` = **320x320**, then `(1, 320, 320, 3)`.

The detector plugin receives that array. The Hailo plugin's own
`preprocess_tensor` (grey-114 letterbox) is a **no-op**, because the shape already
matches.

### 4. Boxes come back region-normalised and are clamped to the frame

`frigate/video/detect.py:150-170`

```python
        box = d[2]
        size = region[2] - region[0]
        x_min = int(max(0, (box[1] * size) + region[0]))
        y_min = int(max(0, (box[0] * size) + region[1]))
        x_max = int(min(detect_config.width - 1, (box[3] * size) + region[0]))
        y_max = int(min(detect_config.height - 1, (box[2] * size) + region[1]))

        # ignore objects that were detected outside the frame
        if (x_min >= detect_config.width - 1) or (y_min >= detect_config.height - 1):
            continue
```

A detection centred on the black padding is scaled up by `size` and then
**clamped to `detect.width - 1` / `detect.height - 1`** — which is exactly how a
box over the black remainder becomes the full-width sliver pinned to the bottom
or right frame edge. `data.box` reports that clamped box.

## The one qualification that matters

"It is not the full frame" is true *by construction*, but the region is **sized
from the box**, so on a 16:9 detect frame:

* box longest side > `frame_h / 1.35` (~42% of frame width) -> region taller than
  the frame (vertical padding)
* box longest side > `frame_w / 1.35` (~74% of frame width) -> region wider **and**
  taller -> **the region contains the entire frame**

At that point the model's input is the *whole frame* squeezed into the top-left
corner, plus black. That is not the exception here — measured over production
events:

| | median black | regions larger than the frame |
| --- | --- | --- |
| cat (3707 events) | **68.0%** | **98.4%** |
| person (5083 events) | 0.0% | 7.4% |

and **3398/3625 (93.7%)** of cat events had a region covering 100% of the frame.

This is also why the *stored training crop* for camera2 is a whole-frame image
(568x320): the snapshot path computes an oversized region for the same box and
then **clips** it to the frame instead of padding. The collector was not
reproducing the detector; it was saving the clip.

## What the collector must do (phase 2)

Reproduce steps 1-3 exactly:

1. take the **detect-resolution** frame at the event's `snapshot_frame_time`;
2. take the **stored `data.region`** — do not recompute it from `data.box`. The
   region is sized from the tracker's velocity-extrapolated estimate box unioned
   over its cluster, so it is not recoverable from the returned box (measured
   exact-match 0/40 on deck, 20/40 on camera2);
3. materialise the `size x size` canvas, fill **black**, paste the frame's
   in-region part at offset 0, resize to the model input size;
4. label in **region-normalised** coordinates:
   `(box_frame_px - region_origin) / region_size`.

## Conformance: implemented, and gated

`tests/frigate_reference.py` transcribes Frigate's own `calculate_region`,
`get_min_region_size`, `get_yuv_crop`, `yuv_crop_and_resize`, `yuv_region_2_rgb`,
`create_tensor_input` and `detect.py`'s box scaling, verbatim from commit
`77a66e75`. The collector is measured against *that*, not against itself.
`tests/test_detector_conformance.py` is the gate.

Reproduced **bit for bit**:

* the region tuple — `(0, 0, 860, 860)` for the camera2 cat box, and every other
  geometry branch, across all three multipliers (1.0 / 1.35 / 2.0);
* canvas dimensions and the paste offset (top-left, never centred);
* the pad: exactly `(0, 0, 0)`, landing bottom and right, matching
  `region_black_fraction` to 1e-6;
* the label mapping, as the inverse of `detect.py`'s scaling, within the int
  truncation of upstream's `int(...)`.

Reproduced **within a bounded residual**: pixels are bit-exact for neutral-chroma
(grey) content; colour content differs by at most 16 levels (mean ≤ 2, p99 ≤ 5).
Frigate crops 4:2:0 planes and converts to RGB *after* cropping, while the
collector receives a server-rendered JPEG of the whole frame and pastes decoded
RGB. That is a frame-source difference, not a geometry one, and it is bounded in
the test rather than assumed away.

The end-to-end replay is
`test_stored_sample_is_the_tensor_frigate_would_feed_the_model`: it runs the
recorded camera2 cat event (`1790857794.518031-g6a6xz`, 640x360, region
`(0, 0, 860, 860)`) through `Collector` and asserts the stored PNG is
`np.array_equal` to `region_2_rgb(to_yuv(served_frame), region)` — identical, not
merely close.

Two details the conformance work turned up that the trace above does not state:

* the model's box is **YOLO-ordered** `[y1, x1, y2, x2]`, while the events API
  reports the stored `box` as `xywh` and `data.region` as normalized `xyxy`.
  Mixing those up yields a plausible-looking wrong label;
* `create_tensor_input`'s `cv2.resize` to `model.width x model.height` is a
  **no-op for an already-square region**, so the collector stores the canvas at
  its natural size and lets the training loader resize — the model still sees the
  same 320x320 tensor.

The suite was mutation-checked: filling the pad grey 114 instead of black, using
the snapshot path's 1.1 multiplier, dropping the `region_min_size` floor, or
pasting the frame centred instead of at the region origin each fail it.

## The region format, verified against the live deployment

`data.region` is **not** xyxy. Frigate stores it with the same `to_relative_box`
helper as the box (`frigate/util/builtin.py:204`), which returns
`(x/W, y/H, w/W, h/H)` — a normalized **xywh** — which `parse_event` converts to
xyxy on the same terms as `data.box`.

This is not a documentation detail. Reading it as xyxy drops the region's x
origin off its x extent, cropping that many pixels off the right-hand side of
the detector's actual input, and skews every label computed against it. On live
Frigate `0.18.0-77a66e7`, camera2 (640x360), seven consecutive real cat events:

| interpretation | regions that round-trip to a square |
| --- | --- |
| xyxy (wrong) | 4 / 7 — only those whose region starts at `x = 0` |
| xywh (correct) | **7 / 7** |

`calculate_region` always returns a square in pixels, so that round-trip is the
invariant that catches it, and it is pinned in
`tests/test_frigate_events.py::test_every_real_region_round_trips_to_a_square`.

The bug survived the original test suite because every fixture used
`region_x1 = 0`, where the two readings coincide. One real event was stored with
a 384px x-extent instead of 512px — a quarter of the detector's input silently
discarded.

Verified live end to end (isolated config and data root, real Frigate):
`collect` -> `dataset build` -> a 1-epoch `yolov8s` train on the result. Every
collected region was square, every stored canvas equalled its region, every
padding band was fully black, and every YOLO label matched the stored
region-normalized box exactly. Against the oracle, a re-fetched frame reproduces
the stored image **bit for bit**; the only difference from Frigate's YUV path is
the 4:2:0 chroma residual (max 11-15, inside the <=16 bound the suite pins).
