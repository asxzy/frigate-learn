# Frigate+ (Plus) flow inside Frigate & the integration surface for an external training pipeline

Research source: GitHub `blakeblackshear/frigate`, **`dev` branch** (targets the current release line), plus
docs.frigate.video and frigate.video. All code quotes are verbatim from files fetched via
`raw.githubusercontent.com/blakeblackshear/frigate/dev/...` with line numbers, unless noted.

**Version reality-check (important):** the repo's default branch is **`dev`** and the latest published
release is **v0.18.0** (2026-09-12, https://github.com/blakeblackshear/frigate/releases/tag/v0.18.0).
`master` is a stale legacy snapshot that does not even contain `frigate/http.py` — do not build against it.
Since 0.17/0.18 the object-detection model configuration moved from per-detector YAML keys to a top-level
`models:` list, and since 0.18 the HTTP API (formerly one big `frigate/http.py`) lives in a
`frigate/api/` package. Everything below reflects 0.18.x (dev at commit time of research; the released
v0.18.0 tag matches `dev` in all areas quoted).

---

## A. Plus integration points inside Frigate

### A.1 Client: `frigate/plus.py` (288 lines on dev)

**Constants** — `frigate/const.py`:
```python
CONFIG_DIR = "/config"
MODEL_CACHE_DIR = f"{CONFIG_DIR}/model_cache"     # const.py:5-7
PLUS_ENV_VAR = "PLUS_API_KEY"                     # const.py:19
PLUS_API_HOST = "https://api.frigate.video"       # const.py:20
```

**API key resolution** — `plus.py:74-101`: env var `PLUS_API_KEY`, or Docker secret
`/run/secrets/PLUS_API_KEY`, or Home Assistant add-on `/data/options.json` key `plus_api_key`.
Key format must match `[a-z0-9]{8}-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{12}:[a-z0-9]{40}`
(i.e. `<uuid>:<40 hex>`), else it is rejected with `Plus API Key is not formatted correctly.`
The docs warn this cannot be set via the config file's `environment_vars` — it must be a real env/secret.

**Auth/token flow** (the only "signing" Frigate does) — `plus.py:104-121`:
```python
parts = self.key.split(":")
r = requests.get(f"{self.host}/v1/auth/token", auth=(parts[0], parts[1]))   # HTTP Basic
...
self._token_data = r.json()            # {"accessToken": ..., "expires": ...}
```
All subsequent calls send `authorization: Bearer <accessToken>` (refreshed when < 60 s from expiry) to
`https://api.frigate.video/v1/<path>`.

**Endpoint inventory used by the client** (`PlusApi` methods):

| Method | Path (relative to `https://api.frigate.video/v1/`) | Purpose |
|---|---|---|
| GET | `image/signed_urls` | get S3 presigned URLs for a new image (`upload_image`, plus.py:145-177) |
| POST | `image/create` body `{"id": <imageId>, "camera": <camera>}` | register uploaded image (plus.py:169-173) |
| PUT | `image/{plus_id}/false_positive` | submit false positive (plus.py:179-221) |
| PUT | `image/{plus_id}/annotation` | submit/overwrite an annotation (plus.py:223-254) |
| GET | `model/{model_id}/signed_url` | signed download URL for a trained model (`get_model_download_url`, plus.py:256-267) |
| GET | `model/{model_id}` | model metadata (`get_model_info`, plus.py:269-275) |
| GET | `model/list` | list of the user's Plus models (`get_models`, plus.py:277-288) |

Image upload itself is a two-step: POST the JPEG to the S3 presigned URLs returned by `image/signed_urls`
(original: resized to max 1920 px, JPEG quality 85; thumbnail: max 200 px, quality 70 — `get_jpg_bytes`,
plus.py:58-70), then POST `image/create` to reference it. `imageId` is returned as the **plus_id**.

False-positive payload, `plus.py:190-207`:
```python
r = self._put(f"image/{plus_id}/false_positive", {
    "label": label, "x": bbox[0], "y": bbox[1], "w": bbox[2], "h": bbox[3],
    "regionX": region[0], "regionY": region[1], "regionW": region[2], "regionH": region[3],
    "score": score, "model_hash": model_hash, "model_type": model_type, "detector_type": detector_type})
```
Annotation payload, `plus.py:230-239`: `{"label", "x", "y", "w", "h", "difficult"}`.
Both parse the API error body for `{"param": "label", "type": "invalid_enum_value"}` → raise
`ValueError("Unsupported label value provided: ...")` (label enum is enforced server-side).

**Cached model metadata** — `plus.py:40-55`: `load_plus_model_info(model_id)` reads
`/config/model_cache/<model_id>.json`; `add_hailo_alias` (plus.py:19-37) appends `"hailo"` to
`supportedDetectors` when the Plus metadata contains `"hailo8l"` (detector rename compat).

### A.2 Where PlusApi is wired into Frigate

- `frigate/config/config.py` — `FrigateConfig._plus_api: PlusApi` (line 653, property 661-663); instantiated in
  `post_validation` unless injected via validation context (874-883); used by `_load_model` →
  `loaded.check_and_load_plus_model(self.plus_api, detector)` (762).
- `frigate/detectors/detector_config.py` — `ModelConfig.check_and_load_plus_model` (171-233), the Plus
  download/apply logic (see B.2).
- `frigate/api/app.py` — `GET /plus/models` (1355-1397); `/config` GET enriches `config["plus"] = {"enabled": ...}`
  and attaches per-model `plus` metadata (387-403).
- `frigate/api/event.py` — `POST /events/{event_id}/plus` (1056-1178), `PUT /events/{event_id}/false_positive`
  (1181-1277).
- `frigate/api/media.py` — `POST /{camera_name}/plus/{frame_time}` (412-477).

### A.3 Frigate HTTP routes that trigger Plus (exact routes, 0.18)

All routes are served under the `/api` prefix by the bundled nginx (FastAPI app itself mounts at root,
`frigate/api/fastapi_app.py:143-158`; docs and web client use the `/api/...` form).

1. **`POST /api/events/{event_id}/plus`** (admin; `frigate/api/event.py:1056-1178`)
   - Body: `SubmitPlusBody {"include_annotation": int = 1}` (`frigate/api/defs/request/events_body.py`).
   - Refuses when: Plus not active (`PLUS_API_KEY environment variable is not set`), event in progress
     (`event.end_time is None`), event already submitted (`event.plus_id` set → `Already submitted to plus`),
     no clean snapshot.
   - Loads the **clean snapshot only**: `image, is_clean_snapshot = load_event_snapshot_image(event, clean_only=True)` (line 1115), uploads via `plus_api.upload_image(image, event.camera)` **in a thread** (`asyncio.to_thread`, 1138-1140 — 0.18 moved Plus calls off the event loop), persists `event.plus_id`, then optionally
     `plus_api.add_annotation(event.plus_id, event.data["box"], event.label)` (1152-1174).
   - Response model `EventUploadPlusResponse {"success": bool, "plus_id": str}`.
   - Events without `data.box` (pre-0.13) can't include annotations (1091-1093).
2. **`PUT /api/events/{event_id}/false_positive`** (admin; `event.py:1181-1277`)
   - If the event has no `plus_id`, it first calls `send_to_plus(request, event_id)` (1230) then refetches.
   - Sends `region`, `box`, `score` (falls back to `top_score`, 1239-1244), `event.label`, and the per-event
     `event.model_hash`, `event.model_type`, `event.detector_type` (1246-1257) — i.e. Frigate records which
     model produced the detection (md5-hash + enum values), so Plus can attribute false positives to a model.
   - Sets `event.false_positive = True` (1272). Fails for events missing `data.box`.
3. **`POST /api/{camera_name}/plus/{frame_time}`** (`frigate/api/media.py:412-477`) — extracts a PNG frame at
   `frame_time` from the matching `Recordings` row (`get_image_from_recording(config.ffmpeg, recording.path, time_in_segment, "png")`) and calls `plus_api.upload_image(nd, camera_name)` (457). This is the "submit arbitrary frame from a recording" path used to send missed detections.
4. **`GET /api/plus/models?filterByCurrentModelDetector=<bool>`** (any authenticated user; `app.py:1355-1397`)
   - Requires active Plus (`{"success": false, "message": "Frigate+ is not enabled"}` otherwise).
   - Returns `plus_api.get_models()["list"]` filtered when the flag is set to models whose
     `supportedDetectors` includes the primary model's detector and whose `type` matches the primary
     model's `model_type`; sorted by `trainDate` descending. `filterByCurrentModelDetector` semantics:
     `detectorType in m["supportedDetectors"] and modelType in m["type"]` (1386-1389 — note `modelType in m["type"]` matches substrings like "yolov9" in "yolov9s").
   - Web type for an entry (`web/src/components/config-form/theme/fields/ModelSourcePicker.tsx`):
     `{ id, name, baseModel, trainDate, isBaseModel, supportedDetectors, hailoDevice?, width, height }`.
5. **`GET /api/config`** — `config["plus"] = {"enabled": is_active()}`; for each model, if Plus is enabled and
   `model.path` resolves, `model_dict["plus"] = load_plus_model_info(os.path.basename(model.path))` and
   `model_dict["labelmap"] = model.merged_labelmap` etc. (`app.py:387-403`). This is how the UI displays
   the "current Plus model" card (`web/src/views/settings/components/FrigatePlusCurrentModelSummary.tsx`).

**There is no standalone "install model" endpoint in 0.18.** Selecting a Plus model in the UI
(`ModelSourcePicker.tsx`, tab "Frigate+") simply writes `models[].path = "plus://<id>"` into config
(`onPathChange(\`${PLUS_PREFIX}${id}\`)`), saved through the normal config API, then the backend resolves
`plus://` on the next config parse (see B.2). In older versions (≤0.16) the flow was
`/api/plus/models/{id}/install`-style; that is gone.

### A.4 Local storage after download

- Weights: **`/config/model_cache/<model_id>`** (no extension)
- Metadata: **`/config/model_cache/<model_id>.json`**
- Written by `check_and_load_plus_model` (`detector_config.py:171-194`, quote in B.2). Docs confirm:
  "Models are downloaded into the /config/model_cache folder and only downloaded if needed"
  (`docs/docs/integrations/plus.md`), and FAQ confirms models + metadata are fully usable offline from cache.
- `plus_id` persists per event in SQLite (`Event.plus_id = CharField(max_length=30)`,
  `frigate/models.py:47`, migration `migrations/010_add_plus_image_id.py`).

---

## B. Model file & config management inside Frigate

### B.1 `ModelConfig` — the exact keys that define a trained model

`frigate/detectors/detector_config.py:60-120` (0.18; pydantic `ModelConfig(BaseModel)`):

| Key | Default | Meaning |
|---|---|---|
| `scene` | `all` | `all` \| `indoor` \| `outdoor` \| `indoor_thermal` \| `outdoor_thermal`; cameras pick a model via `detect.scene` |
| `devices` | `[]` | list of `<detector>[:<device>]` strings, e.g. `edgetpu:pci:0`, `openvino:GPU`, `hailo` |
| `path` | None | local path **or** `plus://<model_id>` for Plus downloads |
| `labelmap_path` | None | path to a labelmap file mapping numeric classes → strings |
| `width` / `height` | 320 / 320 | model input tensor size in px |
| `labelmap` | `{}` | dict of index→label **overrides** merged over the file |
| `attributes_map` | default | object label → attribute label list (e.g. `car → [license_plate]`) |
| `input_tensor` | `nhwc` | `nchw` \| `nhwc` \| `hwnc` \| `hwcn` |
| `input_pixel_format` | `rgb` | `rgb` \| `bgr` \| `yuv` |
| `input_dtype` | `int` | `float` \| `float_denorm` (non-normalized float) \| `int` |
| `model_type` | `ssd` | `ssd` \| `dfine` \| `rfdetr` \| `yolox` \| `yolonas` \| `yologeneric` (**"yolo-generic"**) — see below |

There is **no `yolov5`/`yolov8`/`yolov9`/`yolo11` enum** inside Frigate. Exported Ultralytics-style YOLO
models are declared as `model_type: yolo-generic` and decoded by `post_process_yolo`
(`frigate/util/model.py:261-265`): multi-output (3 heads, 85-channel anchors) via
`__post_process_multipart_yolo` or single NMS-style `[N, 4+classes]` output via `__post_process_nms_yolo`.
`yolox` is the separate YOLOX decoder (`post_process_yolox`, util/model.py:268-312). The docs corroborate:
the config example uses `model_type: yolo-generic` with `path: /config/model_cache/yolov9-s.onnx`
(`docs/docs/configuration/object_detectors.md:78-90`).

**Labelmap merging** — `ModelConfig.__init__` (`detector_config.py:151-157`):
```python
self._merged_labelmap = {
    **load_labels(config.get("labelmap_path", "/labelmap.txt")),
    **config.get("labelmap", {}),
}
```
`load_labels` (`frigate/util/builtin.py:166-199`) accepts either `"<index> <label>"` lines (auto-detected
from the first line) or bare label lines (indexed sequentially 0..N-1) and returns `dict[int, str]`. So a
custom labelmap shipped next to a weights file is just a text file: one `class_id name` (or bare name) per
line, pointed to by `labelmap_path`.

`compute_model_hash` (`detector_config.py:235-243`) = md5 of the weights file (hex), or `md5(b"unknown")`
when missing — stored per event (`Event.model_hash`, models.py:48) and sent to Plus with false positives.

### B.2 The `plus://` resolution & download

`ModelConfig.check_and_load_plus_model` (`detector_config.py:171-233`, verbatim highlights):
```python
def check_and_load_plus_model(self, plus_api: PlusApi, detector: str = None) -> None:
    if not self.path or not self.path.startswith("plus://"):
        return
    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
    model_id = self.path[7:]
    self.path = os.path.join(MODEL_CACHE_DIR, model_id)          # rewrites path to local cache file
    model_info_path = f"{self.path}.json"
    if not os.path.isfile(self.path):                            # download weights only if missing
        download_url = plus_api.get_model_download_url(model_id)
        r = requests.get(download_url)
        with open(self.path, "wb") as f:
            f.write(r.content)
    if not os.path.isfile(model_info_path):                      # cache {id}.json metadata
        with open(model_info_path, "w") as f:
            json.dump(plus_api.get_model_info(model_id), f)
    model_info = load_plus_model_info(model_id)
    ...
    if detector and detector not in model_info["supportedDetectors"]:
        raise ValueError(f"Model does not support detector type of {detector}")
    self.width = model_info["width"]
    self.height = model_info["height"]
    self.input_tensor = InputTensorEnum(model_info["inputShape"])
    self.input_pixel_format = PixelFormatEnum(model_info["pixelFormat"])
    self.model_type = ModelTypeEnum(model_info["type"])
    if model_info.get("inputDataType"):
        self.input_dtype = InputDTypeEnum(model_info["inputDataType"])
    if detector == "rknn":
        self.input_tensor = InputTensorEnum.nhwc                 # RKNN always NHWC
    ...
    self._merged_labelmap = {**{int(k): v for k, v in model_info["labelMap"].items()}, **self.labelmap}
```
So the **`model_info` JSON contract from Plus is** (keys read here): `type`, `width`, `height`,
`inputShape`, `pixelFormat`, `inputDataType` (optional), `labelMap` (string-keyed dict), `attributes`
(optional, merged with user `attributes_map`), `supportedDetectors`. The web `FrigatePlusModel` type adds
`id, name, baseModel, trainDate, isBaseModel, hailoDevice?`.

**Config load chain**: `FrigateConfig.parse → parse_object → model_validate(context={plus_api, install}) →
post_validation → _load_models() → per model: _load_model() → ModelConfig.model_validate(...) →
check_and_load_plus_model(self.plus_api, device.detector) → compute_model_hash()`
(config.py:740-764, 874-918, 1388-1398). The `install: bool` context flag exists for
config-install tooling.

**Top-level config shape (0.18)**: `models: [<ModelConfig>]` (config.py:536), default
`DEFAULT_MODELS = [{"devices": ["cpu"]}]` (config.py:85); new configs default to OpenVINO
`DEFAULT_MODEL` = 300x300 `ssdlite_mobilenet_v2.xml` + coco labelmap (94-102). A model's devices are
parsed by `parse_device` (`frigate/detectors/device.py`) against the registry built by
`frigate/detectors/detector_types.py` (scans `frigate/detectors/plugins/` via `pkgutil`; `config_types`
from `BaseDetectorConfig.__subclasses__()` discriminated on `type`). Models are validated one-per-scene
(`_load_models`, config.py:766-839); cameras resolve their model by `detect.scene` with `all` fallback
(`model_for_camera`, 694-715).

### B.3 Detectors / plugins

- Plugins: `frigate/detectors/plugins/{onnx,openvino,tensorrt,hailo,rknn,edgetpu_tfl,cpu_tfl,axengine,
  deepx,memryx,synaptics,teflon_tfl,zmq_ipc}.py`; each exposes `type_key` and a `*DetectorConfig`
  discriminated on `type`. Model-input metadata (tensor layout, dtype, pixel format, model_type) comes
  from the `model:` block/`ModelConfig` and each plugin branches on it (e.g. ONNX: `onnx.py:57-143` maps
  `ModelTypeEnum` to post-processors; OpenVINO restricted to `{ssd, yolox, yolonas, yolo-generic, rfdetr, dfine}`, `openvino.py:40-45`).
- **Generic async model downloader** `frigate/util/downloader.py` (`ModelDownloader`): downloads files
  under a `FileLock`, reports per-file state on the `UPDATE_MODEL_STATE` inter-process channel and
  `model_download_failed` notices; used by **embeddings and classification models (face/LPR/audio/bird)** —
  not by the object-detection plugins (those take a path/URL, e.g. openvino/tensorrt resolve from
  `/openvino-model` defaults or `MODEL_CACHE_DIR`).
- **Hailo specifics** (`frigate/detectors/plugins/hailo.py`):
  - HEF only (`download_model` rejects non-`.hef` URLs, line 360-361); `path` may be a local file path or an
    `http(s)://` URL (`is_url`, 339-344); default `yolov6n.hef` pulled from the Hailo Model Zoo on first run
    (58-61); cached under `MODEL_CACHE_DIR` — code: `/config/model_cache/<basename>.hef` (368-392).
  - The **input shape is read from the HEF at runtime**, not from config: `get_input_shape()` →
    `self.hef.get_input_vstream_infos()[0].shape` (223-224). `preprocess_tensor` (34-52) letterboxes with
    `cv2.resize(..., INTER_CUBIC)` + pad-to-114 to exactly that shape, so **a mismatched model input size is
    padded, not an error** — but `model.width/height` config should still match the compiled HEF for the
    derive/track math.
  - **No YAML file is required** by the plugin; the runtime (`HailoRT 4.21.0`) is downloaded/installed at
    first start from the `frigate-nvr/hailort` GitHub release (65-106) and `detect_hailo_arch()` queries
    `hailortcli fw-control identify` (109-129). The docs additionally say models "cached under
    /config/model_cache/hailo" (`docs/docs/configuration/object_detectors.md` Hailo section) — code
    currently uses `MODEL_CACHE_DIR` directly; treat the code as ground truth.
  - Detection output shape: per-class arrays; `detect_raw` normalizes to `(20,6)`
    `[class_id, score, y1, x1, y2, x2]` (394-442). Plus Hailo models advertise
    `supportedDetectors: ["hailo8l", ...]` (+ `hailoDevice`) and Frigate adds the `"hailo"` alias.

### B.4 Reload mechanics — there is no hot detector swap in 0.18

- The **entire models section is restart-required**: `web/src/components/config-form/section-configs/models.ts`
  `restartRequired: ["scene", "devices", "path", "labelmap_path", "width", "height", "input_pixel_format",
  "input_tensor", "input_dtype", "model_type", "labelmap", "attributes_map"].map(f => \`*.${f}\`)`.
- Config write paths:
  - `PUT /api/config/set` (`app.py:811-993`) — JSON patch with `body.requires_restart` flag; when
    `requires_restart == 0` (or an `update_topic` is given) it calls
    `swap_runtime_config(app, config)` (`frigate/api/config_util.py:51-84`: rebinds `app.frigate_config`,
    ConfigHolder, genai manager, profile manager, stats emitter, dispatcher) — **but detection processes
    are not rebuilt**; otherwise it replies `Config successfully updated, restart to apply`.
  - `POST /api/config/save?save_option=restart|...` (`app.py:526-648`) — accepts the **raw YAML body**,
    validates with `FrigateConfig.parse_yaml`, writes the file, optionally `restart_frigate()`.
- `POST /api/restart` (admin) → `restart_frigate()` (`app.py:1124-1144`); detectors start as child
  processes at boot (app.py `DetectorProxy`/detection processes) and pick up the new `models:` config after restart.
- Config file discovery (`frigate/util/config.py:129-142`): `CONFIG_FILE` env or
  **`/config/config.yml`** (`.yaml` fallback), config dir `CONFIG_DIR = "/config"`.

---

## C. Event data available as training input

### C.1 `Event` model — `frigate/models.py:16-51`

```python
id (str, pk, max 30), label (max 20), sub_label (max 100), camera (max 20),
start_time, end_time (DateTime), top_score, score (Float), false_positive (Bool),
zones (JSON), thumbnail (Text, base64), has_clip, has_snapshot (Bool),
region (JSON), box (JSON), area (Int), retain_indefinitely (Bool), ratio (Float),
plus_id (CharField(30)), model_hash (CharField(32)), detector_type (CharField(32)),
model_type (CharField(32)), data (JSON)   # ex: tracked object box, region, score, draw, ...
```
Per-event detection attributes usable for training: `label`, `sub_label`, `box` + `region`
(**relative 0..1 coordinates** — the code comment at `event.py:1091` calls out that pre-0.13 events lack
usable `data.box`), `score`/`top_score`, `model_hash`/`model_type`/`detector_type` (which model produced it),
`zones`, `thumbnail`. Review items: `ReviewSegment` (models.py:116-123: `id, camera, start_time, end_time,
severity (alert|detection), thumb_path, data`). `Recordings` (69-87) give `path`, `start_time/end_time`,
motion/object/dBFS stats for frame-level harvesting.

### C.2 Snapshot endpoints (0.18, `frigate/api/media.py`)

- `GET /api/events/{event_id}/snapshot.jpg` — on-demand rendering; 0.18 query params
  `timestamp`, `bounding_box`, `crop`, `height`, `quality` (defaults come from camera `snapshots` config;
  v0.18.0 changelog). 
- `GET /api/events/{event_id}/snapshot-clean.webp` — **clean, unannotated** snapshot (route `media.py:1300-1310`).
- `GET /api/events/{event_id}/thumbnail.{jpg|webp}` (`media.py:1054-1057`; blob from `event.thumbnail`
  base64 or `/media/frigate/clips/thumbs/{camera}/{id}.webp`).
- `GET /api/events/{event_id}/clip.mp4`, `GET /api/review/{review_id}/clip.mp4`.
- **Disk layout** (`frigate/util/file.py:41-62`): clean snapshot saved as
  `/media/frigate/clips/{camera}-{id}-clean.webp` (0.18; legacy `-clean.png` or annotated
  `{camera}-{id}.jpg` also accepted). Clips dir = `CLIPS_DIR = f"{BASE_DIR}/clips"` with `BASE_DIR =
  /media/frigate` (const.py:9, media dir for the default container mount). This is exactly the file a
  training pipeline should read: Plus itself reads `load_event_snapshot_image(event, clean_only=True)`
  (`util/file.py:65-77`), i.e. the same clean WebP.
- Events listing: `GET /api/events` (query params `camera/label/sub_label/zone/has_snapshot/has_clip/
  min_score/max_score/is_submitted/min_length/max_length/after/before/time_range/...`,
  `frigate/api/defs/query/events_query_parameters.py`), `GET /api/events/explore`,
  `GET /api/events/summary`, `GET /api/event_ids?ids=`, `GET /api/events/{id}`. Response
  `EventResponse` includes `plus_id`, `model_hash`, `detector_type`, `model_type`, `data` (full dict for
  `/events/{id}` via `model_to_dict`, filtered keys for `/events/explore`).

---

## D. Feasibility verdict for an external training pipeline

Scenario: you train your own YOLO family models locally and want to deploy them into a Frigate 0.18.x
instance (target: Hailo-8 per this workspace).

### (a) Registering models — yes, via the standard config surface

1. **Recommended path (custom model, no Plus involvement):** write weights + a labelmap file into the
   config volume, then
   `PUT /api/config/set` (or `POST /api/config/save` with raw YAML) setting, e.g.:

   ```yaml
   models:
     - devices: [hailo]            # or openvino:GPU / onnx / edgetpu:pci:0 ...
       path: /config/model_cache/frigate-learn.hef   # or .onnx / .xml / .tflite
       labelmap_path: /config/model_cache/frigate-learn-labelmap.txt
       model_type: yolo-generic    # or yolox / ssd / yolonas / dfine / rfdetr
       width: 320
       height: 320
       input_tensor: nhwc          # nchw for Hailo HEF-compiled exports; read from model_info for Plus
       input_pixel_format: rgb
       input_dtype: int            # float for normalized float32 ONNX
   ```
   Frigate resolves `path` directly (plugins never call Plus unless the path starts with `plus://`), the
   web UI's `ModelsField`/`ModelSourcePicker` "Custom" tab shows and edits it, and every camera on that
   model's scene uses it. Labelmap file format: `<index> <label>` per line (or bare lines, auto-indexed).
2. **Plus-like path (emulate the cache contract without the SaaS):** pre-place
   `/config/model_cache/<id>` (weights) **and** `/config/model_cache/<id>.json` with the metadata keys
   Frigate reads (`type`, `width`, `height`, `inputShape`, `pixelFormat`, `inputDataType?`, `labelMap`,
   `attributes?`, `supportedDetectors`) and set `path: plus://<id>`. `check_and_load_plus_model` only
   calls Plus (signed URL / model info) when those files are missing — a fully local pair means zero Plus
   traffic. Caveats: the web UI hides the "Frigate+" picker unless a `PLUS_API_KEY` is configured
   (`config.plus.enabled`), the `/api/config` `models[i].plus` metadata comes from the cached
   `<id>.json`, and `load_plus_model_info` returns `None` (and the model fails validation) if the `.json`
   is missing/unreadable. There is **no public Plus API** to register models with
   (auth: user-scoped Bearer token from `/v1/auth/token`, key UUID:40hex; label enums server-validated),
   so for a local pipeline path 1 is strictly simpler.
3. **Model type mapping:** exported YOLOv8/v9-style ONNX must be declared `yolo-generic` and produce the
   decoder-consumable outputs (3-anchor multi-head 85-channel, or single `[N, 4+C]`) — Frigate has no
   yolov8/yolov9/yolo11 enum. For Hailo, compile to HEF (`hailo_dataflow_compiler`, as this workspace
   already does) and note Frigate pads/letterboxes to the HEF's baked input shape.

### (b) Runtime swap — restart required, but that's the supported mechanism

There is **no live detector/model hot-swap API** in 0.18: every `models` field is UI-marked
restart-required, `/api/config/set` with `requires_restart=0` only hot-swaps the config object (camera
toggles, GenAI, profiles, enrichment), and detection processes are boot-time children. The pipeline should
do: write config (config/save or config/set) → `POST /api/restart` (or `save_option=restart`), wait for
restart (up to ~1 min), then verify via `GET /api/config` (`models[i].plus` is null for custom models;
labelmap/colormap are in the response). Multi-model scenarios: cameras select among
simultaneously-configured models by `detect.scene` — a second model can be pre-registered and a camera
flipped to it in the same restart.

### (c) Feeding a Plus-style labeling loop

- **Reuse what Frigate already exposes:** the entire Plus submission surface is 3 routes:
  `POST /api/events/{id}/plus`, `PUT /api/events/{id}/false_positive`, `POST /api/{camera}/plus/{frame}`,
  plus `GET /api/plus/models`. You can (i) point a self-hosted labeling service at Plus by implementing
  the same `/v1/...` contract and overriding `PLUS_API_HOST`, or (ii) — cleaner — **bypass Plus entirely**:
  pull events with `GET /api/events?has_snapshot=1&is_submitted=0` (+ `data.box`, `data.region`, `label`,
  `model_hash`), download `GET /api/events/{id}/snapshot-clean.webp`, annotate locally, and ship results
  back through your own DB; training stays fully local.
- **Training-input invariant:** Frigate detectors consume the **region crop** of a frame, not the full
  frame — boxes/regions are relative to the crop (as the `data.box`/`data.region` fields and this
  workspace's AGENTS.md both require). Match the detector pixels (crop + letterbox per detector) 1:1 for
  domain alignment.
- **What is closed:** the Plus web/API (plus.frigate.video) is undocumented and user-auth-gated; the Plus
  SaaS owns training, model registry, and label enums (unsupported label → 400 `invalid_enum_value`);
  `plus_id` is write-once per event ("Already submitted to plus"). Frigate's OSS code contains **zero
  object-detection training code** (no ultralytics/torch training path for detectors; grep hits are LPR
  embedding model URLs and torch imports for whisper/rknn conversion). The *only* training code in OSS is
  the 0.18 **custom classification model** feature — `ClassificationTrainingProcess` in
  `frigate/util/classification.py` fine-tunes a frozen MobileNetV2 (TensorFlow), dataset at
  `/media/frigate/clips/<model>/dataset/<category>/*.{jpg,png,webp}`, outputs
  `/config/model_cache/<model>/model.tflite + labelmap.txt`, driven by
  `POST /api/classification/{name}/train` (`frigate/api/classification.py:825-848`) — that is image
  classification, not detection, and is a useful in-repo reference for "how Frigate trains", nothing more.

### (d) Gaps/notes for the deployment path

- Config/dirs to ship: `/config/config.yml` (or `CONFIG_FILE` env), `/config/model_cache/` for weights +
  labelmap (+ optional `<id>.json` for plus-style metadata), media at `/media/frigate/clips` (snapshots &
  thumbs), DB `/config/frigate.db`.
- Restart cost: model change = config write + `POST /api/restart`; acceptable for a nightly gate→deploy.
- Detector-specific conversion needed: Hailo → `.hef`; ONNX/OpenVINO/TensorRT devices need their own
  formats (`onnx`/`openvino` models run directly; TensorRT engine caching under
  `/config/model_cache/tensorrt/ort/...` per `frigate/util/model.py:347-373`).
- `labelmap` file names must also be mirrored by `objects:` filters/`track` on the camera if you want
  specific labels tracked; labels unknown to Plus are rejected only when *submitting to Plus*, not when running locally.
- Release line: target **0.18.x** (`dev`); latest tag `v0.18.0`; do not use `master` (stale snapshot).

---

## Key sources (all URLs)

- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/plus.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/const.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/config/config.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/detectors/detector_config.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/detectors/device.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/detectors/detector_types.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/detectors/plugins/onnx.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/detectors/plugins/hailo.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/api/app.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/api/event.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/api/media.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/api/config_util.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/api/classification.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/api/defs/request/events_body.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/api/defs/response/event_response.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/models.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/util/file.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/util/model.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/util/downloader.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/util/builtin.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/util/config.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/frigate/util/classification.py`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/web/src/components/config-form/theme/fields/ModelSourcePicker.tsx`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/web/src/components/config-form/section-configs/models.ts`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/web/src/utils/modelUtil.ts`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/docs/docs/plus/index.md` (Frigate+ models/training)
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/docs/docs/plus/first_model.md`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/docs/docs/plus/annotating.md`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/docs/docs/plus/faq.md`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/docs/docs/integrations/plus.md`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/docs/docs/configuration/object_detectors.md`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/docs/docs/configuration/snapshots.md`
- `https://raw.githubusercontent.com/blakeblackshear/frigate/dev/docs/docs/frigate/network_requirements.md`
- Live docs: `https://docs.frigate.video/integrations/plus/`, `https://docs.frigate.video/plus/`
- Release: `https://github.com/blakeblackshear/frigate/releases/tag/v0.18.0`