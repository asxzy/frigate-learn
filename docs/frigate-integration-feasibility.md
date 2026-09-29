# Integrating frigate-learn's training pipeline with Frigate's existing Frigate+ flow / logic / APIs

Status: **feasibility assessment + integration contract** (research complete; see
`docs/frigate-plus-flows.md` for the full source-cited inventory of Frigate's Plus client, HTTP
routes, and model/config management).

> Scope of this pass: **plan + report only. No camera/training writes, no Frigate config changes,
> no code beyond the report artifact.** Implementation of the code lanes is a follow-up phase and is
> gated on approval. All facts below are grounded in the verbatim Frigate source quoted in
> `docs/frigate-plus-flows.md` (branch `dev`, line 0.18.x).

---

## 1. Verdict

**Yes — it is possible to integrate our training pipeline with the existing Frigate+ flow/logic/APIs
inside Frigate, *except* for the one piece that is a closed SaaS.** The decomposition:

| Lane | What "Plus" does there | Feasible for frigate-learn? | Path |
|---|---|---|---|
| **A. Deploy/register models** | "Plus" hands Frigate a signed URL to weights + a metadata JSON; Frigate caches `model_cache/<id>` + `<id>.json`, resolves `plus://<id>`, merges the labelmap, and runs the detector | **YES — fully, with zero Plus SaaS** | Pre-place weights+labelmap+metadata and set `models[].path` / `model.path` accordingly (Sections 3-4) |
| **B. Data / labeling loop** | Plus is a closed SaaS that owns training; Frigate only *submits* images + false positives + annotations | **YES for the collection side** (we already collect the same inputs); **NO for driving the actual Plus training** (closed, undocumented SaaS; label enums are server-validated, no public train endpoint) | Self-host local labeling loop reusing the same endpoints Plus uses (`POST /api/events/{id}/plus`, false-positive + annotation) (Section 6) |
| **C. Training inside Frigate** | — | **NO.** Frigate OSS has no object-detection training code; the only OSS training is 0.18 *classification* (TensorFlow MobileNetV2), unrelated to YOLO detection | Keep training in frigate-learn (that's the design) |

Bottom line: **reuse Frigate's own Plus model-download/cache/config surface to deliver our locally
trained models, and run the entire labeling + training loop locally.** Do not try to route training
through the closed Plus SaaS.

---

## 2. What Frigate's Plus machinery actually is (the contract to target)

All verbatim from `frigate/plus.py` and `frigate/detectors/detector_config.py` (0.18.x, `dev`):

- **Auth:** `PLUS_API_KEY` env/secret, format `<uuid>:<40hex>`; HTTP Basic `POST /v1/auth/token` →
  Bearer `accessToken`; every later call is `Bearer` to `https://api.frigate.video/v1/*`.
- **Image submission** (the "submit to Plus" flow): `image/signed_urls` (S3 presigned) →
  upload JPEG (original resized ≤1920 px q85; thumbnail ≤200 px q70) → `POST image/create`
  `{id, camera}` → returns `plus_id`.
- **Annotation/false-positive:** `image/{plus_id}/false_positive` and `image/{plus_id}/annotation`
  with `label, x, y, w, h, regionX/Y/W/H, score, model_hash, model_type, detector_type`.
- **Model endpoints:** `model/{id}/signed_url` (download), `model/{id}`, `model/list`.
- **`plus://` resolution:** `ModelConfig.check_and_load_plus_model` (`detector_config.py:171-233`)
  downloads to `/config/model_cache/<id>` (weights) + `<id>.json` (metadata) with keys
  `type, width, height, inputShape, pixelFormat, inputDataType, labelMap, supportedDetectors`; the
  labelmap is merged `{file, inline labelmap, user overrides}`.
- **`model_hash`:** md5 of the weights file, stored per event (`Event.model_hash`, `models.py:48`) —
  the exact attribution signal Plus uses to tie false positives to a model.
- **Frigate 0.18 config shape:** top-level `models:` list; cameras pick a model via `detect.scene`;
  width/height/input_tensor/input_pixel_format/model_type per model. Restart-required (no hot
  swap).

---

## 3. Deploy lane — how our models enter Frigate (recommended)

The cleanest, Plus-contract-native integration: **write the trained artifact as a fully-local
`model_cache` pair and reference it with standard config**, so Frigate behaves exactly as it does
for a downloaded Plus model — but with zero Plus traffic.

### 3.1 What our pipeline already produces (matches the contract)

`deploy/hailo.py` already emits, per `DeployOutcome`:
- `best.onnx` → **`<name>.hef`** (Hailo) — the weights file.
- `manifest.json` (model hash, width/height, label space, detector).
- `frigate-detector.yml` — currently renders **only a `detectors:` block** snippet.

### 3.2 Gap: the config snippet is incomplete for 0.18

The current `render_frigate_detector_config` only renders the `detectors:` mapping. Frigate 0.18
requires the full `models:` + `model:` contract (plus per-camera `detect.scene`). **The one concrete
code change in the deploy surface:** render the complete block from `DeployOutcome`:

```yaml
models:
  - path: /config/model_cache/frigate-learn-<name>          # or plus://<id> style
    labelmap_path: /config/model_cache/frigate-learn-<name>.txt
    model_type: yolo-generic                                 # yolo-generic | yolox | ssd | dfine ...
    width: 320
    height: 320
    input_tensor: nhwc
    input_pixel_format: rgb
    input_dtype: int
    # detectors/devices wiring unchanged (hailo section already correct)
```

### 3.3 Delivery mechanisms (choose per deployment)

1. **Local file (recommended default):** copy `.hef` (or `.onnx`) + labelmap into Frigate's
   `/config/model_cache/` (the NVR's config volume / mounted model dir), set `path`/`labelmap_path`
   in config, restart. This is the Plus-cache contract minus the download.
2. **`plus://`-emulation (Plus-compatible, still offline):** pre-place `<id>` weights + `<id>.json`
   metadata with the exact keys Frigate reads. Frigate then resolves `path: plus://<id>` with **no
   Plus traffic** (files already cached). This keeps the UI "Plus" picker working if we ever want
   the SaaS; but for a locally trained dock there is no benefit over (1).

### 3.4 API push lane (optional, behind a flag)

Add to `frigate/client.py` (reusing the existing auth/retry/frigate-only adapter):
- `set_model_config(models_snippet, labelmap, ...)` → `PUT /api/config/set` (JSON patch)
- `save_config` → `POST /api/config/save` (raw YAML, `save_option=restart`)
- `restart` → `POST /api/restart`
Then verify: `GET /api/config` (models present, `models[i].plus` null → not Plus-dependent) +
`GET /api/stats` (`detection_fps`, cameras streaming). Gate on `frigate.auto_restart: true`
(default **false** — never auto-restart the NVR unless the operator opts in).

---

## 4. Data lane — production-faithful training input (the Plus-parity we actually gain)

Even without the SaaS, the pipeline can implement Plus's *collection* contract locally so our
training data stays exactly aligned with Frigate's detector input:

- **Crop invariant (already implemented + documented):** Frigate detectors consume the **region
  crop** (region-crop snapshots, `region_crop` default true). Boxes/regions are relative 0..1 to the
  crop. Our collector already conditions on this — keep it (AGENTS.md invariant).
- **Event surface:** `GET /api/events` (`has_snapshot=1`, `is_submitted`, `camera`, `label`,
  `min_score`, after/before); `GET /api/events/{id}/snapshot-clean.webp` (clean, unannotated —
  exactly the file Plus reads via `load_event_snapshot_image(event, clean_only=True)`).
- **Labeling feedback (optional future lane):** `POST /api/events/{id}/plus` + false-positive can
  be pointed at a **self-hosted Plus-contract server** (a tiny local service implementing
  `api.frigate.video`-shaped `/v1` endpoints under a `PLUS_API_HOST` override), letting an operator
  label in a familiar Frigate-style UI while all data stays local. This is the "existing Plus flow"
  reused without the SaaS. (Not this pass.)
- **Missed-object discovery (already implemented, P9):** motion windows without collected evidence
  are our replacement for annotations-as-data; plugs the false-negative hole Plus uses annotations
  to fill.

---

## 5. Hard boundaries (do not cross)

- **No training code inside Frigate.** Frigate OSS has none for detection; adding it would fork
  upstream and break the "training runs on a separate machine" constraint.
- **No Plus SaaS traffic** — Plus API is closed, undocumented, label-enum-gated, and owns training.
  Everything stays local.
- **No detector hot-swap** — 0.18 requires a restart for model changes; that's the supported path
  and fine for a nightly gate→deploy.
- **Secrets stay in env** (`PLUS_API_KEY` never appears in config.yaml / manifests).
- **Nothing CPU/GPU-heavy on the Frigate VM** (training/VLM/HEF stays on the training host).

---

## 6. Integration contract summary (what we commit to)

| Contract | Frigate side | frigate-learn side |
|---|---|---|
| Model registration | `models:`/`model:` block (`path`, `labelmap_path`, `model_type`, w/h, input_tensor, input_pixel_format) | `deploy/hailo.py` renders the complete block (3.2); artifact = `.hef`/`.onnx` + labelmap + manifest |
| Model cache | `/config/model_cache/<id>` + `<id>.json` | [future] optional `plus://`-compatible local pair |
| Labeling | `POST /api/events/{id}/plus`, false-positive/annotation, clean snapshots | collector already aligns; [future] local Plus-contract tab |
| Restart-verify | `POST /api/restart`, `GET /api/config`, `GET /api/stats` | [optional] client methods behind `frigate.auto_restart` |
| Attribution | `Event.model_hash` (md5), `model_type`, `detector_type` | stored per sample in the ledger |

---

## Next steps (forward plan, gated)

1. **This pass (done on approval):** this report + the research artifact (`docs/frigate-plus-flows.md`).
   No other files change.
2. **Phase B (code, separate scope):** extend `render_frigate_detector_config` (3.2); add
   `frigate/client.py` push methods + `frigate.auto_restart` config (3.4); respx tests; docs. Updates
   only in `frigate/`, `deploy/`, `config.py`, tests, docs.
3. **Phase C (optional, later):** local Plus-contract labeling server (4), Plus-cache pair writer.
