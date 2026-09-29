# Dataset audit & pseudo-labeling (`frigate-learn audit`)

Curates an existing Frigate detection dataset into YOLO training material
without touching the Frigate vocabulary. For every stored detection crop the
pipeline runs a **two-stage auditor agreement protocol**:

* **Stage 1 (verification).** SAM 3.1 (MLX) and a blind reader (oMLX VLM,
  or the on-device decider-2b-vision model) are each asked whether the box
  actually contains the Frigate label. SAM ground-truths the label inside
  the box; the reader answers the strict question `label_agrees` +
  `box_covers_object`. A sample is KEEP only when **all auditors agree** and
  the deterministic geometry gates pass.
* **Stage 2 (presence fallback).** Only when the stage-1 auditors do *not*
  all agree, the reader is asked the label-free question *is any object
  present?* A confirmed "no object" (SAM found nothing either) is a
  **confirmed false positive**: the crop becomes a **hard negative**. Any
  other disagreement is a DROP.

The protocol never enumerates the label vocabulary — the reader is never
shown a list of candidate classes — so the audit is independent of how many
categories the deployment uses. Labels and classes always come from the
Frigate vocabulary; the auditors can only confirm or reject them.

Naming the Frigate label in stage 1 means the reader is *told* which class
is claimed (the pre-v4 "blind identification" design deliberately hid it).
Two properties guard against a lazy over-confirming reader: a KEEP now
requires **two independent agreements** (SAM grounding + the reader), and an
empty crop still fails the label-free stage 2, which also produces the hard
negatives.

## Commands

```bash
.venv/bin/frigate-learn audit run --config config.yaml --limit 200
.venv/bin/frigate-learn audit run --config config.yaml --resume
.venv/bin/frigate-learn audit stats audit/
.venv/bin/frigate-learn audit-dataset run --config config.yaml   # alias for audit run
.venv/bin/frigate-learn sam-server --host 0.0.0.0 --port 8001  # remote SAM endpoint (Apple Silicon host)
```

`run` options: `--input`, `--output`, `--training-output`, `--resume`,
`--limit N`, `--class <name>` (repeatable), `--sam-only` (never calls the
VLM), `--stats-json`, `--no-hard-negatives`, `--negative-samples N`.
`stats <audit-dir>` rebuilds the aggregate report from existing
`decision.json` files without re-running any model.

Audit runs register a job in the dashboard's Jobs drawer and stream a live
log tail (start / per-sample outcomes / finish summary) into it as they run;
the same applies to `collect` runs.

## Inputs (the adapter auto-detects, in order)

* a SQLite database file: `frigate-learn audit run --input data/frigate_learn.db`
* a dataset root containing `frigate_learn.db` or `frigate.db` (this repo's
  `<data>/` layout); images resolve against `<root>/images`
* a manifest root with `annotations/manifest.json` or `manifest.json` — the
  explicit interchange format (see `adapter.py` for the schema and every
  coordinate convention supported: `xyxy|xywh|cxcywh`, normalized or not,
  image- or frame-relative)

Boxes are normalized to absolute `xyxy` pixels in crop space by the adapter
and clamped to the crop. Everything else in the pipeline speaks crop pixels.

### Data distribution: the stored image must be the detector input

The training-domain invariant: whatever the Frigate detector sends to its
model at inference is exactly what collection must store and what training /
golden eval consume — nothing else. The detector works on the server-side
region crop of the event box, so `collection.region_crop` now defaults to
`true` (`crop=1&height=<H>` snapshots; height defaults to
`training.image_size`). Full-frame storage is a legacy opt-out
(`collection.region_crop: false` or `collect --no-region-crop`) and must only
be used when the detector genuinely receives full frames. The two modes must
never be mixed inside one dataset: crop-trained weights regress on
full-frame evaluation and vice versa.

Crop-mode data stores its boxes on the sample row (no `annotations` rows;
one sample per event) with the box normalized to the stored crop. The DB does
not record that fact, so the audit wires the collection mode through to the
adapter: `build_adapter(..., assume_crop=collection.region_crop)` — DB inputs
are interpreted crop-relative in crop mode, frame-relative otherwise (manifest
inputs declare their own coordinate space and are unaffected).

## Config (`audit:` section)

```yaml
audit:
  pipeline_version: 4            # bump to invalidate all caches
  max_consecutive_vlm_errors: 5  # abort when the VLM server stays down
  input: "data"
  output: "audit"                # per-sample caches + decisions + provenance
  training: "training_audit"     # positive/ + hard_negative/ + classes.txt
  labels: []                     # empty = audit every label in the DB; set to a
                                 # copy of `classes:` to only audit labels the
                                 # dataset builder can emit (saves reader calls)
  hard_negatives_enabled: false  # export reader-confirmed false positives
  negative_sampling_enabled: false
  samples_per_crop: 0            # optional in-crop background negatives
  models:
    sam:
      backend: "mlx"            # "mlx" (local sam3_mlx) or "http" (remote sam-server)
      checkpoint: ""             # "" -> weights from the HF repo
      load_from_hf: true
      hf_repo: "mlx-community/sam3-image"   # native sam3_mlx format; transformers-format quantized repos (sam3-8bit/4bit) are rejected
      quantize_bits: 0           # 0 = keep precision; 4/8 = in-memory mx.quantize (breaks sam3_mlx decoder heads upstream)
      resolution: 1008
      confidence_threshold: 0.5
      candidate_classes: []      # extra candidates; Frigate class always asked
      # --- remote mode (backend: "http") ---
      # base_url: "http://192.168.1.50:8001"   # frigate-learn sam-server endpoint
      # api_key: "${SAM_SERVER_KEY}"           # optional Bearer token the server checks
      # model: "sam3-1"                        # cache-key label; bump when server weights change
      # timeout_seconds: 120.0                 # hard wall-clock deadline per attempt
      # max_retries: 2                         # extra attempts on transport/5xx failures
    vlm:
      base_url: "http://127.0.0.1:8080/v1"   # oMLX OpenAI-compatible endpoint
      model: ""
      temperature: 0.0
      timeout_seconds: 180     # hard wall-clock deadline per attempt (slow/stalled servers cannot hang a run)
      max_retries: 2
      json_mode: true
    decider:
      enabled: false            # on-device decider-2b-vision source; OFF by default
      model: "Mapika/decider-2b-vision"
      max_side: 1024            # downscale the input image's longest side (VLM parity)
  geometry:
    min_mask_area: 0             # all gates opt-in (record-only by default)
    min_bbox_iou: 0.0
    mask_bbox_ratio_min: 0.0
    mask_bbox_ratio_max: 9999.0
    min_mask_frigate_containment: 0.0
```

`audit.models.decider.enabled: true` swaps the reader: the local
`Mapika/decider-2b-vision` decision model (image + lettered options, one
forward pass, no generation) replaces the oMLX VLM endpoint. It runs the
same two stages — stage 1: "does the marked rectangle contain a `<label>`?",
"does it tightly cover it?"; stage 2: "is any object present?" — and returns
the same strict verdict shapes, so the decision rule, caches and stats are
unchanged; only the reader differs. Disabled by default; nothing is
imported, downloaded or run while disabled.

## Pipeline (one object at a time)

1. load the existing crop (never re-crops, never loads full frames)
2. SAM 3.1 (cached): mask, refined bbox, and its grounding read of the
   Frigate label inside the box (auditor 1)
3. deterministic geometry metrics (IoU, edges, mask/bbox ratios) — this is
   where the SAM segment is checked against the Frigate bbox
4. render the full-overlay reconciliation image (cached, for humans) and a
   separate reader input (crop + Frigate box only, no SAM box, no mask text)
5. stage-1 reader verdict (cached): `label_agrees` and `box_covers_object`
   for the Frigate label (auditor 2). The question names the label — there
   is no candidate list, so the protocol is category-count independent.
   Malformed answers are DROP, transport failures PENDING, never a guess.
6. the two-stage rule:
   * all auditors agree (SAM result whose class canonicalizes to the label,
     AND `label_agrees` + `box_covers_object`) plus geometry gates ⇒ KEEP
   * otherwise stage 2 (cached): the label-free presence question
     `object_present`;
     * no object (and SAM did not agree) ⇒ DROP
       `verified_false_positive` — a confirmed false positive, exported as
       a hard negative when enabled
     * no object but SAM had agreed (contradictory) ⇒ DROP
       `verification_failed` — never a hard negative
     * an object is present ⇒ DROP `verification_failed` (unresolved
       disagreement)
7. write provenance; export positives (images/labels/masks) and, when
   enabled, hard negatives (crops where both auditors found no object)

Accepted samples land in `<training>/positive/{images,labels,masks}/`,
`provenance.jsonl` and `classes.txt` (class id = line index). Hard negatives
and optional random backgrounds land in `<training>/hard_negative/`.

## Hard negatives in training

A hard negative is a **DROP decision with reason**
`verified_false_positive` **whose `failing_conditions` includes
`object_present`**: stage 2 found no object in the Frigate box, and SAM
never agreed either — an independent pair of readings confirms nothing is
present in the crop, i.e. a *confirmed false positive* from the base
detector. Contradictory (SAM agreed, stage 2 says no object) and unresolved
(stage 2 finds an object) disagreements are DROP `verification_failed` and
never exported as negatives.

With `audit.hard_negatives_enabled: true` those crops are exported to
`<training>/hard_negative/` with empty label files. The dataset builder then
consumes them natively: when `dataset.audited_only` and
`dataset.hard_negatives` are on (both default), every sample whose audit
decision is DROP with the no-object condition is written to the **train split
only** as an empty-label image (ground truth has no boxes), so the detector
sees realistic empty crops from its own distribution and learns not to
hallucinate there. Ultralytics treats empty-label images as background
samples (`cache_labels` counts them as "backgrounds"); val/test stay
box-clean so splits keep measuring detection quality. Hard negatives are
class-agnostic (they survive `--label` filters), never count toward
`max_per_class`, and are exempt from the KEEP phash dedup (they cannot be a
near-duplicate of a positive: a crop is either KEEP or DROP). `dataset build
--no-hard-negatives` opts out per build.

Optional in-crop `random_background` negatives (`negative_sampling_enabled` +
`samples_per_crop`) remain an audit-export-only feature: their synthetic ids
(`{sid}-bgN`) do not map to database samples, so the builder does not pick
them up.

## Determinism, caches and resume

Every artifact is keyed by a stable sample hash (image content + class +
bbox + SAM key + VLM key + pipeline version). The SAM key is derived from the
model config (weight source, resolution, confidence threshold, candidate
classes; in remote mode: `sam3-http:<base_url>:<model>`) and the VLM key from the endpoint base URL, model, temperature and
json mode — so changing any of those invalidates the matching caches and
`--resume` re-decides affected samples. A rerun reuses SAM, reconciliation and
both reader caches (`vlm.json` = stage 1, `vlm_presence.json` = stage 2);
`--resume` skips samples with a valid final KEEP/DROP decision and
retries PENDING ones. Decisions written under *older* reader schemas —
the pre-v3 six self-confirming booleans told the expected class, or the v3
blind-identification schema (`class_label`) — are detected and refreshed on
the next `--resume`: those samples get a fresh stage-1/stage-2 reading
without re-running SAM. A cached `sam_failure` DROP recorded while `sam3_mlx`
was missing (provenance `vlm.error_kind == "import"`) is refreshed on the next
`--resume` once the backend is importable — install `sam3_mlx` and resume to
re-attempt those samples; model-driven failures (`error_kind == "run"`) stay
final because they are deterministic for the given weights. SAM candidate
selection is deterministic (Frigate-class tie-break, documented in `sam.py`).

## Remote SAM (small VM)

SAM 3.1 is the only Apple-Silicon-only component of the pipeline (MLX +
`sam3_mlx`). If the pipeline itself should run on a small VM that has no
SAM weights and no MLX stack, isolate SAM behind an endpoint exactly like
the VLM already is:

1. **On the Apple Silicon host** (the machine with `pip install -e ".[audit,web]"`):

   ```bash
   # the command only exists inside the project venv — use the full path,
   # `source .venv/bin/activate` first, or `make sam-server` from the repo root
   .venv/bin/frigate-learn sam-server --host 0.0.0.0 --port 8001
   ```

   It loads the local teacher from `audit.models.sam` (backend `mlx`) and
   serves:

   * `GET /healthz` — liveness probe used by the client's `is_available()`
     and by `--resume` to refresh stale `sam_failure` decisions
   * `POST /predict` — `{image: <png data url>, frigate_class, bbox}` →
     `{class_name, bbox, confidence, mask: {encoding: png, base64},
     model_key, raw_metadata}`

   Model weights load lazily on the first request; predictions are
   serialised (the MLX processor is not thread-safe). Keep the endpoint on
   a trusted network or set `audit.models.sam.api_key` — the server does
   not check auth on its own.

2. **On the small VM** set `audit.models.sam` to:

   ```yaml
   audit:
     models:
       sam:
         backend: "http"
         base_url: "http://192.168.1.50:8001"
         model: "sam3-1"        # cache-key label; bump when server weights change
         api_key: "${SAM_SERVER_KEY}"
         timeout_seconds: 120
         max_retries: 2
   ```

   The VM then needs no `sam3_mlx`/`mlx` at all — every crop is sent as a
   base64 PNG and the mask comes back png-encoded, so geometry, caches,
   reconciliation rendering and exports are byte-identical to the local
   path. `--resume` skips finished samples even while the SAM endpoint is
   down (the cache key is derived from config, not from probing), and a
   cached `sam_failure` recorded while the endpoint was unreachable
   (`error_kind: import`) is refreshed on the next `--resume` once
   `/healthz` answers again.

## Degradation without extras/server

With `sam3_mlx`/`mlx` absent the `MlxSam3Teacher` raises a clear
`SamTeacherError`, every sample is dropped with reason `sam_failure`, and
the run still writes decisions/provenance and exits 0 — the CLI never
crashes on a bare `pip install -e .[dev]`. The same holds when a remote
`sam-server` endpoint is unreachable (`sam3-http` teacher) — those
`sam_failure` decisions are re-attempted on the next `--resume` once the
endpoint answers `/healthz` again.

## End-to-end tests (no deployment)

`tests/test_audit_cli_e2e.py` drives the real click group over real on-disk
datasets (manifest and SQLite layouts) with a deterministic SAM stand-in and
a local HTTP fake of the oMLX endpoint: it asserts decisions, caches,
`--resume` (including PENDING retries), class filters, exports, hard
negatives, `audit stats`, and the no-extras degradation path.
