# Dataset audit & pseudo-labeling (`frigate-learn audit`)

Curates an existing Frigate detection dataset into YOLO training material
without touching the Frigate vocabulary. For every stored detection crop the
pipeline runs a **two-stage auditor agreement protocol**:

* **Stage 1 (verification).** SAM 3.1 (MLX) and a blind reader (an opencode
  subagent by default; the on-device decider-2b-vision model or the retired
  oMLX VLM endpoint are selectable alternatives) are each asked whether the
  box actually contains the Frigate label. SAM ground-truths the label inside
  the box; the reader answers the strict question `label_agrees` +
  `box_covers_object`. A sample is KEEP only when **all auditors agree** and
  the deterministic geometry gates pass — with one exception that is not a
  disagreement about content: if the reader agrees with the label and SAM
  grounds the object, but reports the stored box does not cover it, the sample
  is KEEPed with the SAM box. The KEEP path replaces the stored box anyway, so
  a sliver or whole-region Frigate box (which Frigate records when its own
  detection fills the region) cannot disprove the object. An *ungrounded* SAM
  mask still drops: a prompt-following sliver is no evidence of presence.
* **Stage 2 (presence fallback).** Only when the stage-1 auditors do *not*
  all agree, the reader is asked the label-free question *is any object
  present?* A confirmed "no object" is a **confirmed false positive**: the
  crop becomes a **hard negative** — unless SAM actually *grounded* a
  region of the crop. SAM is prompted with the expected class, so it
  segments something on any crop; only a mask covering
  `sam_grounding_ratio` of it counts as grounding. Any other
  disagreement is a DROP.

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
reader), `--vlm-concurrency N` (parallel reader questions), `--per-label-limit
<label>=N` (repeatable; capped labels are audited first), `--stats-json`,
`--no-hard-negatives`, `--negative-samples N`.

Reader questions are expensive (each is a fresh, archived opencode session),
so they run concurrently: `vlm_concurrency` workers each process one sample's
SAM + reader + decision, with the local MLX SAM serialised behind a lock.
`per_label_limit` caps how many samples of a given class enter the audit —
useful to spend the budget on a troublesome class first; the global `--limit`
then applies to the capped, priority-ordered set.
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
  max_consecutive_vlm_errors: 5  # abort when the reader fails this many samples in a row
  vlm_concurrency: 8             # parallel reader questions; SAM stays serial (MLX)
  per_label_limit:               # cap samples per label; listed labels are audited first
    cat: 400                     # 0 excludes a label entirely
  reader: "opencode_vlm"         # vlm | opencode_vlm | systemone | decider
  input: "data"
  output: "audit"                # per-sample caches + decisions + provenance
  training: "training_audit"     # positive/ + hard_negative/ + classes.txt
  labels: []                     # empty = audit every label in the DB; set to a
                                 # copy of `classes:` to only audit labels the
                                 # dataset builder can emit (saves reader calls)
  hard_negatives_enabled: false  # export reader-confirmed false positives
  sam_grounding_ratio: 0.02      # SAM veto only if its mask covers this much of the crop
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
      base_url: "http://127.0.0.1:8080/v1"   # retired oMLX endpoint (kept for reference)
      model: ""
      temperature: 0.0
      timeout_seconds: 180     # hard wall-clock deadline per attempt (slow/stalled servers cannot hang a run)
      max_retries: 2
      json_mode: true
    opencode_vlm:
      model: "asxzy/mimo-v2.6-flash-free"  # fast vision-capable blind-reader subagent
      agent: "general"
      timeout_seconds: 180     # hard deadline for the whole subagent run
      cwd: ""                  # repo root for the subagent; empty = current directory
    decider:
      enabled: false            # on-device decider-2b-vision source; OFF by default
      model: "Mapika/decider-2b-vision"
      max_side: 1024            # downscale the input image's longest side (VLM parity)
    systemone:
      enabled: false            # oMLX typed-decision reader; OFF by default
      base_url: "http://127.0.0.1:4001"
      model: "clef-oQ4e"        # only the clef decision models answer /v1/systemone
      api_key: "${VLM_API_KEY}"
      timeout_seconds: 180.0
      max_retries: 2
      fallback: "band"          # never | band | always (YAML off/on also accepted)
      band_low: 0.25            # "band": consult the VLM when a typed answer
      band_high: 0.75           # probability lands inside this range
  geometry:
    min_mask_area: 0             # all gates opt-in (record-only by default)
    min_bbox_iou: 0.0
    mask_bbox_ratio_min: 0.0
    mask_bbox_ratio_max: 9999.0
    min_mask_frigate_containment: 0.0
```

`audit.reader: opencode_vlm` is the default in this deployment: the oMLX VLM
server is gone, so the blind reader is an opencode subagent. Each question is
sent through `opencode --standalone run --auto --format json` with a vision-
capable model and the same crop-and-green-box image (downscaled to 1024px and
attached with `--file`) that the oMLX reader received; the strict JSON reply
is parsed with the same schema. Missing
fields, wrong types and malformed JSON are DROPs; a timed-out or failed
subagent is a transport failure (PENDING / retry). Model, agent, deadline and
working directory are configured under `audit.models.opencode_vlm`. The
subagent is read-only — it only answers the question and never edits files.

`audit.models.decider.enabled: true` swaps the reader: the local
`Mapika/decider-2b-vision` decision model (image + lettered options, one
forward pass, no generation) replaces the oMLX VLM endpoint. It runs the
same two stages — stage 1: "does the marked rectangle contain a `<label>`?",
"does it tightly cover it?"; stage 2: "is any object present?" — and returns
the same strict verdict shapes, so the decision rule, caches and stats are
unchanged; only the reader differs. Disabled by default; nothing is
imported, downloaded or run while disabled.

`audit.models.systemone.enabled: true` selects the oMLX **typed-decision**
endpoint (`POST /v1/systemone`) instead. It answers the same two stages as
`noul` (yes/no) questions — "does the marked rectangle contain a `<label>`?"
plus "does it tightly cover it?", then "is any object present?" — but every
answer is a probability per option rather than generated text, so no JSON
parsing, no prose wrapping and no truncation can misread it; the probabilities
are kept in the verdict's `raw` payload for the audit ledger. The reader also
exposes `identify()`, a `choice` question that names the main object, which is
how a rejected crop is described as "a bird" rather than just "not a person".
Only the clef family serves this endpoint (a chat VLM there answers 400).

Accuracy on this deployment's own ground truth (106 labelled crops: 40 real,
40 SAM-rejected, 11 cloud-as-car, 15 weak): 100% real-object recall against
the oMLX VLM's 92%, and 78% against 65% rejection of the rejected crops, at
roughly half the latency (~2.5s against 5-8s per sample). `fallback: band`
therefore keeps the VLM as a *second opinion* rather than the routine reader:
it is consulted only when a SystemOne probability lands inside
`band_low`..`band_high` (an undecided typed answer), and then its verdict wins
with both readings recorded. `never` drops the VLM entirely, `always` consults
it on every sample. Both readers share one cache identity, so a wrapped
verdict records which readers answered and under which mode — a SystemOne
verdict can never be replayed for the VLM or vice versa.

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
   * the reader agrees with the label and SAM grounds the object, but the
     stored box does not cover it ⇒ KEEP with the SAM box (the KEEP path
     replaces that box; an ungrounded mask still falls through to stage 2)
   * otherwise stage 2 (cached): the label-free presence question
     `object_present`;
      * no object, SAM grounded nothing ⇒ DROP
        `verified_false_positive` — a confirmed false positive, exported as
        a hard negative when enabled. SAM is prompted with the expected
        class, so it segments something on any crop; only a mask covering
        `sam_grounding_ratio` of the crop counts as grounding, and a sliver
        is no evidence that an object is there.
      * no object but SAM grounded a real region ⇒ DROP
        `verification_failed` with `ambiguous_presence` — an unresolved
        contradiction, never exported as a negative.
     * an object is present ⇒ DROP `verification_failed` (unresolved
       disagreement)
7. write provenance; export positives (images/labels/masks) and, when
   enabled, hard negatives (crops the reader found empty)

Accepted samples land in `<training>/positive/{images,labels,masks}/`,
`provenance.jsonl` and `classes.txt` (class id = line index). Hard negatives
and optional random backgrounds land in `<training>/hard_negative/`.

## Hard negatives in training

A hard negative is a **DROP decision with reason**
`verified_false_positive` **whose `failing_conditions` includes
`object_present`**: stage 2's label-free question found no object in the
Frigate box — a *confirmed false positive* from the base detector, since
the reader is never shown a label to anchor its answer on. SAM blocks
the export only when its mask *grounds* a real region of the crop:
prompted with the expected class, SAM segments exactly what it was asked
for even on plain background, so only a mask covering
`sam_grounding_ratio` (default 2% of the crop) counts as evidence that
something is there. That cut cleanly on this store — masks above 2% were
the crops a detector fires on at high confidence, below it none were. An
agreement that grounds nothing still exports, recording
`ambiguous_presence` beside `object_present` so the contradiction stays
visible in the dashboard; a grounded disagreement is DROP
`verification_failed` with only `ambiguous_presence` and never exported.
Unresolved disagreements (stage 2 finds an object) are also DROP
`verification_failed`.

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

### Operator-marked `frigate_fp` negatives

The other negative source is a database row with `source="frigate_fp"` and
`status="collected"`: an event the operator (or a review pass) has declared a
false positive. The builder separates it out of the positive pass exactly like
a mined background tile and writes it as a train-only empty-label image.
Unlike an audit DROP, this route deliberately allows a crop that *does* contain
something — a chair, a pile of building material, a stone — to be taught as
"no object of my classes here". That is the point: measured on this store, a
detector whose positives for those scenes were merely removed still fired the
wrong class above the production threshold on 68% of them, while the crops
converted to `frigate_fp` are what actually suppresses the response. The
golden-recall floor in the gate is the guard: over-suppression shows up as
recall loss and fails the deployment, which is why the conversion set is
recorded (camera, label, reader verdict) and can be reverted per row.

Audit DROP `verification_failed` with an object present stays
`status="excluded"` instead — no negative at all — when the intent is only to
keep a poisoned crop out of the positives.

## Human re-audit (the Audit tab)

The pipeline's verdict is not final: a human can override any sample, and
`overrides.json` in the audit output root (`<audit.output>/overrides.json`)
is the only thing a review pass writes. Each entry is
`{sample_id: {status, note, updated_at}}` with `status` in `KEEP`/`DROP`;
the file is rewritten atomically, and `audit run` (or `--resume`) applies it
on its next pass — `_apply_override` swaps the status, sets
`reason=human_override` for a DROP, and records `original_status` /
`original_reason` in provenance so the pipeline's own verdict stays visible.
A bulk review is therefore one `overrides.json` write, not one write per
sample, and removing the entry returns the sample to the pipeline's verdict.

The dashboard's Audit tab is built for that loop: a grid of the reconciliation
overlays (green Frigate box, blue SAM box, red mask — the same crop the
reader judged), each card showing verdict, label, camera, reason and failing
conditions. Clicking a card opens the full overlay; `←`/`→` walk the page, `x`
rejects and `k` keeps. Ticking cards (or "select all N matching", which spans
pages through `GET /api/audit/ids`) and pressing **reject selected** writes one
bulk override, with an **undo** button that removes exactly that batch.
Filters cover verdict, label, reason and overridden/not. Because the grid is
about *spotting* a wrong decision, overridden samples are drawn with a dashed
border and keep their pipeline verdict in the tooltip.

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
