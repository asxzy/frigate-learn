# Frigate Learn

Active-learning / auto-training pipeline for a Frigate NVR deployment.

The system collects real camera data from Frigate (0.18.x) over its HTTP API,
builds a reproducible, deduplicated dataset from that data, uses a
SAM + blind-VLM reconciliation audit to confirm / correct the detector labels
(see `docs/audit-pipeline.md`), trains smaller detector models intended for
Hailo-8 deployment, and only deploys a new model when it meets configurable
accuracy / performance criteria — always measured against an **immutable
golden dataset**.

The current production detector (`YOLOv8l`) is used only as an expensive teacher
on difficult cases. The point is the accuracy/speed tradeoff: get most of the
accuracy at a fraction of the inference cost.

**Deployment constraints**

- Frigate runs on a shared VM (Intel N150 + Hailo-8, ~20-30 cameras). CPU is
  constrained.
- **Nothing CPU- or GPU-heavy from this pipeline may run on the Frigate VM.**
  Training and VLM processing run on a separate machine that only talks to
  Frigate over HTTP.
- Frigate remains the real-time production system. This pipeline never touches
  `frigate.db`, never scrapes the web UI, and (in this version) does not use
  MQTT.

## Roadmap

The whole pipeline is implemented; `run` chains the stages end to end.

| Phase | Deliverable | Status |
|---|---|---|
| P0 | Golden dataset representation + metric interfaces + scaffolding | ✅ implemented |
| P1 | Frigate 0.18 HTTP collector (reviews → events → clean snapshots → SQLite), CLI | ✅ implemented |
| P2 | Dataset inspector (HTML report per camera/day) | ✅ implemented |
| P3 | Perceptual hashing + temporal sampling + dedup | ✅ implemented |
| P4 | VLM-assisted verification (strict JSON schema) | removed — labels come from the stored Frigate detections, curated by the audit reconciliation pipeline |
| P5 | Versioned YOLO dataset builder (+ deterministic splits, manifest) | ✅ implemented |
| P6 | Candidate benchmark against the golden dataset | ✅ implemented (needs `ml` extra) |
| P7 | Candidate training (YOLO fine-tunes) | ✅ implemented (needs `ml` extra) |
| P8 | VLM teacher (forced re-verify replaces prior VLM annotations) | removed — the audit SAM + blind-VLM reconciliation plays the independent-label role |
| P9 | Missed-object discovery (motion windows without collected evidence) | ✅ implemented |
| P10 | External data import (COCO annotations + images) | ✅ implemented |
| P11 | Deployment gate (candidate vs. baseline deltas, deployment ledger) | ✅ implemented |
| P12 | Hailo deploy (ONNX export + HEF compile, dry-run artifacts) | ✅ implemented |
| P13 | Automation (`frigate-learn run` orchestrated stages + cron docs) | ✅ implemented |

`data/`, `previews/`, `datasets/`, `golden/` under this repo are gitignored;
source images and SQLite are runtime data.

## Install

```bash
cd frigate-learn
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Run

```bash
cp .env.example .env          # fill in FRIGATE_TOKEN etc.
cp config.example.yaml config.yaml

# initialize the SQLite database (applies migrations)
.venv/bin/frigate-learn --config config.yaml db init

# collect the last 7 days of review/event data
.venv/bin/frigate-learn --config config.yaml collect --from "7 days ago"

# camera/time-scoped collection
.venv/bin/frigate-learn collect --camera driveway --from "2026-09-01" --to "2026-09-08"

# what have we got?
.venv/bin/frigate-learn status
.venv/bin/frigate-learn db stats

# inspect collected samples (HTML report per camera/day)
.venv/bin/frigate-learn inspect --html previews/report

# dataset build: the SAM+VLM audit is the label gate — versions contain only
# samples with a KEEP audit decision (audited label + SAM-refined box).
# --include-unaudited reverts to the raw Frigate detections stored at collection.
.venv/bin/frigate-learn dataset build v003

# extend an existing full dataset with newly collected samples (the default
# audited-only build would shrink it to the KEEP subset): both flags restore
# the Frigate-label path used for the large baseline versions.
.venv/bin/frigate-learn dataset build v004 --include-unverified --include-unaudited

# missed-object discovery: motion buckets with no collected sample
.venv/bin/frigate-learn discover --days 1

# import external training data (COCO JSON + images → external samples)
.venv/bin/frigate-learn import-coco data/external/coco.json data/external/images

# evaluate candidates / gate / deploy
.venv/bin/frigate-learn benchmark          # needs the `ml` extra (ultralytics)
.venv/bin/frigate-learn gate               # vs. deployment.baseline, writes ledger
.venv/bin/frigate-learn train v003 --real  # needs the `ml` extra
.venv/bin/frigate-learn deploy --real      # ONNX export + Hailo HEF (dry-run by default)
# real HEF compile: no Hailo device needed, but the DFC runs only on x86-64
# Linux (macOS -> docker, see hailo.docker_image / docs/hailo-deploy.md):
.venv/bin/frigate-learn deploy yolov9s data/models/yolov9s/best.onnx --real

# the whole pipeline in one shot (stages/minimal deps are skipped cleanly)
.venv/bin/frigate-learn run --days 1
```

`collect` is idempotent: re-running the same range produces no duplicate
samples (dedup by Frigate `event_id`, with SHA-256 image hashing + optional
dHash near-duplicate suppression).

# dataset audit + pseudo-labeling (SAM 3.1 + blind VLM, see docs/audit-pipeline.md)
# SAM is MLX-only (Apple Silicon); on a small VM isolate it as a remote endpoint:
# on the SAM host:  .venv/bin/frigate-learn sam-server --host 0.0.0.0 --port 8001  (venv path; not on PATH)
# on the VM:        audit.models.sam.backend: http + base_url (VLM already remote)
.venv/bin/frigate-learn audit run --config config.yaml --resume

## Webapp

A local dashboard (`frigate-learn web`) is the pipeline's control panel: it
reads the same SQLite DB and config the CLI uses, and lets you inspect state
and launch pipeline stages — no shell needed.

```bash
# one-time extra (fastapi + uvicorn)
.venv/bin/pip install -e ".[web]"

# run the dashboard, then open http://127.0.0.1:8080 in a browser
.venv/bin/frigate-learn web --host 127.0.0.1 --port 8080
```

The SPA has no build step (plain HTML/JS) and six
views:

- **Overview** — headline counts (samples, cameras, disk free), next build
  version, recent `jobs`, and the pipeline-stage strip.
- **Benchmark** — candidate-vs-baseline metrics, a latency vs mAP50 scatter,
  the deployments ledger, and the **Re-benchmark + gate** button.
- **Audit** — the human re-audit view. A thumbnail grid of the SAM
  reconciliation images (the same crop the VLM judged, with the Frigate box,
  SAM box and mask drawn on it), so a dubious decision is visible without
  opening anything. Each card carries its verdict, label, camera, reason and
  failing conditions; clicking opens a lightbox with the full-size overlay,
  `←`/`→` to walk the page, `x` to reject and `k` to keep. Above the grid, a
  batch bar turns triage into one action: tick cards (or **select all N
  matching**, which spans pages) and apply **reject selected** / **keep
  selected** in a single write, with an **undo** button for the last batch.
  Filters cover verdict, label, reason and whether a sample was overridden;
  the ✗ button on a card rejects that one sample directly. The decision
  funnel and per-class bars are still there, folded into a collapsible block,
  as is a plain-text sample table. Overrides accumulate in the audit root's
  `overrides.json`, which the pipeline applies on its next run.
- **Datasets** — dataset version table (train/val splits, verified counts) and
  golden-dataset status.
- **Training** — pick a training run: best/latest mAP50, weights presence, and
  mAP50/recall epoch curves.
- **Samples** — filter the sample grid (status/camera/verified);
  click a thumbnail for a lightbox with detection + Frigate bbox overlays.

There are two POST actions: the **Re-benchmark + gate** button runs the
`benchmark` and `gate` stages, and the **Run Audit** action in the Overview
pipeline panel runs the SAM + VLM reconciliation pipeline.

Constraints, plainly:

- Localhost-only and single-user: no auth, no CORS. Bind to `127.0.0.1` and
  don't expose it on a network.
- Pipeline stages run **in the same process as the server** (a background
  thread). Stopping the server stops a running stage; a restart marks the stale
  job `failed`.
- Every run is recorded in the `jobs` table and shown in Overview; only one
  pipeline job runs at a time.

## Deploy decision: real benchmark + gate

The deploy/no-deploy call is made by **benchmark → gate**. `gate` only becomes
meaningful once there are real numbers (the gate reads the *last*
`data/benchmark-results.json`), so the flow is:

```bash
# 1. install the ML extra (torch + ultralytics) — one-time, on the training host
.venv/bin/pip install -e ".[ml]"

# 2. benchmark the baseline AND the candidates in ONE run: the gate compares
#    candidates against the baseline by name, so both must land in the same
#    results file. yolov8l is the configured baseline (deployment.baseline).
#    Available candidates: yolov8{n,s,m,l}, yolo11{n,s,m}, yolov9{t,s}.
.venv/bin/frigate-learn benchmark \
    --candidate yolov8l --candidate yolov8n --candidate yolov8s

# 3. gate the results: PASS/FAIL per candidate vs. the deployment envelope,
#    recorded in the deployments ledger
.venv/bin/frigate-learn gate
```

All candidates are **COCO-pretrained checkpoints** (ultralytics downloads the
`.pt` on first use) fine-tuned on your collected dataset — no public image
dataset is needed. The pretrained weights carry the backbone knowledge; the
frozen dataset versions provide the task-specific fine-tuning. If accuracy is
short, grow/verify the collected data — adding COCO images is not a lever.

What each step produces, measured on the **immutable golden dataset**
(`data/golden/golden-v001/`, seeded from verified crop samples):

- **Accuracy** — COCO-style `mAP50`, `mAP50-95`, precision, recall, F1,
  small-object recall, FP rate; per class and overall.
- **Speed** — mean per-image latency (30 repeats after 3 warmups) and
  throughput FPS; on this box latency is measured in the untrained ultralytics
  runtime — real Hailo latency is only known after `deploy --real` on the Hailo
  host.

A candidate **PASSes** (`evaluation/gate.py`) when it stays inside the
`deployment:` envelope in `config.yaml`:

- latency ≤ `max_latency_ms` — **off by default** (`null`). The benchmark times
  PyTorch on the host CPU, but the artifact that ships is a HEF for a Hailo-8,
  and nothing measures device-side latency; set a float to enforce a host budget
- recall ≥ baseline − `min_recall_delta` (−0.01)
- mAP50 ≥ baseline − `min_map50_delta` (−0.01)
- fp rate ≤ baseline + `max_fp_rate_delta` (+0.05)
- CPU ≤ `max_cpu_percent` (80 %, unmeasured → skipped)

The `gate` run itself prints `[PASS]`/`[FAIL]` per candidate with the reasons;
each verdict is also persisted in the `deployments` ledger table
(`model_name`, `version`, `verdict`, `metrics_json`, `reasons_json`). A PASS is
the hand-off for `train <model> <version> --real` + `deploy <model> <best.pt>
--real` on the Hailo/training host.

> **Caveat:** golden-v001 is only 26 images — fine as a regression tripwire, too
> small for a statistically decisive mAP. Grow it by curating more verified
> samples before trusting the verdict on its own.

## Background false positives

A camera whose plain background triggers a confident class (the cat camera is
the classic case) keeps producing that class out of nowhere, and the golden
dataset cannot show it: golden is built from **detection crops**, so every
golden image contains an object. Precision and the FP-rate delta are therefore
blind to a model that hallucinates on empty background.

The fix has three parts, all in the pipeline:

**1. Mine the background (measure + train).**

```bash
frigate-learn collect-background --days 3          # object-free, detector-shaped tiles
frigate-learn collect-background --snapshot        # ... also from the cameras' quiet moments
frigate-learn dataset build v010                  # they join train as empty labels
```

`collect-background` cuts tiles out of real frames in two ways, because neither
source covers every camera on its own:

* **event frames** (`--days 3`) — clean frames of *existing* events, no new
  camera access and no motion tuning;
* **the live feed** (`--snapshot`) — the camera's recording at a moment when its
  event log is empty. This is the source that matters for a close-up camera: an
  event frame is by definition a frame with an object in it, so a camera whose
  detections span the frame (a cat filling the view) has *no* empty region left
  to cut, and event mining stores nothing for it at all. Frigate 0.18 has no
  `/api/snapshot`; the frame comes from
  `GET /api/{camera}/recordings/{frame_time}/snapshot.jpg`, `snapshot_lag`
  seconds in the past because recordings are written in segments.

A tile is the same size as the stored region crops, so the training domain still
matches, and it is never taken from a frame Frigate is tracking something in: the
live pass skips a camera with an event inside `quiet_seconds`, and the box test
still rejects any tile overlapping a recorded box within ±2 s. The live pass also
*asks* the reader whether a tile is empty, unconditionally — a live frame has no
boxes to test, and a wrongly emptied tile teaches a false negative. For event
frames the same check is opt-in (`verify_presence`) because it costs a model
call per candidate; without it, expect contamination, since the box test cannot
see an object the tracker never evented.

The tiles land in `data/background/manifest.jsonl` and become train-only,
class-agnostic empty-label images, capped at `dataset.background_ratio` of the
emitted positives. Frigate events the operator marks as false positives do the
same thing (`source: frigate_fp`) and arrive through normal `collect`.

**2. Score it, and calibrate per class.**

```bash
frigate-learn benchmark --background              # data/background-results.json
```

`fp_per_image` counts detections above `evaluation.background_conf_floor` on
tiles that contain nothing. For every class that fires, the smallest
`min_confidence` that removes all of its background hits — while costing at
most `evaluation.background_recall_budget` of golden recall — is reported. A
class with no safe threshold gets no recommendation: that answer is *retrain on
background*, not *threshold harder*.

**3. Gate on it.**

`deployment.max_background_fp_per_image` and `deployment.background_fp_by_class`
are absolute limits, checked with or without a baseline; a missing measurement
fails with `background set not measured` rather than passing silently. They are
scored at the operating point the model ships with: `evaluation.frigate_min_score`
(default 0.5, Frigate's own `objects.filters.*.min_score`) is a lower bound on
every per-class floor, because Frigate drops anything below it before the
tracker. Modelling an unconfigured class at 0.0 charges candidates for
detections no camera ever sees (KI-040). A
fine-tune inherits its base checkpoint's priors, and a frozen trunk cannot shed
them — the pretrained `yolov8s.pt` scores 0.0758 background FP/image on its own
— so both absolute criteria are charged against the **pretrained base** of the
candidate and count only what the run added (KI-038). The deploy step writes the
calibrated per-class floors into the model manifest and renders them as
commented `objects:`/`min_score` entries in `frigate-detector.yml`
(frigate-learn never edits Frigate's config).

Jitter matters here too: `training.augment` is forwarded to ultralytics
(`cutmix`, `scale`, `translate`, …) so a handful of tiles from fixed cameras
cannot be memorized. `copy_paste`/`erasing`/`auto_augment` are inert for
detection in ultralytics 8.4.x and are skipped with a warning.

## Pipeline

`frigate-learn run` executes the configured stages in order:

```
collect → collect-background → build → benchmark-before → train → benchmark → gate → deploy
```

The golden dataset is benchmarked **twice** around training:
`benchmark-before` scores the configured candidates before fine-tuning starts
(giving the user a baseline to refer to during the nightly run), and
`benchmark` re-scores golden after training including the freshly trained
candidate so the gate has a before/after pair to compare. Both passes also
score the mined background set, so the gate sees hallucination the golden set
structurally cannot show.

Each stage reports `executed | skipped | failed` (a skipped stage explains
why — ML extra not installed, no new dataset, golden
missing, nothing trained, etc.), so a nightly cron can be launched
unconditionally while humans only read the summary. Stages honour
`automation.enable` / `automation.till`, `--steps`, `--until`, `--keep-going`
and `--days` (see `--help`). Dry-run is the default for `train`/`benchmark`/
`deploy` so smoke runs never touch real artifacts without `--real`.

## Layout

```
src/frigate_learn/
├── cli.py                 # `frigate-learn` command (collect, collect-background,
│                          #   inspect, discover, dataset, import-coco, benchmark,
│                          #   train, gate, deploy, run, status, db)
├── run.py                 # P13: `run` pipeline orchestrator (collect…deploy)
├── config.py              # YAML config + env interpolation
├── db.py                  # SQLite + migration runner
├── models.py              # SQLAlchemy ORM models
├── times.py               # "7 days ago" → timestamp
├── logutil.py             # key=value structured logging helpers
├── frigate/               # Frigate 0.18 HTTP adapter (API specifics live HERE)
│   ├── client.py          # transport, auth, retries
│   ├── reviews.py         # review model + parsing + event extraction
│   ├── events.py          # event model + parsing
│   ├── snapshots.py       # snapshot / preview URL + download helpers
│   └── motion.py          # motion-activity model + parsing (P9 consumer)
├── collection/
│   ├── collector.py       # review → event → snapshot → SQLite pipeline
│   ├── sampling.py        # P3: temporal sampling within an event
│   ├── dedup.py           # P3: SHA-256 + dHash near-duplicate suppression
│   ├── discover.py        # P9: motion windows without collected evidence
│   ├── background.py      # mine object-free detector-shaped tiles (negatives)
│   └── external.py        # P10: COCO import as external samples
├── inspect/
│   └── report.py          # P2: HTML/exif report grouped by camera/day
├── dataset/
│   ├── yolo.py            # YOLO-labelfmt: normalization + validation
│   ├── manifest.py        # JSONL manifest reader/writer
│   ├── splits.py          # deterministic splits
│   └── builder.py         # P5: versioned dataset builder
├── evaluation/
│   ├── metrics.py         # detector-agnostic metrics (precision/recall/F1/mAP…)
│   ├── golden.py          # immutable golden dataset representation
│   ├── benchmark.py       # P6: candidate benchmark runner
│   ├── gate.py            # P11: evaluate_gate + deployments ledger
│   ├── background.py      # background-set FP metrics + per-class min_confidence
│   └── backends.py        # P6: ultralytics/onnx backend wrapper
├── training/
│   ├── trainer.py         # P7: YOLO fine-tuning (real run needs `ml` extra)
│   └── candidates.py      # P7: candidate table (name → weights)
├── deploy/
│   └── hailo.py           # P12: ONNX export + HEF compile + Frigate detector YAML
├── audit/                 # SAM 3.1 + blind-VLM reconciliation pipeline
│   ├── pipeline.py        # per-sample orchestration + batch runner + resume
│   ├── sam.py             # teachers: MlxSam3Teacher (local MLX) / HttpSamTeacher (remote)
│   ├── server.py          # remote SAM FastAPI endpoint (`frigate-learn sam-server`)
│   ├── vlm.py             # oMLX VLM reconciler (always remote, OpenAI-compatible)
│   ├── decision.py        # conservative KEEP/DROP/PENDING rule
│   └── cache.py           # per-sample caches keyed by the sample hash
└── webapp/                # local control-panel dashboard (`frigate-learn web`)
    ├── app.py             # FastAPI app factory + static mount
    ├── api.py             # HTTP surface: 23 endpoints under /api/*
    ├── queries.py         # read-side queries (overview, benchmark, datasets, …)
    ├── serving.py         # image/thumb resolution + on-demand thumbnail cache
    ├── jobs.py            # JobManager: pipeline stages in a background thread (jobs ledger)
    └── static/            # no-build SPA: index.html, app.js, styles.css
```

## Design rules

- **Frigate specifics stay inside `frigate/`.** Nothing else in the codebase
  knows the URL layout or response shapes.
- **The collector owns its state.** Dedup and progress live in the SQLite pool
  (`samples.event_id` unique key + image hashes); Frigate's review flags are
  not consulted.
- **One segment ≠ one object.** Review items are expanded to their underlying
  event IDs; each event becomes (at most) one sample.
- **Training images are clean snapshots.** The annotated snapshot is only
  optionally stored for debugging, never used for training.
- **The golden dataset is immutable.** Later collection/training jobs can read
  it but never overwrite it.
- **Secrets come from env / `.env`** (e.g. `FRIGATE_TOKEN`), never from the
  config file or the repo.

## Frigate 0.18 API deviations (isolated in `frigate/`)

The collection plan assumed `GET /api/events/{id}/snapshot-clean.webp`. Frigate
0.18 actually serves clean snapshots at
`GET /api/events/{id}/snapshot.jpg?bbox=0&timestamp=0` (JPEG). The adapter
implements that; everything above the adapter is unaffected. Other specifics:

- Review listing is `GET /api/review` (singular) and returns a plain array —
  pagination is windowed with the `before` cursor inside `client.py`.
- Review `data.detections` is a list of event-ID strings (labels in
  `data.objects`). The parser also accepts the older dict-shaped form.
- List endpoints return ISO-8601 timestamps, single-item endpoints return unix
  floats; `parse_ts()` handles both.

## Tests

```bash
.venv/bin/pytest
```

All tests use mocked HTTP (`respx`); no live Frigate instance required.

## Security notes

- Never print, log, or commit the Frigate token.
- Never put the token in dataset metadata, manifest files, or URLs.
- The config file resolution does `$VAR` / `${VAR}` / `${VAR:-default}`
  interpolation from the environment, so secrets stay out of YAML.