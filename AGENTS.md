# Frigate Learn — agent guide

Active-learning / auto-training pipeline for a Frigate NVR (0.18.x) deployment.
Collects real camera data over Frigate's HTTP API, curates the stored
detections with a SAM + blind-VLM audit (`audit/`, `docs/audit-pipeline.md`),
builds frozen YOLO dataset versions, fine-tunes small detector candidates
(`ml` extra), benchmarks/gates them against an immutable golden dataset, and
deploys winners to Hailo-8. A local FastAPI dashboard (`web` extra) is the
control panel.

## Training-domain invariant

Training input must match what Frigate's detector sends to its model at
inference **100%**: the **cropped region image** (`collection.region_crop`
snapshots), never a full camera frame. Multi-object support changes nothing
about that contract — it only means several objects can live inside one
cropped image: one crop carries several annotation rows (the dataset builder
emits every box for the image). Never switch collection to full frames to
"fix" multi-object, and never assume full-frame coordinates for crop-mode
boxes: stored boxes are normalized to the stored crop, and the audit DB
adapter needs `assume_crop=True` for crop datasets. Crop-mode collection
stays one sample per event — Frigate event boxes are frame-relative, so
same-crop events cannot be geometry-merged; identical **full-frame**
duplicates from separate events are merged as extra annotations on the same
sample.

## What is implemented

- **Pipeline phases (P0-P13):** golden dataset, Frigate 0.18 collector →
  SQLite, dataset inspector, perceptual-hash dedup, SAM + blind-VLM dataset audit
  (see `audit/` and `docs/audit-pipeline.md`), versioned
  dataset builder (deterministic splits + manifest; audited-only by default:
  versions contain samples with a KEEP audit decision — audited label +
  SAM-refined box — falling back to stored `frigate_*` detections only with
  `audited_only=false`; KEEP crops that are near-duplicates of an
  already-emitted KEEP crop — same labels, perceptual hash within
  `collection.phash_threshold` — are skipped so one physical object recorded
  across separate events can't enter training twice), candidate benchmark on the
  golden dataset, YOLO fine-tuning, missed-object discovery, COCO
  external import, deployment gate (vs. baseline, `deployments` ledger), Hailo
  deploy (ONNX → HEF), and the `frigate-learn run` orchestrator.
- **Webapp (`frigate-learn web`):** FastAPI backend (`webapp/{app,api,queries,
  serving,jobs}.py`) + no-build vanilla-JS SPA (`webapp/static/`). 23 endpoints
  under `/api/*`, six views (Overview, Benchmark,
  Audit, Datasets, Training, Samples gallery), pipeline stages run
  in a background daemon thread (`jobs.py` JobManager, single job at a time,
  `jobs` SQLite ledger, bounded log tail). Localhost-only, no auth/CORS.
  The Audit view is a review grid: audit artifacts are served as lazily built
  JPEG thumbnails (`serving.resolve_audit_thumb`, cached under
  `previews/audit_thumbs/<kind>/<sample>.jpg`), verdicts are applied in bulk
  through `PUT /api/audit/overrides` (`queries.set_audit_overrides` →
  `audit.overrides.save_overrides`, one atomic `overrides.json` write, unknown
  ids rejected before anything is written) and undone through
  `POST /api/audit/overrides/remove`; `GET /api/audit/ids` returns every id
  matching the filters so "select all" spans pages, not just the current one.

## Commands

```bash
.venv/bin/pip install -e ".[dev]"        # dev: pytest, respx, ruff etc.
.venv/bin/pip install -e ".[dev,web]"    # + fastapi/uvicorn (dashboard)
.venv/bin/pip install -e ".[ml]"         # + torch/ultralytics (train/benchmark)
.venv/bin/frigate-learn --config config.yaml db init   # SQLite + migrations
.venv/bin/frigate-learn web --host 127.0.0.1 --port 8080
.venv/bin/python -m pytest               # full suite (506 tests)
.venv/bin/python -m pytest -p no:warnings 2>&1 | tail -1   # pass count (warnings hide the summary line)
.venv/bin/python -m pytest tests/test_webapp.py -v
```

## Conventions

- **No comments in code.** The repo generically uses `# ---` section banners,
  but the webapp directive is strict: zero comments in Python/JS/HTML/CSS.
  Do not add comments anywhere in `webapp/` or `static/`.
- **CLI is click** (`cli.py`), subcommands: collect, collect-background,
  inspect, discover, dataset, import-coco, benchmark, train, gate, deploy,
  run, status, db, web, audit (`audit-dataset` is an alias for `audit run`; dataset audit /
  pseudo-labeling, see `audit/` and `docs/audit-pipeline.md`).
  `benchmark` scores the configured candidates *and* the latest trained run
  (both on golden and on the background set — the model you just trained is the
  one whose background hits matter); names resolve through
  `evaluation.benchmark.weights_for`, so a trained run is never rejected as an
  unknown candidate. The gate matches background metrics **by candidate name**:
  handing a model the best model's numbers would pass a model that hallucinates
  on its own background. `benchmark` takes `--confidence`, `--background`, `--no-background`,
  `--background-conf-floor`, `--background-recall-budget`; `collect-background`
  takes `--snapshot/--no-snapshot`, `--live-only`, `--snapshot-seconds`,
  `--snapshot-interval`, `--quiet-seconds`; `dataset build` takes
  `--no-background-negatives` / `--background-ratio`; `train` takes `--device`
  / `--mps`, `run` takes `--device`.
- **Training device resolution** lives in `training/device.py`.
  `resolve_device()` is called by `Trainer.train` only: `null`/`auto` probes
  torch and picks cuda:0 → mps → cpu, `"mps"` forces Apple Metal (and sets
  `PYTORCH_ENABLE_MPS_FALLBACK=1`, without which YOLO's loss raises
  `NotImplementedError` mid-epoch), an unavailable request warns and falls
  back to auto, and anything unrecognised (hailo, npu, `0,1`) passes through.
  Needed because ultralytics' own default is cuda-else-cpu — it never picks
  mps, so an M-series Mac silently trained on CPU. Benchmarks deliberately
  **do not** resolve `auto` (`evaluation.backends._bench_device` drops the
  sentinel): `latency_ms` feeds the gate, and an auto-picked mps would move
  that number for every operator who set `device: auto`. An explicit
  `device: mps` still reaches the benchmark.
- **SQLite via SQLAlchemy**, WAL mode; schema migrations run through
  `frigate-learn db init` (see `db.py`, `models.py`). Tests build fresh DBs in
  `tmp_path` and dispose sessions.
- **Webapp optionality:** endpoints/CLI that need FastAPI are guarded by
  `pytest.importorskip("fastapi")` at module top of `tests/test_webapp.py`, and
  `frigate_learn.webapp` imports happen lazily inside `create_app`/`web`
  command. Optional-heavy stages (`train`, `benchmark`, `deploy`)
  also lazy-import and raise clear `RuntimeError` hints when extras are missing.
- **Frigate specifics live only in `frigate/`** — URLs/response shapes nowhere
  else. Secrets come from env / `.env`; the webapp never reads `.env`.
- **Pipeline stages** are `collect → collect-background → build →
  benchmark-before → train → benchmark → gate → deploy`, each reporting
  `executed|skipped|failed` with a reason. `benchmark-before` scores the golden
  dataset before training starts (the baseline a human can refer to during the
  nightly run) and `benchmark` re-scores golden after training so the gate
  compares before/after. Both also score the mined background set. Stages
  honour `automation.enable`/`till`, `--steps`, `--until`, `--keep-going`,
  `--days`. `run_pipeline` in `run.py` is the single entry point the CLI and
  webapp jobs reuse.
- **Background negatives** (`collection/background.py`) are the other half of
  the hard-negative loop: the audit can only turn a detector *hit* into a
  negative, so a camera whose plain background triggers a confident class
  needs background *evidence*. Golden cannot show it — every golden image
  contains an object, so precision and the FP-rate delta stay blind. Two frame
  sources, because neither covers every camera: event frames (`mine`, free to
  re-run for any past window) and the camera's recording at a quiet moment
  (`mine_live`, `collection.background.snapshot`) — the only source for a
  close-up camera whose detections span the frame, since every frame of such an
  event is an object. 0.18 has no `/api/snapshot`; the live frame is
  `GET /api/{camera}/recordings/{frame_time}/snapshot.jpg` with
  `snapshot_lag` seconds of slack, which is a Frigate detail and lives in
  `frigate/`. Mined tiles never overlap an event box of that camera (±2 s,
  normalized boxes scaled to the served frame), require `region_crop: true`,
  and reach the dataset as train-only empty labels capped at
  `dataset.background_ratio`. The live pass always asks the presence reader
  whether a tile is empty (a live frame has no boxes to test); for event frames
  that check is `verify_presence`, and skipping it is how objects end up
  labelled as background. `source="frigate_fp"` (operator-marked FP events)
  rides the same path. Gate limits
  `max_background_fp_per_image`/`background_fp_by_class` are absolute; a missing
  measurement fails loudly, never passes silently. `metrics_schema` guards
  FP-rate deltas across schema changes. Results are matched **by candidate name**
  only: `_load_background`/`_load_degenerate` never fall back to a lone entry,
  because that handed a single `yolov8s-v023` background result to unrelated
  candidates and judged them on another model's numbers instead of reporting
  "not measured".
- **Degenerate probes carry an identity** (`evaluation/degenerate.py`). The
  padding probes are rebuilt at evaluation time from `data/background/`, which is
  append-only, so a tile mined later silently joins the probe pool and moves the
  measurement underneath an already-scored candidate. Every
  `DegenerateMetrics` records `probe_set_id` (hash of the probe membership) and
  `gate` fails a result whose id differs from the family in use. This was a real
  defect, not a hypothetical: 17 tiles were appended on 2026-10-07, 11 landed in
  the probe pool, and the stored `0 detections` for v012/v015/v017 stopped being
  reproducible — the same checkpoints score 20/12/3 today, firing on exactly the
  late-added tiles. `evaluate_degenerate` must be called with `probe_set=`; the
  CLI builds probes through `build_probe_set` so the scored set and the recorded
  id cannot disagree.
- **Batch size is a gate-relevant hyperparameter.** The uniform solids
  (`SOLID_PROBES`: black/flat dark/grey 114/white) are byte-identical in every
  dataset version, so any detection on them is a property of the optimisation.
  Every batch-16 run in the ledger scores 0; the only batch-4 run (`--low-resource`)
  fired on three of them. `Trainer` therefore logs a `small batch size` warning
  below `MIN_BATCH_FOR_GATE = 8` and runs `degenerate_preflight` on the solids as
  soon as `best.pt` is written, so a broken run is caught in minutes instead of
  after a full benchmark pass.
- **Structured logging:** `logutil` `key=value` formatters (`info`, `warn`,
  `err`, `success`); the webapp JobManager captures them for the running-job
  log tail.
- **Never commit:** `.DS_Store`, `yolov8*.pt`, `yolov9*.pt`, `yolo11*.pt`, or
  any `data/` contents (gitignored).