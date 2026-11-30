"""Automated pipeline runner (Phase 13).

``frigate-learn run`` executes the configured stages in order:

    collect → collect-background → build → benchmark-before → train →
    benchmark → gate → deploy

The golden dataset is benchmarked **twice** around training: ``benchmark-before``
scores the configured candidates on golden *before* fine-tuning starts (the
baseline a human can refer to while the nightly training runs), and ``benchmark``
re-runs golden *after* training including the freshly trained candidate so the
gate has a before/after pair to compare. Both passes also score the
background-only set (``evaluation.background_set``) so the gate can see
detections on plain camera background, which the golden set — built from
detection crops — can never show.

Each stage registers a skip condition (missing data, missing ML deps, no new
dataset, etc.) and reports ``executed | skipped | failed`` so a nightly cron can
be launched unconditionally while humans only watch the summary. Stage results
flow through a small context dict (e.g. the dataset version built by ``build``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import AppConfig
from .db import Database
from .logutil import debug, error, info, warning

PIPELINE = [
    "collect",
    "collect-background",
    "build",
    "benchmark-before",
    "train",
    "benchmark",
    "gate",
    "deploy",
]

BACKGROUND_RESULTS = "background-results.json"
DEGENERATE_RESULTS = "degenerate-results.json"


@dataclass
class StepReport:
    name: str
    status: str  # executed | skipped | failed
    message: str = ""
    data: dict = field(default_factory=dict)


def next_build_version(config: AppConfig) -> str:
    """Next auto dataset version, e.g. v001 -> v002 (max existing + 1)."""
    datasets = config.datasets_dir()
    highest = 0
    if datasets.is_dir():
        for entry in datasets.iterdir():
            if not (entry.is_dir() and entry.name.startswith("v")):
                continue
            try:
                highest = max(highest, int(entry.name[1:]))
            except ValueError:
                continue
    return f"v{highest + 1:03d}"


def _default_steps(config: AppConfig) -> list[str]:
    enabled = [s for s in config.automation.enable if s in PIPELINE]
    till = config.automation.till
    if till:
        if till not in enabled:
            # allow "till=deploy" to extend past the explicit enable list
            ordered = PIPELINE
            if till in ordered:
                idx = ordered.index(till)
                base = ordered[: idx + 1]
                enabled = base if not enabled else enabled
        else:
            idx = enabled.index(till)
            enabled = enabled[: idx + 1]
    return enabled


def run_pipeline(
    config: AppConfig,
    db: Database,
    *,
    steps: list[str] | None = None,
    until: str | None = None,
    dry_run: bool = False,
    keep_going: bool = False,
    days: int | None = None,
    limit: int | None = None,
    device: str | None = None,
) -> list[StepReport]:
    db.migrate()
    ordered = steps or _default_steps(config)
    ordered = [s for s in ordered if s in PIPELINE]
    if until:
        idx = PIPELINE.index(until)
        ordered = [s for s in ordered if PIPELINE.index(s) <= idx] or ordered[: idx + 1]
    ordered = list(dict.fromkeys(ordered))  # dedupe, keep order

    ctx: dict = {"dry_run": dry_run, "version": None, "train": None,
                 "benchmark_before": None, "benchmark": None, "gate": None,
                 "train_device": device,
                 "device": config.training.device}
    reports: list[StepReport] = []

    handlers = {
        "collect": lambda: _step_collect(config, db, days, limit, ctx),
        "collect-background": lambda: _step_collect_background(config, db, days, limit, ctx),
        "build": lambda: _step_build(config, db, ctx),
        "benchmark-before": lambda: _step_benchmark_before(config, db, ctx),
        "train": lambda: _step_train(config, db, ctx),
        "benchmark": lambda: _step_benchmark(config, db, ctx),
        "gate": lambda: _step_gate(config, db, ctx),
        "deploy": lambda: _step_deploy(config, db, ctx),
    }

    for name in ordered:
        try:
            info("pipeline step start", step=name)
            report = handlers[name]()
        except Exception as exc:
            error("step failed", step=name, error=str(exc))
            report = StepReport(name=name, status="failed", message=str(exc))
        reports.append(report)
        if report.status == "failed" and not keep_going:
            debug("pipeline halted", step=name)
            break
    for report in reports:
        info("pipeline step", step=report.name, status=report.status, msg=report.message)
    return reports


# --- stage implementations -------------------------------------------------


def _step_collect(
    config: AppConfig, db: Database, days: int | None, limit: int | None, ctx: dict
) -> StepReport:
    from .collection.collector import Collector

    now = datetime.now(timezone.utc)
    from_ts = now - timedelta(days=days or config.collection.default_days)
    collector = Collector(config, db)
    summary = collector.collect(
        from_ts=from_ts.timestamp(), to_ts=now.timestamp(), limit=limit,
        record_job=False,
    )
    ctx["collect"] = summary
    return StepReport(
        name="collect",
        status="failed" if summary.error else "executed",
        message=f"new={summary.new_samples} dup={summary.duplicate_samples} "
        f"merged={summary.merged_events} fail={summary.failures} "
        f"in {summary.duration_seconds:.1f}s",
    )


def _step_collect_background(
    config: AppConfig, db: Database, days: int | None, limit: int | None, ctx: dict
) -> StepReport:
    """Mine object-free detector-shaped tiles for every camera.

    The audit can only turn a detector *hit* into a hard negative, so a camera
    whose plain background triggers a confident class keeps producing that
    class out of nowhere. This stage is the other half of the loop: it mines
    background crops from the same cameras and the dataset build writes them
    as train-only empty labels.
    """
    from .collection.background import BackgroundMiner

    settings = config.collection.background
    if not settings.enabled:
        return StepReport(
            name="collect-background", status="skipped", message="background mining disabled"
        )
    window = days or settings.days
    now = datetime.now(timezone.utc)
    summary = BackgroundMiner(config, db).mine(
        from_ts=(now - timedelta(days=window)).timestamp(),
        to_ts=now.timestamp(),
        limit=limit,
    )
    ctx["collect_background"] = summary
    if summary.error:
        return StepReport(
            name="collect-background", status="failed", message=summary.error
        )
    if summary.stored == 0:
        return StepReport(
            name="collect-background",
            status="skipped",
            message=f"no new background tiles (frames={summary.frames} "
            f"dup={summary.skipped_dup} overlap={summary.skipped_overlap})",
        )
    return StepReport(
        name="collect-background",
        status="executed",
        message=f"stored={summary.stored} frames={summary.frames} "
        f"skipped_overlap={summary.skipped_overlap} fail={summary.failures}",
        data={"stored": summary.stored, "per_camera": summary.per_camera},
    )


def _step_build(config: AppConfig, db: Database, ctx: dict) -> StepReport:
    from .dataset.builder import DatasetBuilder

    version = next_build_version(config)
    builder = DatasetBuilder(config, db)
    summary = builder.build(
        version,
        verified_only=config.dataset.verified_only,
        audited_only=config.dataset.audited_only,
        hard_negatives=config.dataset.hard_negatives,
        background_negatives=config.dataset.background_negatives,
        background_ratio=config.dataset.background_ratio,
        padding_negatives=config.dataset.padding_negatives,
        padding_ratio=config.dataset.padding_ratio,
    )
    ctx["version"] = version
    return StepReport(
        name="build",
        status="executed",
        message=f"version={version} total={summary.total} written={summary.images_written} "
        f"hn={summary.hard_negatives} bg={summary.background_negatives} "
        f"pad={summary.padding_negatives}",
        data={
            "version": version,
            "written": summary.images_written,
            "hard_negatives": summary.hard_negatives,
            "background_negatives": summary.background_negatives,
            "padding_negatives": summary.padding_negatives,
        },
    )


def _step_train(config: AppConfig, db: Database, ctx: dict) -> StepReport:
    version = ctx.get("version")
    if version is None:
        return StepReport(name="train", status="skipped", message="no dataset built this run")
    from .training.trainer import Trainer

    trainer = Trainer(config, db)
    result = trainer.train(
        config.training.model,
        version,
        dry_run=ctx["dry_run"],
        tag="nightly",
        device=ctx.get("train_device"),
    )
    ctx["train"] = result
    return StepReport(
        name="train",
        status="executed",
        message=f"model={result.model_name} best={result.weights_path or 'dry-run'}",
    )


def _run_golden_benchmark(
    config: AppConfig, ctx: dict, *, out_rel: str, ctx_key: str, name: str
) -> StepReport:
    try:
        from ultralytics import YOLO  # noqa: F401 (probe availability)
    except ImportError:
        return StepReport(name=name, status="skipped", message="ml extra not installed")
    from .evaluation.backends import UltralyticsBackend
    from .evaluation.benchmark import (
        BenchmarkConfig,
        benchmark_candidate,
        golden_to_examples,
        latest_trained_run,
        results_to_json,
    )
    from .evaluation.golden import GoldenDataset

    golden_path = config.golden_dir() / config.evaluation.golden_dataset
    if not golden_path.is_dir():
        return StepReport(name=name, status="skipped", message=f"golden missing: {golden_path}")
    golden = GoldenDataset.load(golden_path)
    examples = golden_to_examples(golden, config.classes)
    if not examples:
        return StepReport(name=name, status="skipped", message="golden has no examples")

    results = []
    pairs: list[tuple[str, str]] = []
    for cand_name in config.evaluation.candidates:
        from .training.candidates import resolve as resolve_candidate

        spec = resolve_candidate(cand_name)
        backend = UltralyticsBackend(
            spec.weights,
            imgsz=config.training.image_size,
            device=ctx.get("device"),
        )
        pairs.append((cand_name, spec.weights))
        results.append(
            benchmark_candidate(
                backend,
                examples,
                version=config.evaluation.golden_dataset,
                kind="golden",
                config=BenchmarkConfig(
                    classes=list(config.classes),
                    confidence=config.evaluation.confidence,
                ),
            )
        )
    trained = latest_trained_run(config)
    if trained is not None and not any(r.name == trained[0] for r in results):
        run_name, weights = trained
        backend = UltralyticsBackend(
            str(weights),
            imgsz=config.training.image_size,
            device=ctx.get("device"),
            name=run_name,
        )
        pairs.append((run_name, str(weights)))
        results.append(
            benchmark_candidate(
                backend,
                examples,
                version=config.evaluation.golden_dataset,
                kind="golden",
                config=BenchmarkConfig(
                    classes=list(config.classes),
                    confidence=config.evaluation.confidence,
                ),
            )
        )
    out_path = config.resolve(config.data.root, out_rel)
    results_to_json(results, out_path)
    ctx[ctx_key] = results
    _run_background_benchmark(config, ctx, backends=pairs)
    summary = "; ".join(
        f"{r.name} mAP50={r.map50:.3f} lat={r.latency_ms:.0f}ms" for r in results
    )
    return StepReport(name=name, status="executed", message=summary,
                      data={"results_path": str(out_path)})


def _run_background_benchmark(
    config: AppConfig,
    ctx: dict,
    *,
    backends: list[tuple[str, str]] | None = None,
) -> StepReport | None:
    """Score the mined background set and write ``background-results.json``.

    Skipped (never failed) when no set is configured, the directory is empty,
    or the ml extra is missing, so the nightly run is unaffected until a set
    exists.
    """
    root = config.background_set_dir()
    if root is None:
        return StepReport(
            name="background-benchmark", status="skipped", message="no evaluation.background_set"
        )
    if not root.is_dir():
        return StepReport(
            name="background-benchmark", status="skipped", message=f"background set missing: {root}"
        )
    try:
        from ultralytics import YOLO  # noqa: F401 (probe availability)
    except ImportError:
        return StepReport(
            name="background-benchmark", status="skipped", message="ml extra not installed"
        )
    from .evaluation.background import (
        BackgroundSet,
        evaluate_background,
        results_to_json as background_to_json,
    )
    from .evaluation.backends import UltralyticsBackend
    from .evaluation.golden import GoldenDataset

    bg_set = BackgroundSet.load(root)
    if not len(bg_set):
        return StepReport(
            name="background-benchmark", status="skipped", message=f"background set empty: {root}"
        )
    golden_path = config.golden_dir() / config.evaluation.golden_dataset
    golden = GoldenDataset.load(golden_path) if golden_path.is_dir() else None
    if backends is None:
        backends = _configured_backends(config, ctx)
    metrics = []
    for name, weights in backends:
        backend = UltralyticsBackend(
            weights, imgsz=config.training.image_size, device=ctx.get("device"), name=name
        )
        metrics.append(
            evaluate_background(
                backend,
                bg_set,
                conf_floor=config.evaluation.background_conf_floor,
                golden=golden,
                classes=list(config.classes),
                recall_budget=config.evaluation.background_recall_budget,
            )
        )
    out_path = config.resolve(config.data.root, BACKGROUND_RESULTS)
    background_to_json(metrics, out_path)
    ctx["background"] = metrics
    worst = max(metrics, key=lambda m: m.fp_per_image)
    return StepReport(
        name="background-benchmark",
        status="executed",
        message=f"{worst.name} fp/image={worst.fp_per_image:.4f} "
        f"images={worst.images} classes={','.join(sorted(worst.per_class)) or 'none'}",
        data={"results_path": str(out_path), "fp_per_image": worst.fp_per_image},
    )


def _configured_backends(config: AppConfig, ctx: dict) -> list[tuple[str, str]]:
    """Candidate weights for the background pass: the configured list plus the
    latest trained run, mirroring the golden benchmark."""
    from .evaluation.benchmark import latest_trained_run
    from .training.candidates import resolve as resolve_candidate

    pairs = [(name, resolve_candidate(name).weights) for name in config.evaluation.candidates]
    trained = latest_trained_run(config)
    if trained is not None and trained[0] not in {p[0] for p in pairs}:
        pairs.append((trained[0], str(trained[1])))
    return pairs


def _step_benchmark_before(config: AppConfig, db: Database, ctx: dict) -> StepReport:
    return _run_golden_benchmark(
        config, ctx,
        out_rel="benchmark-baseline.json",
        ctx_key="benchmark_before",
        name="benchmark-before",
    )


def _step_benchmark(config: AppConfig, db: Database, ctx: dict) -> StepReport:
    return _run_golden_benchmark(
        config, ctx,
        out_rel="benchmark-results.json",
        ctx_key="benchmark",
        name="benchmark",
    )


def _step_gate(config: AppConfig, db: Database, ctx: dict) -> StepReport:
    results = ctx.get("benchmark")
    if not results:
        file = config.resolve(config.data.root, "benchmark-results.json")
        if not file.is_file():
            return StepReport(name="gate", status="skipped", message="no benchmark results")
        from .evaluation.benchmark import results_from_json

        results = results_from_json(file)
    from .evaluation.degenerate import current_probe_set_id
    from .evaluation.gate import evaluate_gate, record_deployment

    baseline = None
    for r in results:
        if r.name == config.deployment.baseline:
            baseline = r
            break
    probe_set = current_probe_set_id(config.background_set_dir())
    verdicts = []
    for result in results:
        ref = baseline if result.name != config.deployment.baseline else None
        background = _load_background(config, ctx, result.name)
        degenerate = _load_degenerate(config, ctx, result.name)
        gate = evaluate_gate(
            result,
            config.deployment,
            ref,
            background=background,
            degenerate=degenerate,
            expected_probe_set=probe_set,
            class_floors=config.hailo.class_min_confidence,
        )
        record_deployment(
            config,
            db,
            result,
            gate,
            version=result.version,
            background=background,
            degenerate=degenerate,
            class_floors=config.hailo.class_min_confidence,
        )
        verdicts.append(f"{result.name}={'PASS' if gate.passed else 'FAIL'}")
    ctx["gate"] = "; ".join(verdicts)
    return StepReport(
        name="gate", status="executed",
        message=" | ".join(verdicts),
        data={"verdicts": verdicts},
    )


def _load_background(config: AppConfig, ctx: dict, name: str | None = None):
    """Background metrics for one candidate, matched by name.

    Matching by name is the whole point: a verdict has to be judged against the
    numbers measured for *that* model. Handing every candidate the best model's
    result would pass models that hallucinate on their own background.

    A candidate with no entry returns None, which the gate reports as "not
    measured" rather than as a pass. A file holding exactly one result is *not*
    a licence to reuse it: that fallback handed a lone ``yolov8s-v023`` entry to
    unrelated candidates, so the gate judged them on another model's numbers.
    """
    from .evaluation.background import results_from_json

    metrics = ctx.get("background")
    if not metrics:
        file = config.resolve(config.data.root, BACKGROUND_RESULTS)
        if not file.is_file():
            return None
        try:
            metrics = results_from_json(file)
        except (OSError, ValueError):
            return None
    if not metrics:
        return None
    if name is None:
        return min(metrics, key=lambda m: (round(m.fp_per_image, 6), m.total_detections))
    for m in metrics:
        if m.name == name:
            return m
    return None


INHERITED_BACKGROUND = "inherited-background.json"


def inherited_background(config: AppConfig, name: str, *, recompute: bool = False):
    """Background metrics of the pretrained model ``name`` was built from.

    The absolute background criterion asks "does this model fire on plain
    camera background?", but a fine-tune of a pretrained detector inherits that
    detector's priors. Measured on 198 tiles at the deployed floors, the
    pretrained ``yolov8s.pt`` fires 0.0758 times per image (``bicycle`` 13) and
    the fine-tune built from it fires 0.0758 as well. A frozen class row is
    bit-identical to the teacher's, so those hits were present before the run
    started and no amount of training removes them. Gating the raw count
    therefore fails the student for the teacher's behaviour.

    Returns a :class:`~frigate_learn.evaluation.background.BackgroundMetrics` for
    the base checkpoint, so the gate can apply *the same* deployed floors it uses
    for the candidate. Comparing a raw count against an above-floor count would
    credit the teacher with hits the candidate is never charged for.

    None when the base cannot be determined or the set is missing, which keeps
    the absolute criterion in force -- an unknown baseline must not silently
    excuse a candidate. Cached on disk: the inputs are immutable and the pass is
    a full sweep of the set.
    """
    from .evaluation.background import (
        BackgroundMetrics,
        BackgroundSet,
        evaluate_background,
        results_from_json,
        results_to_json,
    )
    from .evaluation.backends import UltralyticsBackend
    from .evaluation.benchmark import base_model_for

    path = config.resolve(config.data.root, INHERITED_BACKGROUND)
    if not recompute and path.is_file():
        try:
            for metrics in results_from_json(path):
                if metrics.name == name:
                    return metrics
        except (OSError, ValueError):
            pass

    base = base_model_for(name)
    if base is None:
        return None
    root = config.background_set_dir()
    if not root.is_dir():
        return None
    try:
        bg_set = BackgroundSet.load(root)
        if not bg_set.images:
            return None
        backend = UltralyticsBackend(
            str(base),
            imgsz=config.training.image_size,
            device=config.training.device,
            name=name,
        )
        metrics = evaluate_background(
            backend, bg_set, conf_floor=config.evaluation.background_conf_floor
        )
    except Exception as exc:
        warning("inherited background not measured", candidate=name, error=str(exc))
        return None
    existing: list[BackgroundMetrics] = []
    if path.is_file():
        try:
            existing = [m for m in results_from_json(path) if m.name != name]
        except (OSError, ValueError):
            existing = []
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        results_to_json([*existing, metrics], path)
    except OSError:
        pass
    return metrics


INHERITED_DEGENERATE = "inherited-degenerate.json"


def inherited_degenerate(config: AppConfig, name: str, *, recompute: bool = False):
    """Degenerate-probe metrics of the pretrained model ``name`` was built from.

    Same argument as :func:`inherited_background`: the padding defect is a
    property of the COCO prior. On this probe family the pretrained
    ``yolov8s.pt`` fires 60 times (``refrigerator`` 37, ``person`` 9,
    ``toilet`` 7, ``dining table`` 4, ``cake`` 1), and a frozen trunk cannot
    remove any of it. Charging the candidate for the teacher's firing fails it
    for behaviour it did not introduce and cannot change.

    Returns the base checkpoint's ``DegenerateMetrics`` (probe set included, so
    the gate can verify both were measured on the same yardstick), or None.
    """
    from .evaluation.backends import UltralyticsBackend
    from .evaluation.benchmark import base_model_for
    from .evaluation.degenerate import (
        build_probe_set,
        evaluate_degenerate,
        probe_tiles,
    )
    from .evaluation.degenerate import results_from_json as degenerate_from_json
    from .evaluation.degenerate import results_to_json as degenerate_to_json

    path = config.resolve(config.data.root, INHERITED_DEGENERATE)
    if not recompute and path.is_file():
        try:
            for metrics in degenerate_from_json(path):
                if metrics.name == name:
                    return metrics
        except (OSError, ValueError):
            pass

    base = base_model_for(name)
    if base is None:
        return None
    size = config.training.image_size
    root = config.resolve(config.data.root, "degenerate")
    try:
        probes, probe_set = build_probe_set(
            root, size, probe_tiles(config.background_set_dir())
        )
        backend = UltralyticsBackend(
            str(base), imgsz=size, device=config.training.device, name=name
        )
        metrics = evaluate_degenerate(
            backend,
            probes,
            conf_floor=config.evaluation.background_conf_floor,
            probe_set=probe_set,
        )
    except Exception as exc:
        warning("inherited degenerate not measured", candidate=name, error=str(exc))
        return None
    existing = []
    if path.is_file():
        try:
            existing = [m for m in degenerate_from_json(path) if m.name != name]
        except (OSError, ValueError):
            existing = []
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        degenerate_to_json([*existing, metrics], path)
    except OSError:
        pass
    return metrics


def _load_degenerate(config: AppConfig, ctx: dict, name: str | None = None):
    """Degenerate-input metrics for one candidate, matched by name.

    Same name-matching contract as ``_load_background``: a candidate is judged on
    the probes that were scored *for it*, and a candidate with no entry returns
    None, which the gate reports as "not measured" rather than as a pass. A
    single-entry file is not reused for a different candidate's name.
    """
    from .evaluation.degenerate import results_from_json

    metrics = ctx.get("degenerate")
    if not metrics:
        file = config.resolve(config.data.root, DEGENERATE_RESULTS)
        if not file.is_file():
            return None
        try:
            metrics = results_from_json(file)
        except (OSError, ValueError):
            return None
    if not metrics:
        return None
    if name is None:
        return min(
            metrics,
            key=lambda m: (m.total_detections, max(m.max_conf.values(), default=0.0)),
        )
    for m in metrics:
        if m.name == name:
            return m
    return None


def _step_deploy(config: AppConfig, db: Database, ctx: dict) -> StepReport:
    from .deploy.hailo import deploy as deploy_model

    verdicts = [v for v in (ctx.get("gate") or "").split(" | ") if v]
    if verdicts:
        return StepReport(name="deploy", status="skipped", message="gate summary only (no auto-CI deploy)")
    trained = ctx.get("train")
    if trained is None or trained.weights_path is None:
        return StepReport(name="deploy", status="skipped", message="nothing trained this run")
    outcome = deploy_model(
        config,
        db,
        model_name=trained.model_name,
        weights=Path(trained.weights_path),
        version=ctx.get("version") or "",
        imgsz=config.training.image_size,
        dry_run=ctx["dry_run"],
    )
    ctx["deploy"] = outcome
    return StepReport(
        name="deploy",
        status="executed",
        message=f"hef={outcome.hef_path} dry_run={outcome.dry_run}",
    )


__all__ = ["run_pipeline", "next_build_version", "StepReport", "PIPELINE"]