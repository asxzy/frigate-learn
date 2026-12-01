"""``frigate-learn`` command line interface.

Implemented commands (P1):

    frigate-learn db init|migrate|stats|migrations   manage the SQLite DB
    frigate-learn collect ...                         collect from Frigate
    frigate-learn status                              pipeline overview
    frigate-learn web [--host --port]                 run the local webapp dashboard
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import click

from . import __version__
from .collection.collector import Collector, CollectSummary
from .config import AppConfig, load_config
from .db import Database
from .logutil import JobLogTailHandler, configure_logging, get_logger, info
from .times import parse_time_arg

logger = get_logger("frigate_learn.cli")


def _load_config(ctx: click.Context) -> AppConfig:
    config_path = ctx.obj.get("config") if ctx.obj else None
    return load_config(config_path)


def _setup(verbose: bool) -> None:
    configure_logging(verbose=verbose)


def _db(config: AppConfig) -> Database:
    return Database(config.database_path(), migrations_dir=config.migrations_dir())


@click.group()
@click.version_option(__version__, prog_name="frigate-learn")
@click.option("--config", "config_path", type=click.Path(dir_okay=False),
              default=None, help="Path to YAML config (default: config.yaml or FRIGATE_LEARN_CONFIG).")
@click.option("-v", "--verbose", is_flag=True, help="Verbose (debug) logging.")
@click.pass_context
def cli(ctx: click.Context, config_path: str | None, verbose: bool) -> None:
    """Active-learning / auto-training pipeline for Frigate NVR."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = config_path
    _setup(verbose)


# --- database --------------------------------------------------------------


@cli.group()
def db() -> None:
    """Database management."""


@db.command("init")
@click.pass_context
def db_init(ctx: click.Context) -> None:
    """Create the database and apply all migrations."""
    config = _load_config(ctx)
    database = _db(config)
    applied = database.init()
    if applied is not None:  # init() applies pending
        pass
    click.echo(f"Database ready: {database.path}")
    click.echo(f"Schema version: {database.schema_version()}")
    remaining = database.pending_migrations()
    if remaining:
        click.echo(f"Pending migrations: {[f.name for f in remaining]}")


@db.command("migrate")
@click.pass_context
def db_migrate(ctx: click.Context) -> None:
    """Apply pending migrations."""
    config = _load_config(ctx)
    database = _db(config)
    applied = database.migrate()
    if applied:
        click.echo("Applied:")
        for name in applied:
            click.echo(f"  {name}")
    else:
        click.echo("No pending migrations.")
    click.echo(f"Schema version: {database.schema_version()}")


@db.command("migrations")
@click.pass_context
def db_migrations(ctx: click.Context) -> None:
    """List applied and pending migrations."""
    config = _load_config(ctx)
    database = _db(config)
    click.echo("Migrations:")
    for name in database.applied_migrations():
        click.echo(f"  [applied]  {name}")
    for path in database.pending_migrations():
        click.echo(f"  [pending]  {path.name}")


@db.command("stats")
@click.pass_context
def db_stats(ctx: click.Context) -> None:
    """Show database statistics."""
    config = _load_config(ctx)
    database = _db(config)
    database.migrate()
    from sqlalchemy import func, text

    with database.session() as session:
        total = session.execute(text("SELECT COUNT(*) FROM samples")).scalar()
        annotated = session.execute(
            text("SELECT COUNT(*) FROM annotations WHERE verified = 0")
        ).scalar()
        failures = session.execute(text("SELECT COUNT(*) FROM collection_failures")).scalar()
        jobs = session.execute(text("SELECT COUNT(*) FROM jobs")).scalar()
    click.echo(f"Database:      {database.path}")
    click.echo(f"Schema:        v{database.schema_version()}")
    click.echo(f"Samples:       {total}")
    click.echo(f"Annotations:   {annotated}")
    click.echo(f"Failures:      {failures}")
    click.echo(f"Jobs:          {jobs}")
    click.echo()
    click.echo("Samples by camera:")
    with database.session() as session:
        rows = session.execute(
            text("SELECT camera, COUNT(*) FROM samples GROUP BY camera ORDER BY 2 DESC LIMIT 20")
        )
        for camera, count in rows:
            click.echo(f"  {camera or '?'}: {count}")


# --- collection ------------------------------------------------------------


def _summary_lines(summary: CollectSummary) -> list[str]:
    def fmt_ts(ts: float | None) -> str:
        if ts is None:
            return "?"
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

    lines = [
        "Collecting Frigate reviews",
        f"Range: {fmt_ts(summary.range_from)} -> {fmt_ts(summary.range_to)}",
        "",
        f"Reviews found: {summary.reviews_found:,}",
        f"Reviews selected: {summary.reviews_selected:,}",
        f"Events found: {summary.events_found:,}",
        f"New samples: {summary.new_samples:,}",
        f"Duplicates: {summary.duplicate_samples:,}",
        f"Failures: {summary.failures:,}",
    ]
    if summary.merged_events:
        lines.append(f"Merged: {summary.merged_events:,}")
    if summary.skipped_no_box:
        lines.append(f"No-box skipped: {summary.skipped_no_box:,}")
    if summary.error:
        lines.append(f"Error: {summary.error}")
    lines.append("")
    lines.append(f"Done in {summary.duration_seconds:.1f}s.")
    return lines


@cli.command()
@click.option("--from", "from_arg", default=None, help="Start time: '7 days ago', '2026-09-01', ISO, ...")
@click.option("--to", default=None, help="End time (default: now).")
@click.option("--days", type=int, default=None, help="Collect the last N days (alternative to --from).")
@click.option("--camera", "cameras", multiple=True, help="Camera name (repeatable).")
@click.option("--label", "labels", multiple=True, help="Label (repeatable).")
@click.option("--severity", "severities", multiple=True,
              type=click.Choice(["alert", "detection"]), help="Severity (repeatable).")
@click.option("--limit", type=int, default=None, help="Max reviews to process.")
@click.option("--concurrency", type=int, default=None, help="Parallel downloads (default: config).")
@click.option("--no-region-crop", "no_region_crop", is_flag=True, default=False,
              help="Collect full-frame clean snapshots instead of region crops.")
@click.option("--refresh-images", "refresh_images", is_flag=True, default=False,
              help="Re-collect already-stored events under current settings (replaces prior samples).")
@click.pass_context
def collect(
    ctx: click.Context,
    from_arg: str | None,
    to: str | None,
    days: int | None,
    cameras: tuple[str, ...],
    labels: tuple[str, ...],
    severities: tuple[str, ...],
    limit: int | None,
    concurrency: int | None,
    no_region_crop: bool,
    refresh_images: bool,
) -> None:
    """Collect review/event data from Frigate into the local dataset."""
    config = _load_config(ctx)
    if no_region_crop:
        config.collection.set_image_domain("full_frame")

    now = datetime.now(timezone.utc).timestamp()
    if from_arg is not None:
        from_ts = parse_time_arg(from_arg)
    elif days is not None:
        from_ts = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
    else:
        from_ts = now - timedelta(days=config.collection.default_days).total_seconds()
    to_ts = parse_time_arg(to) if to is not None else None
    if to_ts is not None and to_ts <= from_ts:
        raise click.ClickException("--to must be after --from")

    database = _db(config)
    collector = Collector(config, database)
    severity = list(severities) if severities else None

    job_id = str(uuid.uuid4())
    db_path = str(config.database_path())
    run_logger = get_logger("frigate_learn")
    tail_handler = JobLogTailHandler(db_path, job_id)
    run_logger.addHandler(tail_handler)
    try:
        summary = collector.collect(
            from_ts=from_ts,
            to_ts=to_ts,
            cameras=list(cameras) or None,
            labels=list(labels) or None,
            severity=severity,
            limit=limit if limit is not None else config.collection.max_reviews,
            concurrency=concurrency,
            progress=info,
            refresh=refresh_images,
            job_id=job_id,
        )
        for line in _summary_lines(summary):
            info(line)
        if summary.error:
            info("collection failed", error=summary.error)
            sys.exit(1)
    except Exception as exc:  # fatal (e.g. bad token / connection refused)
        info("collection failed", error=str(exc))
        raise click.ClickException(f"collection failed: {exc}")
    finally:
        run_logger.removeHandler(tail_handler)


# --- collect-background ----------------------------------------------------


@cli.command("collect-background")
@click.option("--from", "from_arg", default=None,
              help="Start time: '7 days ago', '2026-09-01', ISO, ...")
@click.option("--to", default=None, help="End time (default: now).")
@click.option("--days", type=int, default=None,
              help="Look back N days (default: collection.background.days).")
@click.option("--camera", "cameras", multiple=True,
              help="Camera (default: collection.background.cameras, else all).")
@click.option("--label", "labels", multiple=True,
              help="Label whose events provide the frames (default: collection.background.classes).")
@click.option("--limit", type=int, default=None, help="Max events to pull frames from.")
@click.option("--side", type=int, default=None, help="Force the tile side in pixels.")
@click.option("--snapshot/--no-snapshot", "snapshot", default=None,
              help="Also sample quiet moments from the cameras' recordings (default: "
                   "collection.background.snapshot).")
@click.option("--snapshot-seconds", type=float, default=None,
              help="How long to sample the live feed (default: "
                   "collection.background.snapshot_seconds).")
@click.option("--snapshot-interval", type=float, default=None,
              help="Seconds between live samples (default: "
                   "collection.background.snapshot_interval).")
@click.option("--quiet-seconds", type=float, default=None,
              help="Skip a camera with an event inside this window (default: "
                   "collection.background.quiet_seconds).")
@click.option("--live-only", is_flag=True,
              help="Skip the event-frame pass; sample the recordings only.")
@click.pass_context
def collect_background(
    ctx: click.Context,
    from_arg: str | None,
    to: str | None,
    days: int | None,
    cameras: tuple[str, ...],
    labels: tuple[str, ...],
    limit: int | None,
    side: int | None,
    snapshot: bool | None,
    snapshot_seconds: float | None,
    snapshot_interval: float | None,
    quiet_seconds: float | None,
    live_only: bool,
) -> None:
    """Mine object-free, detector-shaped background tiles from camera frames.

    The audit can only turn a detector *hit* into a hard negative, so a camera
    whose plain background triggers a confident class keeps producing that
    class out of nowhere. This mines the other half of the evidence: tiles of
    those same cameras that contain nothing, which the dataset build then
    writes as train-only empty-label images.

    Event frames cover every camera that has events, but an event frame is by
    definition a frame with an object in it: a close-up camera whose detections
    span the frame has no empty region left to cut. --snapshot adds the second
    source, the camera's recording at a moment when its event log is empty.
    """
    from .collection.background import BackgroundMiner

    config = _load_config(ctx)
    settings = config.collection.background
    if days is not None:
        settings.days = days
    if cameras:
        settings.cameras = list(cameras)
    if labels:
        settings.classes = list(labels)
    if side is not None:
        settings.side = side
    if snapshot is not None:
        settings.snapshot = snapshot
    if snapshot_seconds is not None:
        settings.snapshot_seconds = snapshot_seconds
    if snapshot_interval is not None:
        settings.snapshot_interval = snapshot_interval
    if quiet_seconds is not None:
        settings.quiet_seconds = quiet_seconds
    if not settings.enabled:
        settings.enabled = True

    now = datetime.now(timezone.utc).timestamp()
    if from_arg is not None:
        from_ts = parse_time_arg(from_arg)
    else:
        from_ts = now - timedelta(days=settings.days).total_seconds()
    to_ts = parse_time_arg(to) if to is not None else None
    if to_ts is not None and to_ts <= from_ts:
        raise click.ClickException("--to must be after --from")

    database = _db(config)
    miner = BackgroundMiner(config, database)
    if live_only:
        settings.snapshot = True
        summary = miner.mine_live(cameras=list(cameras) or None, progress=info)
    else:
        summary = miner.mine(from_ts=from_ts, to_ts=to_ts, limit=limit, progress=info)
    click.echo(
        f"frames={summary.frames} tiles={summary.tiles} stored={summary.stored} "
        f"skipped_overlap={summary.skipped_overlap} dup={summary.skipped_dup} "
        f"cap={summary.skipped_cap} small={summary.skipped_small_frame} "
        f"busy={summary.skipped_busy} fail={summary.failures}"
    )
    for camera, count in sorted(summary.per_camera.items()):
        click.echo(f"  {camera:<24} {count}")
    root = config.background_dir()
    click.echo(f"Background set: {root} (mined.jsonl, {summary.stored} new tiles)")
    if summary.error:
        raise click.ClickException(f"background mining failed: {summary.error}")


# --- status ----------------------------------------------------------------


@cli.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Overview of collected data and recent jobs."""
    config = _load_config(ctx)
    database = _db(config)
    database.migrate()
    from sqlalchemy import text

    click.echo(f"Database: {database.path}")
    click.echo(f"Schema:   v{database.schema_version()}")
    with database.session() as session:
        total = session.execute(text("SELECT COUNT(*) FROM samples")).scalar()
        by_status = session.execute(
            text("SELECT status, COUNT(*) FROM samples GROUP BY status ORDER BY 2 DESC")
        ).all()
        failures = session.execute(text("SELECT COUNT(*) FROM collection_failures")).scalar()
        jobs = session.execute(
            text(
                "SELECT id, type, status, started_at, finished_at, error FROM jobs "
                "ORDER BY started_at DESC LIMIT 10"
            )
        ).all()
    click.echo(f"Samples:  {total} (failures recorded: {failures})")
    for status_, count in by_status:
        click.echo(f"  {status_ or '?'}: {count}")
    from .evaluation.gate import deployed_model

    live = deployed_model(database)
    if live is None:
        click.echo("Deployed: (none recorded — `frigate-learn mark-deployed <model>`)")
    else:
        click.echo(
            f"Deployed: {live['model_name']} ({live['version']}) "
            f"since {live['deployed_at']}"
        )
    click.echo()
    click.echo("Recent jobs:")
    for job in jobs:
        job_id, jtype, jstatus, started, finished, err = job
        marker = "ok " if jstatus == "finished" else ("ERR" if jstatus == "failed" else "RUN")
        click.echo(f"  [{marker}] {jtype} {job_id[:8]} {started or ''}"
                   + (f" error={err[:60]}" if err else ""))
    if not jobs:
        click.echo("  (none yet — run `frigate-learn collect`)")


# --- inspection ------------------------------------------------------------


@cli.command()
@click.option("--html", "html_path", type=click.Path(dir_okay=True, file_okay=False),
              default=None, help="Write a static HTML report into this directory.")
@click.option("--days", type=int, default=None, help="Only samples newer than N days.")
@click.option("--camera", "cameras", multiple=True, help="Camera (repeatable).")
@click.option("--label", "labels", multiple=True, help="Label (repeatable).")
@click.pass_context
def inspect(
    ctx: click.Context,
    html_path: str | None,
    days: int | None,
    cameras: tuple[str, ...],
    labels: tuple[str, ...],
) -> None:
    """Inspect the collected dataset (terminal or static HTML report)."""
    from .inspect.report import collect_records, render_html_report

    config = _load_config(ctx)
    database = _db(config)
    database.migrate()

    records = collect_records(
        config, database,
        cameras=list(cameras) or None,
        days=days,
        labels=list(labels) or None,
    )
    if html_path:
        from .inspect.report import ReportSummary

        summary: ReportSummary = render_html_report(records, html_path)
        click.echo(f"Report written: {summary.out_dir / 'index.html'}")
        click.echo(f"Frames: {summary.total} | cameras: {', '.join(summary.cameras)}")
        click.echo("Open it in a browser to review the collected detections.")
        return

    if not records:
        click.echo("No matching samples. Run `frigate-learn collect` first.")
        return
    for rec in records[:50]:
        ts = datetime.fromtimestamp(rec.timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        score = rec.score if rec.score is not None else 0.0
        click.echo(
            f"{rec.sample_id[:8]}  {rec.camera:<14} {rec.label or '?':<12} "
            f"({score:.2f})  {ts}"
        )
    if len(records) > 50:
        click.echo(f"... and {len(records) - 50} more (use --html for the full gallery).")


# --- dataset management ----------------------------------------------------


@cli.group()
def dataset() -> None:
    """Build and list frozen training dataset versions."""


@dataset.command("build")
@click.argument("version")
@click.option("--camera", "cameras", multiple=True)
@click.option("--label", "labels", multiple=True)
@click.option("--include-unverified", is_flag=True, help="Also write samples labeled only by Frigate (default: verified-only).")
@click.option("--include-unaudited", is_flag=True, help="Also write samples without/with a DROP audit decision (default: audited KEEP samples only).")
@click.option("--no-hard-negatives", is_flag=True, help="Suppress VLM-confirmed false-positive crops (default: train-only empty-label images when audited-only).")
@click.option("--no-background-negatives", is_flag=True, help="Suppress mined background tiles and Frigate-marked false-positive events (default: train-only empty-label images, capped by --background-ratio).")
@click.option("--background-ratio", type=float, default=None, help="Background negatives as a fraction of emitted positives (default: dataset.background_ratio).")
@click.option("--no-padding-negatives", is_flag=True, help="Suppress padded detector-domain canvases (default: train-only empty-label images, capped by --padding-ratio).")
@click.option("--padding-ratio", type=float, default=None, help="Padding negatives as a fraction of emitted positives (default: dataset.padding_ratio).")
@click.option("--max-per-class", type=int, default=None)
@click.option("--max-images", type=int, default=None, help="Stop after N emitted images (deterministic first-N of the sorted rows).")
@click.option("--seed", default=None)
@click.option(
    "--since",
    default=None,
    help="ISO created_at floor for samples to include (e.g. 2026-09-14T00:00:00+00:00).",
)
@click.option("--overwrite", is_flag=True)
@click.pass_context
def dataset_build(
    ctx: click.Context,
    version: str,
    cameras: tuple[str, ...],
    labels: tuple[str, ...],
    include_unverified: bool,
    include_unaudited: bool,
    no_hard_negatives: bool,
    no_background_negatives: bool,
    background_ratio: float | None,
    no_padding_negatives: bool,
    padding_ratio: float | None,
    max_per_class: int | None,
    max_images: int | None,
    seed: str | None,
    since: str | None,
    overwrite: bool,
) -> None:
    """Build dataset version VERSION (e.g. v001) from the sample pool."""
    from .dataset.builder import DatasetBuilder

    config = _load_config(ctx)
    database = _db(config)
    database.migrate()
    summary = DatasetBuilder(config, database).build(
        version,
        cameras=list(cameras) or None,
        labels=list(labels) or None,
        verified_only=not include_unverified,
        audited_only=not include_unaudited,
        hard_negatives=not no_hard_negatives,
        background_negatives=not no_background_negatives,
        background_ratio=background_ratio,
        padding_negatives=not no_padding_negatives,
        padding_ratio=padding_ratio,
        max_per_class=max_per_class,
        max_images=max_images,
        seed=seed,
        since=since,
        overwrite=overwrite,
    )
    split = ", ".join(f"{s}={c}" for s, c in summary.split_counts.items())
    click.echo(
        f"Built {version}: total={summary.total} written={summary.images_written} "
        f"hn={summary.hard_negatives} bg={summary.background_negatives} "
        f"pad={summary.padding_negatives} "
        f"verified={summary.verified} "
        f"skipped(no_box={summary.skipped_no_box} "
        f"class={summary.skipped_class} cap={summary.skipped_cap} "
        f"dup={summary.skipped_dup})"
    )
    click.echo(f"Splits: {split or 'none'}")
    click.echo(f"Root: {summary.root}")


@dataset.command("list")
@click.pass_context
def dataset_list(ctx: click.Context) -> None:
    """List built dataset versions and their build summaries."""
    import json

    config = _load_config(ctx)
    root = config.datasets_dir()
    if not root.is_dir():
        click.echo("No datasets yet.")
        return
    for entry in sorted(root.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        build_json = entry / "build.json"
        if build_json.is_file():
            payload = json.loads(build_json.read_text(encoding="utf-8"))
            s = payload.get("summary", {})
            click.echo(
                f"{entry.name}: written={s.get('images_written', 0)} "
                f"epoch={payload.get('built_at', '?')[:19]}"
            )
        else:
            click.echo(f"{entry.name}: <no build.json>")


# --- discovery / external import -------------------------------------------


@cli.command()
@click.option("--days", type=int, default=1, help="Look back N days (default 1).")
@click.option("--camera", "cameras", multiple=True)
@click.option("--motion-threshold", type=float, default=0.3)
@click.option("--closing-gap", type=float, default=60.0,
              help="Seconds between motion buckets that still count as one window.")
@click.option("--store", is_flag=True, help="Persist windows to SQLite.")
@click.pass_context
def discover(
    ctx: click.Context,
    days: int,
    cameras: tuple[str, ...],
    motion_threshold: float,
    closing_gap: float,
    store: bool,
) -> None:
    """Find motion buckets never seen by detection (potential missed objects)."""
    from .collection.discover import find_motion_windows, store_windows
    from .frigate.client import FrigateClient

    config = _load_config(ctx)
    database = _db(config)
    database.migrate()
    client = FrigateClient(
        base_url=config.frigate.base_url,
        token=config.frigate.token,
        timeout_seconds=config.frigate.timeout_seconds,
    )
    now = datetime.now(timezone.utc).timestamp()
    windows = find_motion_windows(
        client, config, database,
        after=now - days * 86400.0,
        before=now,
        cameras=list(cameras) or None,
        motion_threshold=motion_threshold,
        closing_gap=closing_gap,
    )
    missed = [w for w in windows if not w.covered]
    click.echo(f"Motion windows: {len(windows)} (uncovered potential misses: {len(missed)})")
    for w in missed[:50]:
        ts = datetime.fromtimestamp(w.start, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        click.echo(f"  {w.camera:<14} {ts} peak={w.peak_motion:.2f} buckets={w.buckets}")
    if store and missed:
        stored = store_windows(database, missed)
        click.echo(f"Stored {stored} discovery window(s).")
    elif store:
        click.echo("Nothing to store.")


@cli.command("import-coco")
@click.argument("annotations_json", type=click.Path(exists=True, dir_okay=False))
@click.argument("images_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--camera", required=True, help="Store images under this camera key.")
@click.option("--class-map", "class_map", multiple=True, default=None,
              help="COCO category=configclass (repeatable).")
@click.pass_context
def import_coco_cmd(
    ctx: click.Context,
    annotations_json: str,
    images_dir: str,
    camera: str,
    class_map: tuple[str, ...],
) -> None:
    """Import a COCO annotations JSON + image folder as external samples."""
    from .collection.external import import_coco

    config = _load_config(ctx)
    database = _db(config)
    database.migrate()
    mapping: dict[str, str] = {}
    for item in class_map:
        if "=" in item:
            k, _, v = item.partition("=")
            mapping[k.strip()] = v.strip()
    summary = import_coco(
        config, database, annotations_json, images_dir,
        camera=camera, class_map=mapping or None,
    )
    click.echo(
        f"images={summary.images} objects={summary.objects} "
        f"written={summary.samples_written} "
        f"skipped(missing={summary.skipped_missing} unmapped={summary.skipped_unmapped})"
    )


# --- training / evaluation --------------------------------------------------


def _require_ml() -> None:
    try:
        import ultralytics  # noqa: F401 (probe)
    except ImportError:
        raise click.ClickException(
            "ultralytics/torch not installed here. On the training machine run: "
            "pip install -e '.[ml]'"
        )


@cli.command()
@click.option("--candidate", "candidates", multiple=True,
              help="Candidate to benchmark (default: config evaluation.candidates).")
@click.option("--golden-version", default=None, help="Golden dataset version.")
@click.option("--limit", type=int, default=None, help="Cap the number of golden examples.")
@click.option("--confidence", type=float, default=None,
              help="Detector confidence floor (default: config evaluation.confidence).")
@click.option("--background", "background_set", default=None,
              help="Also score this object-free background set (default: config evaluation.background_set).")
@click.option("--no-background", "no_background", is_flag=True,
              help="Skip the background pass even when evaluation.background_set is set.")
@click.option("--background-conf-floor", type=float, default=None,
              help="Confidence floor for the background pass (default: config).")
@click.option("--background-recall-budget", type=float, default=None,
              help="Max recall a recommended per-class min_confidence may cost (default: config).")
@click.option("--dry-run", is_flag=True, help="Dry-run: write results without loading models.")
@click.pass_context
def benchmark(
    ctx: click.Context,
    candidates: tuple[str, ...],
    golden_version: str | None,
    limit: int | None,
    confidence: float | None,
    background_set: str | None,
    no_background: bool,
    background_conf_floor: float | None,
    background_recall_budget: float | None,
    dry_run: bool,
) -> None:
    """Benchmark candidates on the golden dataset; write benchmark-results.json."""
    from .evaluation.backends import UltralyticsBackend
    from .evaluation.benchmark import (
        BenchmarkConfig,
        benchmark_candidate,
        golden_to_examples,
        latest_trained_run,
        results_to_json,
        weights_for,
    )
    from .evaluation.golden import GoldenDataset

    config = _load_config(ctx)
    golden = GoldenDataset.load(
        config.golden_dir() / (golden_version or config.evaluation.golden_dataset)
    )
    conf = config.evaluation.confidence if confidence is None else confidence
    examples = golden_to_examples(golden, config.classes, limit=limit)
    if not examples:
        raise click.ClickException(f"golden {golden.root} has no usable examples")
    names = list(candidates) or config.evaluation.candidates

    results = []
    for name in names:
        try:
            weights = weights_for(name, config)
        except KeyError as exc:
            raise click.ClickException(
                f"{exc.args[0]}; a trained run is benchmarked automatically, "
                f"so it does not need to be passed here"
            ) from exc
        if dry_run:
            result = benchmark_candidate(
                _DryBackend(name),
                examples, version=golden.root.name, kind="golden",
                config=BenchmarkConfig(classes=list(config.classes), confidence=conf),
            )
            result.metrics.latency_ms = 0.0
            results.append(result)
            continue
        _require_ml()
        backend = UltralyticsBackend(
            weights,
            imgsz=config.training.image_size,
            device=config.training.device,
            name=name,
        )
        results.append(
            benchmark_candidate(
                backend, examples, version=golden.root.name, kind="golden",
                config=BenchmarkConfig(classes=list(config.classes), confidence=conf),
            )
        )
    if not dry_run:
        trained = latest_trained_run(config)
        if trained is not None and not any(r.name == trained[0] for r in results):
            run_name, weights = trained
            _require_ml()
            backend = UltralyticsBackend(
                str(weights),
                imgsz=config.training.image_size,
                device=config.training.device,
                name=run_name,
            )
            results.append(
                benchmark_candidate(
                    backend,
                    examples,
                    version=golden.root.name,
                    kind="golden",
                    config=BenchmarkConfig(classes=list(config.classes), confidence=conf),
                )
            )
    out_path = config.resolve(config.data.root, "benchmark-results.json")
    results_to_json(results, out_path)
    for r in results:
        marker = "dry-run" if dry_run else "eval"
        latency = r.latency_ms if r.latency_ms is not None else 0.0
        click.echo(
            f"[{marker}] {r.name:<10} mAP50={r.map50:.3f} recall={r.recall:.3f} "
            f"latency={latency:.1f}ms"
        )
    click.echo(f"Wrote {out_path}")
    if not no_background:
        _background_benchmark(
            config,
            set_name=background_set,
            names=[r.name for r in results],
            conf_floor=(
                config.evaluation.background_conf_floor
                if background_conf_floor is None
                else background_conf_floor
            ),
            recall_budget=(
                config.evaluation.background_recall_budget
                if background_recall_budget is None
                else background_recall_budget
            ),
            golden=golden,
        )
    _degenerate_benchmark(
        config,
        names=[r.name for r in results],
        conf_floor=config.evaluation.background_conf_floor,
    )


def _degenerate_benchmark(config, *, names, conf_floor):
    """Score the degenerate probes: inputs that provably contain no object.

    Kept separate from the background pass because it exercises a different
    regime. The background set is mined through the snapshot path, which clips at
    the frame edge and never pads, so it structurally cannot contain the black
    out-of-frame padding Frigate's detector is fed whenever a region does not fit
    inside the frame. Pure black and object-free tiles pasted into a real
    oversized region can, and a model that fires on them has a defect no golden
    or background number will show.
    """
    from .evaluation.backends import UltralyticsBackend
    from .evaluation.benchmark import weights_for
    from .evaluation.degenerate import (
        build_probe_set,
        evaluate_degenerate,
        probe_tiles,
    )
    from .evaluation.degenerate import (
        results_to_json as degenerate_to_json,
    )

    size = config.training.image_size
    root = config.resolve(config.data.root, "degenerate")
    probes, probe_set = build_probe_set(
        root, size, probe_tiles(config.background_set_dir())
    )

    _require_ml()
    metrics = []
    for name in names:
        try:
            weights = weights_for(name, config)
        except KeyError as exc:
            raise click.ClickException(str(exc)) from exc
        backend = UltralyticsBackend(
            weights,
            imgsz=size,
            device=config.training.device,
            name=name,
        )
        metrics.append(
            evaluate_degenerate(
                backend, probes, conf_floor=conf_floor, probe_set=probe_set
            )
        )
    out_path = config.resolve(config.data.root, "degenerate-results.json")
    degenerate_to_json(metrics, out_path)
    for m in metrics:
        verdict = "clean" if m.total_detections == 0 else "FIRES"
        click.echo(
            f"[degenerate] {m.name:<10} detections={m.total_detections} "
            f"probes={m.images} set={m.probe_set_id} {verdict}"
        )
        for probe, counts in m.offending().items():
            detail = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            click.echo(f"    {probe}: {detail}")
    click.echo(f"Wrote {out_path}")


def _background_benchmark(config, *, set_name, names, conf_floor, recall_budget, golden):
    """Score the object-free background set and report per-class advice.

    The golden labels are what make the per-class ``min_confidence`` advice
    trustworthy: a threshold is only worth recommending if it costs no real
    detections, and only the golden set knows what the real detections are.
    """
    from .evaluation.backends import UltralyticsBackend
    from .evaluation.background import (
        BackgroundSet,
        evaluate_background,
    )
    from .evaluation.background import results_to_json as background_to_json
    from .evaluation.benchmark import weights_for

    if set_name is None:
        root = config.background_set_dir()
    else:
        root = config.resolve(config.data.root, set_name)
    if root is None or not root.is_dir():
        click.echo(f"background set not found: {root}")
        return
    bg_set = BackgroundSet.load(root)
    if not len(bg_set):
        click.echo(f"background set empty: {root}")
        return
    _require_ml()
    metrics = []
    for name in names:
        try:
            weights = weights_for(name, config)
        except KeyError as exc:
            raise click.ClickException(str(exc)) from exc
        backend = UltralyticsBackend(
            weights,
            imgsz=config.training.image_size,
            device=config.training.device,
            name=name,
        )
        metrics.append(
            evaluate_background(
                backend,
                bg_set,
                conf_floor=conf_floor,
                golden=golden,
                classes=list(config.classes),
                recall_budget=recall_budget,
            )
        )
    out_path = config.resolve(config.data.root, "background-results.json")
    background_to_json(metrics, out_path)
    for m in metrics:
        click.echo(
            f"[background] {m.name:<10} fp/image={m.fp_per_image:.4f} "
            f"images={m.images} classes={','.join(sorted(m.per_class)) or 'none'}"
        )
        for label, advice in sorted(m.thresholds.items()):
            click.echo(f"    {label:<10} {advice.describe(recall_budget)}")
    click.echo(f"Wrote {out_path}")


class _DryBackend:
    """Returns no predictions (dry-run benchmark placeholder)."""

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def predict(self, image_path, confidence=0.25):  # noqa: ARG001
        return []


@cli.command()
@click.argument("model")
@click.argument("dataset_version")
@click.option("--epochs", type=int, default=None)
@click.option("--imgsz", type=int, default=None)
@click.option("--batch", type=int, default=None)
@click.option(
    "--device",
    default=None,
    help="Training device: auto (default), mps, cuda, cuda:0, cpu. "
         "'auto' picks the best accelerator present (cuda, then mps, then cpu).",
)
@click.option(
    "--mps",
    is_flag=True,
    default=False,
    help="Train on Apple Metal (MPS); warns and falls back if unavailable.",
)
@click.option("--freeze", type=int, default=None)
@click.option("--dry-run", "dry_run", flag_value=True, default=True, help="Dry-run (default).")
@click.option("--real", "dry_run", flag_value=False, help="Actually train (needs ultralytics).")
@click.option("--low-resource", is_flag=True, default=False,
              help="Limit torch threads and dataloader workers to keep the machine responsive.")
@click.pass_context
def train(
    ctx: click.Context,
    model: str,
    dataset_version: str,
    epochs: int | None,
    imgsz: int | None,
    batch: int | None,
    device: str | None,
    mps: bool,
    freeze: int | None,
    dry_run: bool,
    low_resource: bool,
) -> None:
    """Train MODEL on a built DATASET_VERSION (e.g. yolov8n v001)."""
    from .training.trainer import Trainer

    if mps and device:
        raise click.UsageError("--mps and --device are mutually exclusive; use one or the other")
    if mps:
        device = "mps"
    config = _load_config(ctx)
    if not dry_run:
        _require_ml()
    database = _db(config)
    database.migrate()
    result = Trainer(config, database).train(
        model, dataset_version,
        epochs=epochs, imgsz=imgsz, batch=batch, device=device, freeze=freeze,
        dry_run=dry_run, low_resource=low_resource,
    )
    click.echo(f"model={result.model_name} version={result.dataset_version}")
    click.echo(f"out={result.output_dir}")
    click.echo(
        f"weights={result.weights_path}"
        if result.weights_path
        else f"dry-run (no weights; install '.[ml]' to train)"
    )


@cli.command()
@click.option("--results", "results_path", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option(
    "--baseline",
    default=None,
    help="Baseline candidate name for deltas (default: deployment.baseline).",
)
@click.pass_context
def gate(ctx: click.Context, results_path: str | None, baseline: str | None) -> None:
    """Evaluate benchmark results against the deployment envelope; record verdicts."""
    from .evaluation.benchmark import results_from_json
    from .evaluation.degenerate import current_probe_set_id
    from .evaluation.gate import evaluate_gate, record_deployment
    from .run import (
        _load_background,
        _load_degenerate,
        inherited_background,
        inherited_degenerate,
    )

    config = _load_config(ctx)
    if baseline is None:
        baseline = config.deployment.baseline
    database = _db(config)
    database.migrate()
    path = results_path or str(config.resolve(config.data.root, "benchmark-results.json"))
    results = results_from_json(Path(path))
    if not results:
        raise click.ClickException(f"no results in {path}")
    baseline_result = next((r for r in results if r.name == baseline), None)
    probe_set = current_probe_set_id(config.background_set_dir())
    for r in results:
        ref = baseline_result if r.name != baseline else None
        background = _load_background(config, {}, r.name)
        degenerate = _load_degenerate(config, {}, r.name)
        res = evaluate_gate(
            r,
            config.deployment,
            ref,
            background=background,
            degenerate=degenerate,
            expected_probe_set=probe_set,
            class_floors=config.hailo.class_min_confidence,
            inherited_background=inherited_background(config, r.name),
            inherited_degenerate=inherited_degenerate(config, r.name),
            recall_budget=config.evaluation.background_recall_budget,
            default_floor=config.evaluation.frigate_min_score,
        )
        record_deployment(
            config, database, r, res, version=r.version,
            background=background,
            degenerate=degenerate,
            class_floors=config.hailo.class_min_confidence,
        )
        click.echo(f"[{'PASS' if res.passed else 'FAIL'}] {r.name}" + ("  (baseline)" if r.name == baseline else ""))
        for reason in res.reasons:
            click.echo(f"    - {reason}")


@cli.command("mark-deployed")
@click.argument("model")
@click.option("--version", default="", help="Restrict to this version (default: latest passing row).")
@click.pass_context
def mark_deployed_cmd(ctx: click.Context, model: str, version: str) -> None:
    """Record MODEL as the detector currently running on the box.

    The gate ledger stores what a candidate scored; this records the operator's
    decision that it is live, which is the only way the database can answer
    "which model is deployed" later. Only a row that passed the gate can be
    marked, and marking one clears the previous deployment.
    """
    from .evaluation.gate import latest_artifact, latest_deployment, mark_deployed

    config = _load_config(ctx)
    database = _db(config)
    database.migrate()
    row = latest_artifact(database, model) or latest_deployment(database, model)
    if row is None:
        raise click.ClickException(
            f"no gate verdict recorded for {model!r}: run `frigate-learn gate` first"
        )
    if version and row["version"] != version:
        raise click.ClickException(
            f"latest recorded verdict for {model!r} is version {row['version']!r}, "
            f"not {version!r}"
        )
    try:
        marked = mark_deployed(database, row["id"])
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"marked deployed: {marked['model_name']} ({marked['version']}) "
        f"at {marked['deployed_at']}"
    )


@cli.command("mark-false-positive")
@click.argument("event_id")
@click.option("--camera", default=None, help="Camera the event came from (recorded, not required).")
@click.option("--label", default=None, help="Label the detector fired (recorded, not required).")
@click.option("--notes", default=None, help="Why it was wrong (e.g. 'glass railing', 'food bowl').")
@click.pass_context
def mark_false_positive_cmd(
    ctx: click.Context,
    event_id: str,
    camera: str | None,
    label: str | None,
    notes: str | None,
) -> None:
    """Record EVENT_ID as a false positive so training learns from it.

    Frigate's own false-positive button is a Frigate+ feature -- on the free
    build the API answers "PLUS_API_KEY environment variable is not set" -- so
    the verdict is kept in this database instead. The next `collect` stores the
    event as a negative and the dataset builder emits its detector-region image
    with an empty label file.
    """
    from .collection.collector import Collector

    config = _load_config(ctx)
    database = _db(config)
    database.migrate()
    collector = Collector(config, database)
    try:
        created = collector.mark_false_positive(
            event_id, camera=camera, label=label, notes=notes
        )
    finally:
        collector.client.close()
    if not created:
        click.echo(f"already marked: {event_id}")
        return
    click.echo(f"marked false positive: {event_id}")
    click.echo("run `frigate-learn collect --refresh-images` to store it as a negative")


# --- deploy -----------------------------------------------------------------

@cli.command()
@click.argument("model")
@click.argument("weights", type=click.Path(exists=True))
@click.option("--version", default="")
@click.option("--imgsz", type=int, default=None)
@click.option("--out-dir", type=click.Path(file_okay=False), default=None)
@click.option("--calib", "calib_dir", type=click.Path(exists=True, file_okay=False), default=None,
              help="Directory of camera frames for Hailo quantization (default: hailo.calib_images).")
@click.option("--hw-arch", type=click.Choice(["hailo8", "hailo8l", "hailo8r"], case_sensitive=False), default=None,
              help="Hailo architecture (default: hailo.hw_arch, hailo8 for the Frigate box).")
@click.option("--docker-image", default=None,
              help="DFC docker image for macOS hosts (default: hailo.docker_image).")
@click.option("--calib-samples", type=int, default=None,
              help="Calibration frames to fold into the .npy set (default: hailo.calib_samples).")
@click.option("--dry-run", "dry_run", flag_value=True, default=True, help="Placeholder artifacts (default).")
@click.option("--real", "dry_run", flag_value=False, help="Run the Hailo/ONNX export on this host.")
@click.pass_context
def deploy(
    ctx: click.Context,
    model: str,
    weights: str,
    version: str,
    imgsz: int | None,
    out_dir: str | None,
    calib_dir: str | None,
    hw_arch: str | None,
    docker_image: str | None,
    calib_samples: int | None,
    dry_run: bool,
) -> None:
    """Export a trained model to a deployable Hailo/Frigate artifact."""
    from .deploy.hailo import deploy as deploy_model

    config = _load_config(ctx)
    database = _db(config)
    database.migrate()
    outcome = deploy_model(
        config, database,
        model_name=model,
        weights=Path(weights),
        version=version,
        imgsz=imgsz or config.training.image_size,
        dry_run=dry_run,
        out_dir=Path(out_dir) if out_dir else None,
        calib_dir=Path(calib_dir) if calib_dir else None,
        hw_arch=hw_arch,
        docker_image=docker_image,
        calib_samples=calib_samples,
    )
    click.echo(f"onnx={outcome.onnx_path}")
    click.echo(f"hef={outcome.hef_path}")
    click.echo(f"hw_arch={outcome.hw_arch}")
    click.echo(f"manifest={outcome.manifest_path}")
    click.echo()
    click.echo(outcome.config_snippet)


# --- run --------------------------------------------------------------------


@cli.command()
@click.option("--steps", "steps", multiple=True, help="Pipeline stage(s) to run (repeatable).")
@click.option("--until", default=None, help="Run stages up to and including this one.")
@click.option("--dry-run", is_flag=True, help="Dry-run: placeholders wherever real ML/hardware is needed.")
@click.option("--real", "no_dry_run", is_flag=True, help="Turn off dry-run default.")
@click.option("--keep-going", is_flag=True, help="Continue past a failed stage.")
@click.option("--days", type=int, default=None, help="Look back N days for collection.")
@click.option(
    "--device",
    default=None,
    help="Training device for the train stage: auto (default), mps, cuda, cuda:0, cpu.",
)
@click.pass_context
def run(
    ctx: click.Context,
    steps: tuple[str, ...],
    until: str | None,
    dry_run: bool,
    no_dry_run: bool,
    keep_going: bool,
    days: int | None,
    device: str | None,
) -> None:
    """Run the automated learning pipeline (collect → build → benchmark-before → train → benchmark → gate → deploy)."""
    from .run import PIPELINE, run_pipeline

    config = _load_config(ctx)
    database = _db(config)
    selected: list[str] | None = list(steps) or None
    if selected:
        unknown = [s for s in selected if s not in PIPELINE]
        if unknown:
            raise click.ClickException(f"unknown stage(s): {', '.join(unknown)}; choose from {', '.join(PIPELINE)}")
    dry = dry_run and not no_dry_run
    reports = run_pipeline(
        config, database, steps=selected, until=until, dry_run=dry,
        keep_going=keep_going, days=days, device=device,
    )
    for report in reports:
        marker = {"executed": "ok ", "skipped": "-- ", "failed": "ERR"}[report.status]
        click.echo(f"[{marker}] {report.name:<10} {report.message}")
    if any(r.status == "failed" for r in reports):
        sys.exit(1)


# --- webapp -----------------------------------------------------------------


@cli.command()
@click.option("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
@click.option("--port", type=int, default=8080, help="Port to listen on (default: 8080).")
def web(host: str, port: int) -> None:
    """Run the local webapp dashboard."""
    import uvicorn

    from .webapp.app import create_app

    uvicorn.run(create_app(), host=host, port=port)


@cli.command(name="sam-server")
@click.option("--host", default="127.0.0.1",
              help="Bind address (default: 127.0.0.1; use 0.0.0.0 for remote clients).")
@click.option("--port", type=int, default=8001, help="Port to listen on (default: 8001).")
@click.pass_context
def sam_server(ctx: click.Context, host: str, port: int) -> None:
    """Serve the local SAM 3.1 (MLX) teacher as a remote HTTP endpoint.

    Run this on the Apple Silicon host; point small VMs at it with
    ``audit.models.sam.backend: http`` + ``base_url`` in their config, so the
    pipeline there only performs HTTP calls (see docs/audit-pipeline.md).
    """
    import uvicorn

    from .audit.server import create_sam_app

    config = _load_config(ctx)
    try:
        app = create_sam_app(config)
    except RuntimeError as exc:
        raise click.ClickException(str(exc))
    uvicorn.run(app, host=host, port=port)


# --- audit ------------------------------------------------------------------


@cli.command(name="audit-dataset", context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
@click.pass_context
@click.option("--config", "config_path", type=click.Path(dir_okay=False), default=None,
              help="Path to YAML config (default: config.yaml or FRIGATE_LEARN_CONFIG).")
def audit_dataset(ctx: click.Context, args: tuple[str, ...], config_path: str | None) -> None:
    """Alias for `frigate-learn audit run` (dataset audit + pseudo-labeling)."""
    from .audit.cli import audit_group

    parts = list(args)
    if parts and parts[0] == "run":
        parts = parts[1:]
    argv = ["run", *parts]
    if config_path:
        argv.append("--config")
        argv.append(config_path)
    audit_group.main(args=argv, standalone_mode=False)


def _register_audit() -> None:
    from .audit.cli import audit_group

    cli.add_command(audit_group)


_register_audit()


def _import_new_training():
    """Import the independent training package, which lives at the repo root.

    ``new_training`` is deliberately outside ``src/`` (decision D-001) and is not
    part of the installed distribution, so a plain ``import new_training`` only
    works when the repo root is on ``sys.path``. The candidates below cover the
    three ways this bridge is used: an editable install, a source checkout
    invoked from a subdirectory, and an installed wheel running next to the
    source tree.
    """
    import sys

    try:
        import new_training  # noqa: F401

        from new_training import train as new_train

        return new_train
    except ImportError:
        pass

    candidates = [Path.cwd(), *Path.cwd().parents]
    candidates += [Path(__file__).resolve().parents[2], *Path(__file__).resolve().parents]
    for candidate in candidates:
        if (candidate / "new_training" / "__init__.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            from new_training import train as new_train

            return new_train
    raise click.ClickException(
        "the independent trainer (new_training) was not found. It ships in the "
        "frigate-learn source tree, so run this from a checkout that contains "
        "new_training/ (see docs/new_training/MASTER_HANDOFF.md)."
    )


@cli.command("train-v2")
@click.argument("model")
@click.argument("dataset_version")
@click.option("--epochs", type=int, default=None)
@click.option("--imgsz", type=int, default=None)
@click.option("--batch", type=int, default=None)
@click.option(
    "--device",
    default=None,
    help="Training device: auto (default), mps, cuda, cuda:0, cpu.",
)
@click.option(
    "--mps",
    is_flag=True,
    default=False,
    help="Train on Apple Metal (MPS); warns and falls back if unavailable.",
)
@click.option("--freeze", type=int, default=None)
@click.option("--dry-run", "dry_run", flag_value=True, default=True, help="Dry-run (default).")
@click.option("--real", "dry_run", flag_value=False, help="Actually train (needs ultralytics).")
@click.option("--resume", "resume", default=None, type=click.Path(file_okay=False),
              help="Resume from a run directory (uses checkpoints/resume_state.pt).")
@click.option("--tag", default=None, help="Run name suffix. Default is the dataset version.")
@click.option("--evaluate", "evaluate", is_flag=True, default=False,
              help="After training, write the original-vs-student report.")
@click.option("--holdout-cameras", "holdout_cameras", default=None,
              help="Comma-separated cameras to hold out for generalization evaluation.")
@click.option("--validate-only", "validate_only", is_flag=True, default=False,
              help="Skip training; validate --weights and write a report.")
@click.option("--weights", "weights", default=None,
              help="Weights for --validate-only (default: the run's best.pt).")
@click.option("--low-resource", is_flag=True, default=False,
              help="Limit torch threads and dataloader workers to keep the machine responsive.")
@click.option("--allow-untested-ultralytics", "allow_untested", is_flag=True, default=False,
              help="Proceed on an in-range but untested ultralytics version.")
@click.option("-v", "--verbose", "verbose", is_flag=True, default=False)
@click.pass_context
def train_v2(
    ctx: click.Context,
    model: str,
    dataset_version: str,
    epochs: int | None,
    imgsz: int | None,
    batch: int | None,
    device: str | None,
    mps: bool,
    freeze: int | None,
    dry_run: bool,
    resume: str | None,
    tag: str | None,
    evaluate: bool,
    holdout_cameras: str | None,
    validate_only: bool,
    weights: str | None,
    low_resource: bool,
    allow_untested: bool,
    verbose: bool,
) -> None:
    """Train MODEL on DATASET_VERSION with the independent KD + L2-SP pipeline.

    Interface-compatible with ``train`` (same arguments, same run directory, same
    ``weights/best.pt`` + ``results.csv``), but with its own epoch loop, sampler
    and resumable checkpoints. Extra knobs live in a ``new_training:`` block in
    the YAML config; existing configs work unchanged.
    """
    if mps and device:
        raise click.UsageError("--mps and --device are mutually exclusive; use one or the other")
    if mps:
        device = "mps"
    new_train = _import_new_training()
    config_path = ctx.obj.get("config") if ctx.obj else None
    argv = [model, dataset_version]
    if config_path:
        argv += ["--config", str(config_path)]
    for flag, value in (
        ("--epochs", epochs),
        ("--imgsz", imgsz),
        ("--batch", batch),
        ("--device", device),
        ("--freeze", freeze),
        ("--resume", resume),
        ("--tag", tag),
        ("--holdout-cameras", holdout_cameras),
        ("--weights", weights),
    ):
        if value is not None:
            argv += [flag, str(value)]
    if dry_run:
        argv.append("--dry-run")
    else:
        argv.append("--real")
    if evaluate:
        argv.append("--evaluate")
    if validate_only:
        argv.append("--validate-only")
    if low_resource:
        argv.append("--low-resource")
    if allow_untested:
        argv.append("--allow-untested-ultralytics")
    if verbose:
        argv.append("--verbose")
    ctx.exit(new_train.main(argv))


def main() -> None:
    cli()


if __name__ == "__main__":
    main()