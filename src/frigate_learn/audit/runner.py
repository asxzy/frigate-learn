"""Programmatic audit-pipeline entry point shared by the CLI and webapp.

Builds the dataset adapter, SAM teacher, VLM reconciler and geometry gates
from config, then executes the reconciliation pipeline. The CLI adds click
plumbing and a jobs-ledger row around it; the webapp runs it inside a
JobManager thread so the dashboard can record and stream the run like any
other job.
"""

from __future__ import annotations

from pathlib import Path

from ..config import AppConfig


class AuditRunError(Exception):
    """Raised when the audit run cannot start (missing input, bad config)."""


from .adapter import adapter_is_empty


def build_adapter(input_path: Path, assume_crop: bool | None = None):
    """Build a DatasetAdapter from the input path.

    Recognizes, in order: a SQLite database file (``data/frigate.db`` or
    ``data/frigate_learn.db``), a dataset root containing either database
    (images resolved against ``<root>/images``), and a manifest root
    (``annotations/manifest.json`` or ``manifest.json`` at the root).

    ``assume_crop`` forwards the collection mode to the DB adapter: crop-mode
    data (``collection.image_domain`` in ``CROP_DOMAINS``) stores boxes
    normalized to the stored crop, and the DB does not record that fact, so the
    adapter must be told via ``assume_crop=True`` (manifest datasets declare
    their own coordinate space and ignore it).
    """
    from .adapter import FrigateDatabaseAdapter, ManifestDatasetAdapter

    if input_path.is_file() and input_path.suffix == ".db":
        return FrigateDatabaseAdapter(input_path, assume_crop=assume_crop or False)
    for db_name in ("frigate_learn.db", "frigate.db"):
        db_file = input_path / db_name
        if db_file.is_file():
            return FrigateDatabaseAdapter(
                db_file,
                images_root=input_path / "images",
                assume_crop=assume_crop or False,
            )
    if ((input_path / "annotations" / "manifest.json").is_file()
            or (input_path / "manifest.json").is_file()):
        return ManifestDatasetAdapter(input_path)
    raise AuditRunError(
        f"No database (frigate_learn.db|frigate.db) or manifest.json found in {input_path}"
    )


def build_sam_teacher(audit):
    """Build the SAM teacher from config (local MLX or remote endpoint)."""
    if audit.sam.backend == "http":
        from .sam import HttpSamTeacher

        if not audit.sam.base_url:
            raise AuditRunError(
                "audit.models.sam.backend=http requires audit.models.sam.base_url"
                " (URL of a frigate-learn sam-server endpoint)"
            )
        return HttpSamTeacher(
            base_url=audit.sam.base_url,
            api_key=audit.sam.api_key,
            model=audit.sam.model,
            timeout_seconds=audit.sam.timeout_seconds,
            max_retries=audit.sam.max_retries,
        )
    from .sam import MlxSam3Teacher

    return MlxSam3Teacher(
        checkpoint_path=audit.sam.checkpoint or None,
        load_from_hf=audit.sam.load_from_hf,
        hf_repo=audit.sam.hf_repo,
        quantize_bits=audit.sam.quantize_bits,
        resolution=audit.sam.resolution,
        confidence_threshold=audit.sam.confidence_threshold,
        candidate_classes=list(audit.sam.candidate_classes),
    )


def build_reconciler(audit):
    """Build the blind-reading reconciler from config.

    ``audit.models.decider.enabled`` selects the on-device decider-2b-vision
    model instead of the oMLX VLM endpoint; both return the same
    ``VlmResult`` verdict shape, so the decision engine is identical.
    ``audit.models.systemone.enabled`` selects the oMLX SystemOne
    typed-decision endpoint as the primary reader, optionally keeping the
    oMLX VLM as a second opinion when a typed answer is undecided
    (``systemone.fallback``). ``audit.reader: opencode_vlm`` selects the
    opencode subagent reader instead of the oMLX VLM server.
    """
    reader = getattr(audit, "reader", "vlm")
    if reader == "opencode_vlm":
        from .opencode_vlm import build_reconciler as _build_opencode_reconciler

        cfg = audit.opencode_vlm
        return _build_opencode_reconciler(
            model=cfg.model,
            agent=cfg.agent,
            timeout_seconds=cfg.timeout_seconds,
            cwd=cfg.cwd,
        )
    if reader not in ("vlm", "systemone", "decider"):
        raise AuditRunError(
            f"unknown audit.reader {reader!r}; expected 'vlm', 'opencode_vlm', "
            "'systemone' or 'decider'"
        )
    if audit.decider.enabled:
        from .decider import DeciderReconciler

        return DeciderReconciler(
            model=audit.decider.model,
            max_side=audit.decider.max_side,
            device=audit.decider.device,
        )
    from .vlm import build_reconciler as _build_reconciler

    def _vlm():
        return _build_reconciler(
            base_url=audit.vlm.base_url,
            model=audit.vlm.model,
            api_key=audit.vlm.api_key,
            temperature=audit.vlm.temperature,
            timeout_seconds=audit.vlm.timeout_seconds,
            max_retries=audit.vlm.max_retries,
            json_mode=audit.vlm.json_mode,
        )

    if audit.systemone.enabled:
        from .systemone import FallbackReconciler, SystemOneReconciler

        primary = SystemOneReconciler(
            base_url=audit.systemone.base_url,
            model=audit.systemone.model,
            api_key=audit.systemone.api_key,
            timeout_seconds=audit.systemone.timeout_seconds,
            max_retries=audit.systemone.max_retries,
        )
        if audit.systemone.fallback == "never":
            return primary
        return FallbackReconciler(
            primary=primary,
            secondary=_vlm(),
            mode=audit.systemone.fallback,
            band_low=audit.systemone.band_low,
            band_high=audit.systemone.band_high,
        )

    return _vlm()


def build_gates(audit):
    """Build GeometryThresholds from config."""
    from .decision import GeometryThresholds

    return GeometryThresholds(
        min_mask_area=audit.geometry.min_mask_area,
        min_bbox_iou=audit.geometry.min_bbox_iou,
        mask_bbox_ratio_min=audit.geometry.mask_bbox_ratio_min,
        mask_bbox_ratio_max=audit.geometry.mask_bbox_ratio_max,
        min_mask_frigate_containment=audit.geometry.min_mask_frigate_containment,
    )


def run_audit(
    config: AppConfig,
    *,
    resume: bool = False,
    limit: int | None = None,
    class_filter: tuple[str, ...] = (),
    sam_only: bool = False,
    no_hard_negatives: bool = False,
    neg_samples: int | None = None,
) -> dict:
    """Execute the audit pipeline; returns ``AuditStats.as_dict()``."""
    audit = config.audit

    in_path = config.resolve(audit.input)
    out_path = config.resolve(audit.output)
    trn_path = config.resolve(audit.training)

    if not in_path.exists():
        raise AuditRunError(f"input path does not exist: {in_path}")

    adapter = build_adapter(in_path, assume_crop=config.collection.assume_crop)
    if adapter_is_empty(adapter):
        raise AuditRunError(
            f"no auditable objects in {in_path}: the adapter for "
            f"{type(adapter).__name__} yielded 0 samples. Check that "
            "collection.image_domain names a crop domain and that the selected "
            "annotation source actually has rows."
        )
    sam_teacher = build_sam_teacher(audit)
    reconciler = build_reconciler(audit)
    gates = build_gates(audit)

    hn_enabled = audit.hard_negatives_enabled if not no_hard_negatives else False
    neg_enabled = audit.negative_sampling_enabled
    neg_per_crop = neg_samples if neg_samples is not None else audit.samples_per_crop

    from .pipeline import AuditPipeline, PipelineOptions

    pipeline = AuditPipeline(
        adapter=adapter,
        sam_teacher=sam_teacher,
        reconciler=reconciler,
        audit_root=out_path,
        training_root=trn_path,
        pipeline_version=audit.pipeline_version,
        gates=gates,
        sam_grounding_ratio=audit.sam_grounding_ratio,
        hard_negatives_enabled=hn_enabled,
        negative_sampling_enabled=neg_enabled,
        samples_per_crop=neg_per_crop,
    )

    cfg_labels = list(audit.labels)
    effective_filter = tuple(dict.fromkeys([*class_filter, *cfg_labels]))
    options = PipelineOptions(
        limit=limit,
        classes=list(effective_filter),
        ontology=cfg_labels or None,
        sam_only=sam_only,
        resume=resume,
        max_consecutive_vlm_errors=audit.max_consecutive_vlm_errors,
        vlm_concurrency=audit.vlm_concurrency,
        per_label_limit=dict(audit.per_label_limit),
    )

    stats = pipeline.run(options)
    from .export import reconcile_exports

    reconciled = reconcile_exports(trn_path, out_path)
    result = stats.as_dict()
    result["exports_reconciled"] = reconciled
    return result


__all__ = [
    "AuditRunError",
    "build_adapter",
    "build_gates",
    "build_reconciler",
    "build_sam_teacher",
    "run_audit",
]