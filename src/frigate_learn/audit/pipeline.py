"""Per-sample audit pipeline + batch runner.

Two-stage auditor agreement protocol. For every Frigate object:

1. loads the existing crop (never crops again, never loads full frames)
2. runs SAM 3.1 (cached) to get mask, refined bbox and its class read
3. computes deterministic geometry metrics
4. renders the full-overlay reconciliation image (cached, for humans)
5. renders the reader input (crop + Frigate box only) and runs stage 1 of
   the auditor protocol (cached): does the box contain the Frigate label,
   and does it cover it? The question names the label; there is no
   candidate list, so the protocol is independent of category count.
6. when the stage-1 auditors do not all agree, runs stage 2 (cached):
   the label-free presence question — is any object present at all?
7. applies the decision engine's two-stage rule (KEEP / DROP /
   PENDING): all-agree + geometry => KEEP; confirmed empty crop =>
   DROP ``verified_false_positive`` (hard negative); anything else =>
   DROP; VLM transport failures => PENDING.
8. writes provenance + optionally exports positives / hard negatives

``--resume`` skips samples with a valid final decision; PENDING samples are
reprocessed. Caches are invalidated when image content, class, bbox, model
or pipeline version change; verdicts written by older reader schemas are
detected as stale and re-read on the next ``--resume``.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .. import logutil
from . import cache
from .adapter import DatasetAdapter
from .decision import (
    REASON_VERIFIED_FALSE_POSITIVE,
    GeometryThresholds,
    decide_sample,
    sam_agrees,
)
from .export import (
    build_provenance,
    sample_background_negative_box,
    write_classes,
    write_hard_negative,
    write_positive_sample,
)
from .geometry import compute_geometry
from .overrides import load_overrides
from .render import render_reconciliation_image, render_vlm_input_image
from .sam import SamTeacher, SamTeacherError, is_sam_available
from .types import Decision, FrigateObject, PresenceVerdict, SamResult, VlmResult
from .vlm import VisualReconciler, VlmResultError, VlmTransportError


class PipelineAbort(RuntimeError):
    """Abort the whole run (e.g. VLM server is down repeatedly)."""


@dataclass
class ObjectPlan:
    """Everything the main thread prepared for one sample's reader questions."""

    obj: Any
    sample_dir: Path
    expected_hash: str
    sam_key: str
    vlm_key: str
    crop: Any
    sam_result: Any
    geometry: Any
    error_kind: str | None
    outcome: str | None
    sam_error: Any = None


@dataclass
class ReaderAnswers:
    """Verdicts returned by the reader for one sample."""

    vlm_result: Any = None
    vlm_error: str | None = None
    presence: Any = None
    presence_error: str | None = None


@dataclass
class PipelineOptions:
    limit: int | None = None
    classes: list[str] = field(default_factory=list)
    ontology: list[str] | None = None
    sam_only: bool = False
    resume: bool = False
    max_consecutive_vlm_errors: int = 5
    vlm_concurrency: int = 1
    per_label_limit: dict[str, int] = field(default_factory=dict)
    phase_batch_size: int = 64


@dataclass
class AuditStats:
    total: int = 0
    cached_skipped: int = 0
    image_fail: int = 0
    sam_ok: int = 0
    sam_fail: int = 0
    vlm_calls: int = 0
    vlm_fail: int = 0
    vlm_transport: int = 0
    presence_checks: int = 0
    verified_false_positives: int = 0
    agreements: int = 0
    disagreements: int = 0
    accepted: int = 0
    dropped: int = 0
    pending: int = 0
    hard_negatives_written: int = 0
    by_class: dict[str, dict[str, int]] = field(default_factory=dict)

    def class_stats(self, label: str) -> dict[str, int]:
        return self.by_class.setdefault(
            label,
            {"processed": 0, "accepted": 0, "dropped": 0, "pending": 0, "sam_fail": 0, "vlm_fail": 0},
        )

    @property
    def processed(self) -> int:
        return self.total - self.cached_skipped - self.image_fail

    def as_dict(self) -> dict[str, Any]:
        accepted = self.accepted
        processed = self.processed
        acceptance_rate = accepted / processed if processed else 0.0
        return {
            "total": self.total,
            "processed": processed,
            "cached_skipped": self.cached_skipped,
            "image_fail": self.image_fail,
            "sam_ok": self.sam_ok,
            "sam_fail": self.sam_fail,
            "vlm_calls": self.vlm_calls,
            "vlm_fail": self.vlm_fail,
            "vlm_transport": self.vlm_transport,
            "presence_checks": self.presence_checks,
            "verified_false_positives": self.verified_false_positives,
            "agreements": self.agreements,
            "disagreements": self.disagreements,
            "accepted": accepted,
            "dropped": self.dropped,
            "pending": self.pending,
            "hard_negatives_written": self.hard_negatives_written,
            "acceptance_rate": round(acceptance_rate, 4),
            "by_class": {k: dict(v) for k, v in self.by_class.items()},
        }


@dataclass
class AuditPipeline:
    """Configuration object; ``run`` executes the batch."""

    adapter: DatasetAdapter
    sam_teacher: SamTeacher
    reconciler: VisualReconciler
    audit_root: Path
    training_root: Path
    pipeline_version: int = 1
    gates: GeometryThresholds = field(default_factory=GeometryThresholds)
    sam_grounding_ratio: float = 0.02
    hard_negatives_enabled: bool = False
    negative_sampling_enabled: bool = False
    samples_per_crop: int = 0

    _effective_ontology: list[str] | None = field(default=None, init=False)
    _last_sample_id: str | None = field(default=None, init=False)
    _sam_lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def run(self, options: PipelineOptions | None = None) -> AuditStats:
        """Process the whole dataset; returns aggregated stats."""
        options = options or PipelineOptions()
        self.audit_root.mkdir(parents=True, exist_ok=True)
        self.training_root.mkdir(parents=True, exist_ok=True)
        self._effective_ontology = self._apply_ontology_filter(options)
        write_classes(self.training_root, self._ontology())
        stats = AuditStats()
        consecutive_vlm_errors = 0
        processed_count = 0
        logutil.info(
            "audit run started",
            pipeline_version=self.pipeline_version,
            resume=options.resume,
            sam_only=options.sam_only,
            hard_negatives=self.hard_negatives_enabled,
            vlm_model=getattr(self.reconciler, "settings", None) and getattr(self.reconciler.settings, "model", ""),
            vlm_concurrency=options.vlm_concurrency,
            per_label_limit=options.per_label_limit,
        )
        objects = self._select_objects(options)
        if options.vlm_concurrency <= 1:
            processed_count, consecutive_vlm_errors = self._run_serial(
                objects, options, stats, processed_count, consecutive_vlm_errors
            )
        else:
            processed_count, consecutive_vlm_errors = self._run_parallel(
                objects, options, stats, processed_count, consecutive_vlm_errors
            )
        rate = stats.accepted / stats.processed if stats.processed else 0.0
        logutil.info(
            "audit run finished",
            accepted=stats.accepted,
            dropped=stats.dropped,
            pending=stats.pending,
            cached_skipped=stats.cached_skipped,
            sam_fail=stats.sam_fail,
            vlm_fail=stats.vlm_fail,
            presence_checks=stats.presence_checks,
            verified_false_positives=stats.verified_false_positives,
            acceptance_rate=round(rate, 4),
        )
        return stats

    def _select_objects(self, options: PipelineOptions) -> list:
        """Filter objects by class, global limit and per-label caps.

        Labels named in ``per_label_limit`` are visited first (the "trouble
        some" classes operators want more of), and the rest follow in adapter
        order. A limit of zero excludes a label entirely; a label absent from
        the map has no cap. The global limit counts objects visited after
        filtering, so caps and the limit compose predictably.
        """
        selected: list = []
        priority = list(options.per_label_limit)
        buckets: dict[str, list] = {label: [] for label in priority}
        rest: list = []
        for obj in self.adapter.iter_objects():
            label = obj.class_name
            if options.classes and label not in options.classes:
                continue
            if label in buckets:
                cap = options.per_label_limit[label]
                if cap <= 0 or len(buckets[label]) >= cap:
                    continue
                buckets[label].append(obj)
            else:
                rest.append(obj)
        for label in priority:
            selected.extend(buckets[label])
        selected.extend(rest)
        if options.limit is not None:
            selected = selected[: options.limit]
        self._selection_counts = {label: len(buckets.get(label, [])) for label in priority}
        return selected

    def _account_outcome(
        self, obj, outcome: str, stats: AuditStats, cs: dict[str, int], done: int
    ) -> str:
        self._last_sample_id = obj.sample_id
        logutil.info(
            "sample",
            sample=obj.sample_id[:12],
            label=obj.class_name,
            outcome=outcome,
            done=done,
            total=stats.total,
        )
        if outcome == "cached":
            stats.cached_skipped += 1
        elif outcome == "image_fail":
            stats.image_fail += 1
        elif outcome not in ("sam_only", "accepted", "dropped", "pending"):
            raise RuntimeError(f"unknown pipeline outcome {outcome!r}")
        return outcome

    def _run_serial(
        self, objects: list, options: PipelineOptions, stats: AuditStats,
        processed_count: int, consecutive_vlm_errors: int,
    ) -> tuple[int, int]:
        """Two phases per batch, so SAM and the reader never share memory.

        SAM 3 (MLX) and the decider (4GB torch) paged each other on a 16GB
        machine: SAM ran 3.1s alone but 10-30s with the decider resident, and
        each reader question went from 1.4s to 8-21s. Running every SAM pass
        before every reader pass lets `sam_teacher.unload()` release the MLX
        model first, at the cost of one reload.

        The batch size is what keeps that affordable. An `ObjectPlan` holds the
        crop image and the SAM mask, so planning the whole run up front pins
        thousands of decoded crops in RAM -- the very pressure the split is
        meant to relieve -- and it also reloads SAM only once per batch rather
        than once per sample. 64 plans is a few hundred MB at the sizes here.
        """
        batch_size = max(1, int(options.phase_batch_size))
        for start in range(0, len(objects), batch_size):
            batch = objects[start : start + batch_size]
            plans: list[tuple] = []
            if self._reader_is_local():
                release_reader = getattr(self.reconciler, "unload", None)
                if callable(release_reader):
                    release_reader()
            for obj in batch:
                stats.total += 1
                cs = stats.class_stats(obj.class_name)
                plan = self._prepare_object(obj, options, stats, cs)
                if plan.outcome is not None:
                    self._account_outcome(obj, plan.outcome, stats, cs, processed_count)
                    continue
                plans.append((obj, cs, plan))

            if plans and self._release_sam_between_phases(options):
                unload = getattr(self.sam_teacher, "unload", None)
                if callable(unload):
                    unload()

            for obj, cs, plan in plans:
                reader = self._reader_questions(plan)
                outcome = self._finish_object(obj, plan, reader, options, stats, cs)
                self._account_outcome(obj, outcome, stats, cs, processed_count)
                if outcome in ("cached", "image_fail", "sam_only"):
                    continue
                processed_count += 1
                consecutive_vlm_errors = (
                    consecutive_vlm_errors + 1 if outcome == "pending" else 0
                )
                if consecutive_vlm_errors >= options.max_consecutive_vlm_errors:
                    raise PipelineAbort(
                        "aborting after " + str(consecutive_vlm_errors)
                        + " consecutive VLM transport failures (last sample "
                        + str(obj.sample_id) + "; reader server down?"
                    )
            del plans
        return processed_count, consecutive_vlm_errors

    def _reader_is_local(self) -> bool:
        """Whether the reader model shares this process's memory.

        Only the local decider competes with SAM; a remote reader (oMLX VLM
        server, opencode subagent) keeps its weights in another process, so
        unloading either side there would pay a reload for nothing.
        """
        return type(self.reconciler).__module__.endswith(".decider")

    def _release_sam_between_phases(self, options: PipelineOptions) -> bool:
        """Whether the reader phase runs without SAM resident."""
        if options.sam_only:
            return False
        return self._reader_is_local()

    def _run_parallel(
        self, objects: list, options: PipelineOptions, stats: AuditStats,
        processed_count: int, consecutive_vlm_errors: int,
    ) -> tuple[int, int]:
        """Run SAM on the main thread and reader questions in worker threads.

        MLX SAM deadlocks when called from a non-main thread, so preparation
        (image load, hash, SAM, geometry, render, cache checks) and finalisation
        (decision, cache writes, exports, stats) stay on the main thread. Only
        the reader's ``agree``/``presence`` subprocess calls run concurrently.
        """
        plans: list[tuple] = []
        for obj in objects:
            stats.total += 1
            cs = stats.class_stats(obj.class_name)
            plan = self._prepare_object(obj, options, stats, cs)
            if plan.outcome is not None:
                self._account_outcome(obj, plan.outcome, stats, cs, processed_count)
                continue
            plans.append((obj, cs, plan))

        with ThreadPoolExecutor(max_workers=options.vlm_concurrency) as pool:
            futures = {
                pool.submit(self._reader_questions, plan): (obj, cs, plan)
                for obj, cs, plan in plans
            }
            for future in as_completed(futures):
                obj, cs, plan = futures[future]
                reader = future.result()
                outcome = self._finish_object(obj, plan, reader, options, stats, cs)
                self._account_outcome(obj, outcome, stats, cs, processed_count)
                if outcome in ("cached", "image_fail", "sam_only"):
                    continue
                processed_count += 1
                consecutive_vlm_errors = (
                    consecutive_vlm_errors + 1 if outcome == "pending" else 0
                )
                if consecutive_vlm_errors >= options.max_consecutive_vlm_errors:
                    raise PipelineAbort(
                        "aborting after " + str(consecutive_vlm_errors)
                        + " consecutive VLM transport failures (last sample "
                        + str(obj.sample_id) + "; reader server down?"
                    )
        return processed_count, consecutive_vlm_errors

    def _apply_ontology_filter(self, options: PipelineOptions) -> list[str] | None:
        if not options.ontology:
            return None
        full = list(self.adapter.ontology())
        return [label for label in full if label in options.ontology]

    def _apply_override(
        self,
        decision: Decision,
        override: dict[str, object] | None,
    ) -> tuple[Decision, dict[str, object] | None]:
        if not override or override.get("status") not in ("KEEP", "DROP"):
            return decision, None
        return (
            replace(
                decision,
                status=str(override["status"]),
                reason=None if override["status"] == "KEEP" else "human_override",
            ),
            {
                "status": override["status"],
                "note": override.get("note") or "",
                "updated_at": override.get("updated_at"),
                "original_status": decision.status,
                "original_reason": decision.reason,
            },
        )

    def _process_object(
        self,
        obj: FrigateObject,
        options: PipelineOptions,
        stats: AuditStats,
        class_stats: dict[str, int],
    ) -> str:
        """Process one object end to end (serial path)."""
        plan = self._prepare_object(obj, options, stats, class_stats)
        if plan.outcome is not None:
            return plan.outcome
        reader = self._reader_questions(plan)
        return self._finish_object(obj, plan, reader, options, stats, class_stats)

    def _prepare_object(
        self,
        obj: FrigateObject,
        options: PipelineOptions,
        stats: AuditStats,
        class_stats: dict[str, int],
    ) -> "ObjectPlan | None":
        """Load, hash, SAM and cache-check one object on the calling thread."""
        self._last_sample_id = obj.sample_id
        sample_dir = self.audit_root / obj.sample_id
        sam_key = self.sam_teacher.model_key
        vlm_key = getattr(self.reconciler, "vlm_key", "") or "vlm"

        try:
            crop = Image.open(obj.image_path).convert("RGB")
        except OSError:
            stats.image_fail += 1
            return ObjectPlan(obj, self.audit_root / obj.sample_id, "", "", "",
                              None, None, None, None, "image_fail")

        image_hash = cache.content_hash(np.asarray(crop))
        expected_hash = cache.sample_hash(
            image_hash, obj.class_name, obj.bbox, sam_key, vlm_key,
            self.pipeline_version,
        )

        if options.resume and not options.sam_only:
            final = cache.load_decision(
                sample_dir, expected_hash, sam_key, vlm_key, self.pipeline_version
            )
            if final is not None and not self._cached_sam_failure_stale(final) \
                    and not self._cached_vlm_stale(final):
                self._account_final(final, stats, class_stats)
                return ObjectPlan(obj, sample_dir, expected_hash, sam_key, vlm_key,
                                  crop, None, None, None, "cached")

        sam_result, sam_error = self._run_sam(
            crop, obj, sample_dir, expected_hash, sam_key, sam_only=options.sam_only
        )
        class_stats["processed"] += 1

        if sam_result is None:
            stats.sam_fail += 1
            class_stats["sam_fail"] += 1
            error_kind = sam_error.kind if sam_error is not None else "run"
            if error_kind != "import":
                self._ensure_vlm_input(crop, obj, sample_dir, expected_hash, sam_key)
            return ObjectPlan(
                obj, sample_dir, expected_hash, sam_key, vlm_key, crop,
                None, None, error_kind, None, sam_error=sam_error,
            )

        stats.sam_ok += 1
        geometry = compute_geometry(obj.bbox, sam_result.bbox, sam_result.mask)
        self._ensure_reconciliation(
            crop, obj, sam_result, sample_dir, expected_hash, sam_key
        )
        if options.sam_only:
            return ObjectPlan(obj, sample_dir, expected_hash, sam_key, vlm_key,
                              crop, sam_result, geometry, None, "sam_only")
        self._ensure_vlm_input(crop, obj, sample_dir, expected_hash, sam_key)
        return ObjectPlan(obj, sample_dir, expected_hash, sam_key, vlm_key,
                          crop, sam_result, geometry, None, None)

    def _reader_questions(self, plan: "ObjectPlan") -> "ReaderAnswers":
        """Ask the reader both stages; runs on a worker thread."""
        obj = plan.obj
        vlm_result: VlmResult | None = None
        vlm_error: str | None = None
        presence: PresenceVerdict | None = None
        presence_error: str | None = None

        if plan.sam_result is not None:
            vlm_result, vlm_error = self._run_vlm(
                plan.sample_dir, plan.expected_hash, plan.vlm_key, obj.class_name
            )
            needs_presence = (
                vlm_result is not None
                and not (
                    sam_agrees(plan.sam_result, obj.class_name)
                    and vlm_result.all_conditions_met
                )
            )
        else:
            needs_presence = plan.error_kind != "import"

        if needs_presence:
            presence, presence_error = self._run_presence(
                plan.sample_dir, plan.expected_hash, plan.vlm_key
            )
        return ReaderAnswers(vlm_result, vlm_error, presence, presence_error)

    def _finish_object(
        self,
        obj: FrigateObject,
        plan: "ObjectPlan",
        reader: "ReaderAnswers",
        options: PipelineOptions,
        stats: AuditStats,
        class_stats: dict[str, int],
    ) -> str:
        """Apply the decision, write caches/exports and update stats."""
        vlm_result, vlm_error = reader.vlm_result, reader.vlm_error
        presence, presence_error = reader.presence, reader.presence_error
        sam_result = plan.sam_result

        if sam_result is None:
            if presence is not None:
                stats.vlm_calls += 1
                stats.presence_checks += 1
        else:
            if vlm_result is None:
                if vlm_error != "transport":
                    stats.vlm_fail += 1
                    class_stats["vlm_fail"] += 1
            else:
                stats.vlm_calls += 1
                if presence is not None:
                    stats.vlm_calls += 1
                    stats.presence_checks += 1

        decision = decide_sample(
            sam_result, vlm_result, presence, plan.geometry, obj.class_name,
            gates=self.gates, vlm_error=vlm_error or ("sam" if sam_result is None else None),
            presence_error=presence_error,
            sam_grounding_ratio=self.sam_grounding_ratio,
        )
        overrides = load_overrides(self.audit_root)
        decision, override_meta = self._apply_override(
            decision, overrides.get(obj.sample_id)
        )
        provenance = build_provenance(
            obj.sample_id, obj, plan.expected_hash, sam_result, plan.geometry,
            vlm_result, vlm_error or ("sam" if sam_result is None else None),
            decision, error_kind=plan.error_kind,
            presence_result=presence, presence_error=presence_error,
        )
        if override_meta:
            provenance["override"] = override_meta
        self._save_decision(
            plan.sample_dir, plan.expected_hash, plan.sam_key, plan.vlm_key,
            decision, provenance,
        )

        status = decision.status
        if status == "KEEP":
            stats.agreements += 1
            stats.accepted += 1
            class_stats["accepted"] += 1
            self._export_positive(obj, plan.crop, decision, sam_result, provenance)
            stats.hard_negatives_written += self._maybe_random_backgrounds(
                obj, plan.crop, plan.expected_hash, sam_result, provenance
            )
            return "accepted"
        if status == "PENDING":
            stats.pending += 1
            stats.vlm_transport += 1
            class_stats["pending"] += 1
            return "pending"
        stats.dropped += 1
        stats.disagreements += 1
        class_stats["dropped"] += 1
        if decision.reason == REASON_VERIFIED_FALSE_POSITIVE:
            stats.verified_false_positives += 1
        if self.hard_negatives_enabled and self._is_hard_negative(decision):
            if self._write_hard_negative(obj, plan.crop, provenance):
                stats.hard_negatives_written += 1
        return "dropped"

    def _cached_vlm_stale(self, entry: dict) -> bool:
        """Cached decisions from older reader schemas are stale.

        Verdicts recorded under the old biased schema (six self-confirming
        booleans told the expected class) or the blind-identification schema
        (``class_label``) cannot be reused: resume must re-read those samples
        under the two-stage agreement schema so every decision reflects it.
        SAM-failure entries never reached the reader and keep their own
        staleness rule.
        """
        vlm_block = (entry.get("provenance") or {}).get("vlm") or {}
        if not isinstance(vlm_block, dict):
            return True
        if vlm_block.get("error") == "sam":
            return False
        agree = vlm_block.get("agree") or {}
        if not isinstance(agree, dict):
            return True
        return "label_agrees" not in agree and "box_covers_object" not in agree

    def _cached_sam_failure_stale(self, entry: dict) -> bool:
        """sam_failure is final only when the backend was really there.

        A cached DROP with reason ``sam_failure`` produced while ``sam3_mlx``
        was missing (unknown or ``import`` kind) is stale once the backend is
        importable: resume must re-attempt it. Model failures (``run`` kind)
        are deterministic for the given weights and stay final.
        """
        decision = entry.get("decision") or {}
        if decision.get("status") != "DROP" or decision.get("reason") != "sam_failure":
            return False
        vlm_block = (entry.get("provenance") or {}).get("vlm") or {}
        kind = vlm_block.get("error_kind") or "import"
        if kind == "run":
            return False
        # Local backend: sam3_mlx importable? Remote backend: endpoint up?
        available = getattr(self.sam_teacher, "is_available", None)
        if callable(available):
            return bool(available())
        return is_sam_available()

    def _ontology(self) -> list[str]:
        if self._effective_ontology is not None:
            return list(self._effective_ontology)
        try:
            return list(self.adapter.ontology())
        except Exception:
            return []

    def _run_sam(
        self,
        crop: Image.Image,
        obj: FrigateObject,
        sample_dir: Path,
        expected_hash: str,
        sam_key: str,
        *,
        sam_only: bool,
    ) -> tuple[SamResult | None, SamTeacherError | None]:
        cached = cache.load_sam_cache(sample_dir, expected_hash, sam_key)
        if cached is not None:
            return cached[0], None
        with self._sam_lock:
            try:
                result = self.sam_teacher.predict(crop, obj.class_name, obj.bbox)
            except SamTeacherError as exc:
                return None, exc
        cache.save_sam_cache(sample_dir, expected_hash, sam_key, result)
        return result, None

    def _ensure_reconciliation(
        self,
        crop: Image.Image,
        obj: FrigateObject,
        sam_result: SamResult,
        sample_dir: Path,
        expected_hash: str,
        sam_key: str,
    ) -> None:
        if cache.reconciliation_is_cached(sample_dir, expected_hash, sam_key):
            return
        image = render_reconciliation_image(
            crop, obj.bbox, sam_result, obj.class_name, sam_result.class_name,
        )
        cache.save_reconciliation_cache(sample_dir, expected_hash, sam_key, image)

    def _ensure_vlm_input(
        self,
        crop: Image.Image,
        obj: FrigateObject,
        sample_dir: Path,
        expected_hash: str,
        sam_key: str,
    ) -> None:
        if cache.vlm_input_is_cached(sample_dir, expected_hash, sam_key):
            return
        image = render_vlm_input_image(crop, obj.bbox)
        cache.save_vlm_input_cache(sample_dir, expected_hash, sam_key, image)

    def _run_vlm(
        self,
        sample_dir: Path,
        expected_hash: str,
        vlm_key: str,
        label: str,
    ) -> tuple[VlmResult | None, str | None]:
        cached = cache.load_vlm_cache(sample_dir, expected_hash, vlm_key)
        if cached is not None:
            return cached, None
        vlm_path = sample_dir / "vlm.png"
        try:
            result = self.reconciler.agree(str(vlm_path), label)
        except VlmTransportError:
            return None, "transport"
        except VlmResultError:
            return None, "malformed"
        cache.save_vlm_cache(sample_dir, expected_hash, vlm_key, result)
        return result, None

    def _run_presence(
        self,
        sample_dir: Path,
        expected_hash: str,
        vlm_key: str,
    ) -> tuple[PresenceVerdict | None, str | None]:
        cached = cache.load_presence_cache(sample_dir, expected_hash, vlm_key)
        if cached is not None:
            return cached, None
        vlm_path = sample_dir / "vlm.png"
        try:
            result = self.reconciler.presence(str(vlm_path))
        except VlmTransportError:
            return None, "transport"
        except VlmResultError:
            return None, "malformed"
        cache.save_presence_cache(sample_dir, expected_hash, vlm_key, result)
        return result, None

    def _save_decision(
        self,
        sample_dir: Path,
        expected_hash: str,
        sam_key: str,
        vlm_key: str,
        decision: Decision,
        provenance: dict[str, Any],
    ) -> None:
        cache.save_decision(
            sample_dir, expected_hash, sam_key, vlm_key, self.pipeline_version,
            decision, provenance,
        )

    def _account_final(
        self,
        entry: dict[str, Any],
        stats: AuditStats,
        class_stats: dict[str, int],
    ) -> None:
        decision = entry.get("decision", {})
        status = decision.get("status")
        provenance = entry.get("provenance", {})
        label = provenance.get("source", {}).get("class_name") or str(decision.get("frigate_label", "") or "")
        cs = stats.class_stats(label) if label else class_stats
        if status == "KEEP":
            stats.agreements += 1
            stats.accepted += 1
            cs["processed"] += 1
            cs["accepted"] += 1
        elif status == "DROP":
            stats.dropped += 1
            stats.disagreements += 1
            cs["processed"] += 1
            cs["dropped"] += 1
            if decision.get("reason") == REASON_VERIFIED_FALSE_POSITIVE:
                stats.verified_false_positives += 1
        else:
            stats.pending += 1
            cs["processed"] += 1
            cs["pending"] += 1

    def _export_positive(
        self,
        obj: FrigateObject,
        crop: Image.Image,
        decision: Decision,
        sam_result: SamResult,
        provenance: dict[str, Any],
    ) -> None:
        ontology = self._ontology()
        class_id = ontology.index(obj.class_name) if obj.class_name in ontology else None
        if class_id is None:
            return
        write_positive_sample(
            self.training_root, obj.sample_id, crop, class_id, sam_result, provenance,
            frame_key=str(obj.extra.get("sample_id") or obj.sample_id),
        )

    def _is_hard_negative(self, decision: Decision) -> bool:
        """A confirmed false positive: stage 2 found no object present.

        The reader's label-free presence verdict is what carries the
        ``object_present`` failing condition. SAM vetoes it only when its
        mask grounds a real region of the crop (``sam_grounding_ratio``);
        a prompted class match covering a sliver of the crop is no
        evidence that an object is there. Unresolved disagreements
        (stage 2 found an object) are never exported as negatives.
        """
        return "object_present" in decision.failing_conditions

    def _write_hard_negative(
        self,
        obj: FrigateObject,
        crop: Image.Image,
        provenance: dict[str, Any],
    ) -> bool:
        """Record a confirmed false positive; False when the frame stays positive."""
        written = write_hard_negative(
            self.training_root, obj.sample_id, crop, provenance,
            frame_key=str(obj.extra.get("sample_id") or obj.sample_id),
        )
        return written is not None

    def _maybe_random_backgrounds(
        self,
        obj: FrigateObject,
        crop: Image.Image,
        expected_hash: str,
        sam_result: SamResult,
        provenance: dict[str, Any],
    ) -> int:
        """Write optional in-crop random background negatives; returns count.

        The negative is the *sampled box*, not the whole crop. The crop was cut
        around the audited object, so writing it with empty labels would tell
        the model "this object is background" — the opposite of what a negative
        is for. The sampled box weakly overlaps the object at most
        (``max_iou``) and is object-free by construction.
        """
        if not self.negative_sampling_enabled or self.samples_per_crop <= 0:
            return 0
        width, height = crop.size
        written = 0
        for i in range(self.samples_per_crop):
            box = sample_background_negative_box(
                width,
                height,
                sam_result.bbox,
                int(expected_hash[:8], 16) + i,
            )
            if box is None:
                continue
            bg_prov = dict(provenance)
            bg_prov["extra"] = {
                "background_box": box.to_list(),
                "source_crop_size": [width, height],
                "index": i,
            }
            write_hard_negative(
                self.training_root,
                f"{obj.sample_id}-bg{i}",
                crop.crop((int(box.x1), int(box.y1), int(box.x2), int(box.y2))),
                bg_prov,
                kind="random_background",
            )
            written += 1
        return written

    @property
    def last_sample_id(self) -> str | None:
        return self._last_sample_id


__all__ = [
    "AuditPipeline",
    "AuditStats",
    "PipelineAbort",
    "PipelineOptions",
]