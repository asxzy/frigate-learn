"""Read-side queries for the webapp dashboard.

Pure DB + artifact reads. No HTTP; every function returns plain dicts shaped
for the SPA. Artifacts are read in place, never cached.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func

from ..audit.overrides import (
    OverrideError,
    load_overrides,
    remove_override,
    remove_overrides,
    save_override,
    save_overrides,
)
from ..dataset.yolo import read_yolo_label
from ..evaluation.benchmark import pareto_frontier, results_from_json
from ..evaluation.golden import GoldenDataset
from ..models import Annotation, Deployment, Job, Sample
from ..run import PIPELINE, next_build_version

BENCHMARK_FILE = "benchmark-results.json"
BASELINE_FILE = "benchmark-baseline.json"
BACKGROUND_FILE = "background-results.json"
TRAINING_DIR = "training"
MAP50_KEY = "metrics/mAP50(B)"
MAX_LIMIT = 200
AUDIT_IMAGE_FILES = {
    "reconciliation": "reconciliation.png",
    "vlm": "vlm.png",
    "mask": "mask.png",
}


def overview(config, db) -> dict:
    with db.session() as session:
        total = session.query(func.count(Sample.id)).scalar() or 0
        verified = (
            session.query(func.count(Sample.id))
            .filter(Sample.verified == 1)
            .scalar()
            or 0
        )
        cameras = [
            row[0]
            for row in session.query(Sample.camera)
            .distinct()
            .order_by(Sample.camera)
            .all()
        ]
        jobs = (
            session.query(Job)
            .order_by(Job.started_at.desc())
            .limit(20)
            .all()
        )
    return {
        "steps": list(PIPELINE),
        "auto_enable": list(config.automation.enable),
        "samples": {
            "total": total,
            "verified": verified,
            "unverified": total - verified,
        },
        "cameras": cameras,
        "disk_free_bytes": shutil.disk_usage(config.base_dir)[2],
        "next_build_version": next_build_version(config),
        "collection": {
            "default_days": config.collection.default_days,
            "max_reviews": config.collection.max_reviews,
            "max_events": config.collection.max_events,
        },
        "pipeline": [_job_item(j) for j in jobs],
    }


def benchmark(config) -> dict:
    path = config.resolve(config.data.root, BENCHMARK_FILE)
    baseline_path = config.resolve(config.data.root, BASELINE_FILE)
    results = []
    updated_at = None
    if path.is_file():
        results = results_from_json(path)
        updated_at = datetime.fromtimestamp(path.stat().st_mtime).isoformat()
    baseline_results = []
    baseline_updated_at = None
    if baseline_path.is_file():
        baseline_results = results_from_json(baseline_path)
        baseline_updated_at = datetime.fromtimestamp(baseline_path.stat().st_mtime).isoformat()
    return {
        "golden": config.evaluation.golden_dataset,
        "baseline": config.deployment.baseline,
        "max_latency_ms": config.deployment.max_latency_ms,
        "results": [r.to_dict() for r in results],
        "pareto": [p.name for p in pareto_frontier(results)],
        "results_updated_at": updated_at,
        "baseline_results": [r.to_dict() for r in baseline_results],
        "baseline_updated_at": baseline_updated_at,
    }


def deployments(db) -> dict:
    with db.session() as session:
        rows = (
            session.query(Deployment)
            .order_by(Deployment.created_at.desc())
            .all()
        )
    return {
        "deployments": [
            {
                "id": d.id,
                "model_name": d.model_name,
                "version": d.version,
                "artifact_path": d.artifact_path,
                "artifact_hash": d.artifact_hash,
                "metrics": _parse_json(d.metrics_json),
                "reasons": _parse_json(d.reasons_json),
                "verdict": d.verdict,
                "deployed": d.deployed,
                "deployed_at": d.deployed_at,
                "created_at": d.created_at,
            }
            for d in rows
        ]
    }


def datasets(config) -> dict:
    versions = []
    datasets_dir = config.datasets_dir()
    if datasets_dir.is_dir():
        for entry in sorted(
            (
                d
                for d in datasets_dir.iterdir()
                if d.is_dir() and d.name.startswith("v")
            ),
            key=lambda d: d.name,
            reverse=True,
        ):
            versions.append(_dataset_version(entry))
    return {"versions": versions, "golden": _golden_segment(config)}


def _run_status(entry: Path) -> str | None:
    payload = _read_json(entry / "run.json")
    if not isinstance(payload, dict):
        return None
    status = payload.get("status")
    return str(status) if status is not None else None


def training_index(config) -> dict:
    runs = []
    root = config.resolve(config.data.root, TRAINING_DIR)
    if root.is_dir():
        for entry in (d for d in root.iterdir() if d.is_dir()):
            results_csv = entry / "results.csv"
            if not results_csv.is_file():
                continue
            _, rows = _read_csv(results_csv)
            map50s = [r[MAP50_KEY] for r in rows if r.get(MAP50_KEY) is not None]
            model, tag = _split_run(entry.name)
            mtime = results_csv.stat().st_mtime
            status = _run_status(entry)
            runs.append(
                {
                    "run": entry.name,
                    "model": model,
                    "tag": tag,
                    "dataset": tag,
                    "results_mtime": datetime.fromtimestamp(mtime).isoformat(),
                    "results_mtime_epoch": mtime,
                    "latest_map50": map50s[-1] if map50s else None,
                    "best_map50": max(map50s) if map50s else None,
                    "epochs": len(rows),
                    "has_weights": (entry / "weights" / "best.pt").is_file(),
                    "status": status,
                    "active": status == "running",
                }
            )
    runs.sort(key=lambda r: (r["results_mtime_epoch"], r["run"]), reverse=True)
    return {"runs": runs}


def training_run(config, run) -> dict | None:
    results_csv = config.resolve(config.data.root, TRAINING_DIR, run, "results.csv")
    if not results_csv.is_file():
        return None
    columns, rows = _read_csv(results_csv)
    map50s = [r[MAP50_KEY] for r in rows if r.get(MAP50_KEY) is not None]
    _, tag = _split_run(run)
    run_dir = results_csv.parent
    return {
        "run": run,
        "columns": columns,
        "rows": rows,
        "best_map50": max(map50s) if map50s else None,
        "latest_map50": map50s[-1] if map50s else None,
        "epochs": len(rows),
        "weights_exists": (run_dir / "weights" / "best.pt").is_file(),
        "before_after": _read_before_after(run_dir),
        "dataset": tag,
    }


def samples(
    db,
    *,
    status=None,
    camera=None,
    label=None,
    verified=None,
    source=None,
    limit=50,
    offset=0,
) -> dict:
    limit = max(1, min(MAX_LIMIT, int(limit)))
    offset = max(0, int(offset))
    with db.session() as session:
        query = session.query(Sample)
        if status is not None:
            query = query.filter(Sample.status == status)
        if camera is not None:
            query = query.filter(Sample.camera == camera)
        if label is not None:
            with_label = (
                session.query(Annotation.sample_id)
                .filter(Annotation.label == label)
            )
            query = query.filter(Sample.id.in_(with_label))
        if verified is not None:
            query = query.filter(Sample.verified == int(verified))
        if source is not None:
            query = query.filter(Sample.source == source)
        total = query.count()
        rows = (
            query.order_by(Sample.timestamp.desc(), Sample.id)
            .offset(offset)
            .limit(limit)
            .all()
        )
        annotation_counts = _annotation_counts(session, [r.id for r in rows])
        items = [_sample_item(r, annotation_counts.get(r.id, 0) > 0) for r in rows]
    return {"total": total, "limit": limit, "offset": offset, "samples": items}


def sample_sources(db) -> dict:
    with db.session() as session:
        rows = (
            session.query(Sample.source, Sample.id)
            .order_by(Sample.source)
            .all()
        )
    counts: dict[str, int] = {}
    for source, _ in rows:
        counts[source or ""] = counts.get(source or "", 0) + 1
    return {"sources": [{"source": k, "count": v} for k, v in sorted(counts.items())]}


def background(config) -> dict:
    from ..evaluation.background import BackgroundSet, results_from_json

    root = config.background_set_dir()
    configured = root is not None
    if root is None:
        root = config.background_dir()
    set_info: dict = {
        "root": str(root) if root else None,
        "configured": configured,
        "images": 0,
        "cameras": [],
        "exists": bool(root and root.is_dir()),
    }
    if root is not None and root.is_dir():
        try:
            bg_set = BackgroundSet.load(root)
        except (OSError, ValueError):
            bg_set = None
        if bg_set is not None:
            set_info["images"] = len(bg_set)
            set_info["cameras"] = sorted(bg_set.cameras())
            set_info["version"] = bg_set.version
    path = config.resolve(config.data.root, BACKGROUND_FILE)
    results = []
    updated_at = None
    if path.is_file():
        try:
            results = results_from_json(path)
        except (OSError, ValueError):
            results = []
        updated_at = datetime.fromtimestamp(path.stat().st_mtime).isoformat()
    return {
        "set": set_info,
        "results": [r.to_dict() for r in results],
        "results_updated_at": updated_at,
        "limits": {
            "max_background_fp_per_image": config.deployment.max_background_fp_per_image,
            "background_fp_by_class": dict(config.deployment.background_fp_by_class),
        },
    }


def sample_detail(db, sample_id) -> dict | None:
    with db.session() as session:
        sample = session.get(Sample, sample_id)
        if sample is None:
            return None
        annotations = (
            session.query(Annotation)
            .filter(Annotation.sample_id == sample_id)
            .order_by(Annotation.created_at)
            .all()
        )
    has_image = _has_image(sample.image_path)
    item = _sample_item(sample, bool(annotations))
    item["created_at"] = sample.created_at
    result = {
        "sample": item,
        "annotations": [_annotation_item(a) for a in annotations],
        "frigate": _frigate_item(sample),
    }
    if has_image:
        result["image_url"] = f"/images/{sample.id}"
        result["thumb_url"] = f"/images/{sample.id}/thumb"
    return result


def _job_item(job) -> dict:
    return {
        "id": job.id,
        "type": job.type,
        "status": job.status,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "error": job.error,
    }


def _parse_json(value) -> object | None:
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _dataset_version(entry: Path) -> dict:
    build_path = entry / "build.json"
    if not build_path.is_file():
        return {"version": entry.name, "error": "build.json missing"}
    try:
        payload = json.loads(build_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": entry.name, "error": "build.json unreadable"}
    summary = payload.get("summary") or {}
    return {
        "version": payload.get("version", entry.name),
        "built_at": payload.get("built_at"),
        "images_written": summary.get("images_written"),
        "total": summary.get("total"),
        "verified": summary.get("verified"),
        "hard_negatives": summary.get("hard_negatives"),
        "skipped_class": summary.get("skipped_class"),
        "split_counts": summary.get("split_counts"),
        "classes": list(payload.get("classes") or []),
    }


def _golden_segment(config) -> dict:
    root = config.golden_dir() / config.evaluation.golden_dataset
    exists = root.is_dir()
    classes: list[str] = []
    image_count = 0
    per_class: dict[str, int] = {}
    if exists:
        try:
            golden = GoldenDataset.load(root)
        except (OSError, ValueError):
            golden = None
        if golden is not None:
            classes = list(golden.classes)
            images_dir = golden.images_dir()
            if images_dir.is_dir():
                image_count = len([f for f in images_dir.iterdir() if f.is_file()])
            num_classes = max(1, len(classes))
            labels_dir = golden.labels_dir()
            if labels_dir.is_dir():
                for label_file in sorted(labels_dir.glob("*.txt")):
                    try:
                        for line in read_yolo_label(
                            label_file, num_classes=num_classes
                        ):
                            label = (
                                classes[line.class_id]
                                if 0 <= line.class_id < len(classes)
                                else f"class-{line.class_id}"
                            )
                            per_class[label] = per_class.get(label, 0) + 1
                    except (OSError, ValueError):
                        continue
    per_class = dict(sorted(per_class.items()))
    return {
        "version": config.evaluation.golden_dataset,
        "exists": exists,
        "classes": classes,
        "image_count": image_count,
        "per_class": per_class,
    }


def _split_run(name: str) -> tuple[str, str]:
    if "-" in name:
        model, _, tag = name.rpartition("-")
        return model or name, tag
    return name, ""


def _to_float_or_str(value: str | None) -> float | str | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return value
    return parsed if math.isfinite(parsed) else None


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_before_after(run_dir: Path) -> dict | None:
    path = run_dir / "before_after.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    def _segment(key: str) -> dict | None:
        seg = payload.get(key)
        if not isinstance(seg, dict):
            return None
        out: dict[str, float | None] = {}
        for metric in ("map50", "recall", "latency_ms"):
            value = seg.get(metric)
            if isinstance(value, (int, float)) and math.isfinite(value):
                out[metric] = float(value)
            else:
                out[metric] = None
        return out

    before = _segment("before")
    after = _segment("after")
    if before is None or after is None:
        return None
    return {"before": before, "after": after}


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = [{k: _to_float_or_str(v) for k, v in row.items()} for row in reader]
        return list(reader.fieldnames or []), rows


def _has_image(image_path: str | None) -> bool:
    return bool(image_path) and Path(image_path).is_file()


def _annotation_counts(session, sample_ids: list[str]) -> dict[str, int]:
    if not sample_ids:
        return {}
    counts = dict(
        session.query(Annotation.sample_id, func.count(Annotation.id))
        .filter(Annotation.sample_id.in_(sample_ids))
        .group_by(Annotation.sample_id)
        .all()
    )
    return {sample_id: counts.get(sample_id, 0) for sample_id in sample_ids}


def _sample_item(sample, has_annotations: bool) -> dict:
    has_image = _has_image(sample.image_path)
    item = {
        "id": sample.id,
        "camera": sample.camera,
        "timestamp": sample.timestamp,
        "label": sample.frigate_label,
        "score": sample.frigate_score,
        "status": sample.status,
        "source": sample.source,
        "verified": sample.verified,
        "has_image": has_image,
        "has_annotations": has_annotations,
    }
    if has_image:
        item["image_url"] = f"/images/{sample.id}"
        item["thumb_url"] = f"/images/{sample.id}/thumb"
    return item


def _annotation_item(annotation) -> dict:
    return {
        "source": annotation.source,
        "label": annotation.label,
        "box": _box([annotation.x1, annotation.y1, annotation.x2, annotation.y2]),
        "confidence": annotation.confidence,
        "verified": annotation.verified,
    }


def _frigate_item(sample) -> dict | None:
    if sample.frigate_label is None:
        return None
    return {
        "label": sample.frigate_label,
        "score": sample.frigate_score,
        "box": _box(
            [sample.frigate_x1, sample.frigate_y1, sample.frigate_x2, sample.frigate_y2]
        ),
    }


def _box(coords: list[float | None]) -> list[float] | None:
    if any(c is None for c in coords):
        return None
    return [float(c) for c in coords]


def _audit_entries(config) -> dict:
    root = config.resolve(config.audit.output)
    entries: list[dict] = []
    labels: set[str] = set()
    reasons: set[str] = set()
    updated_at: float | None = None
    if root.is_dir():
        for path in sorted(root.glob("*/decision.json")):
            entry = _parse_audit_decision(path)
            if entry is None:
                continue
            entries.append(entry)
            if entry["frigate_label"]:
                labels.add(entry["frigate_label"])
            if entry["reason"]:
                reasons.add(entry["reason"])
            mtime = path.stat().st_mtime
            if updated_at is None or mtime > updated_at:
                updated_at = mtime
    overrides = load_overrides(root)
    entries = [
        _apply_override_entry(e, overrides.get(e["sample_id"]))
        for e in entries
    ]
    return {
        "root": root,
        "entries": entries,
        "labels": labels,
        "reasons": reasons,
        "updated_at": updated_at,
    }


def audit_index(
    config,
    *,
    status: str | None = None,
    label: str | None = None,
    reason: str | None = None,
    overridden: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict:
    limit = max(1, min(MAX_LIMIT, int(limit)))
    offset = max(0, int(offset))
    loaded = _audit_entries(config)
    root = loaded["root"]
    entries = loaded["entries"]
    filtered = [
        e for e in entries
        if _audit_matches(
            e, status=status, label=label, reason=reason, overridden=overridden,
        )
    ]
    stats = _audit_aggregate(entries, config)
    updated_at = loaded["updated_at"]
    return {
        "root": str(root),
        "exists": root.is_dir(),
        "pipeline_version": config.audit.pipeline_version,
        "updated_at": (
            datetime.fromtimestamp(updated_at, tz=timezone.utc).isoformat()
            if updated_at is not None
            else None
        ),
        "stats": stats,
        "labels": sorted(loaded["labels"]),
        "reasons": sorted(loaded["reasons"]),
        "total": len(filtered),
        "limit": limit,
        "offset": offset,
        "samples": [
            _audit_sample_item(e, root) for e in filtered[offset : offset + limit]
        ],
    }


def audit_ids(
    config,
    *,
    status: str | None = None,
    label: str | None = None,
    reason: str | None = None,
    overridden: str | None = None,
) -> dict:
    """Every sample id matching the filters, so a batch can span pages."""
    loaded = _audit_entries(config)
    ids = [
        e["sample_id"] for e in loaded["entries"]
        if _audit_matches(
            e, status=status, label=label, reason=reason, overridden=overridden,
        )
    ]
    return {"total": len(ids), "ids": ids}


def audit_sample(config, sample_id: str) -> dict | None:
    root = config.resolve(config.audit.output)
    sample_dir = _audit_sample_dir(root, sample_id)
    if sample_dir is None:
        return None
    entry = _parse_audit_decision(sample_dir / "decision.json")
    if entry is None:
        return None
    override = load_overrides(root).get(sample_id)
    if override:
        entry = _apply_override_entry(entry, override)
    payload = json.loads((sample_dir / "decision.json").read_text(encoding="utf-8"))
    provenance = payload.get("provenance") or {}
    sam_block = provenance.get("sam") or {}
    vlm_block = provenance.get("vlm") or {}
    has_sam = bool(sam_block.get("class_name"))
    vlm_error = None
    if isinstance(vlm_block, dict):
        err = vlm_block.get("error") or vlm_block.get("presence_error")
        if err not in (None, "sam"):
            vlm_error = err
    has_vlm = isinstance(vlm_block, dict) and (
        "agree" in vlm_block or "presence" in vlm_block or "presence_error" in vlm_block
    )
    artifacts = {"reconciliation": None, "vlm": None, "mask": None}
    if (sample_dir / "reconciliation.png").is_file():
        artifacts["reconciliation"] = (
            f"/audit-images/{sample_id}/reconciliation"
        )
    if (sample_dir / "vlm.png").is_file():
        artifacts["vlm"] = f"/audit-images/{sample_id}/vlm"
    if (sample_dir / "mask.png").is_file():
        artifacts["mask"] = f"/audit-images/{sample_id}/mask"
    return {
        "sample_id": sample_id,
        "meta": payload.get("meta") or {},
        "decision": entry,
        "override": override,
        "pipeline_status": entry.get("pipeline_status"),
        "provenance": provenance,
        "has_sam": has_sam,
        "has_vlm": has_vlm,
        "vlm_error": vlm_error,
        "artifacts": artifacts,
    }


def audit_image_path(config, sample_id: str, kind: str) -> Path | None:
    filename = AUDIT_IMAGE_FILES.get(kind)
    if filename is None:
        return None
    sample_dir = _audit_sample_dir(config.resolve(config.audit.output), sample_id)
    if sample_dir is None:
        return None
    path = sample_dir / filename
    return path if path.is_file() else None


def _audit_sample_dir(root: Path, sample_id: str) -> Path | None:
    if (
        not sample_id
        or sample_id in (".", "..")
        or "/" in sample_id
        or "\\" in sample_id
    ):
        return None
    try:
        candidate = (root / sample_id).resolve()
        candidate.relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return candidate if candidate.is_dir() else None


def _parse_audit_decision(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    decision = payload.get("decision")
    if not isinstance(decision, dict):
        return None
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    return {
        "sample_id": path.parent.name,
        "status": str(decision.get("status") or ""),
        "reason": decision.get("reason"),
        "frigate_label": str(
            (provenance.get("source") or {}).get("class_name")
            or decision.get("frigate_label")
            or ""
        ),
        "sam_class": decision.get("sam_class"),
        "training_label": decision.get("training_label"),
        "bbox_source": decision.get("bbox_source"),
        "mask_source": decision.get("mask_source"),
        "failing_conditions": list(decision.get("failing_conditions") or []),
        "source_extra": _audit_source_extra(provenance.get("source") or {}),
        "sam": provenance.get("sam") or {},
        "geometry": provenance.get("geometry"),
        "vlm": provenance.get("vlm") or {},
        "decision": decision,
    }


_SOURCE_FIXED_KEYS = {"type", "class_name", "class_id", "bbox", "extra"}


def _audit_source_extra(source: dict) -> dict:
    extra = {k: v for k, v in source.items() if k not in _SOURCE_FIXED_KEYS}
    nested = source.get("extra")
    if isinstance(nested, dict):
        extra.update(nested)
    return extra


def _audit_matches(
    entry: dict,
    *,
    status: str | None,
    label: str | None,
    reason: str | None = None,
    overridden: str | None = None,
) -> bool:
    if status and entry["status"] != status:
        return False
    if label and entry["frigate_label"] != label:
        return False
    if reason and (entry["reason"] or "") != reason:
        return False
    if overridden == "yes" and not entry.get("override"):
        return False
    return not (overridden == "no" and entry.get("override"))


def _apply_override_entry(entry: dict, override: dict | None) -> dict:
    if not override or override.get("status") not in ("KEEP", "DROP"):
        return entry
    updated = dict(entry)
    updated["pipeline_status"] = updated["status"]
    updated["status"] = override["status"]
    updated["override"] = override
    return updated


def audit_overrides(config) -> dict:
    return load_overrides(config.resolve(config.audit.output))


def set_audit_override(config, sample_id: str, status: str, note: str = "") -> dict:
    root = config.resolve(config.audit.output)
    if _audit_sample_dir(root, sample_id) is None:
        raise OverrideError("unknown audit sample")
    return save_override(root, sample_id, status, note)


def remove_audit_override(config, sample_id: str) -> bool:
    return remove_override(config.resolve(config.audit.output), sample_id)


def set_audit_overrides(config, sample_ids: list[str], status: str, note: str = "") -> dict:
    """Apply one verdict to many samples; unknown ids are rejected up front."""
    root = config.resolve(config.audit.output)
    known: list[str] = []
    unknown: list[str] = []
    for sample_id in dict.fromkeys(sample_ids or []):
        if _audit_sample_dir(root, sample_id) is None:
            unknown.append(sample_id)
        else:
            known.append(sample_id)
    if unknown:
        raise OverrideError("unknown audit sample: " + ", ".join(sorted(unknown)[:5]))
    return {"root": str(root), "overrides": save_overrides(root, known, status, note)}


def remove_audit_overrides(config, sample_ids: list[str]) -> dict:
    return {
        "removed": remove_overrides(
            config.resolve(config.audit.output), sample_ids or [],
        )
    }


def _audit_aggregate(entries: list[dict], config) -> dict:
    accepted = 0
    dropped = 0
    hard_negatives = 0
    pending = 0
    agreements = 0
    disagreements = 0
    sam_ok = 0
    sam_fail = 0
    vlm_calls = 0
    vlm_fail = 0
    vlm_transport = 0
    by_class: dict[str, dict[str, int]] = {}
    for entry in entries:
        label = entry["frigate_label"] or "unknown"
        cs = by_class.setdefault(
            label,
            {
                "processed": 0,
                "accepted": 0,
                "dropped": 0,
                "pending": 0,
                "sam_fail": 0,
                "vlm_fail": 0,
            },
        )
        status = entry["status"]
        reason = entry["reason"]
        if status == "KEEP":
            accepted += 1
            agreements += 1
            sam_ok += 1
            vlm_calls += 1
            cs["processed"] += 1
            cs["accepted"] += 1
        elif status == "PENDING":
            pending += 1
            sam_ok += 1
            vlm_transport += 1
            cs["processed"] += 1
            cs["pending"] += 1
        else:
            dropped += 1
            disagreements += 1
            if "object_present" in (entry.get("failing_conditions") or []):
                hard_negatives += 1
            if entry["sam"].get("class_name"):
                sam_ok += 1
            if reason in ("vlm_failure", "vlm_malformed"):
                vlm_fail += 1
                cs["vlm_fail"] += 1
            elif reason and "vlm" in reason:
                vlm_calls += 1
            elif reason in ("verified_false_positive", "verification_failed"):
                vlm_calls += 1
            if reason == "sam_failure":
                sam_fail += 1
                cs["sam_fail"] += 1
            cs["processed"] += 1
            cs["dropped"] += 1
    total = len(entries)
    by_class = {k: dict(v) for k, v in sorted(by_class.items())}
    return {
        "total": total,
        "processed": total,
        "cached_skipped": 0,
        "image_fail": 0,
        "sam_ok": sam_ok,
        "sam_fail": sam_fail,
        "vlm_calls": vlm_calls,
        "vlm_fail": vlm_fail,
        "vlm_transport": vlm_transport,
        "agreements": agreements,
        "disagreements": disagreements,
        "accepted": accepted,
        "dropped": dropped,
        "pending": pending,
        "hard_negatives_written": hard_negatives,
        "positives_written": _export_count(config, "positive", "images"),
        "acceptance_rate": round(accepted / total, 4) if total else 0.0,
        "by_class": by_class,
    }


def _export_count(config, group: str, subdir: str) -> int:
    root = config.resolve(config.audit.training) / group / subdir
    if not root.is_dir():
        return 0
    return len([f for f in root.iterdir() if f.is_file()])


def _audit_sample_item(entry: dict, root: Path) -> dict:
    sample_dir = root / entry["sample_id"]
    has_reconciliation = (sample_dir / "reconciliation.png").is_file()
    source_extra = entry["source_extra"] or {}
    item = {
        "sample_id": entry["sample_id"],
        "status": entry["status"],
        "reason": entry["reason"],
        "frigate_label": entry["frigate_label"],
        "sam_class": entry["sam_class"],
        "training_label": entry["training_label"],
        "failing_conditions": entry["failing_conditions"],
        "source_extra": entry["source_extra"],
        "camera": source_extra.get("camera"),
        "timestamp": source_extra.get("timestamp"),
        "override": entry.get("override"),
        "pipeline_status": entry.get("pipeline_status"),
        "has_reconciliation": has_reconciliation,
        "has_mask": (sample_dir / "mask.png").is_file(),
        "has_vlm": (sample_dir / "vlm.png").is_file(),
    }
    if has_reconciliation:
        item["thumb_url"] = f"/audit-images/{entry['sample_id']}/reconciliation/thumb"
        item["image_url"] = f"/audit-images/{entry['sample_id']}/reconciliation"
    return item


__all__ = [
    "audit_ids",
    "audit_image_path",
    "audit_index",
    "audit_overrides",
    "audit_sample",
    "benchmark",
    "datasets",
    "deployments",
    "overview",
    "remove_audit_override",
    "remove_audit_overrides",
    "sample_detail",
    "samples",
    "set_audit_override",
    "set_audit_overrides",
    "training_index",
    "training_run",
]