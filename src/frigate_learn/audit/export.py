"""Training export writer + provenance builder.

Positive samples are written as YOLO-style annotations:

    <training>/positive/images/<frame_key>.jpg
    <training>/positive/labels/<frame_key>.txt
    <training>/positive/masks/<object_id>.png
    <training>/positive/provenance.jsonl
    <training>/classes.txt

The label uses the original Frigate class and the SAM-refined bbox; the mask
is the SAM mask. Exports group by physical frame: when several accepted
objects share one frame, the image is written once and every object's YOLO
line is appended to the shared ``.txt`` (the frame key defaults to the object
id, so single-object frames keep the classic layout). Hard negatives
(optional) land under ``<training>/hard_negative/`` with empty label files.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image

from .. import logutil
from .types import (
    BoundingBox,
    Decision,
    FrigateObject,
    GeometryMetrics,
    PresenceVerdict,
    SamResult,
    VlmResult,
)


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + chr(10) for line in lines), encoding="utf-8")


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + chr(10))


def _read_provenance(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def frame_key_of(record: dict[str, Any], fallback: str = "") -> str:
    """The frame an export record belongs to.

    A crop carries one image and one label file shared by every accepted
    object in it, so the export identity is the *frame*, not the object. The
    adapter stores it as ``source.sample_id``; object-level identities live in
    ``sample_id`` and differ when a frame has several annotations.
    """
    source = record.get("source")
    if isinstance(source, dict):
        value = source.get("sample_id")
        if value:
            return str(value)
    return fallback


def _rewrite_provenance(
    path: Path,
    *,
    sample_ids: set[str] | None = None,
    frame_key: str | None = None,
) -> int:
    """Drop provenance rows, rewritten in place; returns the number removed."""
    if not path.is_file():
        return 0
    kept: list[str] = []
    dropped = 0
    for record in _read_provenance(path):
        if sample_ids and str(record.get("sample_id")) in sample_ids:
            dropped += 1
            continue
        if frame_key and frame_key_of(record) == frame_key:
            dropped += 1
            continue
        kept.append(json.dumps(record, sort_keys=True))
    if dropped:
        _write_lines(path, kept)
    return dropped


def _discard_negative_export(training_root: Path, frame_key: str) -> None:
    """Remove an earlier hard-negative copy of a frame now accepted."""
    negative = training_root / "hard_negative"
    (negative / "images" / f"{frame_key}.jpg").unlink(missing_ok=True)
    (negative / "labels" / f"{frame_key}.txt").unlink(missing_ok=True)
    _rewrite_provenance(negative / "provenance.jsonl", frame_key=frame_key)


def write_classes(training_root: Path, ontology: list[str]) -> Path:
    """Frigate vocabulary as classes.txt (one name per line, id = line index)."""
    path = training_root / "classes.txt"
    _write_lines(path, list(ontology))
    return path


def yolo_label_line(
    class_id: int,
    bbox: BoundingBox,
    image_width: int,
    image_height: int,
) -> str:
    """Normalized cxcywh YOLO label line for one box."""
    cx = bbox.cx / image_width
    cy = bbox.cy / image_height
    w = max(0.0, bbox.width) / image_width
    h = max(0.0, bbox.height) / image_height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def write_positive_sample(
    training_root: Path,
    sample_id: str,
    crop: Image.Image,
    class_id: int,
    sam_result: SamResult,
    provenance: dict[str, Any],
    *,
    frame_key: str | None = None,
) -> Path:
    """Write one accepted object; returns the labels path.

    ``sample_id`` is the per-object identity (unique per object in a frame);
    ``frame_key`` names the image/label files so one physical frame is written
    once with every accepted object appended to its shared label file.
    Per-object masks keep object-unique filenames. Re-exporting an already
    recorded object is a no-op (idempotent label append + provenance).
    """
    positive = training_root / "positive"
    (positive / "images").mkdir(parents=True, exist_ok=True)
    (positive / "labels").mkdir(parents=True, exist_ok=True)
    (positive / "masks").mkdir(parents=True, exist_ok=True)
    key = frame_key or sample_id
    _discard_negative_export(training_root, key)
    crop.convert("RGB").save(positive / "images" / f"{key}.jpg", quality=92)
    width, height = crop.size
    line = yolo_label_line(class_id, sam_result.bbox, width, height)
    label_path = positive / "labels" / f"{key}.txt"
    provenance_path = positive / "provenance.jsonl"
    if not _provenance_has_object(provenance_path, sample_id):
        label_path.parent.mkdir(parents=True, exist_ok=True)
        with label_path.open("a", encoding="utf-8") as fh:
            fh.write(line + chr(10))
        _append_jsonl(provenance_path, provenance)
    Image.fromarray(sam_result.mask.to_uint8(), mode="L").save(
        positive / "masks" / f"{sample_id}.png"
    )
    return label_path


def _provenance_has_object(path: Path, sample_id: str) -> bool:
    if not path.is_file():
        return False
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("sample_id") == sample_id:
                return True
    return False


def _discard_positive_export(training_root: Path, sample_id: str, frame_key: str) -> bool:
    """Remove a frame's positive copy; returns True when it was removed.

    One crop is one image and one label file shared by every accepted object,
    so an earlier positive can only be withdrawn when this object was its last
    accepted occupant. A frame that still carries another accepted object stays
    positive: the crop demonstrably holds something, and the caller must not
    record it as background.
    """
    positive = training_root / "positive"
    path = positive / "provenance.jsonl"
    rows = _read_provenance(path)
    frame_rows = [r for r in rows if frame_key_of(r, str(r.get("sample_id", ""))) == frame_key]
    if not frame_rows:
        return False
    if [r for r in frame_rows if str(r.get("sample_id")) != sample_id]:
        return False
    (positive / "images" / f"{frame_key}.jpg").unlink(missing_ok=True)
    (positive / "labels" / f"{frame_key}.txt").unlink(missing_ok=True)
    (positive / "masks" / f"{sample_id}.png").unlink(missing_ok=True)
    _rewrite_provenance(path, sample_ids={sample_id})
    return True


def write_hard_negative(
    training_root: Path,
    sample_id: str,
    crop: Image.Image,
    provenance: dict[str, Any],
    *,
    kind: str = "hard_negative",
    frame_key: str | None = None,
) -> Path | None:
    """Write a negative sample (empty label); returns the labels path.

    Returns ``None`` when the crop still carries another accepted object: that
    frame is positive for the other object, so recording the same image with an
    empty label would teach the detector that a real object is background.
    Writing a negative also withdraws this object's earlier positive copy, which
    is stale once the audit rejects it.
    """
    key = frame_key or sample_id
    if not _discard_positive_export(training_root, sample_id, key):
        positive_rows = _read_provenance(training_root / "positive" / "provenance.jsonl")
        if any(frame_key_of(r, str(r.get("sample_id", ""))) == key for r in positive_rows):
            return None
    negative = training_root / "hard_negative"
    (negative / "images").mkdir(parents=True, exist_ok=True)
    (negative / "labels").mkdir(parents=True, exist_ok=True)
    crop.convert("RGB").save(negative / "images" / f"{key}.jpg", quality=92)
    labels_path = negative / "labels" / f"{key}.txt"
    _write_lines(labels_path, [])
    record = dict(provenance)
    record["kind"] = kind
    _append_jsonl(negative / "provenance.jsonl", record)
    return labels_path


def reconcile_exports(training_root: Path, audit_root: Path) -> dict[str, int]:
    """Withdraw exports whose audit decision no longer supports them.

    Export writes happen only on the path that settles a decision. ``--resume``
    reuses cached finals and skips writes entirely, so a rule change that
    re-judges an already-audited sample leaves its old export in place
    indefinitely: 305 positive images kept a ``presence_confirmed`` DROP, and a
    re-judged KEEP kept an empty-label hard negative. Nothing removed them,
    because no code path ever re-visits a settled sample.

    A frame is withdrawn when its decision is missing or is a DROP. Rejected
    samples never contribute a negative here -- most are ``presence_confirmed``
    (the crop holds something, just not what Frigate claimed), which is
    deliberately *not* background evidence.
    """
    removed = {"positive": 0, "hard_negative": 0, "kept_negative": 0}
    for group in ("positive", "hard_negative"):
        images = training_root / group / "images"
        if not images.is_dir():
            continue
        want_keep = group == "positive"
        for image in sorted(images.glob("*.jpg")):
            frame = image.stem
            decision_path = audit_root / frame / "decision.json"
            status = None
            if decision_path.is_file():
                try:
                    with decision_path.open(encoding="utf-8") as fh:
                        status = (json.load(fh) or {}).get("decision", {}).get("status")
                except ValueError:
                    status = None
            if (status == "KEEP") == want_keep:
                continue
            image.unlink(missing_ok=True)
            (training_root / group / "labels" / f"{frame}.txt").unlink(missing_ok=True)
            _rewrite_provenance(
                training_root / group / "provenance.jsonl", frame_key=frame
            )
            removed["positive" if want_keep else "kept_negative"] += 1
    if removed["positive"] or removed["kept_negative"]:
        logutil.info(
            "export reconciliation",
            stale_positive_removed=removed["positive"],
            stale_negative_removed=removed["kept_negative"],
        )
    return removed


def sample_background_negative_box(
    image_width: int,
    image_height: int,
    object_box: BoundingBox,
    seed: int,
    *,
    max_iou: float = 0.2,
    min_box_side: int = 32,
    attempts: int = 16,
) -> BoundingBox | None:
    """Deterministic random background box inside the crop.

    Used only for optional in-crop background sampling (off by default). The
    sampled box is constrained to the crop and must weakly overlap the
    audited object; the seed makes the draw reproducible per sample.
    """
    rng = random.Random(seed)
    max_side = min(image_width, image_height, 256)
    for _ in range(attempts):
        side = rng.randint(min_box_side, max(min_box_side, max_side))
        x = rng.randint(0, max(0, image_width - side))
        y = rng.randint(0, max(0, image_height - side))
        box = BoundingBox(float(x), float(y), float(x + side), float(y + side))
        from .geometry import bbox_iou

        if bbox_iou(box, object_box) <= max_iou:
            return box
    return None


def build_provenance(
    sample_id: str,
    obj: FrigateObject,
    sample_hash: str,
    sam_result: SamResult | None,
    geometry: GeometryMetrics | None,
    vlm_result: VlmResult | None,
    vlm_error: str | None,
    decision: Decision,
    *,
    error_kind: str | None = None,
    presence_result: PresenceVerdict | None = None,
    presence_error: str | None = None,
) -> dict[str, Any]:
    """Machine-readable provenance.

    The ``vlm`` block records the stage-1 agreement verdict under ``agree``
    and the stage-2 presence verdict under ``presence`` (when it ran), plus
    stage errors; entries produced while SAM itself failed carry
    ``error == "sam"`` with the failure kind in ``error_kind``.
    """
    source = {
        "type": "frigate",
        "class_name": obj.class_name,
        "class_id": obj.class_id,
        "bbox": obj.bbox.to_list(),
    }
    source.update(obj.extra)
    sam_block: dict[str, Any] = {"class_name": None, "bbox": None, "confidence": None}
    if sam_result is not None:
        sam_block = {
            "class_name": sam_result.class_name,
            "bbox": sam_result.bbox.to_list(),
            "confidence": sam_result.confidence,
            "mask_area": sam_result.mask.area,
        }
    geometry_block = geometry.as_dict() if geometry is not None else None
    vlm_block: dict[str, Any] = {"error": vlm_error} if vlm_error else {}
    if error_kind is not None:
        vlm_block["error_kind"] = error_kind
    if vlm_result is not None:
        vlm_block["agree"] = vlm_result.as_dict()
    if presence_result is not None:
        vlm_block["presence"] = presence_result.as_dict()
    if presence_error is not None:
        vlm_block["presence_error"] = presence_error
    return {
        "sample_id": sample_id,
        "sample_hash": sample_hash,
        "source": source,
        "sam": sam_block,
        "geometry": geometry_block,
        "vlm": vlm_block,
        "decision": decision.as_dict(),
    }


__all__ = [
    "build_provenance",
    "frame_key_of",
    "reconcile_exports",
    "sample_background_negative_box",
    "write_classes",
    "write_hard_negative",
    "write_positive_sample",
    "yolo_label_line",
]
