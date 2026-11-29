"""GT-centric matching and the five-category false-negative taxonomy.

Why GT-centric
--------------
A detector-centric count ("how many boxes did the model emit, and were they
right?") answers *precision*. It cannot answer the question this pipeline
exists to answer: **for each object a human labelled, what did the model do
with it?** A missed object contributes nothing to a detection-centric count, so
the dominant failure mode of a small student (silent misses) would be
invisible. This module walks the ground truth instead.

The taxonomy (one category per GT, always exactly one)
-----------------------------------------------------
Let ``T`` be the deployment confidence threshold, ``I`` the matching IoU
threshold (0.5) and ``F`` the localization floor (0.1). Categories are
assigned in this **precedence order**; the first rule that fires wins:

1. ``DETECTED`` — an *unclaimed* same-class detection with
   ``IoU >= I`` **and** ``confidence >= T`` exists.
2. ``WRONG_CLASS`` — an unclaimed detection of a *different* class with
   ``IoU >= I`` **and** ``confidence >= T`` exists.
3. ``POOR_LOCALIZATION`` — an unclaimed detection of *any* class with
   ``confidence >= T`` and ``IoU >= F`` exists (it fired confidently near the
   object, but the box is wrong; when the confident box is of the wrong class
   *and* badly localized, this rule still owns it, because the box is wrong
   first and the label second).
4. ``LOW_CONFIDENCE`` — an unclaimed *same-class* detection with
   ``IoU >= I`` exists but every such detection is below ``T``.
5. ``NO_CANDIDATE`` — nothing else: no unclaimed detection of any class
   reaches the localization floor ``F``.

Rationale for the precedence. Confidence-passing evidence outranks
confidence-failing evidence: a confident wrong-class box (2) is stronger
evidence that the model found the object than a weak same-class box (4), so
``WRONG_CLASS`` beats ``LOW_CONFIDENCE`` when a GT has both. Within
confidence-passing evidence, class correctness outranks geometry (1 beats 2),
and a confident but badly placed box (3) beats a weak but well placed one (4).
The ordering is a single principle — *sort by "did the model commit", then by
"was the label right", then by "was the box right"* — and it is what makes the
report actionable: each category names a different fix.

One-to-one assignment
---------------------
Matching is greedy one-to-one: candidate ``(GT, detection)`` pairs are sorted by
descending IoU (ties: descending confidence, then index) and assigned so that
no detection is evidence for two GTs and no GT is matched twice. Consequence
that must be understood when reading the counts: if two GT rows annotate the
*same* physical object and the model emits one box, exactly one row is
``DETECTED``; the other row cannot be, because its only evidence is already
spent. Such a row is reported as ``NO_CANDIDATE`` with
``duplicate_evidence=True`` in the per-GT detail, since the taxonomy has no
"duplicate annotation" bucket. The detail list is the place to look before
blaming the model.

Stage
-----
Every metric here is *GT-centric* and takes its evidence from a declared
detection population. ``Detection.stage`` must be uniform across the input
(mixing pre-NMS candidates with post-NMS detections is meaningless and raises).
See ``STAGE_NOTES`` for what each stage does and does not measure.

Shared metric primitives
------------------------
``iou`` and ``box_area`` come from ``frigate_learn.evaluation.metrics``, the
repo's audited detector-agnostic module, rather than being reimplemented here.
COCO-style AP is *not* recomputed here; callers use ``evaluate()`` from that
same module (see ``camera_metrics``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from frigate_learn.evaluation.metrics import box_area, iou

from ..interfaces import Box, Detection, FnCategory, GTRecord, MatchSummary, Stage

DEFAULT_LOCALIZATION_FLOOR = 0.1

UNKNOWN_CAMERA = "unknown"
UNKNOWN_STAGE = "unrecorded"

STAGE_NOTES: dict[str, str] = {
    Stage.POST_NMS.value: (
        "Post-NMS detections (what predict() returns). Precision, false-positive "
        "counts and per-class AP are meaningful here; the population is already "
        "thresholded and de-duplicated, so a miss can be caused by the box never "
        "surviving NMS."
    ),
    Stage.PRE_NMS.value: (
        "Pre-NMS candidates (raw head output decoded, one best class per anchor). "
        "This isolates the *representation* from the *post-processing*: a GT that "
        "is DETECTED here but missed post-NMS was suppressed or thresholded, not "
        "unlearned. False-positive counts are meaningless here (almost every "
        "candidate is a false positive); only FN categories and best-IoU evidence "
        "should be read."
    ),
}

CATEGORY_SEVERITY: dict[FnCategory, int] = {
    FnCategory.NO_CANDIDATE: 0,
    FnCategory.POOR_LOCALIZATION: 1,
    FnCategory.LOW_CONFIDENCE: 2,
    FnCategory.WRONG_CLASS: 3,
    FnCategory.DETECTED: 4,
}


def _stage_value(stage: Stage | str) -> str:
    return stage.value if isinstance(stage, Stage) else str(stage)


def _camera_key(camera: str | None) -> str:
    return camera if camera else UNKNOWN_CAMERA


@dataclass(frozen=True)
class GTMatch:
    """Per-GT diagnostic record. One per ground-truth box, never more."""

    image_id: str
    label: str
    box: Box
    category: FnCategory
    camera: str | None = None
    area: float = 0.0
    best_same_class_iou: float = 0.0
    best_same_class_confidence: float = 0.0
    best_any_class_iou: float = 0.0
    best_any_class_confidence: float = 0.0
    matched_detection: int | None = None
    matched_iou: float | None = None
    matched_confidence: float | None = None
    wrong_class_label: str | None = None
    duplicate_evidence: bool = False

    @property
    def is_detected(self) -> bool:
        return self.category is FnCategory.DETECTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "label": self.label,
            "box": list(self.box),
            "category": self.category.value,
            "camera": self.camera,
            "area": self.area,
            "best_same_class_iou": self.best_same_class_iou,
            "best_same_class_confidence": self.best_same_class_confidence,
            "best_any_class_iou": self.best_any_class_iou,
            "best_any_class_confidence": self.best_any_class_confidence,
            "matched_detection": self.matched_detection,
            "matched_iou": self.matched_iou,
            "matched_confidence": self.matched_confidence,
            "wrong_class_label": self.wrong_class_label,
            "duplicate_evidence": self.duplicate_evidence,
        }


@dataclass
class MatchDetails:
    """Summary plus the evidence behind it, so a count can always be explained."""

    summary: MatchSummary
    matches: list[GTMatch]
    claimed: dict[int, int]
    false_positive_indices: list[int]
    conf_threshold: float
    iou_threshold: float
    localization_floor: float
    stage: str = ""

    @property
    def recall(self) -> float:
        return self.summary.detected / self.summary.total_gt if self.summary.total_gt else 0.0

    @property
    def duplicates(self) -> list[GTMatch]:
        return [m for m in self.matches if m.duplicate_evidence]

    def by_camera(self) -> dict[str, dict[str, int]]:
        return self.summary.per_camera

    def by_class(self) -> dict[str, dict[str, int]]:
        return self.summary.per_class

    def to_dict(self, *, limit: int | None = None) -> dict[str, Any]:
        rows = self.matches if limit is None else self.matches[:limit]
        return {
            "stage": self.stage,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "localization_floor": self.localization_floor,
            "summary": self.summary.to_dict(),
            "recall": self.recall,
            "duplicate_evidence": len(self.duplicates),
            "matches": [m.to_dict() for m in rows],
            "false_positive_indices": list(self.false_positive_indices),
        }


def _uniform_stage(
    detections: Sequence[Detection], declared: Stage | str | None
) -> str:
    stages = {_stage_value(d.stage) for d in detections}
    if declared is not None:
        wanted = _stage_value(declared)
        if stages and stages != {wanted}:
            raise ValueError(
                f"declared stage {wanted!r} disagrees with the detections' stage(s) "
                f"{sorted(stages)}"
            )
        return wanted
    if len(stages) > 1:
        raise ValueError(
            f"mixed detection stages {sorted(stages)}: pre-NMS candidates and "
            "post-NMS detections are different populations and must never be "
            "matched together"
        )
    return stages.pop() if stages else UNKNOWN_STAGE


def _blank_counts() -> dict[str, int]:
    counts = {category.value: 0 for category in FnCategory}
    counts["total_gt"] = 0
    return counts


def _accumulate(
    table: dict[str, dict[str, int]], key: str, category: FnCategory
) -> None:
    row = table.setdefault(key, _blank_counts())
    row["total_gt"] += 1
    row[category.value] += 1


def _detections_by_image(detections: Sequence[Detection]) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for i, det in enumerate(detections):
        index.setdefault(det.image_id, []).append(i)
    return index


def _best_same_class(
    gt: GTRecord, detections: Sequence[Detection], indices: Iterable[int]
) -> tuple[float, float]:
    best_iou = 0.0
    best_conf = 0.0
    for i in indices:
        det = detections[i]
        if det.label != gt.label:
            continue
        score = iou(gt.box, det.box)
        if score > best_iou or (score == best_iou and det.confidence > best_conf):
            best_iou = score
            best_conf = det.confidence
    return best_iou, best_conf


def _best_any_class(
    gt: GTRecord, detections: Sequence[Detection], indices: Iterable[int]
) -> tuple[float, float]:
    best_iou = 0.0
    best_conf = 0.0
    for i in indices:
        det = detections[i]
        score = iou(gt.box, det.box)
        if score > best_iou or (score == best_iou and det.confidence > best_conf):
            best_iou = score
            best_conf = det.confidence
    return best_iou, best_conf


def _greedy_assign(
    gt: Sequence[GTRecord],
    detections: Sequence[Detection],
    detections_by_image: Mapping[str, list[int]],
    conf_threshold: float,
    iou_threshold: float,
) -> dict[int, tuple[int, float]]:
    pairs: list[tuple[float, float, int, int]] = []
    for gt_index, record in enumerate(gt):
        for det_index in detections_by_image.get(record.image_id, ()):
            det = detections[det_index]
            if det.label != record.label:
                continue
            if det.confidence < conf_threshold:
                continue
            score = iou(record.box, det.box)
            if score < iou_threshold:
                continue
            pairs.append((score, det.confidence, gt_index, det_index))
    pairs.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    assigned: dict[int, tuple[int, float]] = {}
    taken: set[int] = set()
    for score, _confidence, gt_index, det_index in pairs:
        if gt_index in assigned or det_index in taken:
            continue
        assigned[gt_index] = (det_index, score)
        taken.add(det_index)
    return assigned


def match_detailed(
    detections: Sequence[Detection],
    gt: Sequence[GTRecord],
    *,
    conf_threshold: float,
    iou_threshold: float = 0.5,
    localization_floor: float = DEFAULT_LOCALIZATION_FLOOR,
    stage: Stage | str | None = None,
) -> MatchDetails:
    """Match every GT to at most one detection and classify it.

    ``conf_threshold`` is the deployment confidence. It is an *input* and is
    never tuned here: the whole point of the taxonomy is to describe the model
    at the threshold it will actually run at.
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")
    if not 0.0 <= localization_floor < iou_threshold:
        raise ValueError(
            f"localization_floor must be in [0, iou_threshold), got {localization_floor}"
        )
    stage_name = _uniform_stage(detections, stage)
    detections_by_image = _detections_by_image(detections)
    assigned = _greedy_assign(
        gt, detections, detections_by_image, conf_threshold, iou_threshold
    )

    summary = MatchSummary()
    matches: list[GTMatch] = []
    claimed_detections = {det_index for det_index, _ in assigned.values()}

    for gt_index, record in enumerate(gt):
        image_indices = detections_by_image.get(record.image_id, ())
        available = [i for i in image_indices if i not in claimed_detections]
        same_iou, same_conf = _best_same_class(record, detections, image_indices)
        any_iou, any_conf = _best_any_class(record, detections, image_indices)

        category = FnCategory.NO_CANDIDATE
        matched_detection: int | None = None
        matched_iou: float | None = None
        matched_confidence: float | None = None
        wrong_class_label: str | None = None
        duplicate_evidence = False

        if gt_index in assigned:
            matched_detection, matched_iou = assigned[gt_index]
            matched_confidence = detections[matched_detection].confidence
            category = FnCategory.DETECTED
        else:
            confident_well_placed = [
                i
                for i in available
                if detections[i].confidence >= conf_threshold
                and iou(record.box, detections[i].box) >= iou_threshold
            ]
            wrong = [
                i for i in confident_well_placed if detections[i].label != record.label
            ]
            if wrong:
                best = max(
                    wrong,
                    key=lambda i: (
                        iou(record.box, detections[i].box),
                        detections[i].confidence,
                    ),
                )
                category = FnCategory.WRONG_CLASS
                wrong_class_label = detections[best].label
            elif any(
                detections[i].confidence >= conf_threshold
                and iou(record.box, detections[i].box) >= localization_floor
                for i in available
            ):
                category = FnCategory.POOR_LOCALIZATION
            elif any(
                detections[i].label == record.label
                and iou(record.box, detections[i].box) >= iou_threshold
                for i in available
            ):
                category = FnCategory.LOW_CONFIDENCE
            duplicate_evidence = category is FnCategory.NO_CANDIDATE and any(
                detections[i].label == record.label
                and i not in available
                and detections[i].confidence >= conf_threshold
                and iou(record.box, detections[i].box) >= iou_threshold
                for i in image_indices
            )

        match = GTMatch(
            image_id=record.image_id,
            label=record.label,
            box=record.box,
            category=category,
            camera=record.camera,
            area=record.area or box_area(record.box),
            best_same_class_iou=same_iou,
            best_same_class_confidence=same_conf,
            best_any_class_iou=any_iou,
            best_any_class_confidence=any_conf,
            matched_detection=matched_detection,
            matched_iou=matched_iou,
            matched_confidence=matched_confidence,
            wrong_class_label=wrong_class_label,
            duplicate_evidence=duplicate_evidence,
        )
        matches.append(match)

        summary.total_gt += 1
        if category is FnCategory.DETECTED:
            summary.detected += 1
        elif category is FnCategory.NO_CANDIDATE:
            summary.no_candidate += 1
        elif category is FnCategory.LOW_CONFIDENCE:
            summary.low_confidence += 1
        elif category is FnCategory.POOR_LOCALIZATION:
            summary.poor_localization += 1
        elif category is FnCategory.WRONG_CLASS:
            summary.wrong_class += 1
        _accumulate(summary.per_camera, _camera_key(record.camera), category)
        _accumulate(summary.per_class, record.label, category)

    false_positives = [
        i
        for i, det in enumerate(detections)
        if i not in claimed_detections and det.confidence >= conf_threshold
    ]
    summary.false_positives = len(false_positives)

    return MatchDetails(
        summary=summary,
        matches=matches,
        claimed={det_index: gt_index for gt_index, (det_index, _) in assigned.items()},
        false_positive_indices=false_positives,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        localization_floor=localization_floor,
        stage=stage_name,
    )


def match(
    detections: Sequence[Detection],
    gt: Sequence[GTRecord],
    *,
    conf_threshold: float,
    iou_threshold: float = 0.5,
    localization_floor: float = DEFAULT_LOCALIZATION_FLOOR,
    stage: Stage | str | None = None,
) -> MatchSummary:
    """Counts-only form of :func:`match_detailed`."""
    return match_detailed(
        detections,
        gt,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        localization_floor=localization_floor,
        stage=stage,
    ).summary


DECODE_NOTES = {
    "space": (
        "decode_boxes returns boxes in *network input pixels* (the letterboxed "
        "imgsz x imgsz frame). candidates_from_raw normalises them by imgsz and, "
        "when ratio_pads/ori_shapes are supplied, undoes the letterbox so the "
        "result is in the same normalized-original space as GTRecord.box."
    ),
    "population": (
        "One candidate per anchor (its best class) unless per_class=True. This is "
        "the population NMS sees; it is not the population predict() returns."
    ),
}


@dataclass(frozen=True)
class _DecodeSpec:
    stride: tuple[float, ...]
    reg_max: int
    nc: int
    names: Mapping[int, str] | None = None


def _resolve_head(criterion_or_model: Any) -> Any:
    candidate = getattr(criterion_or_model, "model", None)
    if candidate is not None and hasattr(getattr(candidate, "model", None), "__getitem__"):
        inner = candidate.model[-1]
        if hasattr(inner, "reg_max"):
            return inner
    if candidate is not None and hasattr(candidate, "__getitem__"):
        try:
            inner = candidate[-1]
        except (TypeError, IndexError):
            inner = None
        if inner is not None and hasattr(inner, "reg_max"):
            return inner
    return None


def decode_spec(
    criterion_or_model: Any, *, names: Mapping[int, str] | None = None
) -> _DecodeSpec:
    """Extract ``(strides, reg_max, nc)`` from a model or a ``v8DetectionLoss``.

    Both are accepted because the trainer has a model and the loss has the same
    geometry; requiring a specific one would push a needless import on callers.
    """
    head = _resolve_head(criterion_or_model)
    if head is not None:
        stride = tuple(float(s) for s in head.stride)
        return _DecodeSpec(
            stride=stride,
            reg_max=int(head.reg_max),
            nc=int(head.nc),
            names=names or getattr(criterion_or_model, "names", None),
        )
    if hasattr(criterion_or_model, "reg_max") and hasattr(criterion_or_model, "stride"):
        stride = criterion_or_model.stride
        stride = tuple(float(s) for s in (stride.tolist() if hasattr(stride, "tolist") else stride))
        return _DecodeSpec(
            stride=stride,
            reg_max=int(criterion_or_model.reg_max),
            nc=int(getattr(criterion_or_model, "nc", 0)),
            names=names or getattr(criterion_or_model, "names", None),
        )
    raise TypeError(
        "expected a DetectionModel (or its Detect head) or a v8DetectionLoss-like "
        f"object exposing reg_max/stride; got {type(criterion_or_model)!r}"
    )


def _as_hw(imgsz: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(imgsz, int):
        return imgsz, imgsz
    values = tuple(int(v) for v in imgsz)
    if len(values) == 1:
        return values[0], values[0]
    if len(values) != 2:
        raise ValueError(f"imgsz must be an int or (h, w), got {imgsz!r}")
    return values[0], values[1]


def decode_boxes(
    raw: Mapping[str, Any],
    criterion_or_model: Any,
    *,
    imgsz: int | Sequence[int],
) -> tuple[Any, Any]:
    """Decode raw head outputs into ``(boxes_xyxy_px, class_probabilities)``.

    ``boxes_xyxy_px`` is ``(B, 4, A)`` with ``x1, y1, x2, y2`` in network input
    pixels, ``probabilities`` is ``(B, nc, A)`` after sigmoid. This is the same
    arithmetic the model's own eval-mode forward performs (DFL expectation,
    anchor decode, stride scaling, sigmoid) with the single difference that the
    model returns centre-wh and this returns corners, so the two are compared
    after converting back.
    ``tests/new_training/integration/test_eval_gt_matching.py`` asserts the
    reproduction to within ``1e-5`` on a real tiny model.
    """
    import torch
    from ultralytics.utils.tal import dist2bbox, make_anchors

    if "boxes" not in raw or "scores" not in raw:
        raise KeyError(
            "raw head dict must contain 'boxes' and 'scores'; got "
            f"{sorted(raw)}. A train/eval tuple or post-NMS output is not raw."
        )
    boxes = raw["boxes"]
    scores = raw["scores"]
    if boxes.dim() != 3 or scores.dim() != 3:
        raise ValueError(
            f"expected boxes (B, 4*reg_max, A) and scores (B, nc, A); got "
            f"{tuple(boxes.shape)} and {tuple(scores.shape)}"
        )
    spec = decode_spec(criterion_or_model)
    if boxes.shape[1] != 4 * spec.reg_max:
        raise ValueError(
            f"boxes channels {boxes.shape[1]} != 4*reg_max {4 * spec.reg_max}"
        )
    height, width = _as_hw(imgsz)
    feats = raw.get("feats")
    if feats is not None:
        anchor_points, stride_tensor = (
            a.transpose(0, 1) for a in make_anchors(feats, head_strides(spec, boxes), 0.5)
        )
    else:
        shapes = torch.tensor(
            [[height / s, width / s] for s in spec.stride],
            dtype=boxes.dtype,
            device=boxes.device,
        )
        anchor_points, stride_tensor = (
            a.transpose(0, 1)
            for a in make_anchors(shapes, head_strides(spec, boxes), 0.5)
        )
    batch, _, anchors = boxes.shape
    projection = torch.arange(
        spec.reg_max, dtype=boxes.dtype, device=boxes.device
    )
    distances = (
        boxes.view(batch, 4, spec.reg_max, anchors)
        .softmax(2)
        .mul(projection.view(1, 1, -1, 1))
        .sum(2)
    )
    decoded = dist2bbox(
        distances, anchor_points.unsqueeze(0), xywh=False, dim=1
    ) * stride_tensor
    return decoded, scores.sigmoid()


def head_strides(spec: _DecodeSpec, boxes: Any) -> Any:
    """Stride tensor on ``boxes``' device/dtype, in the head's own shape."""
    import torch

    return torch.tensor(spec.stride, dtype=boxes.dtype, device=boxes.device)


def candidates_from_raw(
    raw: Mapping[str, Any],
    criterion_or_model: Any,
    *,
    imgsz: int | Sequence[int],
    image_ids: Sequence[str] | None = None,
    names: Mapping[int, str] | None = None,
    conf_floor: float = 0.0,
    top_k: int | None = None,
    per_class: bool = False,
    max_det: int | None = None,
    ratio_pads: Sequence[tuple[float, float, float]] | None = None,
    ori_shapes: Sequence[tuple[int, int]] | None = None,
) -> list[Detection]:
    """Turn raw head outputs into ``Stage.PRE_NMS`` candidate detections.

    ``conf_floor`` keeps candidates at or above a score; ``top_k`` keeps the
    ``top_k`` highest-scoring anchors per image; ``max_det`` caps the output.
    ``per_class=True`` emits every ``(anchor, class)`` pair above ``conf_floor``
    instead of the single best class per anchor, which is what you need when
    the question is "did *any* class fire here?" rather than "what would NMS
    have kept?".

    Boxes are normalized to the network input unless ``ratio_pads`` and
    ``ori_shapes`` are given, in which case the letterbox is undone and boxes
    are normalized to the original image — the space ``GTRecord.box`` lives in.
    See ``DECODE_NOTES``.
    """
    decoded, probabilities = decode_boxes(raw, criterion_or_model, imgsz=imgsz)
    spec = decode_spec(criterion_or_model, names=names)
    names = names or spec.names or {}
    height, width = _as_hw(imgsz)
    batch = decoded.shape[0]
    if image_ids is None:
        image_ids = [str(i) for i in range(batch)]
    if len(image_ids) != batch:
        raise ValueError(
            f"image_ids has {len(image_ids)} entries for a batch of {batch}"
        )
    if ratio_pads is not None and len(ratio_pads) != batch:
        raise ValueError(f"ratio_pads has {len(ratio_pads)} entries for a batch of {batch}")
    if ori_shapes is not None and len(ori_shapes) != batch:
        raise ValueError(f"ori_shapes has {len(ori_shapes)} entries for a batch of {batch}")

    out: list[Detection] = []
    for b in range(batch):
        boxes_b = decoded[b]
        probs_b = probabilities[b]
        if per_class:
            mask = probs_b >= conf_floor
            anchor_idx, class_idx = mask.nonzero(as_tuple=True)
            scores = probs_b[anchor_idx, class_idx]
        else:
            scores, class_idx = probs_b.max(0)
            keep = scores >= conf_floor
            anchor_idx = keep.nonzero(as_tuple=True)[0]
            scores = scores[anchor_idx]
            class_idx = class_idx[anchor_idx]
        if top_k is not None and anchor_idx.numel() > top_k:
            order = scores.argsort(descending=True)[:top_k]
            anchor_idx = anchor_idx[order]
            class_idx = class_idx[order]
            scores = scores[order]
        if max_det is not None and anchor_idx.numel() > max_det:
            order = scores.argsort(descending=True)[:max_det]
            anchor_idx = anchor_idx[order]
            class_idx = class_idx[order]
            scores = scores[order]
        coords = boxes_b[:, anchor_idx]
        pad = ratio_pads[b] if ratio_pads is not None else None
        ori = ori_shapes[b] if ori_shapes is not None else None
        for j in range(anchor_idx.numel()):
            box = _normalized_box(
                coords[:, j].tolist(), width, height, pad=pad, ori_shape=ori
            )
            label = str(names.get(int(class_idx[j]), f"class_{int(class_idx[j])}"))
            out.append(
                Detection(
                    image_id=image_ids[b],
                    label=label,
                    box=box,
                    confidence=float(scores[j]),
                    stage=Stage.PRE_NMS,
                )
            )
    return out


def _normalized_box(
    coords: Sequence[float],
    width: float,
    height: float,
    *,
    pad: tuple[float, float, float] | None,
    ori_shape: tuple[int, int] | None,
) -> Box:
    x1, y1, x2, y2 = (float(v) for v in coords)
    if pad is not None and ori_shape is not None:
        gain, pad_w, pad_h = pad
        ori_h, ori_w = ori_shape
        x1, x2 = (x1 - pad_w) / gain, (x2 - pad_w) / gain
        y1, y2 = (y1 - pad_h) / gain, (y2 - pad_h) / gain
        return (
            max(0.0, min(1.0, x1 / ori_w)),
            max(0.0, min(1.0, y1 / ori_h)),
            max(0.0, min(1.0, x2 / ori_w)),
            max(0.0, min(1.0, y2 / ori_h)),
        )
    return (
        max(0.0, min(1.0, x1 / width)),
        max(0.0, min(1.0, y1 / height)),
        max(0.0, min(1.0, x2 / width)),
        max(0.0, min(1.0, y2 / height)),
    )


__all__ = [
    "CATEGORY_SEVERITY",
    "DECODE_NOTES",
    "DEFAULT_LOCALIZATION_FLOOR",
    "GTMatch",
    "MatchDetails",
    "STAGE_NOTES",
    "UNKNOWN_CAMERA",
    "UNKNOWN_STAGE",
    "candidates_from_raw",
    "decode_boxes",
    "decode_spec",
    "match",
    "match_detailed",
]
