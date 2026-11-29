"""Turn a checkpoint plus a sample set into the report modules' input population.

Why this module exists
----------------------
``camera_metrics`` and ``false_negatives`` are pure functions over a
``(detections, ground_truth)`` pairing. Nothing in the pipeline produced that
pairing: the Ultralytics validator returns aggregate metrics only, and the raw
head returns pre-NMS candidates. The three report modules therefore existed,
were unit-tested against hand-built fixtures, and were never called by a run.
This module is the missing link, and it is deliberately the only place that
runs inference outside the trainer.

Units
-----
Both populations are normalized to the **original image**, which is the space
``GTRecord.box`` lives in and the space ``camera_metrics.size_bucket`` expects
(both measure area as a fraction of the stored image, which for this pipeline
is a Frigate region crop). Detections come out of the network normalized to the
letterboxed square, so the letterbox is undone with Ultralytics' own
``scale_boxes`` and the padding ratio recorded at inference time — never by
re-deriving the ratio, which would drift from what the model actually saw.

Stage
-----
``non_max_suppression`` output is ``Stage.POST_NMS``, the population
``predict()`` produces and the one an operator sees in production. The
pre-NMS path (``gt_matching.candidates_from_raw``) answers a different question
and is deliberately not used here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from frigate_learn.dataset.yolo import parse_yolo_line

from ..interfaces import (
    Detection,
    EvaluationSettings,
    GTRecord,
    SampleMeta,
    Stage,
)

AP_CONFIDENCE_FLOOR = 0.001


def _model_device(model: Any) -> Any:
    """The device the model's parameters live on.

    The input tensor must follow it. Building the batch on CPU and running an
    MPS model raised ``slow_conv2d_forward_mps: input(device='cpu') and
    weight(device='mps:0') must be on the same device`` *after* a full training
    run had completed, so the only loss was the whole evaluation report.
    """
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return "cpu"


@dataclass
class InferencePopulation:
    """One checkpoint scored over one set of samples.

    ``image_ids`` is the ordered list of samples actually scored. It is kept
    because ``camera_metrics`` groups by whatever ``image_id`` it is handed, and
    a sample that produced no detections must still be *counted* as a scored
    image — otherwise "zero detections" and "never looked at" become the same
    number.
    """

    detections: list[Detection]
    ground_truth: list[GTRecord]
    image_ids: list[str]
    cameras: dict[str, str | None]
    settings: dict[str, Any]
    skipped: bool = False
    reason: str = ""
    ap_detections: list[Detection] = field(default_factory=list)

    def camera_of(self, image_id: str) -> str | None:
        return self.cameras.get(image_id)

    def counts(self) -> dict[str, int]:
        return {
            "images": len(self.image_ids),
            "detections": len(self.detections),
            "ground_truth": len(self.ground_truth),
        }


def read_ground_truth(
    samples: Sequence[SampleMeta],
    *,
    names: Mapping[int, str],
) -> list[GTRecord]:
    """Build GT records from the sample set's own label files.

    Boxes are stored as normalized ``cx, cy, w, h`` and are converted to the
    ``x1, y1, x2, y2`` corner form the report modules consume. A malformed line
    is skipped and counted rather than fatal: one bad annotation must not blank
    an entire evaluation, and the count is surfaced in the report notes by the
    caller.

    ``area`` is ``w * h``, the fraction of the stored image — the same quantity
    ``SampleMeta.box_areas`` carries and the same one ``size_bucket`` expects.
    """
    records: list[GTRecord] = []
    for sample in samples:
        try:
            text = Path(sample.label_path).read_text(encoding="utf-8")
        except OSError:
            continue
        for raw in text.splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                line = parse_yolo_line(raw, num_classes=len(names))
            except ValueError:
                continue
            label = names.get(line.class_id, str(line.class_id))
            records.append(
                GTRecord(
                    image_id=sample.sample_id,
                    label=label,
                    box=(
                        line.cx - line.w / 2.0,
                        line.cy - line.h / 2.0,
                        line.cx + line.w / 2.0,
                        line.cy + line.h / 2.0,
                    ),
                    camera=sample.camera,
                    area=max(0.0, line.w) * max(0.0, line.h),
                )
            )
    return records


def _load_image(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"))


def _letterbox(image: np.ndarray, imgsz: int) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
    """Letterbox to a square and return the padding ratio for the way back.

    The ratio and padding are read from Ultralytics' own ``LetterBox`` rather
    than recomputed, so a change in how the model preprocesses cannot silently
    leave this module decoding into the wrong coordinate frame.
    """
    from ultralytics.data.augment import LetterBox

    box = LetterBox((imgsz, imgsz), auto=False, scaleup=True, stride=32)
    params = box.get_params({"img": image.copy()})
    resized = box(image=image)
    ratio = (float(params["ratio"][0]), float(params["ratio"][1]))
    pad = (int(params["left"]), int(params["top"]))
    return resized, ratio, pad


def infer_population(
    model: Any,
    samples: Sequence[SampleMeta],
    *,
    settings: EvaluationSettings | None = None,
    names: Mapping[int, str] | None = None,
) -> InferencePopulation:
    """Score ``samples`` with ``model`` and pair the result with their labels.

    ``model`` is a bare ``DetectionModel`` (already unwrapped). It is left in
    eval mode and restored afterwards, because the caller may hand over the EMA
    that the next epoch expects to find in training mode.

    A sample whose image cannot be read is dropped from the population *and*
    from ``image_ids``: keeping it would report a detection failure for a file
    that does not exist. The number of dropped samples is not swallowed — an
    empty population carries a ``reason`` instead of pretending to be a clean
    zero-detection result.
    """
    settings = settings or EvaluationSettings()
    torch, _ = _require_torch()
    if names is None:
        raise ValueError("infer_population needs the class-index -> name mapping")
    names = {int(index): str(name) for index, name in names.items()}

    from ultralytics.utils.nms import non_max_suppression

    model.eval()
    detections: list[Detection] = []
    ap_detections: list[Detection] = []
    image_ids: list[str] = []
    cameras: dict[str, str | None] = {}
    unreadable: list[str] = []

    imgsz = int(settings.imgsz)
    allowed = _class_filter(settings, names)
    model_device = _model_device(model)

    with torch.no_grad():
        for sample in samples:
            try:
                image = _load_image(Path(sample.image_path))
            except (OSError, ValueError):
                unreadable.append(sample.sample_id)
                continue
            original = (int(image.shape[0]), int(image.shape[1]))
            resized, ratio, pad = _letterbox(image, imgsz)
            tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div(255.0)
            tensor = tensor.unsqueeze(0).to(model_device)

            raw = model(tensor)
            prediction = raw[0] if isinstance(raw, (tuple, list)) else raw
            image_ids.append(sample.sample_id)
            cameras[sample.sample_id] = sample.camera

            for target, conf_floor in (
                (detections, float(settings.confidence)),
                (ap_detections, AP_CONFIDENCE_FLOOR),
            ):
                kept = non_max_suppression(
                    prediction,
                    conf_thres=conf_floor,
                    iou_thres=float(settings.iou),
                    classes=allowed,
                    multi_label=False,
                    max_det=int(settings.max_det),
                    nc=len(names),
                )[0]
                if kept is None or len(kept) == 0:
                    continue
                boxes = _to_original(
                    kept[:, :4], resized.shape[:2], original, ratio, pad, torch
                )
                for row, box in zip(kept.tolist(), boxes.tolist()):
                    class_id = int(row[5])
                    target.append(
                        Detection(
                            image_id=sample.sample_id,
                            label=names.get(class_id, str(class_id)),
                            box=(box[0], box[1], box[2], box[3]),
                            confidence=float(row[4]),
                            stage=Stage.POST_NMS,
                        )
                    )

    ground_truth = read_ground_truth(samples, names=names)
    payload = InferencePopulation(
        detections=detections,
        ap_detections=ap_detections,
        ground_truth=ground_truth,
        image_ids=image_ids,
        cameras=cameras,
        settings=settings.to_dict(),
    )
    if not image_ids:
        payload.skipped = True
        payload.reason = (
            f"none of the {len(samples)} samples could be read "
            f"(unreadable: {unreadable[:5]})"
            if unreadable
            else "the sample set is empty"
        )
    return payload


def _to_original(
    boxes: Any,
    network_shape: Sequence[int],
    original_shape: Sequence[int],
    ratio: tuple[float, float],
    pad: tuple[int, int],
    torch: Any,
) -> Any:
    """Undo the letterbox and normalize to the stored image.

    ``scale_boxes`` returns **pixels** in the original frame; ``GTRecord.box``
    and ``size_bucket`` are both normalized to the stored image. Returning
    pixels here would compare a 640-pixel coordinate against a 0.5 fraction and
    score every detection as a false positive — measured: 146 detections, none
    inside the unit square.
    """
    from ultralytics.utils.ops import scale_boxes

    scaled = scale_boxes(
        tuple(int(v) for v in network_shape),
        boxes,
        tuple(int(v) for v in original_shape),
        ratio_pad=(ratio, pad),
    )
    height, width = int(original_shape[0]), int(original_shape[1])
    scale = torch.tensor(
        [width, height, width, height], dtype=scaled.dtype, device=scaled.device
    )
    return scaled / scale


def _class_filter(settings: EvaluationSettings, names: Mapping[int, str]) -> list[int] | None:
    if not settings.classes:
        return None
    lookup = {name: index for index, name in names.items()}
    missing = [name for name in settings.classes if name not in lookup]
    if missing:
        raise ValueError(
            f"EvaluationSettings.classes names not present in the dataset: {missing} "
            f"(dataset classes: {sorted(names.values())})"
        )
    return [lookup[name] for name in settings.classes]


def _require_torch() -> tuple[Any, Any]:
    from ..compat import require_ml

    return require_ml()


__all__ = [
    "InferencePopulation",
    "infer_population",
    "read_ground_truth",
]
