"""Measure per-class retention of a checkpoint against the original YOLO.

The aggregate mAP hides capability loss completely: on `v022s`, `person` and `car`
are 96% of the split, so a model that has destroyed 25 of 28 classes still reports a
respectable number. This reports the thing that matters for a fine-tune — for each
class, how many val images the original model fires on, and how many the candidate
still fires on.

Use it to decide whether a training change preserved what the teacher knew, and to
verify that `new_training.class_support.trunk: frozen` did what it claims.

A candidate is reported as **lost** when it fires on fewer than half the images the
original does. The 50% band is deliberate: it tolerates the small drift that comes
from the EMA and the box branch, and still catches a collapse to zero.

Note that this counts *firing images*, not detections, and therefore cannot detect a
class that has been over-predicted. A row that drifts upward (which
`class_support.positive_only` can cause) shows as a large increase, not a loss; read
the candidate column, not only the summary line.

Usage:
    python tools/retention_eval.py --dataset data/datasets/v022s \
        --project-root . --weights data/training/run/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]
NAMES = {index: name for index, name in enumerate(COCO)}
CONFIGURED = {"person", "car", "bicycle", "motorcycle", "bus", "truck", "dog", "cat"}
IMGSZ = 320
MIN_IMAGES = 3
LOSS_FRACTION = 0.5


def load_model(weights: str):
    from new_training.models.model_factory import build_student

    _, student = build_student(
        weights, nc=80, names=NAMES, imgsz=IMGSZ, allow_head_rebuild=False
    )
    student.set_eval_mode()
    return student


def val_images(dataset_root: Path, limit: int | None):
    rows = [
        json.loads(line)
        for line in (dataset_root / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    val = [row for row in rows if row["split"] == "val"]
    return val[:limit] if limit else val


def load_image(path: Path):
    image = Image.open(path).convert("RGB").resize((IMGSZ, IMGSZ))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def firing_counts(student, images, threshold: float):
    counts = torch.zeros(80)
    for tensor in images:
        with torch.no_grad():
            scores = student.raw_forward(tensor.unsqueeze(0))["scores"].sigmoid()
        counts += (scores[0].max(dim=1).values.cpu() >= threshold).float()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--weights", action="append", default=[])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    root = Path(args.dataset)
    project = Path(args.project_root)
    rows = val_images(root, args.limit)
    images = [load_image(project / row["image"]) for row in rows]
    print(f"val images evaluated: {len(images)}  threshold={args.threshold}", flush=True)

    original = load_model("yolov8s.pt")
    base = firing_counts(original, images, args.threshold)

    results = {"val_images": len(images), "threshold": args.threshold, "candidates": {}}
    for weights in args.weights:
        label = Path(weights).parent.parent.name
        candidate = load_model(weights)
        counts = firing_counts(candidate, images, args.threshold)
        results["candidates"][label] = {
            name: {"original": int(base[i]), "candidate": int(counts[i])}
            for i, name in enumerate(COCO)
        }

    results["original"] = {name: int(base[i]) for i, name in enumerate(COCO)}

    print()
    header = f"{'class':14} {'kind':11} {'orig':>5}"
    for weights in args.weights:
        header += f" {Path(weights).parent.parent.name:>22}"
    print(header)
    print("-" * len(header))

    lost = {Path(w).parent.parent.name: [] for w in args.weights}
    for i, name in enumerate(COCO):
        if int(base[i]) < MIN_IMAGES:
            continue
        kind = "configured" if name in CONFIGURED else "frozen"
        line = f"{name:14} {kind:11} {int(base[i]):5}"
        for weights in args.weights:
            label = Path(weights).parent.parent.name
            value = results["candidates"][label][name]["candidate"]
            line += f" {value:22}"
            if value < LOSS_FRACTION * int(base[i]):
                lost[label].append(name)
        print(line)

    print()
    for label, names in lost.items():
        print(f"{label}: lost {len(names)} classes -> {names}")

    out = Path(args.out) if args.out else root.parent / "retention.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
