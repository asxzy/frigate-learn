"""Compare checkpoints per class on one dataset split, with one instrument.

Every number here comes from ``new_training.evaluation.reports.evaluate_checkpoint``
over the same samples, so a difference between two rows is a difference in the
model, not in the measurement.

Usage:
    PYTHONPATH=. .venv/bin/python tools/per_class_compare.py \
        --dataset data/datasets/v022s --split val \
        --model teacher=yolov8s.pt \
        --model student=data/training/yolov8l-large-lr3-cos20/weights/best.pt

Pass ``--classes person car cat`` to score the deployed class space instead of
all 80. Classes outside the filter are omitted rather than reported as zeros:
NMS never produced predictions for them, so a 0.0 would be an artefact.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from new_training.data.metadata import build_sample_index, read_dataset_yaml
from new_training.evaluation.reports import evaluate_checkpoint
from new_training.interfaces import EvaluationSettings, RunPaths


def _prepare(paths: RunPaths) -> None:
    for directory in (
        paths.weights,
        paths.checkpoints,
        paths.periodic,
        paths.logs,
        paths.evaluation,
        paths.diagnostics,
        paths.documentation,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def _parse_model(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise SystemExit(f"--model expects LABEL=WEIGHTS, got {raw!r}")
    label, weights = raw.split("=", 1)
    return label.strip(), weights.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--classes", nargs="*", default=None)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    spec = read_dataset_yaml(dataset_dir / "dataset.yaml")
    names = {index: name for index, name in enumerate(spec.names)}
    samples = build_sample_index(dataset_dir).by_split(args.split)
    if not samples:
        raise SystemExit(f"no {args.split} samples in {dataset_dir}")

    settings = EvaluationSettings(
        confidence=args.confidence,
        imgsz=args.imgsz,
        classes=tuple(args.classes) if args.classes else (),
        device=args.device,
    )

    tmp = Path(tempfile.mkdtemp(prefix="per-class-"))
    paths = RunPaths.under(tmp)
    _prepare(paths)

    results: dict[str, dict] = {}
    for raw in args.model:
        label, weights = _parse_model(raw)
        print(f"scoring {label} ({weights}) ...", flush=True)
        measurement = evaluate_checkpoint(
            paths,
            weights,
            samples,
            names=names,
            name=label,
            settings=settings,
            device=args.device,
        )
        if measurement.get("skipped"):
            print(f"  {label} skipped: {measurement.get('reason')}")
            continue
        results[label] = measurement["payload"]

    if not results:
        return 1

    labels = list(results)
    reference = labels[0]
    ref_classes = results[reference]["per_class"]

    header = f"{'class':<12}{'gt':>6}"
    for label in labels:
        header += f"{label[:16]:>20}"
    print()
    print(header)
    for name in sorted(ref_classes):
        row = ref_classes[name]
        count = int(row.get("count") or 0)
        if count <= 0:
            continue
        line = f"{name:<12}{count:>6}"
        for label in labels:
            entry = results[label]["per_class"].get(name)
            if entry is None:
                line += f"{'(not scored)':>20}"
                continue
            line += f"{entry['recall']:>9.4f}/{entry['ap50']:<9.4f}"
        print(line)

    print()
    for label in labels:
        payload = results[label]
        print(
            f"{label:<12} overall recall={payload['recall']:.4f} "
            f"map50={payload['map50']:.4f} precision={payload['precision']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
