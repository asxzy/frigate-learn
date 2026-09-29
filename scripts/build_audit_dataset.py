"""Build a frozen YOLO training dataset from the audit training export.

The audit pipeline writes ``training_audit/positive`` (accepted objects as
images + YOLO labels, boxes refined by SAM) and ``training_audit/
hard_negative`` (VLM-confirmed empty crops). This script assembles a dataset
version under ``data/datasets/<version>/`` in the layout the trainer and the
golden benchmark expect:

* label class ids are remapped from the audit ontology order
  (``training_audit/classes.txt``) into the model label space (COCO-80 ids
  under ``training.label_space: coco80``), so the trained detector's class
  names line up with the name-based evaluation on the golden set;
* hard negatives land in the train split only (empty labels);
* splits are assigned deterministically from the sample id (same seed as the
  regular builder).

Usage: python -m scripts.build_audit_dataset --config config.yaml [version]
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from frigate_learn.classes import coco_index
from frigate_learn.config import load_config
from frigate_learn.dataset.manifest import append_record
from frigate_learn.dataset.splits import VALID_SPLITS, assign_split
from frigate_learn.evaluation.golden import write_dataset_yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class AuditBuildSummary:
    version: str
    root: Path
    positives: int = 0
    labels_written: int = 0
    hard_negatives: int = 0
    skipped: int = 0
    split_counts: dict[str, int] = field(default_factory=dict)


def _remap_line(line: str, id_map: dict[int, int]) -> str | None:
    parts = line.split()
    if len(parts) != 5:
        return None
    try:
        old_id = int(parts[0])
        new_id = id_map.get(old_id)
    except ValueError:
        return None
    if new_id is None:
        return None
    return f"{new_id} " + " ".join(parts[1:])


def main() -> None:
    config_path = ROOT / "config.yaml"
    version = "v002"
    args = sys.argv[1:]
    index = 0
    while index < len(args):
        if args[index] == "--config" and index + 1 < len(args):
            config_path = Path(args[index + 1])
            index += 2
        elif not args[index].startswith("-"):
            version = args[index]
            index += 1
        else:
            index += 1
    config = load_config(config_path)

    trn = Path(config.resolve(config.audit.training))
    classes_txt = trn / "classes.txt"
    if not classes_txt.is_file():
        raise SystemExit(f"missing audit classes.txt at {classes_txt}")
    ontology = [name.strip() for name in classes_txt.read_text(encoding="utf-8").splitlines() if name.strip()]
    if config.training.label_space == "coco80":
        id_map = {i: coco_index(name) for i, name in enumerate(ontology) if name in config.classes}
    else:
        id_map = {i: config.classes.index(name) for i, name in enumerate(ontology) if name in config.classes}

    target = config.datasets_dir() / version
    if target.exists():
        shutil.rmtree(target)
    for split in VALID_SPLITS:
        (target / "images" / split).mkdir(parents=True, exist_ok=True)
        (target / "labels" / split).mkdir(parents=True, exist_ok=True)

    summary = AuditBuildSummary(version=version, root=target)
    key_counts: dict[str, int] = {}

    positive_images = sorted((trn / "positive" / "images").glob("*.jpg"))
    for image in positive_images:
        key = image.stem
        label_src = trn / "positive" / "labels" / f"{key}.txt"
        if not label_src.is_file():
            summary.skipped += 1
            continue
        lines = [_remap_line(ln, id_map) for ln in label_src.read_text(encoding="utf-8").splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            summary.skipped += 1
            continue
        split = assign_split(key)
        summary.split_counts[split] = summary.split_counts.get(split, 0) + 1
        shutil.copy2(image, target / "images" / split / f"{key}.jpg")
        (target / "labels" / split / f"{key}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        summary.positives += 1
        summary.labels_written += len(lines)
        key_counts[key] = len(lines)
        append_record(
            target / "manifest.jsonl",
            {
                "sample_id": key,
                "image": f"{key}.jpg",
                "split": split,
                "source": "audit",
                "verified": True,
                "labels": len(lines),
                "created_at": datetime.now(UTC).isoformat(),
            },
        )

    hard_neg_images = sorted((trn / "hard_negative" / "images").glob("*.jpg"))
    for image in hard_neg_images:
        key = image.stem
        if key in key_counts:
            continue
        shutil.copy2(image, target / "images" / "train" / f"{key}.jpg")
        (target / "labels" / "train" / f"{key}.txt").write_text("", encoding="utf-8")
        summary.hard_negatives += 1
        summary.split_counts["train"] = summary.split_counts.get("train", 0) + 1
        append_record(
            target / "manifest.jsonl",
            {
                "sample_id": key,
                "image": f"{key}.jpg",
                "split": "train",
                "source": "audit",
                "verified": True,
                "labels": 0,
                "created_at": datetime.now(UTC).isoformat(),
            },
        )

    model_classes = config.model_class_names()
    write_dataset_yaml(
        target / "dataset.yaml",
        model_classes,
        train="images/train",
        val="images/val",
        test="images/test",
    )
    for split in VALID_SPLITS:
        lines = sorted(f"images/{split}/{p.name}" for p in (target / "images" / split).glob("*.jpg"))
        if lines:
            (target / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "version": version,
        "label_space": config.training.label_space,
        "audit_training_root": str(trn),
        "built_at": datetime.now(UTC).isoformat(),
        "summary": {
            "positives": summary.positives,
            "labels_written": summary.labels_written,
            "hard_negatives": summary.hard_negatives,
            "skipped": summary.skipped,
            "split_counts": summary.split_counts,
        },
    }
    (target / "build.json").write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()