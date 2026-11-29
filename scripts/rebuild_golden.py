"""Rebuild the golden dataset from verified crop samples.

The golden is the curated detection ground-truth the benchmark/gate evaluate
against, and it must live on the same distribution as training: the stored
region-crop images and their crop-space boxes. The benchmark's baseline is
the model whose detections collected the data, so each golden label is the
Frigate box the detector itself produced (stored region-normalised), for samples
accepted as real objects (the ``verified`` flag set by past VLM verification
passes, or the samples an audit KEEP decision endorses).

With ``--audit-keep`` only samples whose audit decision is KEEP are included:
the SAM+VLM audit is the curation step that separates real objects from
detector false positives, so peer-reviewed crops never pollute the golden.

Class ids in the golden YAML follow the configured class order
(``config.classes``), which is what the benchmark's classes list expects.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC
from pathlib import Path

from frigate_learn.config import load_config
from frigate_learn.dataset.yolo import YoloLine, bbox_to_yolo
from frigate_learn.db import Database
from frigate_learn.evaluation.golden import GoldenDataset

ROOT = Path(__file__).resolve().parents[1]


def _audit_keep_ids(audit_root: Path) -> set[str]:
    keep: set[str] = set()
    if not audit_root.is_dir():
        return keep
    for decision_path in sorted(audit_root.glob("*/decision.json")):
        try:
            payload = json.loads(decision_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        decision = payload.get("decision") or {}
        if decision.get("status") == "KEEP":
            keep.add(decision_path.parent.name)
    return keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument(
        "--audit-keep",
        action="store_true",
        help="include only samples whose audit decision is KEEP",
    )
    parser.add_argument(
        "--detector-labels",
        action="store_true",
        help="include every collected sample and label it with the Frigate "
        "detection box, ignoring the verified flag and audit decisions. This "
        "is the fallback curation the dataset builder already makes when "
        "`dataset.audited_only` is false: it cannot separate real objects "
        "from detector false positives, so the golden carries whatever "
        "precision the collecting detector had.",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))
    db = Database(config.database_path())
    version = config.evaluation.golden_dataset
    root = config.golden_dir() / version
    if root.exists():
        shutil.rmtree(root)
    golden = GoldenDataset.create(root, list(config.classes))

    classes = list(config.classes)
    class_id = {name: i for i, name in enumerate(classes)}
    audit_keep = (
        _audit_keep_ids(config.resolve(config.audit.output)) if args.audit_keep else None
    )

    kept = 0
    skipped = 0
    with db.session() as session:
        from frigate_learn.models import Sample

        query = session.query(Sample).filter(Sample.status == "collected")
        if audit_keep is None and not args.detector_labels:
            query = query.filter(Sample.verified == 1)
        samples = query.order_by(Sample.created_at.asc()).all()
        for sample in samples:
            if audit_keep is not None and sample.id not in audit_keep:
                skipped += 1
                continue
            if (
                sample.frigate_label not in class_id
                or sample.frigate_x1 is None
                or sample.frigate_y1 is None
                or sample.frigate_x2 is None
                or sample.frigate_y2 is None
                or not sample.image_path
                or not Path(sample.image_path).is_file()
            ):
                skipped += 1
                continue
            cx, cy, w, h = bbox_to_yolo(
                sample.frigate_x1, sample.frigate_y1, sample.frigate_x2, sample.frigate_y2
            )
            golden.add_image(
                sample.id,
                Path(sample.image_path),
                [YoloLine(class_id=class_id[sample.frigate_label], cx=cx, cy=cy, w=w, h=h)],
                camera=sample.camera,
                timestamp=sample.timestamp,
                source=sample.source,
            )
            kept += 1

    problems = golden.validate()
    payload = {
        "version": version,
        "classes": classes,
        "samples": kept,
        "skipped": skipped,
        "audit_keep": bool(args.audit_keep),
        "detector_labels": bool(args.detector_labels),
        "built_at": _now_iso(),
        "problems": problems,
    }
    (root / "build.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if problems:
        print("golden problems:", problems, file=sys.stderr)
        sys.exit(2)


def _now_iso() -> str:
    from datetime import datetime

    return datetime.now(UTC).isoformat()


if __name__ == "__main__":
    main()