"""Harvest live-region false positives as detector-domain negatives.

The deployed model can fire on a region that holds none of the classes it was
trained for -- on 2026-11-30 camera2's empty food bowl scored `cat: 0.992` on
every inference -- while Frigate never creates an event for it. Three
independent reasons keep that failure out of the training set:

* Frigate's own false-positive button is a Frigate+ feature; on the free build
  the API answers "PLUS_API_KEY environment variable is not set".
* No event exists, so `collect` has nothing to fetch and `frigate_fp` has no
  row to attach the verdict to.
* The background miner tiles *sub-regions* of a frame, and a floor tile does not
  contain the bowl, so it never reproduces the input that fooled the model.

The image that fooled the model is the detector region canvas itself: the square,
black-padded crop Frigate feeds the network. This script rebuilds that canvas
from the camera's live frame, confirms with the label-aware reader that none of
the trained classes are present, and stores it as a `source="frigate_fp"`
sample, which the dataset builder already emits as a train-only empty-label
image.

Run: ``.venv/bin/python scripts/harvest_live_fp.py --camera camera2``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image

from frigate_learn.audit.decider import DeciderReconciler
from frigate_learn.config import load_config
from frigate_learn.db import Database
from frigate_learn.frigate.client import FrigateClient
from frigate_learn.frigate.region import materialize_detector_region
from frigate_learn.models import Sample, utcnow

DEFAULT_CONF = 0.25
DEFAULT_PRESENCE = 0.5


def _region_canvas(frame: Image.Image, side: int, out: Path) -> Image.Image:
    canvas = materialize_detector_region(frame, (0, 0, side, side), fill=0)
    canvas.save(out, format="PNG")
    return canvas


def _detections(model, path: Path, conf: float) -> list[tuple[str, float]]:
    result = model.predict(str(path), imgsz=320, conf=conf, verbose=False)[0]
    return [(result.names[int(b.cls)], float(b.conf)) for b in result.boxes]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", action="append", required=True)
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF)
    ap.add_argument("--presence", type=float, default=DEFAULT_PRESENCE)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    config = load_config("config.yaml")
    weights = args.weights or "data/training/yolo11l-v11l-lr3-cos20/weights/best.pt"
    from ultralytics import YOLO

    model = YOLO(weights)
    reader = DeciderReconciler(model="Mapika/decider-2b-vision", max_side=1024)
    tracked = list(config.classes)
    db = Database(config.database_path())
    db.migrate()
    client = FrigateClient(
        base_url=config.frigate.base_url,
        token=config.frigate.token,
        timeout_seconds=config.frigate.timeout_seconds,
    )
    scratch = config.background_dir() / "presence"
    scratch.mkdir(parents=True, exist_ok=True)
    stored = 0
    try:
        sizes = client.get_camera_frame_sizes()
        for camera in args.camera:
            size = sizes.get(camera)
            if size is None:
                print(f"{camera}: no detect size, skipped")
                continue
            frame_path = scratch / f"live-{camera}-{uuid.uuid4().hex}.jpg"
            try:
                client.download_live_region_frame(
                    camera,
                    frame_path,
                    height=size[1],
                    lag_seconds=config.collection.background.snapshot_lag,
                )
            except Exception as exc:
                print(f"{camera}: no servable recording ({exc})")
                frame_path.unlink(missing_ok=True)
                continue
            with Image.open(frame_path) as handle:
                frame = handle.convert("RGB")
            frame_path.unlink(missing_ok=True)

            side = max(size[0], size[1])
            canvas_path = scratch / f"canvas-{camera}-{uuid.uuid4().hex}.png"
            _region_canvas(frame, side, canvas_path)

            hits = _detections(model, canvas_path, args.conf)
            wanted = [(lbl, cf) for lbl, cf in hits if lbl in tracked]
            probs = reader.labels_present(canvas_path, tracked)
            worst = max(probs.items(), key=lambda kv: kv[1])
            print(
                f"{camera}: canvas {side}px  fired={wanted or 'none'}  "
                f"reader top={worst[0]} {worst[1]:.3f}"
            )
            if not wanted:
                canvas_path.unlink(missing_ok=True)
                continue
            if worst[1] >= args.presence:
                print(f"  reader agrees {worst[0]} is present -> NOT a negative, kept out")
                canvas_path.unlink(missing_ok=True)
                continue

            sample_id = str(uuid.uuid4())
            day = datetime.now(timezone.utc).strftime("%Y%m%d")
            dest = config.images_dir() / day / camera / f"{sample_id}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            canvas_path.replace(dest)
            label, score = max(wanted, key=lambda kv: kv[1])
            if args.dry_run:
                print(f"  would store {dest.name} as frigate_fp ({label} {score:.3f})")
                dest.unlink(missing_ok=True)
                continue
            with db.session() as session:
                session.add(
                    Sample(
                        id=sample_id,
                        camera=camera,
                        timestamp=time.time(),
                        event_id=None,
                        frame_index=0,
                        image_path=str(dest),
                        source="frigate_fp",
                        frigate_label=label,
                        frigate_score=score,
                        image_domain="detector_region",
                        status="collected",
                        created_at=utcnow(),
                    )
                )
                session.commit()
            stored += 1
            print(f"  stored {dest.name} as frigate_fp ({label} {score:.3f})")
    finally:
        client.close()
    print(json.dumps({"stored": stored}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
