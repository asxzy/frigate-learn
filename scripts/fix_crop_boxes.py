"""Recompute stored crop boxes for samples collected before the region-crop
box conversion fix.

Crop-mode collection previously stored the Frigate event box verbatim
(frame-relative normalized), but the stored image is the server-side region
crop. This rewrites each row's frigate_* box to crop-relative coordinates by
replicating the server crop geometry (frigate.region), validated against the
actual stored crop width: the server width formula must reproduce the on-disk
width or the row is skipped untouched.

Idempotence is guarded by a marker file under the data root; delete it to
re-run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

from frigate_learn.config import load_config
from frigate_learn.frigate.client import FrigateClient
from frigate_learn.frigate.region import region_crop_geometry, served_crop_width

ROOT = Path(__file__).resolve().parents[1]
MARKER = "data/.crop_box_conversion_done"


def main() -> None:
    config = load_config(ROOT / "config.yaml")
    marker = ROOT / MARKER
    if marker.exists():
        print("already converted; delete", marker, "to re-run")
        return
    client = FrigateClient(
        base_url=config.frigate.base_url,
        token=config.frigate.token,
        timeout_seconds=config.frigate.timeout_seconds,
        max_retries=1,
    )
    sizes = client.get_camera_frame_sizes()
    client.close()
    if not sizes:
        print("no camera frame sizes from /api/config", file=sys.stderr)
        sys.exit(1)

    import sqlite3

    conn = sqlite3.connect(ROOT / "data/frigate_learn.db")
    rows = conn.execute(
        "SELECT id, camera, image_path, frigate_x1, frigate_y1, frigate_x2, frigate_y2 "
        "FROM samples WHERE frigate_x1 IS NOT NULL"
    ).fetchall()
    fixed = 0
    skipped = 0
    mismatched = []
    for sid, camera, image_path, x1, y1, x2, y2 in rows:
        size = sizes.get(camera)
        if size is None:
            mismatched.append((sid, "no frame size"))
            continue
        path = ROOT / image_path
        if not path.is_file():
            mismatched.append((sid, "missing image"))
            continue
        with Image.open(path) as img:
            width, height = img.size
        geom = region_crop_geometry(size[0], size[1], (x1, y1, x2, y2), height)
        if geom is None:
            mismatched.append((sid, "degenerate"))
            continue
        crop_w, crop_h, crop_box = geom
        if served_crop_width(crop_w, crop_h, height) != width:
            mismatched.append((sid, f"width {width} != {served_crop_width(crop_w, crop_h, height)}"))
            continue
        conn.execute(
            "UPDATE samples SET frigate_x1=?, frigate_y1=?, frigate_x2=?, frigate_y2=? WHERE id=?",
            (*crop_box, sid),
        )
        fixed += 1
    conn.commit()
    conn.close()
    marker.write_text(json.dumps({"fixed": fixed, "skipped": skipped}), encoding="utf-8")
    print(json.dumps({"fixed": fixed, "skipped": skipped, "mismatched": mismatched[:10], "mismatch_count": len(mismatched)}, indent=2))


if __name__ == "__main__":
    main()