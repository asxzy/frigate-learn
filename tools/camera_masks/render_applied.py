#!/usr/bin/env python3
"""Render snapshots with generated masks filled, as Frigate applies them.

Produces one ``*_applied.jpg`` per camera (masked regions shaded so you can see
exactly what motion detection will ignore), plus a side-by-side contact sheet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLORS = {
    "timestamp": (255, 70, 70),
    "camera_name": (70, 170, 255),
    "roof": (70, 220, 120),
}
LABELS = {
    "timestamp": "timestamp/OSD text",
    "camera_name": "camera name text",
    "roof": "house roof / eaves",
}


def font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def render_applied(image: Image.Image, masks: list[dict], show_labels: bool = False) -> Image.Image:
    base = image.convert("RGBA")
    w, h = base.size
    mask_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(mask_layer)
    f = font(max(14, h // 55))
    for m in masks:
        pts = [(int(x * w), int(y * h)) for x, y in m["polygon"]]
        rgb = COLORS[m["category"]]
        draw.polygon(pts, fill=(*rgb, 120), outline=(*rgb, 255), width=max(1, h // 280))
        if show_labels:
            cx = int(sum(x for x, _ in pts) / len(pts))
            cy = int(sum(y for _, y in pts) / len(pts))
            draw.text((cx + 3, cy + 3), LABELS[m["category"]], font=f, fill=(255, 255, 255, 255),
                      stroke_width=2, stroke_fill=(0, 0, 0, 255))
    return Image.alpha_composite(base, mask_layer).convert("RGB")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", default="data/camera-masks")
    p.add_argument("--cameras", default="")
    args = p.parse_args()
    out = Path(args.dir)
    results = json.loads((out / "results.json").read_text())
    wanted = {c.strip() for c in args.cameras.split(",")} if args.cameras else None
    rendered = []
    for r in results:
        if wanted and r["camera"] not in wanted:
            continue
        snap = out / f"{r['camera']}.jpg"
        if not snap.exists() or not r["masks"]:
            continue
        image = Image.open(snap).convert("RGB")
        applied = render_applied(image, r["masks"])
        applied.save(out / f"{r['camera']}_applied.jpg", quality=90)
        rendered.append((r["camera"], image, applied))
        print(f"rendered {r['camera']}: {len(r['masks'])} masks")
    if rendered:
        thumb_w, thumb_h = 640, 400
        cols = 2
        rows = (len(rendered) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 30)), (25, 25, 25))
        d = ImageDraw.Draw(sheet)
        f = font(20)
        for i, (name, orig, applied) in enumerate(rendered):
            row, col = divmod(i, cols)
            x, y = col * thumb_w, row * (thumb_h + 30)
            a = applied.copy()
            a.thumbnail((thumb_w, thumb_h))
            sheet.paste(a, (x, y + 30))
            d.text((x + 8, y + 5), name, font=f, fill=(255, 255, 255))
        sheet.save(out / "applied_contact_sheet.jpg", quality=90)
        print(f"contact sheet: {out / 'applied_contact_sheet.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
