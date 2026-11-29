#!/usr/bin/env python3
"""Generate Frigate motion masks from snapshots using SAM 3.1 text grounding."""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

PROMPTS: dict[str, list[str]] = {
    "timestamp": [
        "date and time text",
        "printed date and time on the image",
        "timestamp text",
    ],
    "camera_name": [
        "the name of the camera written in text",
        "camera name label",
        "the word printed in the corner of the image",
    ],
    "roof": [
        "roof of a house",
        "the roof of a building",
        "rooftop",
    ],
}

COLORS: dict[str, tuple[int, int, int]] = {
    "timestamp": (255, 60, 60),
    "camera_name": (60, 160, 255),
    "roof": (60, 220, 120),
}

FRIENDLY: dict[str, str] = {
    "timestamp": "SAM timestamp/OSD text",
    "camera_name": "SAM camera name text",
    "roof": "SAM house roof / eaves",
}


@dataclass
class MaskResult:
    category: str
    prompt: str
    score: float
    polygon: list[tuple[float, float]]
    area_norm: float
    source: str = "sam"


@dataclass
class CameraResult:
    camera: str
    snapshot: str | None = None
    image_size: tuple[int, int] | None = None
    masks: list[MaskResult] = field(default_factory=list)
    error: str | None = None
    source: str = ""


def http_json(client: httpx.Client, base: str, path: str, params: dict | None = None) -> Any:
    r = client.get(f"{base}{path}", params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def pick_snapshot(client: httpx.Client, base: str, cam: str, lookback: int = 7 * 86400) -> tuple[str, str]:
    now = int(time.time())
    segs = http_json(client, base, f"/api/{cam}/recordings", {"start": now - lookback, "end": now})
    if segs:
        seg = segs[-1]
        return "recording", str(int(seg["start_time"] + min(2.0, seg.get("duration", 10) / 2)))
    events = http_json(client, base, "/api/events", {"camera": cam, "limit": 5, "sort": "date_desc"})
    for ev in events:
        if ev.get("has_snapshot"):
            return "event", str(ev["id"])
    raise RuntimeError("no recording segments or event snapshots found")


def fetch_snapshot(client: httpx.Client, base: str, cam: str, out: Path, lookback: int) -> tuple[str, float]:
    source, ts = pick_snapshot(client, base, cam, lookback)
    if source == "recording":
        url = f"{base}/api/{cam}/recordings/{ts}/snapshot.jpg"
    else:
        url = f"{base}/api/events/{ts}/snapshot.jpg"
    r = client.get(url, params={"bbox": 0, "timestamp": 0} if source == "event" else None, timeout=60)
    r.raise_for_status()
    if not r.content.startswith(b"\xff\xd8"):
        raise RuntimeError(f"not a JPEG snapshot ({r.headers.get('content-type')})")
    out.write_bytes(r.content)
    return source, ts


def fixed_text_region(category: str, image: Image.Image | None = None) -> list[list[tuple[float, float]]]:
    """Conservative fixed rectangle for burned-in OSD text on these cameras.

    The doorbell prints its timestamp in the top-right corner while the
    Reolink cameras use top-left, so pick the side with more bright pixels.
    """
    if category == "timestamp":
        y1, y2 = 0.035, 0.105
        if image is not None:
            w, h = image.size
            arr = np.asarray(image.convert("L"))
            band = arr[int(h * y1):int(h * y2)]
            left = float(np.mean(band[: int(w * 0.35)] > 150))
            right = float(np.mean(band[int(w * 0.65):] > 150))
            if right > left:
                x1, x2 = 0.65, 0.95
            else:
                x1, x2 = 0.055, 0.33
        else:
            x1, x2 = 0.055, 0.33
    else:
        x1, y1, x2, y2 = 0.87, 0.90, 1.0, 0.99
    return [[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]]


def contrast_text_region(image: Image.Image, category: str) -> list[list[tuple[float, float]]]:
    """Detect bright burned-in text pixels in the screen corner regions.

    Works regardless of OCR language or font; the text is usually light-on-dark
    (timestamp) or bright-on-dark (camera name). Morphological closing joins
    glyphs into line-like components which become one padded rectangle.
    """
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    if category == "timestamp":
        y_off, x_off = int(h * 0.03), int(w * 0.05)
        roi = rgb[y_off:int(h * 0.10), x_off:int(w * 0.36)]
    else:
        y_off, x_off = int(h * 0.91), int(w * 0.88)
        roi = rgb[y_off:, x_off:]
    if roi.size == 0:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, w // 200), max(2, h // 300)))
    joined = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < w * 0.008 or bh < h * 0.005 or bw > w * 0.30 or bh > h * 0.06:
            continue
        if category == "camera_name":
            x += x_off
            y += y_off
        pad_x, pad_y = max(3, bw * 0.04), max(3, bh * 0.15)
        x1 = max(0.0, (x - pad_x) / w)
        y1 = max(0.0, (y - pad_y) / h)
        x2 = min(1.0, (x + bw + pad_x) / w)
        y2 = min(1.0, (y + bh + pad_y) / h)
        boxes.append([(round(x1, 4), round(y1, 4)), (round(x2, 4), round(y1, 4)),
                      (round(x2, 4), round(y2, 4)), (round(x1, 4), round(y2, 4))])
    return boxes


def ocr_text_boxes(image: Image.Image, category: str) -> list[list[tuple[float, float]]]:
    """Locate burned-in text via Tesseract, filtered by screen region and content.

    Tesseract is far more reliable than SAM for small rendered text. Returns
    normalized padded polygons (rectangles) around qualifying words.
    """
    import tempfile

    w, h = image.size
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        outputs = []
        for psm in (3, 6, 11):
            try:
                proc = subprocess.run(
                    ["tesseract", tmp.name, "stdout", "tsv", "--psm", str(psm)],
                    capture_output=True, text=True, timeout=60, check=True,
                )
                outputs.append(proc.stdout)
            except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                continue
    if not outputs:
        return []
    boxes: list[list[tuple[float, float]]] = []
    for output in outputs:
      for line in output.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        try:
            conf = float(cols[10])
            x, y, bw, bh = (int(cols[i]) for i in (6, 7, 8, 9))
            text = cols[11].strip()
        except (ValueError, IndexError):
            continue
        if conf < 20 or bw <= 0 or bh <= 0 or not text:
            continue
        cx, cy = x + bw / 2, y + bh / 2
        if category == "timestamp":
            if not (cy < h * 0.20 and re_digits(text) >= 3):
                continue
        elif category == "camera_name":
            if not (cy > h * 0.80 and bw > 20 and not re_digits(text)):
                continue
        else:
            continue
        pad_x, pad_y = max(4, bw * 0.05), max(4, bh * 0.15)
        x1 = max(0.0, (x - pad_x) / w)
        y1 = max(0.0, (y - pad_y) / h)
        x2 = min(1.0, (x + bw + pad_x) / w)
        y2 = min(1.0, (y + bh + pad_y) / h)
        boxes.append([(round(x1, 4), round(y1, 4)), (round(x2, 4), round(y1, 4)),
                      (round(x2, 4), round(y2, 4)), (round(x1, 4), round(y2, 4))])
    return boxes


def re_digits(text: str) -> int:
    return sum(ch.isdigit() for ch in text)


def load_sam(resolution: int, confidence: float, device: str, hf_repo: str):
    from sam3_mlx import build_sam3_image_model
    from sam3_mlx.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(device=device, checkpoint_path=None, load_from_HF=True, hf_repo=hf_repo)
    processor = Sam3Processor(model, resolution=resolution, device=device, confidence_threshold=confidence)
    return processor


def mask_to_polygon(mask: np.ndarray, epsilon: float, min_area: float) -> list[tuple[float, float]] | None:
    """Largest contour of a binary mask, simplified, in normalized coordinates."""
    h, w = mask.shape
    m = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if abs(cv2.contourArea(contour)) < min_area * w * h:
        return None
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon * max(w, h), True).reshape(-1, 2)
    if len(approx) < 3:
        return None
    poly = [(round(float(x) / w, 4), round(float(y) / h, 4)) for x, y in approx]
    return poly


def merge_polygons(polys: list[list[tuple[float, float]]], distance: float) -> list[list[tuple[float, float]]]:
    """Greedily merge overlapping/nearby polygons via axis-aligned bounding boxes."""
    if not polys:
        return []
    boxes = []
    for p in polys:
        xs = [x for x, _ in p]
        ys = [y for _, y in p]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))

    def expanded_overlap(a, b):
        return not (
            a[2] + distance < b[0] or b[2] + distance < a[0]
            or a[3] + distance < b[1] or b[3] + distance < a[1]
        )

    parent = list(range(len(polys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if expanded_overlap(boxes[i], boxes[j]):
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b

    groups: dict[int, list[int]] = {}
    for i in range(len(polys)):
        groups.setdefault(find(i), []).append(i)
    merged = []
    for indices in groups.values():
        xs = []
        ys = []
        for i in indices:
            xs.extend(x for x, _ in polys[i])
            ys.extend(y for _, y in polys[i])
        # convex hull of the merged point cloud keeps the mask outline tight
        pts = np.array([[x, y] for x, y in zip(xs, ys)], dtype=np.float32).reshape(-1, 1, 2)
        hull = cv2.convexHull(pts).reshape(-1, 2)
        merged.append([(round(float(x), 4), round(float(y), 4)) for x, y in hull])
    return merged


def run_sam_on_image(processor, image: Image.Image, category: str, score_floor: float,
                     max_detections: int, epsilon: float, min_area: float,
                     merge_distance: float) -> tuple[list[list[tuple[float, float]]], list[float]]:
    import mlx.core as mx

    w, h = image.size
    polys: list[list[tuple[float, float]]] = []
    scores: list[float] = []
    state = processor.set_image(np.asarray(image.convert("RGB")))
    for prompt in PROMPTS[category]:
        state = processor.set_text_prompt(prompt, state)
        scores_arr = state.get("scores")
        if scores_arr is None:
            continue
        mx.eval(scores_arr)
        scores_np = np.asarray(scores_arr).reshape(-1)
        masks = state.get("masks")
        if masks is None:
            masks = []
        else:
            mx.eval(*masks)
        order = np.argsort(-scores_np)
        kept = 0
        for i in order:
            if kept >= max_detections:
                break
            score = float(scores_np[i])
            if score < score_floor or i >= len(masks):
                continue
            mask = np.asarray(masks[i], dtype=bool).squeeze()
            poly = mask_to_polygon(mask, epsilon, min_area)
            if poly is None:
                continue
            polys.append(poly)
            scores.append(score)
            kept += 1
    deduped = dedupe_polygons(list(zip(polys, scores)))
    if category == "roof":
        # Reject SAM proposals that blanket a large part of the frame: these
        # are usually an awning/wall misread as a roof and would starve motion.
        deduped = [
            (p, s) for p, s in deduped
            if (max(x for x, _ in p) - min(x for x, _ in p))
            * (max(y for _, y in p) - min(y for _, y in p)) <= 0.20
        ]
        deduped = deduped[:12]
    if merge_distance > 0:
        merged = merge_polygons([p for p, _ in deduped], merge_distance)
        return merged, [s for _, s in deduped[:len(merged)]]
    return [p for p, _ in deduped], [s for _, s in deduped]


def dedupe_polygons(
    items: list[tuple[list[tuple[float, float]], float]], iou_threshold: float = 0.6
) -> list[tuple[list[tuple[float, float]], float]]:
    """Drop polygons that substantially overlap an already-kept one."""
    def bbox(poly):
        xs = [x for x, _ in poly]
        ys = [y for _, y in poly]
        return min(xs), min(ys), max(xs), max(ys)

    kept: list[tuple[list[tuple[float, float]], float]] = []
    for poly, score in sorted(items, key=lambda it: -it[1]):
        bx = bbox(poly)
        duplicate = False
        for other, _ in kept:
            ox = bbox(other)
            ix = max(0.0, min(bx[2], ox[2]) - max(bx[0], ox[0]))
            iy = max(0.0, min(bx[3], ox[3]) - max(bx[1], ox[1]))
            inter = ix * iy
            area = max(0.0, bx[2] - bx[0]) * (bx[3] - bx[1])
            other_area = max(0.0, ox[2] - ox[0]) * (ox[3] - ox[1])
            union = area + other_area - inter
            if union > 0 and inter / union >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append((poly, score))
    return kept


def coords_string(poly: list[tuple[float, float]]) -> str:
    return ",".join(f"{x:.3f},{y:.3f}" for x, y in poly)


def make_overlay(image: Image.Image, result: CameraResult) -> Image.Image:
    overlay = image.convert("RGBA")
    layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    w, h = image.size
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", max(16, h // 40))
    except OSError:
        font = ImageFont.load_default()
    for m in result.masks:
        pts = [(int(x * w), int(y * h)) for x, y in m.polygon]
        rgb = COLORS[m.category]
        draw.polygon(pts, fill=(*rgb, 45), outline=(*rgb, 220), width=max(1, h // 360))
        cx = int(sum(x for x, _ in pts) / len(pts))
        cy = int(sum(y for _, y in pts) / len(pts))
        label = f"{m.category} {m.score:.2f}"
        draw.text((cx + 4, cy + 4), label, font=font, fill=(*rgb, 255),
                  stroke_width=1, stroke_fill=(0, 0, 0, 255))
    return Image.alpha_composite(overlay, layer).convert("RGB")


def yaml_fragment(results: list[CameraResult]) -> str:
    out: dict[str, Any] = {}
    for r in results:
        if not r.masks or r.error:
            continue
        masks: dict[str, Any] = {}
        counter = {c: 0 for c in PROMPTS}
        for m in r.masks:
            counter[m.category] += 1
            name = f"sam_{m.category}_{counter[m.category]}"
            masks[name] = {
                "friendly_name": FRIENDLY[m.category],
                "enabled": True,
                "coordinates": coords_string(m.polygon),
            }
        out[r.camera] = {"motion": {"mask": masks}}
    return yaml.safe_dump(out, sort_keys=False, allow_unicode=True)


def write_review_page(out: Path, results: list[CameraResult]) -> None:
    cards = []
    for r in results:
        if r.error:
            cards.append(
                f'<div class="card"><h2>{html.escape(r.camera)}</h2>'
                f'<p class="error">ERROR: {html.escape(r.error)}</p></div>'
            )
            continue
        overlay = out / f"{r.camera}_overlay.jpg"
        masks = "\n".join(
            f"<li><b>{html.escape(m.category)}</b> score={m.score:.2f} "
            f"area={m.area_norm:.3%}<br><code>{html.escape(coords_string(m.polygon))}</code></li>"
            for m in r.masks
        ) or "<li>No masks generated</li>"
        cards.append(
            f'<div class="card"><h2>{html.escape(r.camera)}</h2>'
            f'<p>source: {html.escape(r.source)} | image: {r.image_size}</p>'
            f'<img src="{html.escape(overlay.name)}" alt="{html.escape(r.camera)}">'
            f'<ul>{masks}</ul></div>'
        )
    page = """<!doctype html><meta charset="utf-8"><title>SAM Camera Masks Review</title>
<style>
body{font-family:system-ui;background:#111;color:#eee;margin:24px}
.card{background:#1c1c1c;border-radius:10px;padding:16px;margin:16px 0;max-width:1100px}
.card img{max-width:100%;border-radius:6px}
ul{font-size:13px;line-height:1.5} code{color:#8fd}
.error{color:#f77}
h1{margin-bottom:4px}
</style><h1>SAM Camera Motion Masks</h1>
<p>Generated proposals only. Review before applying to Frigate. Colors: red=timestamp,
blue=camera name, green=roof.</p>
""" + "\n".join(cards)
    (out / "review.html").write_text(page)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://192.168.1.210:5000")
    p.add_argument("--output-dir", default="data/camera-masks")
    p.add_argument("--resolution", type=int, default=686, help="SAM ViT resolution (multiple of 14)")
    p.add_argument("--confidence", type=float, default=0.25, help="SAM grounding score floor")
    p.add_argument("--detection-confidence", type=float, default=0.25, help="per-detection score floor")
    p.add_argument("--max-detections", type=int, default=12, help="max SAM detections per prompt")
    p.add_argument("--epsilon", type=float, default=0.004, help="polygon simplification tolerance (normalized)")
    p.add_argument("--min-area", type=float, default=0.0002, help="min contour area fraction")
    p.add_argument("--merge-distance", type=float, default=0.0, help="bbox merge gap (normalized); 0 keeps individual mask outlines")
    p.add_argument("--cameras", default="", help="comma-separated camera names (default: all)")
    p.add_argument("--device", default="mlx")
    p.add_argument("--hf-repo", default="mlx-community/sam3-image")
    p.add_argument("--lookback-days", type=int, default=7)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--sam-only", action="store_true", help="skip snapshot download, reuse cached frames")
    p.add_argument("--no-ocr", action="store_true", help="disable Tesseract text localization (use SAM for text)")
    p.add_argument("--merge-existing", action="store_true", help="merge results with existing results.json (for partial re-runs)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.resolution % 14:
        raise SystemExit("--resolution must be a multiple of 14")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(follow_redirects=True)
    base = args.base_url.rstrip("/")
    try:
        config = http_json(client, base, "/api/config")
        cameras = sorted((config.get("cameras") or {}).keys())
        if args.cameras:
            wanted = {c.strip() for c in args.cameras.split(",")}
            cameras = [c for c in cameras if c in wanted]
        results: list[CameraResult] = []
        processor = None
        for cam in cameras:
            result = CameraResult(camera=cam)
            results.append(result)
            snap = out / f"{cam}.jpg"
            try:
                if args.sam_only:
                    if not snap.exists():
                        raise RuntimeError("no cached snapshot")
                    result.source = "cached"
                else:
                    result.source, ts = fetch_snapshot(client, base, cam, snap, args.lookback_days * 86400)
                    print(f"[{cam}] snapshot via {result.source} @ {ts}", flush=True)
                image = Image.open(snap).convert("RGB")
                result.image_size = image.size
                result.snapshot = snap.name
            except Exception as exc:
                result.error = f"snapshot: {exc}"
                print(f"[{cam}] {result.error}", flush=True)
                continue
            if processor is None:
                print("loading SAM 3.1...", flush=True)
                processor = load_sam(args.resolution, args.detection_confidence, args.device, args.hf_repo)
            for category in PROMPTS:
                try:
                    if category in ("timestamp", "camera_name") and not args.no_ocr:
                        boxes = ocr_text_boxes(image, category)
                        source = "ocr"
                        if not boxes:
                            boxes = fixed_text_region(category)
                            source = "fixed-osd-band"
                        items = dedupe_polygons([(p, 0.9) for p in boxes])
                    else:
                        items = list(zip(*run_sam_on_image(
                            processor, image, category, args.confidence, args.max_detections,
                            args.epsilon, args.min_area, args.merge_distance,
                        )))
                        source = "sam"
                    for poly, score in items:
                        xs = [x for x, _ in poly]
                        ys = [y for _, y in poly]
                        result.masks.append(MaskResult(
                            category=category,
                            prompt=source,
                            score=round(score, 4),
                            polygon=poly,
                            area_norm=round((max(xs) - min(xs)) * (max(ys) - min(ys)), 5),
                        ))
                    print(f"[{cam}] {category}: {len(items)} polygons ({source})", flush=True)
                except Exception as exc:
                    print(f"[{cam}] {category} failed: {exc}", flush=True)
            overlay = make_overlay(image, result)
            overlay.save(out / f"{cam}_overlay.jpg", quality=88)
        if args.merge_existing and (out / "results.json").exists():
            existing = json.loads((out / "results.json").read_text())
            by_name = {r["camera"]: r for r in existing}
            for r in results:
                by_name[r.camera] = asdict(r)
            restored = []
            for name in sorted(by_name):
                data = dict(by_name[name])
                data["masks"] = [MaskResult(**m) for m in data.get("masks", [])]
                data["image_size"] = tuple(data["image_size"]) if data.get("image_size") else None
                restored.append(CameraResult(**data))
            results = restored
        (out / "generated_masks.yaml").write_text(yaml_fragment(results))
        payload = [asdict(r) for r in results]
        (out / "results.json").write_text(json.dumps(payload, indent=2))
        write_review_page(out, results)
        ok = sum(1 for r in results if r.masks and not r.error)
        print(f"\nDone: {ok}/{len(results)} cameras produced masks. Review: {out / 'review.html'}")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
