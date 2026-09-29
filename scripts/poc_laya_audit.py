from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import sqlite3
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
AUDIT_ROOT = ROOT / "audit"
DB_PATH = ROOT / "data" / "frigate_learn.db"
OUT_DIR = ROOT / "poc" / "laya-audit"
CLASSES = ["person", "car", "cat"]

QA_PHASE_A = {
    "object_present": {
        "type": "noul",
        "instructions": "A concrete object is visible inside the detector box.",
    },
    "box_covers": {
        "type": "noul",
        "instructions": "The detector box tightly frames the whole object without truncation.",
    },
    "label": {
        "type": "choice",
        "instructions": "What object is inside the detector box? 'empty' if nothing.",
        "criteria": CLASSES + ["empty"],
    },
    "audit_decision": {
        "type": "choice",
        "instructions": "Keep this crop as training data only if an object is present and well framed.",
        "criteria": ["keep", "drop"],
    },
}

QA_PHASE_B = {
    "audit_decision": {
        "type": "choice",
        "instructions": (
            "Independent model readings of one detection crop are given: SAM "
            "reports a class, confidence and mask geometry; a blind visual model "
            "reports whether the box covers an object and its own class label. "
            "Keep the sample as training data only when an object is present, the "
            "box covers it, and both models agree on the class. Otherwise drop."
        ),
        "criteria": ["keep", "drop"],
    }
}


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def box_metrics(bbox, w, h):
    x1, y1, x2, y2 = (float(v) for v in bbox)
    x1c, y1c = max(0.0, min(x1, w)), max(0.0, min(y1, h))
    x2c, y2c = max(0.0, min(x2, w)), max(0.0, min(y2, h))
    bw, bh = max(x2c - x1c, 0.0), max(y2c - y1c, 0.0)
    area_frac = (bw * bh) / max(w * h, 1)
    return {
        "left_margin": round(x1c / w, 4),
        "top_margin": round(y1c / h, 4),
        "right_margin": round((w - x2c) / w, 4),
        "bottom_margin": round((h - y2c) / h, 4),
        "width_frac": round(bw / w, 4),
        "height_frac": round(bh / h, 4),
        "area_frac": round(area_frac, 4),
        "aspect": round(bw / max(bh, 1.0), 4),
    }


def pixel_stats(img: Image.Image, bbox):
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return {"empty_region": True}
    region = arr[y1:y2, x1:x2]
    gray = region @ np.array([0.299, 0.587, 0.114])
    r, g, b = region[..., 0], region[..., 1], region[..., 2]
    grad_y = np.abs(np.diff(gray, axis=0))
    grad_x = np.abs(np.diff(gray, axis=1))
    grad = np.sqrt(grad_x[:-1, :] ** 2 + grad_y[:, :-1] ** 2)
    return {
        "empty_region": False,
        "mean_luma": round(float(gray.mean()), 2),
        "luma_std": round(float(gray.std()), 2),
        "colorfulness": round(
            float(np.sqrt(((r - g) ** 2).mean()) + 0.3 * np.sqrt(((0.5 * (r + g) - b) ** 2).mean())), 2
        ),
        "edge_energy": round(float(grad.mean()), 2),
        "flat_fraction": round(float((grad < 4.0).mean()), 3),
        "region_area_frac": round(region.shape[0] * region.shape[1] / max(h * w, 1), 4),
    }


def phase_a_state(row, image) -> str:
    w, h = image.size
    bbox = row["bbox"]
    bm = box_metrics(bbox, w, h)
    px = pixel_stats(image, bbox)
    parts = [
        f"crop {w}x{h}",
        "box " + ",".join(str(round(v, 1)) for v in bbox),
        f"margins {bm['left_margin']},{bm['top_margin']},{bm['right_margin']},{bm['bottom_margin']}",
        f"area {bm['area_frac']} aspect {bm['aspect']}",
        f"score {round(row['frigate_score'], 2)}",
    ]
    if not px.get("empty_region"):
        parts.append(
            f"luma {px['mean_luma']}/{px['luma_std']} edge {px['edge_energy']} "
            f"flat {px['flat_fraction']} color {px['colorfulness']}"
        )
    return " ".join(parts)


def _hue_name(h):
    if h < 15 or h >= 345:
        return "red"
    if h < 45:
        return "orange"
    if h < 65:
        return "yellow"
    if h < 150:
        return "green"
    if h < 200:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 290:
        return "purple"
    return "pink"


def _colors_desc(region):
    r = region[..., 0]
    g = region[..., 1]
    b = region[..., 2]
    hsv = np.asarray(Image.fromarray(region.astype(np.uint8)).convert("HSV")).astype(np.float32)
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    mask = (chroma > 30) & (hsv[..., 2] > 40)
    luma_mean = float((0.299 * r + 0.587 * g + 0.114 * b).mean())
    tone = "dark" if luma_mean < 60 else ("bright" if luma_mean > 120 else "mid")
    if mask.sum() < max(12, int(region.shape[0] * region.shape[1] * 0.01)):
        return f"muted {tone}-gray tones"
    deg = hsv[..., 0] / 255.0 * 360.0
    hues = np.bincount((deg[mask] / 15).astype(int) % 24, minlength=24)
    top = int(np.argmax(hues))
    hue = _hue_name((top * 15 + 7.5) % 360)
    return f"{tone} {hue} tones"


def box_surround_contrast(luma_map, bbox):
    h, w = luma_map.shape
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    iw, ih = max(2, int((x2 - x1) * 0.2)), max(2, int((y2 - y1) * 0.2))
    ox1, oy1 = max(0, x1 - iw), max(0, y1 - ih)
    ox2, oy2 = min(w, x2 + iw), min(h, y2 + ih)
    box = float(luma_map[y1:y2, x1:x2].mean())
    ring = float(luma_map[oy1:oy2, ox1:ox2].mean())
    return abs(box - ring)


def _position_desc(bm):
    m = min(bm["left_margin"], bm["top_margin"], bm["right_margin"], bm["bottom_margin"])
    if m < 0.04:
        return "touching a crop edge"
    if m < 0.12:
        return "close to a crop edge"
    if m < 0.3:
        return "toward one side"
    return "centered"


def phase_a_state_descriptor(row, image) -> str:
    w, h = image.size
    bbox = row["bbox"]
    bm = box_metrics(bbox, w, h)
    px = pixel_stats(image, bbox)
    if px.get("empty_region"):
        return f"crop {w}x{h}. The detector box lies entirely outside the image."
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    luma_map = arr @ np.array([0.299, 0.587, 0.114])
    area = bm["area_frac"]
    size = "tiny" if area < 0.01 else ("small" if area < 0.05 else ("medium" if area < 0.15 else ("large" if area < 0.3 else "very large")))
    bright = "dark" if px["mean_luma"] < 40 else ("dim" if px["mean_luma"] < 80 else ("bright" if px["mean_luma"] < 140 else "very bright"))
    tex = "smooth and flat" if px["edge_energy"] < 2 else ("lightly textured" if px["edge_energy"] < 8 else ("textured" if px["edge_energy"] < 20 else "highly textured"))
    flat = "mostly uniform" if px["flat_fraction"] > 0.8 else ("partly uniform" if px["flat_fraction"] > 0.5 else "varied")
    contrast = box_surround_contrast(luma_map, bbox)
    stand = "does not stand out from its surroundings" if contrast < 8 else ("stands out moderately from its surroundings" if contrast < 25 else "stands out strongly from its surroundings")
    x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
    x2, y2 = min(w, int(bbox[2])), min(h, int(bbox[3]))
    region = arr[y1:y2, x1:x2]
    colors = _colors_desc(region)
    parts = [
        f"crop {w}x{h}.",
        f"The detector box covers a {size}, {bright}, {tex} region ({round(area * 100, 1)}% of the crop), mostly {flat} with {colors}; it {stand}.",
        f"The box is {_position_desc(bm)}.",
        f"Detector confidence {round(row['frigate_score'], 2)}.",
        f"numbers: area {round(area, 4)} luma {round(px['mean_luma'])}/{round(px['luma_std'])} edge {round(px['edge_energy'], 1)} flat {round(px['flat_fraction'], 2)} contrast {round(contrast, 1)}",
    ]
    return " ".join(parts)


def phase_b_state(row) -> str:
    sam = row.get("sam") or {}
    vlm = row.get("vlm") or {}
    geom = row.get("geometry") or {}
    state = {
        "sam": {
            "class": (sam.get("class_name") or "").lower(),
            "confidence": round(float(sam.get("confidence") or 0.0), 3),
            "mask_area": int(sam.get("mask_area") or 0),
        },
        "geometry": {
            "bbox_iou": round(float(geom.get("bbox_iou") or 0.0), 3),
            "mask_bbox_ratio": round(float(geom.get("mask_bbox_ratio") or 0.0), 3),
            "mask_frigate_containment": round(float(geom.get("mask_frigate_containment") or 0.0), 3),
        },
        "vlm": {
            "bbox_covers_object": bool(vlm.get("bbox_covers_object")),
            "class_label": (vlm.get("class_label") or "").lower(),
        },
        "frigate_label": (row["frigate_label"] or "").lower(),
    }
    return json.dumps(state)


def load_reference(limit):
    con = sqlite3.connect(DB_PATH)
    paths = dict(con.execute("SELECT id, image_path FROM samples"))
    con.close()
    rows = []
    for p in sorted(glob.glob(str(AUDIT_ROOT / "*" / "decision.json"))):
        sample_id = Path(p).parent.name
        doc = json.load(open(p))
        prov = doc.get("provenance") or {}
        source = prov.get("source") or {}
        dec = doc.get("decision") or {}
        row = {
            "sample_id": sample_id,
            "image_path": paths.get(sample_id),
            "status": dec.get("status"),
            "reason": dec.get("reason"),
            "failing_conditions": dec.get("failing_conditions") or [],
            "frigate_label": source.get("class_name"),
            "frigate_score": float(source.get("frigate_score") or 0.0),
            "bbox": source.get("bbox"),
            "sam": prov.get("sam"),
            "vlm": prov.get("vlm"),
            "geometry": prov.get("geometry"),
        }
        rows.append(row)
        if limit and len(rows) >= limit:
            break
    return rows


def make_agent():
    import laya_mlx as laya

    return laya.load("aac6fef/laya-mlx", dtype="float16")


def latency_benchmark(agent, n=50):
    state = "A delivery truck is parked in the driveway."
    questions = {
        "present": {"type": "noul", "instructions": "Is a vehicle present?"},
    }
    agent.predict(state, questions)
    lat = []
    t0 = time.perf_counter()
    for _ in range(n):
        s = time.perf_counter()
        agent.predict(state, questions)
        lat.append((time.perf_counter() - s) * 1000.0)
    wall = time.perf_counter() - t0
    lat.sort()
    return {
        "n": n,
        "q_per_second": round(n / wall, 1),
        "p50_ms": round(lat[n // 2], 2),
        "p95_ms": round(lat[min(int(n * 0.95), n - 1)], 2),
        "min_ms": round(lat[0], 2),
        "max_ms": round(lat[-1], 2),
    }


def clamp_prob(prob):
    try:
        return round(float(prob), 4)
    except (TypeError, ValueError):
        return None


def run_phase_a(agent, rows, style="numeric"):
    results = []
    lat = []
    for row in rows:
        image_path = row["image_path"]
        if not image_path or not os.path.isfile(image_path):
            row["_image_missing"] = True
            results.append({"sample_id": row["sample_id"], "error": "image_missing"})
            continue
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        state = phase_a_state(row, image) if style == "numeric" else phase_a_state_descriptor(row, image)
        t0 = time.perf_counter()
        out = agent.predict(state, QA_PHASE_A)
        dt = (time.perf_counter() - t0) * 1000.0
        lat.append(dt)
        answers = out["answers"]
        res = {
            "sample_id": row["sample_id"],
            "state": state,
            "latency_ms": round(dt, 2),
            "tokens": out.get("usage", {}).get("input_tokens"),
            "object_present": clamp_prob(answers["object_present"].get("noul")),
            "box_covers": clamp_prob(answers["box_covers"].get("noul")),
            "label": answers["label"].get("choice"),
            "label_probs": {
                k: clamp_prob(v) for k, v in answers["label"].get("probabilities", {}).items()
            },
            "audit_decision": answers["audit_decision"].get("choice"),
            "audit_probs": {
                k: clamp_prob(v) for k, v in answers["audit_decision"].get("probabilities", {}).items()
            },
        }
        results.append(res)
    return results, lat


def run_phase_b(agent, rows):
    results = []
    lat = []
    for row in rows:
        state = phase_b_state(row)
        t0 = time.perf_counter()
        out = agent.predict(state, QA_PHASE_B)
        dt = (time.perf_counter() - t0) * 1000.0
        lat.append(dt)
        answers = out["answers"]
        results.append(
            {
                "sample_id": row["sample_id"],
                "latency_ms": round(dt, 2),
                "audit_decision": answers["audit_decision"].get("choice"),
                "audit_probs": {
                    k: clamp_prob(v)
                    for k, v in answers["audit_decision"].get("probabilities", {}).items()
                },
            }
        )
    return results, lat


def confusion(ref_statuses, pred_statuses):
    keep = drop = 0
    cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for ref, pred in zip(ref_statuses, pred_statuses):
        rk = ref == "KEEP"
        pk = pred == "keep"
        if rk and pk:
            cm["tp"] += 1
        elif rk and not pk:
            cm["fn"] += 1
        elif not rk and pk:
            cm["fp"] += 1
        else:
            cm["tn"] += 1
        if rk:
            keep += 1
        else:
            drop += 1
    total = keep + drop
    acc = (cm["tp"] + cm["tn"]) / max(total, 1)
    drop_recall = cm["tn"] / max(drop, 1)
    drop_precision = cm["tn"] / max(cm["tn"] + cm["fn"], 1)
    return {
        "ref_keep": keep,
        "ref_drop": drop,
        "confusion": cm,
        "accuracy": round(acc, 4),
        "drop_recall": round(drop_recall, 4),
        "drop_precision": round(drop_precision, 4),
        "false_drop_of_keep": cm["fn"] / max(keep, 1),
        "majority_baseline_accuracy": round(max(keep, drop) / max(total, 1), 4),
    }


def triage_curve(rows, results_by_id):
    scores = []
    for row in rows:
        res = results_by_id.get(row["sample_id"])
        if not res or res.get("error"):
            continue
        p = res.get("object_present")
        if p is None:
            continue
        scores.append((1.0 - p, row["status"] == "KEEP"))
    scores.sort(reverse=True)
    n_drop = sum(1 for _, keep in scores if not keep)
    curve = []
    for t in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        flagged = [keep for s, keep in scores if s >= t]
        caught = sum(1 for keep in flagged if not keep)
        curve.append(
            {
                "threshold": t,
                "samples_skipped": len(flagged),
                "share_skipped": round(len(flagged) / max(len(scores), 1), 3),
                "ref_drops_caught": caught,
                "ref_drop_recall": round(caught / max(n_drop, 1), 3),
                "false_skips_of_keep": sum(1 for keep in flagged if keep),
            }
        )
    return curve


def run_probe(agent):
    probes = {
        "strong_person": (
            "crop 640x360 box [60,40,580,320] margins 0.09,0.11,0.09,0.11 "
            "area 0.65 aspect 1.9 score 0.92 luma 118/52 edge 38 flat 0.12 color 22"
        ),
        "strong_car": (
            "crop 640x360 box [40,140,600,300] margins 0.06,0.39,0.06,0.17 "
            "area 0.5 aspect 2.7 score 0.9 luma 96/34 edge 30 flat 0.2 color 9"
        ),
        "empty_box": (
            "crop 640x360 box [280,150,380,230] margins 0.44,0.42,0.41,0.36 "
            "area 0.05 aspect 1.1 score 0.51 luma 42/6 edge 1.1 flat 0.96 color 2"
        ),
        "dark_shadow": (
            "crop 640x360 box [150,90,500,340] margins 0.23,0.25,0.22,0.06 "
            "area 0.48 aspect 1.4 score 0.85 luma 18/9 edge 2.6 flat 0.85 color 1"
        ),
        "identity_desc_person": (
            "crop 1280x720. The detector box covers a large bright region; a "
            "bipedal figure with arms and a head occupies most of the box."
        ),
        "identity_desc_car": (
            "crop 1280x720. The detector box covers a wide low region; four "
            "wheels, a windshield and metal panels fill the box."
        ),
        "identity_desc_cat": (
            "crop 1280x720. The detector box covers a small fur-covered animal "
            "with pointy ears, whiskers and a long tail."
        ),
    }
    out = {}
    for name, state in probes.items():
        r = agent.predict(state, QA_PHASE_A)
        answers = r["answers"]
        out[name] = {
            "state": state,
            "tokens": r.get("usage", {}).get("input_tokens"),
            "object_present": clamp_prob(answers["object_present"].get("noul")),
            "box_covers": clamp_prob(answers["box_covers"].get("noul")),
            "label": answers["label"].get("choice"),
            "label_probs": {
                k: clamp_prob(v) for k, v in answers["label"].get("probabilities", {}).items()
            },
            "audit_decision": answers["audit_decision"].get("choice"),
        }
    return out


def crop_stats(crop_arr):
    g = crop_arr @ np.array([0.299, 0.587, 0.114])
    r, gr, b = crop_arr[..., 0], crop_arr[..., 1], crop_arr[..., 2]
    gy = np.abs(np.diff(g, axis=0))
    gx = np.abs(np.diff(g, axis=1))
    if gy.shape[0] and gx.shape[1]:
        grad = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
        edge = float(grad.mean())
        flat = float((grad < 4.0).mean())
    else:
        edge, flat = 0.0, 1.0
    return {
        "w": crop_arr.shape[1],
        "h": crop_arr.shape[0],
        "mean_luma": round(float(g.mean()), 2),
        "luma_std": round(float(g.std()), 2),
        "flat": round(flat, 3),
        "edge": round(edge, 2),
        "colorfulness": round(
            float(np.sqrt(((r - gr) ** 2).mean()) + 0.3 * np.sqrt(((0.5 * (r + gr) - b) ** 2).mean())), 2
        ),
    }


def phase_a_state_verify(row, image, flavor="numeric") -> str:
    w, h = image.size
    x1, y1 = max(0, int(row["bbox"][0])), max(0, int(row["bbox"][1]))
    x2, y2 = min(w, int(row["bbox"][2])), min(h, int(row["bbox"][3]))
    if x2 <= x1 or y2 <= y1:
        return f"empty crop at {w}x{h}"
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    crop = arr[y1:y2, x1:x2]
    cs = crop_stats(crop)
    if flavor == "descriptor":
        size = "tiny" if cs["w"] * cs["h"] < 0.01 * w * h else ("small" if cs["w"] * cs["h"] < 0.05 * w * h else ("medium" if cs["w"] * cs["h"] < 0.15 * w * h else ("large" if cs["w"] * cs["h"] < 0.3 * w * h else "very large")))
        bright = "dark" if cs["mean_luma"] < 40 else ("dim" if cs["mean_luma"] < 80 else ("bright" if cs["mean_luma"] < 140 else "very bright"))
        tex = "smooth and flat" if cs["edge"] < 2 else ("lightly textured" if cs["edge"] < 8 else ("textured" if cs["edge"] < 20 else "highly textured"))
        flat = "mostly uniform" if cs["flat"] > 0.8 else ("partly uniform" if cs["flat"] > 0.5 else "varied")
        return (
            f"crop {cs['w']}x{cs['h']} cut from a {w}x{h} camera frame. "
            f"The crop shows a {size}, {bright}, {tex} region, mostly {flat}, "
            f"color {cs['colorfulness']}. detector score {round(row['frigate_score'], 2)}"
        )
    return (
        f"crop {cs['w']}x{cs['h']} cut from a {w}x{h} camera frame. "
        f"luma {cs['mean_luma']}/{cs['luma_std']} edge {cs['edge']} flat {cs['flat']} "
        f"color {cs['colorfulness']}. detector score {round(row['frigate_score'], 2)}"
    )


def run_phase_verify(agent, rows, flavor="numeric"):
    results = []
    lat = []
    for row in rows:
        image_path = row["image_path"]
        if not image_path or not os.path.isfile(image_path):
            results.append({"sample_id": row["sample_id"], "error": "image_missing"})
            continue
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        fl = (row["frigate_label"] or "").strip().lower()
        state = phase_a_state_verify(row, image, flavor)
        questions = {
            "label_verify": {
                "type": "noul",
                "instructions": (
                    f"The crop contains the object predicted by the Frigate detector: "
                    f"a '{fl}'. Decide whether this claim is true for this crop."
                ),
            },
            "object_present": {
                "type": "noul",
                "instructions": "A concrete object is visible in the crop.",
            },
            "audit_decision": {
                "type": "choice",
                "instructions": "Keep this crop as training data only if a concrete object is present and the detector label matches it.",
                "criteria": ["keep", "drop"],
            },
        }
        t0 = time.perf_counter()
        out = agent.predict(state, questions)
        dt = (time.perf_counter() - t0) * 1000.0
        lat.append(dt)
        answers = out["answers"]
        res = {
            "sample_id": row["sample_id"],
            "state": state,
            "latency_ms": round(dt, 2),
            "tokens": out.get("usage", {}).get("input_tokens"),
            "frigate_label": fl,
            "label_verify": clamp_prob(answers["label_verify"].get("noul")),
            "object_present": clamp_prob(answers["object_present"].get("noul")),
            "audit_decision": answers["audit_decision"].get("choice"),
            "audit_probs": {
                k: clamp_prob(v)
                for k, v in answers["audit_decision"].get("probabilities", {}).items()
            },
        }
        results.append(res)
    return results, lat


def verify_label_gt_metrics(rows, results):
    by_id = {r["sample_id"]: r for r in results}

    def stats_for(positive, negative):
        tp = sum(1 for p in positive if p >= 0.5)
        fn = len(positive) - tp
        fp = sum(1 for p in negative if p >= 0.5)
        tn = len(negative) - fp
        return {
            "n_pos": len(positive),
            "n_neg": len(negative),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "accuracy": round((tp + tn) / max(len(positive) + len(negative), 1), 4),
            "recall": round(tp / max(len(positive), 1), 4),
            "precision": round(tp / max(tp + fp, 1), 4),
            "pos_mean": round(statistics.fmean(positive), 4) if positive else None,
            "neg_mean": round(statistics.fmean(negative), 4) if negative else None,
        }

    keep_p = []
    drop_p = []
    present_p = []
    absent_p = []
    per_class = {c: {"n": 0, "keep_hit": 0, "present_hit": 0} for c in CLASSES}
    for row in rows:
        res = by_id.get(row["sample_id"])
        if not res or res.get("label_verify") is None:
            continue
        p = res["label_verify"]
        cls = (row["frigate_label"] or "").lower()
        is_keep = row["status"] == "KEEP"
        ref_present = bool((row.get("vlm") or {}).get("class_label"))
        (keep_p if is_keep else drop_p).append(p)
        (present_p if ref_present else absent_p).append(p)
        if cls in per_class:
            per_class[cls]["n"] += 1
            if (p >= 0.5) == is_keep:
                per_class[cls]["keep_hit"] += 1
            if (p >= 0.5) == ref_present:
                per_class[cls]["present_hit"] += 1
    return {
        "vs_ref_keep": stats_for(keep_p, drop_p),
        "vs_ref_present": stats_for(present_p, absent_p),
        "per_class": {
            c: {
                "n": v["n"],
                "keep_accuracy": round(v["keep_hit"] / max(v["n"], 1), 4),
                "present_accuracy": round(v["present_hit"] / max(v["n"], 1), 4),
            }
            for c, v in per_class.items()
        },
    }


def ground_truth_label_metrics(rows, by_id):
    per = {c: {"n": 0, "hit": 0} for c in CLASSES}
    agreed = 0
    for row in rows:
        sam = str((row.get("sam") or {}).get("class_name") or "").strip().lower()
        vlm = str((row.get("vlm") or {}).get("class_label") or "").strip().lower()
        if sam not in CLASSES or vlm != sam:
            continue
        agreed += 1
        res = by_id.get(row["sample_id"]) or {}
        laya = res.get("label") or ""
        if laya == "empty":
            laya = ""
        per[sam]["n"] += 1
        if laya == sam:
            per[sam]["hit"] += 1
    hits = sum(v["hit"] for v in per.values())
    return {
        "agreed_samples": agreed,
        "overall_accuracy": round(hits / max(agreed, 1), 4),
        "per_class": {c: {"n": v["n"], "accuracy": round(v["hit"] / max(v["n"], 1), 4)} for c, v in per.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--bench-questions", type=int, default=50)
    ap.add_argument("--state-style", choices=["numeric", "descriptor", "verify"], default="numeric")
    ap.add_argument("--verify-state", choices=["numeric", "descriptor"], default="numeric")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    style = args.state_style

    rows = load_reference(args.limit)
    report = {"sample_count": len(rows), "classes": CLASSES}

    t0 = time.perf_counter()
    agent = make_agent()
    load_s = time.perf_counter() - t0
    report["load"] = {
        "seconds": round(load_s, 2),
        "rss_mb": round(rss_mb(), 0),
        "weights_bytes": _model_disk_bytes(agent),
    }

    import mlx.core as mx

    mx.metal.reset_peak_memory()
    bench = latency_benchmark(agent, args.bench_questions)
    report["latency_benchmark"] = bench
    report["agent_cfg"] = {
        "max_len": agent.cfg.get("max_len"),
        "head_max_len": agent.cfg.get("head_max_len"),
        "batch_size": agent.batch_size,
        "dtype": str(agent.dtype),
        "model": agent.model_id,
    }
    report["mlx_peak"] = {
        "after_benchmark_mb": round(float(mx.metal.get_peak_memory()) / 2**20, 1),
    }

    warm = [r for r in rows[:3]]
    if style == "verify":
        run_phase_verify(agent, warm, args.verify_state)
        t0 = time.perf_counter()
        phase_a, lat_a = run_phase_verify(agent, rows, args.verify_state)
        report["phase_a_wall_s"] = round(time.perf_counter() - t0, 2)
        report["phase_a_tokens"] = _pct([r.get("tokens") for r in phase_a if r.get("tokens")])
        report["phase_a_latency_ms"] = _pct(lat_a)
        by_id = {r["sample_id"]: r for r in phase_a if not r.get("error")}
        ref_statuses = [r["status"] for r in rows]
        pred_statuses = [by_id.get(r["sample_id"], {}).get("audit_decision", "keep") for r in rows]
        report["phase_a_decision"] = confusion(ref_statuses, pred_statuses)
        report["phase_a_label_gt"] = verify_label_gt_metrics(rows, phase_a)
    else:
        run_phase_a(agent, warm, style)
        t0 = time.perf_counter()
        phase_a, lat_a = run_phase_a(agent, rows, style)
        report["phase_a_wall_s"] = round(time.perf_counter() - t0, 2)
        report["probe"] = run_probe(agent)

        phase_a_tokens = [r.get("tokens") for r in phase_a if r.get("tokens")]
        report["phase_a_tokens"] = _pct(phase_a_tokens)

        by_id = {r["sample_id"]: r for r in phase_a if not r.get("error")}
        ref_statuses = [r["status"] for r in rows]
        pred_statuses = [by_id.get(r["sample_id"], {}).get("audit_decision", "keep") for r in rows]
        cm_a = confusion(ref_statuses, pred_statuses)
        report["phase_a_decision"] = cm_a
        report["phase_a_latency_ms"] = _pct(lat_a)
        report["phase_a_label_gt"] = ground_truth_label_metrics(rows, by_id)

        label_rows = []
        for row in rows:
            res = by_id.get(row["sample_id"])
            if not res:
                continue
            f = (row["frigate_label"] or "").lower()
            s = ((row.get("sam") or {}).get("class_name") or "").lower()
            v = ((row.get("vlm") or {}).get("class_label") or "").lower()
            lbl = (res.get("label") or "") if not (res.get("label") == "empty") else ""
            label_rows.append((res, f, s, v, lbl))
        report["phase_a_label"] = _label_metrics(label_rows)
        report["phase_a_noul"] = _noul_metrics(label_rows)
        report["phase_a_triage"] = triage_curve(rows, by_id)

    t0 = time.perf_counter()
    phase_b, lat_b = run_phase_b(agent, rows)
    report["phase_b_wall_s"] = round(time.perf_counter() - t0, 2)
    by_id_b = {r["sample_id"]: r for r in phase_b}
    pred_b = [by_id_b.get(r["sample_id"], {}).get("audit_decision", "keep") for r in rows]
    cm_b = confusion(ref_statuses, pred_b)
    report["phase_b_decision"] = cm_b
    report["phase_b_latency_ms"] = _pct(lat_b)
    report["mlx_peak"]["final_mb"] = round(float(mx.metal.get_peak_memory()) / 2**20, 1)
    report["final_rss_mb"] = round(rss_mb(), 0)

    shared_keys = [
        "sample_count",
        "classes",
        "load",
        "latency_benchmark",
        "agent_cfg",
        "mlx_peak",
        "phase_b_wall_s",
        "phase_b_decision",
        "phase_b_latency_ms",
        "final_rss_mb",
    ]
    summary_path = out_dir / "summary.json"
    merged = {}
    if summary_path.exists():
        try:
            merged = json.load(open(summary_path))
        except json.JSONDecodeError:
            merged = {}
    for k in (
        "phase_a_wall_s",
        "phase_a_tokens",
        "phase_a_decision",
        "phase_a_latency_ms",
        "phase_a_label_gt",
        "phase_a_label",
        "phase_a_noul",
        "phase_a_triage",
        "probe",
        "phase_a_verify",
    ):
        merged.pop(k, None)
    for k in shared_keys:
        if k in report:
            merged[k] = report[k]
    section = f"phase_a_verify_{args.verify_state}" if style == "verify" else f"phase_a_{style}"
    merged[section] = {
        k: v
        for k, v in report.items()
        if k.startswith("phase_a_") or k == "probe"
    }
    with open(summary_path, "w") as fh:
        json.dump(merged, fh, indent=2)
    with open(out_dir / f"{section}.jsonl", "w") as fh:
        for r in phase_a:
            fh.write(json.dumps(r) + "\n")
    with open(out_dir / "phase_b.jsonl", "w") as fh:
        for r in phase_b:
            fh.write(json.dumps(r) + "\n")
    with open(out_dir / "samples.json", "w") as fh:
        slim = [
            {
                "sample_id": r["sample_id"],
                "status": r["status"],
                "reason": r["reason"],
                "failing_conditions": r["failing_conditions"],
                "frigate_label": r["frigate_label"],
                "frigate_score": r["frigate_score"],
                "bbox": r["bbox"],
                "sam_class": (r.get("sam") or {}).get("class_name"),
                "vlm_label": (r.get("vlm") or {}).get("class_label"),
            }
            for r in rows
        ]
        json.dump(slim, fh, indent=1)

    print(json.dumps(report, indent=2, default=str))


def _model_disk_bytes(agent):
    model_dir = Path(agent.model_dir)
    total = 0
    for p in model_dir.rglob("*"):
        if p.is_file() or p.is_symlink():
            try:
                total += os.stat(p).st_size
            except OSError:
                pass
    return total


def _pct(lat):
    lat_sorted = sorted(lat)
    n = len(lat_sorted)
    return {
        "n": n,
        "p50_ms": round(lat_sorted[n // 2], 2) if n else None,
        "p95_ms": round(lat_sorted[min(int(n * 0.95), n - 1)], 2) if n else None,
        "mean_ms": round(statistics.fmean(lat_sorted), 2) if n else None,
    }


def _label_metrics(label_rows):
    from collections import Counter

    agg = {
        "agreement_with_sam": (0, 0),
        "agreement_with_vlm": (0, 0),
        "agreement_with_frigate": (0, 0),
        "empty_rate": 0.0,
    }
    agree_sam = agree_vlm = agree_frig = 0
    empty = 0
    sam_counts = Counter()
    laya_counts = Counter()
    for res, f, s, v, lbl in label_rows:
        if not lbl:
            empty += 1
        if s and lbl:
            agree_sam += int(lbl == s)
            sam_counts[s] += 1
        if v and lbl:
            agree_vlm += int(lbl == v)
        if f and lbl:
            agree_frig += int(lbl == f)
        laya_counts[lbl] += 1
    ents = max(len(label_rows), 1)
    ref_sam = [s for _, _, s, _, _ in label_rows if s]
    majority_sam = max(Counter(ref_sam).values()) if ref_sam else 0
    return {
        "n": len(label_rows),
        "laya_label_dist": dict(laya_counts),
        "sam_class_dist": dict(sam_counts),
        "agreement_with_sam": round(agree_sam / max(sum(1 for _, _, s, _, _ in label_rows if s), 1), 4),
        "agreement_with_vlm": round(agree_vlm / max(sum(1 for _, _, _, v, _ in label_rows if v), 1), 4),
        "agreement_with_frigate": round(agree_frig / max(len(label_rows), 1), 4),
        "empty_rate": round(empty / ents, 4),
        "sam_majority_baseline_agreement": round(majority_sam / max(len(ref_sam), 1), 4),
    }


def _noul_metrics(label_rows):
    present_t = sum(1 for res, _, _, v, _ in label_rows if (res.get("object_present") or 0) >= 0.5)
    ref_present = sum(1 for _, _, _, v, _ in label_rows if v)
    tp = sum(1 for res, _, _, v, _ in label_rows if (res.get("object_present") or 0) >= 0.5 and v)
    fp = sum(1 for res, _, _, v, _ in label_rows if (res.get("object_present") or 0) >= 0.5 and not v)
    fn = sum(1 for res, _, _, v, _ in label_rows if (res.get("object_present") or 0) < 0.5 and v)
    return {
        "n": len(label_rows),
        "ref_present": ref_present,
        "laya_present": present_t,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": len(label_rows) - tp - fp - fn,
    }


if __name__ == "__main__":
    main()