from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import poc_laya_audit as pla

OUT_DIR = ROOT / "poc" / "decider-audit"

QA_VLM = [
    {
        "key": "label",
        "text": "What object is inside the marked rectangle in the image?",
        "options": ["person", "car", "cat", "no object present"],
    },
    {
        "key": "covers",
        "text": "Does the marked rectangle in the image tightly cover the main object?",
        "options": ["yes", "no"],
    },
]

QA_CROP = [
    {
        "key": "label",
        "text": "What object is shown in the image?",
        "options": ["person", "car", "cat", "no object present"],
    },
]

CONTEXT = "You are auditing one object-detection crop from a security camera. Answer every question about the image."


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def load_model():
    import torch

    from decider.vision import VisionDecisionModel

    t0 = time.perf_counter()
    model = VisionDecisionModel("Mapika/decider-2b-vision", grad_ckpt=False)
    model.eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    load_s = time.perf_counter() - t0
    return model, device, load_s


def decide(agent, examples):
    inp = agent.prepare(examples)
    import torch

    with torch.no_grad():
        lg = agent.slot_logits(inp)
    probs = torch.softmax(lg.float(), -1)
    out = []
    for i, (_img, ex) in enumerate(examples):
        nq = len(ex.qs)
        row = {}
        for j, q in enumerate(ex.qs):
            p = probs[i * nq + j]
            row[j] = {
                "options": list(q.options),
                "text": q.text,
                "probs": [round(float(x), 4) for x in p[: len(q.options)]],
                "choice": q.options[int(p[: len(q.options)].argmax())],
            }
        out.append(row)
    return out


def crop_image(image, bbox):
    w, h = image.size
    x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
    x2, y2 = min(w, int(bbox[2])), min(h, int(bbox[3]))
    if x2 <= x1 or y2 <= y1:
        return image
    return image.crop((x1, y1, x2, y2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--variant", choices=["vlm", "crop", "both"], default="both")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from PIL import Image

    rows = pla.load_reference(args.limit)
    variants = ["vlm", "crop"] if args.variant == "both" else [args.variant]
    report = {"sample_count": len(rows), "classes": list(pla.CLASSES), "variants": variants}

    agent, device, load_s = load_model()
    report["load"] = {
        "seconds": round(load_s, 2),
        "device": device,
        "rss_mb": round(rss_mb(), 0),
        "weights_bytes": _weights_bytes(agent),
    }

    for variant in variants:
        results = {}
        lat = []
        prio = []
        for row in rows:
            imgs = _sample_images(row, variant)
            if not imgs:
                results[row["sample_id"]] = {"sample_id": row["sample_id"], "error": "image_missing"}
                continue
            prio.append((row, imgs[0]))
        warmup = prio[: min(args.batch, len(prio))]
        if warmup:
            from decider.infer import Example

            decide(
                agent,
                [
                    (img, Example(CONTEXT, _questions(variant, row)))
                    for row, img in warmup
                ],
            )
        t0 = time.perf_counter()
        for i in range(0, len(prio), args.batch):
            chunk = prio[i : i + args.batch]
            examples = []
            for row, img in chunk:
                from decider.infer import Example

                qs = _questions(variant, row)
                examples.append((img, Example(CONTEXT, qs)))
            s = time.perf_counter()
            answers = decide(agent, examples)
            dt = (time.perf_counter() - s) * 1000.0
            lat.append(dt)
            for (row, _img), ans in zip(chunk, answers):
                out = {"sample_id": row["sample_id"]}
                for j, q in enumerate(_questions(variant, row)):
                    out[q.key] = ans[j]
                results[row["sample_id"]] = out
        report[f"phase_decider_{variant}_wall_s"] = round(time.perf_counter() - t0, 2)
        report[f"phase_decider_{variant}_latency_ms"] = _pct(lat)
        report[f"phase_decider_{variant}"] = _metrics(rows, results, variant)
        with open(out_dir / f"phase_decider_{variant}.jsonl", "w") as fh:
            for r in results.values():
                fh.write(json.dumps(r) + "\n")

    report["final_rss_mb"] = round(rss_mb(), 0)
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2, default=str))


def _sample_images(row, variant):
    from PIL import Image

    image_path = row["image_path"]
    if not image_path or not os.path.isfile(image_path):
        return []
    with Image.open(image_path) as im:
        image = im.convert("RGB")
    if variant == "crop":
        return [crop_image(image, row["bbox"])]
    vlm_path = pla.AUDIT_ROOT / row["sample_id"] / "vlm.png"
    if os.path.isfile(vlm_path):
        with Image.open(vlm_path) as im:
            image = im.convert("RGB")
    if max(image.size) > 1024:
        image.thumbnail((1024, 1024), Image.LANCZOS)
    return [image]


def _questions(variant, row):
    from decider.infer import Q as _Q

    fl = (row["frigate_label"] or "").strip().lower()
    qs = []
    if variant == "vlm":
        specs = [
            ("label", QA_VLM[0]["text"], QA_VLM[0]["options"]),
            ("covers", QA_VLM[1]["text"], QA_VLM[1]["options"]),
            ("claimed", f"Does the image contain the object the detector labeled as '{fl}'?", ["yes", "no"]),
        ]
    else:
        specs = [
            ("label", QA_CROP[0]["text"], QA_CROP[0]["options"]),
            ("claimed", f"Does the image contain the object the detector labeled as '{fl}'?", ["yes", "no"]),
        ]
    out = []
    for key, text, opts in specs:
        q = _Q(text, opts)
        q.key = key
        out.append(q)
    return out


def _metrics(rows, results, variant):
    by_id = results
    gt = {"person": 0, "car": 0, "cat": 0, "": 0}
    agree_gt = 0
    agree_gt_n = 0
    per_class = {c: {"n": 0, "hit": 0} for c in pla.CLASSES}
    label_vs_frigate = 0
    covers_vs_vlm = 0
    covers_n = 0
    claimed_yes_n = 0
    claimed_yes_correct_keep = 0
    ref_keep = 0
    ref_drop = 0
    drop_hits = 0
    drop_preds = 0
    keep_wrong = 0
    for row in rows:
        res = by_id.get(row["sample_id"])
        if not res or res.get("error"):
            continue
        fl = (row["frigate_label"] or "").strip().lower()
        sam = str((row.get("sam") or {}).get("class_name") or "").strip().lower()
        vlm = str((row.get("vlm") or {}).get("class_label") or "").strip().lower()
        label = res["label"]["choice"]
        label_norm = "" if label == "no object present" else label
        is_keep = row["status"] == "KEEP"
        ref_keep += is_keep
        ref_drop += not is_keep
        if sam and vlm and sam == vlm and sam in pla.CLASSES:
            agree_gt_n += 1
            gt[sam] += 1
            if label_norm == sam:
                agree_gt += 1
                per_class[sam]["hit"] += 1
            per_class[sam]["n"] += 1
        label_vs_frigate += int(label_norm == fl)
        if variant == "vlm":
            covers = res["covers"]["choice"]
            ref_covers = bool((row.get("vlm") or {}).get("bbox_covers_object"))
            covers_n += 1
            covers_vs_vlm += int((covers == "yes") == ref_covers)
        claimed_yes = res["claimed"]["choice"] == "yes"
        claimed_yes_n += claimed_yes
        claimed_yes_correct_keep += int(claimed_yes == is_keep)
        present_ok = label_norm in pla.CLASSES
        covers_ok = True
        if variant == "vlm":
            covers_ok = res["covers"]["choice"] == "yes"
        agree_ok = label_norm == fl
        pred_keep = present_ok and covers_ok and agree_ok
        if not is_keep and not pred_keep:
            drop_hits += 1
        if not pred_keep:
            drop_preds += 1
        if is_keep and not pred_keep:
            keep_wrong += 1
    n = len(by_id)
    return {
        "n": n,
        "gt_agreed": agree_gt_n,
        "gt_dist": {k: v for k, v in gt.items() if v},
        "label_accuracy_vs_gt": round(agree_gt / max(agree_gt_n, 1), 4),
        "per_class_label_accuracy": {
            c: {"n": v["n"], "accuracy": round(v["hit"] / max(v["n"], 1), 4)}
            for c, v in per_class.items()
        },
        "label_agreement_with_frigate": round(label_vs_frigate / max(n, 1), 4),
        "covers_agreement_with_vlm": round(covers_vs_vlm / max(covers_n, 1), 4) if covers_n else None,
        "claimed_yes_share": round(claimed_yes_n / max(n, 1), 4),
        "claimed_accuracy_vs_ref_keep": round(claimed_yes_correct_keep / max(n, 1), 4),
        "decision": {
            "ref_keep": ref_keep,
            "ref_drop": ref_drop,
            "keep_pred_ok": ref_keep + ref_drop - drop_preds,
            "drop_hits": drop_hits,
            "drop_preds": drop_preds,
            "keep_wrong": keep_wrong,
            "accuracy": round((n - keep_wrong - (ref_drop - drop_hits)) / max(n, 1), 4),
            "drop_recall": round(drop_hits / max(ref_drop, 1), 4),
            "false_drop_of_keep": round(keep_wrong / max(ref_keep, 1), 4),
            "majority_baseline_accuracy": round(max(ref_keep, ref_drop) / max(n, 1), 4),
        },
    }


def _pct(lat):
    lat_sorted = sorted(lat)
    n = len(lat_sorted)
    return {
        "n": n,
        "p50_ms": round(lat_sorted[n // 2], 2) if n else None,
        "p95_ms": round(lat_sorted[min(int(n * 0.95), n - 1)], 2) if n else None,
        "mean_ms": round(statistics.fmean(lat_sorted), 2) if n else None,
    }


def _weights_bytes(_agent):
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache("Mapika/decider-2b-vision", "model.safetensors")
    if path and os.path.exists(path):
        return os.stat(path).st_size
    return None


if __name__ == "__main__":
    main()