"""Bounded PoC: do detector-domain padding negatives remove the 'black = cat' response?"

Builds a temp dataset = a subset of the v007 train split + synthetic object-free
detector-domain regions (frame content pasted onto a black square canvas, exactly
how Frigate's yuv_crop_and_resize builds a clipped region), fine-tunes from the
deployed v007 weights, then probes pure black and the real deck padded region.
"""
from __future__ import annotations

import glob
import json
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

SRC = Path("data/datasets/v007")
OUT = Path("/tmp/padfix")
random.seed(1234)
np.random.seed(1234)

if OUT.exists():
    shutil.rmtree(OUT)
for split in ("train", "val"):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)


def link_split(split):
    names = []
    for img in sorted(glob.glob(str(SRC / "images" / split / "*"))):
        lab = SRC / "labels" / split / (Path(img).stem + ".txt")
        names.append((img, lab if lab.exists() else None))
    return names


train_all = link_split("train")
val_all = link_split("val")

# keep every image that carries a cat or dog box, sample the rest
def has_class(lab, classes):
    if lab is None:
        return False
    for line in lab.read_text().splitlines():
        p = line.split()
        if p and int(float(p[0])) in classes:
            return True
    return False


rare = [t for t in train_all if has_class(t[1], {15, 16})]
other = [t for t in train_all if t not in rare]
random.shuffle(other)
subset = rare + other[: 900 - len(rare)]
print(f"train subset: {len(subset)} (rare={len(rare)})  val: {len(val_all)}")

for i, (img, lab) in enumerate(subset):
    stem = f"t{i:05d}"
    shutil.copy(img, OUT / "images" / "train" / f"{stem}{Path(img).suffix}")
    if lab is not None:
        shutil.copy(lab, OUT / "labels" / "train" / f"{stem}.txt")
    else:
        (OUT / "labels" / "train" / f"{stem}.txt").write_text("")
for i, (img, lab) in enumerate(val_all):
    stem = f"v{i:05d}"
    shutil.copy(img, OUT / "images" / "val" / f"{stem}{Path(img).suffix}")
    if lab is not None:
        shutil.copy(lab, OUT / "labels" / "val" / f"{stem}.txt")
    else:
        (OUT / "labels" / "val" / f"{stem}.txt").write_text("")

# --- object-free detector-domain negatives -------------------------------
bg_images = []
manifest = Path("data/background/manifest.jsonl")
if manifest.is_file():
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        p = Path(rec["image"])
        if p.is_file():
            bg_images.append(p)
print(f"object-free source tiles available: {len(bg_images)}")

N_NEG = 450
for i in range(N_NEG):
    mode = i % 5
    if mode == 0 or not bg_images:
        size = random.choice([320, 480, 640, 850])
        canvas = np.zeros((size, size, 3), np.uint8)
    else:
        tile = cv2.imread(str(random.choice(bg_images)))
        if tile is None:
            continue
        size = random.choice([320, 480, 640, 850, 1024])
        canvas = np.zeros((size, size, 3), np.uint8)
        scale = random.uniform(0.4, 1.0)
        h = max(16, int(tile.shape[0] * scale))
        w = max(16, int(tile.shape[1] * scale))
        tile = cv2.resize(tile, (w, h), interpolation=cv2.INTER_AREA)
        mode_pos = i % 4
        if mode_pos == 0:
            x, y = 0, 0
        elif mode_pos == 1:
            x, y = size - w, 0
        elif mode_pos == 2:
            x, y = 0, size - h
        else:
            x, y = random.randint(0, max(0, size - w)), random.randint(0, max(0, size - h))
        x, y = max(0, x), max(0, y)
        canvas[y : y + h, x : x + w] = tile[: size - y, : size - x]
    stem = f"neg{i:04d}"
    cv2.imwrite(str(OUT / "images" / "train" / f"{stem}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    (OUT / "labels" / "train" / f"{stem}.txt").write_text("")

names = {}
for line in (SRC / "dataset.yaml").read_text().splitlines():
    if line.strip().startswith(tuple("0123456789")):
        k, v = line.split(":", 1)
        names[int(k)] = v.strip()
yaml = ["path: " + str(OUT), "train: images/train", "val: images/val", "names:"] + [
    f"  {k}: {v}" for k, v in sorted(names.items())
]
(OUT / "dataset.yaml").write_text("\n".join(yaml) + "\n")
print("dataset written:", OUT)

# --- fine-tune from the deployed weights ---------------------------------
model = YOLO("data/training/yolov8s-v007/weights/best.pt")
model.train(
    data=str(OUT / "dataset.yaml"),
    epochs=10,
    imgsz=320,
    batch=16,
    device="mps",
    seed=1234,
    lr0=0.002,
    project="/tmp/padfix-run",
    name="padfix",
    exist_ok=True,
    plots=False,
    val=True,
    workers=4,
)

tuned = YOLO("/tmp/padfix-run/padfix/weights/best.pt")
base = YOLO("data/training/yolov8s-v007/weights/best.pt")

frame = cv2.imread("/tmp/catsnaps/frame_deck.jpg")
deck_region = np.zeros((1676, 1676, 3), np.uint8)
deck_region[0 : frame.shape[0], 0 : frame.shape[1]] = frame

probes = {
    "pure black": np.zeros((320, 320, 3), np.uint8),
    "pure gray": np.full((320, 320, 3), 114, np.uint8),
    "deck padded region": deck_region,
}


def probe(m, img, conf=0.05):
    r = m.predict(img, imgsz=320, conf=conf, verbose=False, device="cpu")[0]
    return sorted(
        [(m.names[int(b.cls)], round(float(b.conf), 3)) for b in r.boxes], key=lambda t: -t[1]
    )[:3]


print("\n================ PROBE RESULTS ================")
for name, img in probes.items():
    print(f"{name:22s} v007={probe(base, img)}")
    print(f"{'':22s} tuned={probe(tuned, img)}")

# cat recall on the held-out v007 val split
cat_gt = 0
for img, lab in val_all:
    if lab and has_class(lab, {15}):
        cat_gt += sum(
            1
            for line in lab.read_text().splitlines()
            if line.split() and int(float(line.split()[0])) == 15
        )
for tag, m in (("v007", base), ("tuned", tuned)):
    found = 0
    for img, lab in val_all:
        if not (lab and has_class(lab, {15})):
            continue
        r = m.predict(img, imgsz=320, conf=0.25, verbose=False, device="cpu")[0]
        found += sum(1 for b in r.boxes if m.names[int(b.cls)] == "cat")
    print(f"val cat GT={cat_gt}  {tag} cat detections={found}")
print("done")
