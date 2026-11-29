"""Rebuild a dataset version with session-safe splits.

The legacy `dataset build` assigns each sample independently from a hash of its
sample id (`frigate_learn.dataset.splits.assign_split`), so crops of one event
land on both sides of a split. `v022` has 259 of 512 sessions spanning more than
one split, which the new pipeline's split validator refuses — correctly, because
validation on leaked data measures memorisation.

This rewrites `images/` and `labels/` into session-safe splits without touching
the source pixels: whole sessions are assigned to one split, weighted so the
resulting sample counts match the requested ratios. It writes a new version
directory and never mutates its input.

Usage:
    python tools/session_resplit.py SOURCE DEST [--ratios 0.8,0.1,0.1] [--seed NAME]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")
SESSION_BUCKET_SECONDS = 6 * 3600


def _bucket(key: str, seed: str) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / (1 << 64)


def _load_manifest(source: Path) -> list[dict]:
    path = source / "manifest.jsonl"
    if not path.is_file():
        raise SystemExit(f"{path} not found: not a built dataset version")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _session_key(row: dict) -> str:
    key = row.get("session")
    if key:
        return key
    camera = row.get("camera")
    timestamp = row.get("timestamp")
    if camera is not None and timestamp is not None:
        return f"{camera}@{int(timestamp // SESSION_BUCKET_SECONDS)}"
    return f"orphan@{row['sample_id']}"


def _group_sessions(rows: list[dict]) -> dict[str, list[dict]]:
    sessions: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        sessions[_session_key(row)].append(row)
    return dict(sessions)


def _assign(sessions: dict[str, list[dict]], ratios: dict[str, float], seed: str) -> dict[str, str]:
    order = sorted(sessions, key=lambda name: _bucket(name, seed))
    total = sum(len(v) for v in sessions.values())
    targets = {split: ratios[split] * total for split in SPLITS}
    filled = {split: 0 for split in SPLITS}
    assignment: dict[str, str] = {}
    for name in order:
        size = len(sessions[name])
        best = max(SPLITS, key=lambda s: (targets[s] - filled[s]) / max(targets[s], 1.0))
        assignment[name] = best
        filled[best] += size
    return assignment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--ratios", default="0.8,0.1,0.1")
    parser.add_argument("--seed", default="frigate-learn-session-v1")
    args = parser.parse_args(argv)

    ratios = dict(zip(SPLITS, (float(x) for x in args.ratios.split(","))))
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise SystemExit(f"ratios must sum to 1.0, got {sum(ratios.values())}")

    rows = _load_manifest(args.source)
    sessions = _group_sessions(rows)
    assignment = _assign(sessions, ratios, args.seed)

    if args.dest.exists():
        shutil.rmtree(args.dest)
    for split in SPLITS:
        (args.dest / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.dest / "labels" / split).mkdir(parents=True, exist_ok=True)

    negative_sessions = {_session_key(r) for r in rows if not r.get("labels")}
    for session in negative_sessions:
        assignment[session] = "train"

    out_rows: list[dict] = []
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        session = _session_key(row)
        is_negative = not row.get("labels")
        split = "train" if is_negative else assignment[session]
        image_name = Path(row["image"]).name
        image_src = Path(row["image"])
        if not image_src.is_file():
            image_src = args.source / "images" / row["split"] / image_name
        label_src = args.source / "labels" / row["split"] / f"{image_name.rsplit('.', 1)[0]}.txt"
        image_dst = args.dest / "images" / split / image_name
        label_dst = args.dest / "labels" / split / label_src.name
        shutil.copy2(image_src, image_dst)
        if label_src.is_file():
            shutil.copy2(label_src, label_dst)
        else:
            label_dst.write_text("", encoding="utf-8")
        updated = dict(row)
        updated["split"] = split
        updated["image"] = str(image_dst)
        out_rows.append(updated)
        counts[split] += 1

    with (args.dest / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    source_yaml = args.source / "dataset.yaml"
    names_block = ""
    if source_yaml.is_file():
        text = source_yaml.read_text(encoding="utf-8")
        marker = text.find("names:")
        if marker >= 0:
            names_block = text[marker:]
    header = f"path: {args.dest.resolve()}\ntrain: images/train\nval: images/val\n"
    if counts["test"]:
        header += "test: images/test\n"
    (args.dest / "dataset.yaml").write_text(header + names_block, encoding="utf-8")

    build = {
        "version": args.dest.name,
        "source_version": args.source.name,
        "split_strategy": "session_grouped",
        "seed": args.seed,
        "ratios": ratios,
        "summary": {
            "images_written": len(out_rows),
            "split_counts": dict(counts),
            "sessions": len(sessions),
        },
    }
    (args.dest / "build.json").write_text(json.dumps(build, indent=2), encoding="utf-8")

    leaked = 0
    per_session: dict[str, set[str]] = defaultdict(set)
    for row in out_rows:
        per_session[_session_key(row)].add(row["split"])
    leaked = sum(1 for v in per_session.values() if len(v) > 1)

    print(f"source      : {args.source}")
    print(f"dest        : {args.dest}")
    print(f"sessions    : {len(sessions)}")
    print(f"samples     : {dict(counts)}")
    print(f"sessions spanning >1 split: {leaked}")
    return 0 if leaked == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
