#!/usr/bin/env python3
"""Merge generated SAM masks into a Frigate config without destroying comments.

The merge is surgical text insertion, not a YAML round-trip: it finds each
camera's ``motion:`` → ``mask:`` block and appends the generated ``sam_*``
entries at the right indentation. Existing mask entries and comments are left
byte-for-byte unchanged.

Usage:
    # preview the merged config + diff
    .venv/bin/python tools/camera_masks/apply.py data/camera-masks/generated_masks.yaml \
        --config /path/to/config.yml --output /path/to/config.with-masks.yml --diff

    # apply to the live host (makes a timestamped backup first)
    .venv/bin/python tools/camera_masks/apply.py data/camera-masks/generated_masks.yaml \
        --config /service/frigate/config.yml --host root@192.168.1.201 --apply --yes
"""

from __future__ import annotations

import argparse
import difflib
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a YAML mapping")
    return data


def read_remote(host: str, path: str) -> str:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"cat {path}"],
        capture_output=True, text=True, check=True,
    ).stdout


def write_remote(host: str, path: str, content: str) -> None:
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", host, f"cat > {path}"],
        stdin=subprocess.PIPE, text=True,
    )
    proc.communicate(content)
    if proc.returncode:
        raise SystemExit(f"remote write failed: {proc.returncode}")


def camera_block_bounds(lines: list[str], camera: str) -> tuple[int, int] | None:
    """Return (start, end) line indices for a top-level camera block."""
    start = None
    for i, line in enumerate(lines):
        if re.match(rf"^  {re.escape(camera)}:\s*(#.*)?$", line):
            start = i
            break
    if start is None:
        return None
    for j in range(start + 1, len(lines)):
        if lines[j].startswith("  ") and not lines[j].startswith("    ") and lines[j].strip() and not lines[j].lstrip().startswith("#"):
            return start, j
    return start, len(lines)


def mask_block_bounds(lines: list[str], cam_start: int, cam_end: int) -> tuple[int, int, int] | None:
    """Locate ``motion:`` → ``mask:`` inside a camera block.

    Returns (mask_line_index, insert_index, mask_indent).
    """
    motion_at = None
    for i in range(cam_start + 1, cam_end):
        m = re.match(r"^(\s*)motion:\s*(#.*)?$", lines[i])
        if m and len(m.group(1)) == 4:
            motion_at = i
            break
    if motion_at is None:
        return None
    mask_at = None
    for i in range(motion_at + 1, cam_end):
        m = re.match(r"^(\s*)mask:\s*(#.*)?$", lines[i])
        if m and len(m.group(1)) == 6:
            mask_at = i
            break
    if mask_at is None:
        return None
    indent = " " * 8
    insert = mask_at + 1
    while insert < cam_end:
        line = lines[insert]
        if line.strip() and not line.lstrip().startswith("#"):
            cur = len(line) - len(line.lstrip())
            if cur <= 6:
                break
        insert += 1
    return mask_at, insert, len(indent)


def render_entries(entries: dict[str, Any], indent: str = "        ") -> list[str]:
    out: list[str] = []
    for name, entry in entries.items():
        out.append(f"{indent}{name}:\n")
        out.append(f"{indent}  friendly_name: {entry.get('friendly_name', name)}\n")
        out.append(f"{indent}  enabled: {str(entry.get('enabled', True)).lower()}\n")
        out.append(f"{indent}  coordinates: {entry['coordinates']}\n")
    return out


def merge_text(text: str, fragment: dict[str, Any]) -> tuple[str, int]:
    lines = text.splitlines(keepends=True)
    added = 0
    for cam in sorted(fragment):
        entries = (fragment[cam].get("motion", {}).get("mask") or {})
        if not entries:
            continue
        bounds = camera_block_bounds(lines, cam)
        if bounds is None:
            print(f"warning: camera {cam!r} not found in config; skipped", file=sys.stderr)
            continue
        cam_start, cam_end = bounds
        found = mask_block_bounds(lines, cam_start, cam_end)
        if found is None:
            motion_at = next(
                (i for i in range(cam_start + 1, cam_end)
                 if re.match(r"^    motion:\s*(#.*)?$", lines[i])),
                None,
            )
            if motion_at is None:
                indent = "    "
                lines.insert(cam_end, f"{indent}motion:\n")
                motion_at = cam_end
                cam_end += 1
            lines.insert(motion_at + 1, "      mask:\n")
            cam_end += 1
            found = (motion_at + 1, motion_at + 2, 8)
        _, insert, _ = found
        lines[insert:insert] = render_entries(entries)
        added += len(entries)
    return "".join(lines), added


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fragment", type=Path, help="generated_masks.yaml")
    p.add_argument("--config", required=True, help="Frigate config.yml path")
    p.add_argument("--host", help="SSH host to read/write config (e.g. root@192.168.1.201)")
    p.add_argument("--output", type=Path, help="write merged config here instead of applying")
    p.add_argument("--diff", action="store_true", help="print a unified diff")
    p.add_argument("--apply", action="store_true", help="write to host; makes a backup")
    p.add_argument("--yes", action="store_true", help="confirm --apply")
    p.add_argument("--restart", action="store_true", help="restart Frigate after --apply")
    args = p.parse_args()

    fragment = load_yaml(args.fragment)
    original = read_remote(args.host, args.config) if args.host else Path(args.config).read_text()
    merged, added = merge_text(original, fragment)

    if args.diff:
        print("\n".join(difflib.unified_diff(
            original.splitlines(), merged.splitlines(),
            fromfile=f"a/{args.config}", tofile=f"b/{args.config}", lineterm="",
        )))

    if args.output:
        args.output.write_text(merged)
        print(f"wrote {args.output} ({added} masks added)")
    elif not args.apply:
        print(f"merge would add {added} masks ({len(merged.splitlines())} lines); pass --output or --apply")

    if args.apply:
        if not args.host:
            raise SystemExit("--apply requires --host")
        if not args.yes:
            raise SystemExit("refusing to apply without --yes")
        ts = time.strftime("%Y%m%d-%H%M%S")
        backup = f"{args.config}.pre-sammasks-{ts}"
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", args.host, f"cp {args.config} {backup}"],
            check=True,
        )
        print(f"backup: {backup}")
        write_remote(args.host, args.config, merged)
        print(f"applied {added} masks to {args.host}:{args.config}")
        if args.restart:
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", args.host, "curl -s -X POST http://127.0.0.1:5000/api/restart"],
                check=False,
            )
            print("restart requested")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
