#!/usr/bin/env bash
# Local Frigate acceptance harness.
#
# Runs a candidate detector through the *real* Frigate detection pipeline on a
# recorded clip, using a CPU ONNX detector instead of the Hailo. That matters
# because the failure this gate exists to catch is produced by Frigate core, not
# by the detector plugin: `create_tensor_input` builds a square region of side
# `max(box_w, box_h) * multiplier`, the region origin is clamped inside the frame
# but the size is not, and `yuv_crop_and_resize` fills the out-of-frame remainder
# with BLACK. A model that scores the black remainder as an object then emits a
# full-width box pinned to the bottom frame edge.
#
# The ONNX path exercises the identical core code, so a candidate can be accepted
# or rejected here before anything reaches the Hailo box.
#
# usage:
#   scripts/frigate-harness.sh --model <weights.pt|model.onnx> [options]
#
# options:
#   --clip PATH      recorded clip to replay as the camera source (required)
#   --seconds N      how long to run before reporting (default 150)
#   --port N         host port for the Frigate API (default 5001)
#   --workdir PATH   scratch dir (default: a mktemp dir)
#   --image TAG      Frigate image (default ghcr.io/blakeblackshear/frigate:0.18.0)
#   --keep           leave the container and workdir in place for inspection
#
# exit status is 0 when no degenerate detection was seen, 1 when one was.
set -euo pipefail

MODEL=""; CLIP=""; SECONDS_TO_RUN=150; PORT=5001; WORKDIR=""; KEEP=0
IMAGE="ghcr.io/blakeblackshear/frigate:0.18.0"
CONTAINER="frigate-harness"

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --clip) CLIP="$2"; shift 2 ;;
    --seconds) SECONDS_TO_RUN="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --workdir) WORKDIR="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[ -n "$MODEL" ] || { echo "--model is required" >&2; exit 2; }
[ -n "$CLIP" ] || { echo "--clip is required" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL" >&2; exit 2; }
[ -f "$CLIP" ] || { echo "clip not found: $CLIP" >&2; exit 2; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$REPO_ROOT/.venv/bin/python"
[ -x "$PYTHON" ] || PYTHON="python3"

if [ -z "$WORKDIR" ]; then
  WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/frigate-harness.XXXXXX")"
fi
mkdir -p "$WORKDIR/config/model_cache" "$WORKDIR/media"

# ONNX is what the CPU detector loads; export a .pt first when given one.
case "$MODEL" in
  *.onnx) ONNX="$MODEL" ;;
  *.pt)
    ONNX="${MODEL%.pt}.onnx"
    if [ ! -f "$ONNX" ]; then
      echo "[harness] exporting $MODEL -> $ONNX"
      "$PYTHON" - "$MODEL" "$ONNX" <<'PY'
import sys
from ultralytics import YOLO
src, dst = sys.argv[1], sys.argv[2]
YOLO(src).export(format="onnx", imgsz=320, opset=12, simplify=False, dynamic=False)
PY
      [ -f "$ONNX" ] || ONNX="${MODEL%.pt}.onnx"
    fi
    ;;
  *) echo "unsupported model type: $MODEL" >&2; exit 2 ;;
esac
[ -f "$ONNX" ] || { echo "onnx not found after export: $ONNX" >&2; exit 1; }
cp "$ONNX" "$WORKDIR/config/model_cache/candidate.onnx"
cp "$CLIP" "$WORKDIR/media/clip.mp4"

cat > "$WORKDIR/config/config.yml" <<'YAML'
auth:
  enabled: false
mqtt:
  enabled: false

detectors:
  onnx:
    type: onnx

model:
  path: /config/model_cache/candidate.onnx
  width: 320
  height: 320
  input_tensor: nchw
  input_pixel_format: rgb
  input_dtype: float
  model_type: yolo-generic
  labelmap_path: /labelmap/coco-80.txt

ffmpeg:
  hwaccel_args: []

cameras:
  deck:
    ffmpeg:
      inputs:
        - path: /media/frigate/clip.mp4
          roles: [detect]
          input_args: -stream_loop -1 -re
    detect:
      enabled: true
      width: 1280
      height: 720
      fps: 2
    objects:
      track: [cat, person, car, dog]
    record:
      enabled: false
    snapshots:
      enabled: true
      clean_copy: true
YAML

cleanup() {
  if [ "$KEEP" -eq 0 ]; then docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT

# The Frigate DB lives under /config, which is a bind mount: without this a
# second run reads the first run's events out of the same SQLite file, and every
# candidate appears to produce identical detections.
rm -f "$WORKDIR/config/frigate.db" \
      "$WORKDIR/config/frigate.db-shm" \
      "$WORKDIR/config/frigate.db-wal"

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER" --shm-size=512m --tmpfs /tmp/cache:size=1g \
  -v "$WORKDIR/config:/config" -v "$WORKDIR/media:/media/frigate" \
  -p "${PORT}:5000" "$IMAGE" >/dev/null

echo "[harness] waiting for the API on :$PORT"
for _ in $(seq 1 60); do
  curl -s -m 3 "http://127.0.0.1:${PORT}/api/version" >/dev/null 2>&1 && break
  sleep 2
done
curl -s -m 5 "http://127.0.0.1:${PORT}/api/version" >/dev/null || { echo "API never came up" >&2; exit 1; }

echo "[harness] replaying for ${SECONDS_TO_RUN}s"
sleep "$SECONDS_TO_RUN"

curl -s -m 20 "http://127.0.0.1:${PORT}/api/events?limit=500" > "$WORKDIR/events.json"

"$PYTHON" - "$WORKDIR/events.json" "$MODEL" <<'PY'
import collections, json, sys
events = json.load(open(sys.argv[1]))
model = sys.argv[2]
cats = [e for e in events if e["label"] == "cat"]
peak = 0.0
for e in cats:
    peak = max(peak, (e.get("data") or {}).get("score") or 0.0)
print(f"[harness] model={model}")
print(f"[harness] events={len(events)} labels={dict(collections.Counter(e['label'] for e in events))}")
print(f"[harness] cat events={len(cats)} peak cat confidence={peak:.3f}")
for e in cats[:5]:
    d = e.get("data") or {}
    print(f"[harness]   box={[round(v, 3) for v in (d.get('box') or [])]} "
          f"region={[round(v, 3) for v in (d.get('region') or [])]}")
if cats:
    print("[harness] DEGENERATE: the model fires on this camera's object-free padding")
    sys.exit(1)
print("[harness] CLEAN: no cat detection on this clip")
PY
