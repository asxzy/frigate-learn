"""Hailo deployment pipeline (Phase 12).

Turn a trained candidate into a deployable Frigate artifact:

    1. export .pt -> ONNX (lazy ultralytics import; skips when already .onnx)
    2. compile ONNX -> .hef with the Hailo Dataflow Compiler 3.x CLI:

           hailo parser onnx model.onnx --net-name <net> --hw-arch <arch> -y
           hailo optimize <net>.har --hw-arch <arch> --calib-set-path calib.npy \
               --model-script nms.alls
           hailo compiler <net>_optimized.har --hw-arch <arch> --output-dir .

        The conversion is fully host-side: no Hailo device is ever needed to
        produce the HEF (a device is only required to *run* it). The Dataflow
        Compiler only runs on x86-64 Linux, so on macOS the three stages run
        inside a docker image (``hailo.docker_image``, see
        ``containers/hailo-dfc/`` and ``docs/hailo-deploy.md``).

        The NMS is injected *explicitly*, as a ``--model-script`` at the
        ``optimize`` stage — the placement where the script runs before
        quantization and ``nms_metadata`` (engine ``cpu``) survives into the
        final HEF. ``-y`` at ``parser`` only answers "yes" to that parser's
        *recommendations* (a reparse, an end-node trim); it does not reliably
        append ``nms_postprocess``, and a fine-tuned head needs none of its
        prompts to mention NMS. Without the script the HEF compiles cleanly and
        ships with raw tensor outputs, which Frigate's plugin reads as
        ``np.zeros`` on every frame — no error, no events. Injecting the same
        script at ``compiler`` instead produces an external postprocess ONNX
        that HailoRT 4.21 (Frigate's pinned runtime) ignores, so it must not be
        moved later in the pipeline. The compiled HEF is checked for the
        embedded NMS and the build fails loudly when it is missing.
    3. write the model manifest + a ready-to-paste Frigate detector config snippet
    4. record the deployment row in SQLite

``dry_run`` writes a placeholder ``.hef`` so the pipeline and its tests run
anywhere.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..config import AppConfig
from ..db import Database
from ..evaluation.gate import GateResult, record_artifact, record_deployment
from ..logutil import debug, info, warning

HAILO_ARCH = "hailo8"  # Hailo-8 (the Frigate box); not "hailo8l" from its docs
DEFAULT_CALIB_SAMPLES = 64
NMS_MODEL_SCRIPT = "nms.alls"
NMS_CONFIG_FILE = "nms_config.json"
NMS_MARKERS = (b"HAILO_NET_FLOW_YOLOV8_NMS", b"_nms_postprocess")
DEFAULT_NUM_CLASSES = 80
DEFAULT_STRIDES = (8, 16, 32)
HEAD_CONV_RE = re.compile(r"^/[^/]*/(cv[23])\.(\d+)/")


class HailoCompilerMissing(RuntimeError):
    pass


class HailoCompileError(RuntimeError):
    pass


@dataclass
class DeployOutcome:
    model_name: str
    version: str
    onnx_path: Path | None
    hef_path: Path | None
    manifest_path: Path | None
    config_snippet: str
    dry_run: bool
    hw_arch: str
    deployment_id: str | None = None


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def export_onnx(weights: Path, out_dir: Path, imgsz: int, name: str | None = None) -> Path:
    """Export a trained weights file to ONNX (ultralytics export).

    ``name`` gives the deployed artifact a model-named file. Without it the
    name comes from the weights (``best.onnx``), which makes a dry run and a
    real run of the same model leave two different files behind: the real HEF
    would never replace the dry-run placeholder of the same name.
    """
    if weights.suffix == ".onnx":
        return weights
    out_dir.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO  # lazy

    model = YOLO(str(weights))
    model.export(format="onnx", imgsz=imgsz, opset=12, simplify=True)
    onnx = weights.with_suffix(".onnx")
    dest = out_dir / (f"{name}.onnx" if name else onnx.name)
    if onnx.exists():
        shutil.copy2(onnx, dest)
        return dest
    # fallback: something in the same run dir ends with .onnx
    for candidate in weights.parent.rglob("*.onnx"):
        return candidate
    raise FileNotFoundError(f"ultralytics export produced no .onnx near {weights}")


# --- calibration ---------------------------------------------------------


def _letterbox(im, size: int):
    from PIL import Image

    w, h = im.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    im = im.resize((nw, nh))
    padded = Image.new("RGB", (size, size), (114, 114, 114))
    padded.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return padded


def build_calibration_set(
    image_dir: Path, imgsz: int, out_npy: Path, samples: int = DEFAULT_CALIB_SAMPLES
) -> Path:
    """Fold camera frames into the float32 NHWC [0, 1] ``.npy`` calibration set
    the DFC ``optimize`` stage consumes (shape (n, h, w, c))."""
    import numpy as np
    from PIL import Image

    exts = {".jpg", ".jpeg", ".png"}
    frames = sorted(
        p for p in Path(image_dir).rglob("*") if p.suffix.lower() in exts
    )
    if not frames:
        raise FileNotFoundError(f"no .jpg/.png calibration images in {image_dir}")
    info(
        "hailo calibration starting",
        images=len(frames),
        samples=min(samples, len(frames)),
    )
    arrays = []
    for path in frames[:samples]:
        with Image.open(path) as raw:
            arr = np.asarray(_letterbox(raw, imgsz), dtype=np.float32) / 255.0
        arrays.append(arr)
    if not arrays:
        raise FileNotFoundError(f"no decodable calibration images in {image_dir}")
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    stacked = np.stack(arrays)
    np.save(out_npy, stacked)
    info("hailo calibration built", images=len(arrays), shape=str(stacked.shape))
    return out_npy


# --- NMS model script ----------------------------------------------------


def write_nms_model_script(
    out_dir: Path,
    *,
    imgsz: int,
    num_classes: int,
    meta_arch: str = "yolov8",
    regression_length: int = 16,
    nms_scores_th: float = 0.001,
    nms_iou_th: float = 0.7,
    max_proposals_per_class: int = 100,
    strides: Sequence[int] = (8, 16, 32),
) -> Path:
    """Write the ``nms.alls`` + ``nms_config.json`` pair handed to
    ``hailo optimize --model-script``.

    This is the only placement that embeds the detection-head NMS as net-flow
    metadata in the HEF. The config describes the head the DFC must decode:
    letterbox input size, the class count of the exported head (``output0`` is
    ``4 + classes`` channels), DFL's ``regression_length``, and the per-stride
    decoders. Empty ``reg_layer``/``cls_layer`` lets the DFC resolve the layers
    itself, which is what the known-good reference pair does.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "nms_scores_th": nms_scores_th,
        "nms_iou_th": nms_iou_th,
        "image_dims": [imgsz, imgsz],
        "max_proposals_per_class": max_proposals_per_class,
        "classes": num_classes,
        "regression_length": regression_length,
        "background_removal": False,
        "background_removal_index": 0,
        "bbox_decoders": [
            {
                "name": f"bbox_decoder_{stride}",
                "stride": stride,
                "reg_layer": "",
                "cls_layer": "",
            }
            for stride in strides
        ],
    }
    config_path = out_dir / NMS_CONFIG_FILE
    config_path.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")
    script_path = out_dir / NMS_MODEL_SCRIPT
    script_path.write_text(
        f'nms_postprocess("{NMS_CONFIG_FILE}", meta_arch={meta_arch})\n',
        encoding="utf-8",
    )
    info(
        "hailo nms model script written",
        imgsz=imgsz,
        classes=num_classes,
        meta_arch=meta_arch,
    )
    return script_path


def hef_embeds_nms(hef_path: Path) -> bool:
    """Host-side acceptance check: does this HEF carry an embedded NMS?

    Grepping the raw bytes for the net-flow marker (or the output-stream name
    HailoRT exposes) is the documented proxy for the real check —
    ``create_infer_model(hef).outputs`` listing exactly one
    ``*_nms_postprocess`` stream — because it needs no Hailo device and no
    HailoRT. A raw-tensor HEF matches neither marker.
    """
    data = hef_path.read_bytes()
    return any(marker in data for marker in NMS_MARKERS)


def _num_classes_from_onnx(onnx_path: Path) -> int | None:
    """Class count of a YOLOv8-style head: ``output0`` is ``4 + classes``.

    Returns ``None`` when the ONNX cannot be read (a placeholder file, no
    ``onnx`` installed), so the caller can fall back explicitly.
    """
    try:
        import onnx
    except ImportError:
        return None
    try:
        model = onnx.load(str(onnx_path))
    except Exception:
        return None
    for output in model.graph.output:
        dims = [dim.dim_value for dim in output.type.tensor_type.shape.dim]
        if len(dims) == 3 and dims[1] and dims[1] > 4:
            return int(dims[1] - 4)
    return None


def export_head_onnx(onnx_path: Path, out_path: Path | None = None) -> tuple[Path, list[int]] | None:
    """Cut the graph at the Detect head's final ``cv2``/``cv3`` convs.

    ``nms_postprocess`` decodes each stride's reg/cls conv pair, and it refuses
    a graph whose tail is the head's decode/reshape path — the DFC error is
    "expected conv but found depth_to_space layer". Extracting the six conv
    outputs hands it exactly the tensors it wants; the outputs are renamed
    ``box<stride>``/``cls<stride>`` the way the known-good reference build did.

    Returns ``(path, strides)`` for the extracted model, or ``None`` when the
    graph has no recognisable head, so the caller can parse the original.
    """
    try:
        import onnx
    except ImportError:
        return None
    try:
        model = onnx.load(str(onnx_path))
    except Exception:
        return None

    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for tensor in node.input:
            consumers.setdefault(tensor, []).append(node)
    heads: dict[tuple[str, int], str] = {}
    for node in model.graph.node:
        match = HEAD_CONV_RE.match(node.name or "")
        if node.op_type != "Conv" or match is None or len(node.output) != 1:
            continue
        if any(other.op_type == "Conv" for other in consumers.get(node.output[0], [])):
            continue
        heads[(match.group(1), int(match.group(2)))] = node.output[0]
    if not heads:
        return None

    roles = {branch for branch, _ in heads}
    indices = sorted({index for _, index in heads})
    if roles != {"cv2", "cv3"} or any((branch, index) not in heads for index in indices for branch in ("cv2", "cv3")):
        raise HailoCompileError(
            f"incomplete detection head in {onnx_path.name}: found {sorted(heads)}, "
            "expected a cv2/cv3 conv pair per stride"
        )
    strides = [8 * (2 ** index) for index in indices]
    outputs = [
        (("box" if branch == "cv2" else "cls") + str(8 * (2 ** index)), heads[(branch, index)])
        for index in indices
        for branch in ("cv2", "cv3")
    ]

    destination = out_path or onnx_path.with_name(f"{onnx_path.stem}_headconv.onnx")
    onnx.utils.extract_model(
        str(onnx_path),
        str(destination),
        input_names=[tensor.name for tensor in model.graph.input],
        output_names=[tensor for _, tensor in outputs],
    )
    extracted = onnx.load(str(destination))
    rename = {tensor: name for name, tensor in outputs}
    for node in extracted.graph.node:
        node.output[:] = [rename.get(tensor, tensor) for tensor in node.output]
        node.input[:] = [rename.get(tensor, tensor) for tensor in node.input]
    for vi in extracted.graph.output:
        vi.name = rename.get(vi.name, vi.name)
    onnx.checker.check_model(extracted)
    onnx.save(extracted, str(destination))
    return destination, strides


# --- compile -------------------------------------------------------------


class _DfcRunner:
    """Runs the DFC 3.x ``hailo`` CLI natively (Linux) or inside docker (macOS)."""

    def __init__(self, docker_image: str | None):
        self.docker_image = docker_image
        self.docker = shutil.which("docker") if docker_image else None
        self.hailo = None if self.docker else shutil.which("hailo")

    @property
    def available(self) -> bool:
        return self.docker is not None or self.hailo is not None

    @property
    def uses_docker(self) -> bool:
        return self.docker is not None

    def run(self, argv: list[str], cwd: Path) -> subprocess.CompletedProcess:
        if self.uses_docker:
            host_dir = Path(cwd).resolve()
            command = [
                "docker", "run", "--rm", "--platform", "linux/amd64",
                "-v", f"{host_dir}:/work", "-w", "/work", self.docker_image, *argv,
            ]
            proc = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
        else:
            command = [self.hailo, *argv[1:]]
            proc = subprocess.Popen(
                command,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        stdout, stderr = _stream_subprocess(proc, stage=argv[1])
        return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


def _stream_subprocess(
    proc: subprocess.Popen,
    *,
    stage: str,
    chunk_size: int = 4096,
) -> tuple[str, str]:
    """Read a subprocess's output live, forwarding each progress line to the
    logger while keeping the full text for error reporting."""

    def reader(stream, sink):
        pending = ""
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            pending += chunk
            while True:
                lf = pending.find("\n")
                cr = pending.find("\r")
                if lf == -1 and cr == -1:
                    break
                if lf == -1:
                    idx = cr
                elif cr == -1:
                    idx = lf
                else:
                    idx = min(lf, cr)
                line, pending = pending[:idx], pending[idx + 1:]
                line = line.strip()
                if line:
                    debug("hailo output", stage=stage, line=line)
                    sink.append(line)
        tail = pending.strip()
        if tail:
            debug("hailo output", stage=stage, line=tail)
            sink.append(tail)

    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    threads = [
        threading.Thread(target=reader, args=(proc.stdout, stdout_lines), daemon=True),
        threading.Thread(target=reader, args=(proc.stderr, stderr_lines), daemon=True),
    ]
    for thread in threads:
        thread.start()
    proc.wait()
    for thread in threads:
        thread.join()
    return "\n".join(stdout_lines), "\n".join(stderr_lines)


def compile_hailo(
    onnx_path: Path,
    out_dir: Path,
    *,
    dry_run: bool = False,
    calib_dir: Path | None = None,
    hw_arch: str = HAILO_ARCH,
    docker_image: str | None = None,
    calib_samples: int = DEFAULT_CALIB_SAMPLES,
    interactive: bool = False,
    imgsz: int | None = None,
    num_classes: int | None = None,
    meta_arch: str = "yolov8",
) -> Path:
    """Compile ONNX -> .hef with the Hailo Dataflow Compiler 3.x CLI.

    Native ``hailo`` on PATH is used when present (Linux); otherwise, when a
    ``docker_image`` is configured (macOS hosts), the DFC stages run in an
    amd64 container. No Hailo device is involved in any mode.

    The graph is first cut at the Detect head's final convs
    (:func:`export_head_onnx`) so the NMS optimizer sees conv outputs rather
    than the head's decode path, and the detection-head NMS is injected at
    ``optimize`` through a generated
    ``nms.alls`` model script (see :func:`write_nms_model_script`) rather than
    left to ``-y`` auto-detection, and the produced HEF is checked for the
    embedded NMS (:func:`hef_embeds_nms`) so a raw-tensor build cannot be
    shipped as a working model.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    hef = out_dir / f"{onnx_path.stem}.hef"
    if dry_run:
        hef.write_text("# dry-run placeholder HEF (run on the compilation host)\n", encoding="utf-8")
        return hef

    runner = _DfcRunner(docker_image)
    if not runner.available:
        if sys.platform == "darwin":
            raise HailoCompilerMissing(
                "Hailo DFC runs only on x86-64 Linux. Set hailo.docker_image and build "
                "the image (scripts/build-hailo-dfc.sh), or run `frigate-learn deploy` "
                "on a Linux box with the 'hailo' CLI installed."
            )
        raise HailoCompilerMissing(
            "Hailo Dataflow Compiler CLI ('hailo') not found on PATH; "
            "install it on this Linux host or set hailo.docker_image to compile "
            "inside Docker"
        )
    if runner.uses_docker and sys.platform != "darwin" and "linux" not in sys.platform:
        warning("compiling inside docker on a non-macOS host", platform=sys.platform)

    staging = out_dir
    onnx_local = staging / onnx_path.name
    if onnx_local.resolve() != onnx_path.resolve():
        shutil.copy2(onnx_path, onnx_local)

    calib_npy: Path | None = None
    if calib_dir is not None:
        if imgsz is None:
            raise ValueError("imgsz is required when a calibration directory is given")
        calib_npy = staging / "calib.npy"
        build_calibration_set(calib_dir, imgsz, calib_npy, samples=calib_samples)
    else:
        warning("no hailo.calib_images configured; quantization will use random calibration data")

    if imgsz is None:
        raise ValueError("imgsz is required: it is the NMS config's image_dims")
    resolved_classes = num_classes if num_classes is not None else _num_classes_from_onnx(onnx_path)
    if resolved_classes is None:
        resolved_classes = DEFAULT_NUM_CLASSES
        warning(
            "could not read the head class count from the ONNX; assuming the COCO default",
            onnx=onnx_path.name,
            classes=resolved_classes,
        )
    head = export_head_onnx(onnx_local)
    head_strides = DEFAULT_STRIDES
    if head is None:
        warning("no detect-head convs recognized; parsing the full graph", onnx=onnx_local.name)
    else:
        onnx_local, head_strides = head
        info("hailo head convs extracted", onnx=onnx_local.name, strides=list(head_strides))

    nms_script = write_nms_model_script(
        staging, imgsz=imgsz, num_classes=resolved_classes, meta_arch=meta_arch,
        strides=head_strides,
    )

    net = onnx_path.stem
    stages: list[list[str]] = [
        [
            "hailo", "parser", "onnx", onnx_local.name,
            "--net-name", net, "--hw-arch", hw_arch,
        ]
        + ([] if interactive else ["-y"]),
        [
            "hailo", "optimize", f"{net}.har", "--hw-arch", hw_arch,
            *(
                ["--calib-set-path", calib_npy.name]
                if calib_npy is not None
                else ["--use-random-calib-set"]
            ),
            "--model-script", nms_script.name,
            "--output-har-path", f"{net}_optimized.har",
        ],
        [
            "hailo", "compiler", f"{net}_optimized.har",
            "--hw-arch", hw_arch, "--output-dir", ".",
        ],
    ]
    for argv in stages:
        info("hailo stage start", stage=argv[1], net=net, cwd=str(staging))
        result = runner.run(argv, cwd=staging)
        if result.returncode != 0:
            raise HailoCompileError(f"hailo {argv[1]} failed: {result.stderr[-2000:]}")
        info("hailo stage done", stage=argv[1], net=net)

    if not hef.exists():
        raise HailoCompileError(f"compiler produced no {hef.name} in {staging}")
    if not hef_embeds_nms(hef):
        raise HailoCompileError(
            f"{hef.name} was compiled without the embedded NMS: its outputs are raw head "
            f"tensors, which Frigate's Hailo plugin reads as zeros on every frame (no "
            f"events, no error). The optimize stage must apply {nms_script.name}; check "
            f"that --model-script reached `hailo optimize`."
        )
    info("hailo hef verified", hef=hef.name, nms=True, classes=resolved_classes, imgsz=imgsz)
    if calib_npy is None:
        warning("HEF compiled with random calibration data; accuracy is not trustworthy", hef=hef.name)
    return hef


def calibrated_min_confidence(
    config: AppConfig, model_name: str
) -> dict[str, float]:
    """Per-class ``min_confidence`` advice from the last background pass.

    Empty when no background set has been scored, or when nothing fired on it
    (no advice is better than a default that would cost recall). frigate-learn
    never writes Frigate's config — this is rendered for a human to paste. An
    explicit ``hailo.class_min_confidence`` floor is merged on top of whatever
    the calibration produced, including when it produced nothing: a stated
    floor must not depend on a results file being present.
    """
    from ..evaluation.background import results_from_json

    advice: dict[str, float] = {}
    path = config.resolve(config.data.root, "background-results.json")
    if path.is_file():
        try:
            results = results_from_json(path)
        except (OSError, ValueError):
            results = []
        if results:
            named = [r for r in results if r.name == model_name]
            chosen = named[0] if named else min(
                results, key=lambda r: (round(r.fp_per_image, 6), r.total_detections)
            )
            advice = chosen.recommended_min_confidence()
            if advice:
                info(
                    "deploy using calibrated confidence",
                    model=model_name,
                    classes=sorted(advice),
                )
    return _apply_confidence_override(config, advice)


def _apply_confidence_override(
    config: AppConfig, advice: dict[str, float]
) -> dict[str, float]:
    """Replace calibrated per-class floors with ``hailo.class_min_confidence``.

    The calibration only knows what the mined background set showed, so an
    operator who wants a stricter floor on one class (a static scene the
    background set does not cover, a synthetic-noise probe) states it in config
    instead of editing the manifest: the override is applied on top of the
    measurement, never in place of it, and the manifest the deploy writes
    records the merged floors.
    """
    override = config.hailo.class_min_confidence
    if not override:
        return advice
    merged = dict(advice)
    merged.update(override)
    info(
        "deploy confidence overridden",
        classes=sorted(override),
        floors={k: round(v, 3) for k, v in sorted(override.items())},
    )
    return merged


def render_frigate_detector_config(
    model_name: str,
    hef_name: str,
    classes: Sequence[str],
    imgsz: int,
    min_confidence: float | None = None,
    class_min_confidence: dict[str, float] | None = None,
) -> str:
    """Frigate ``config.yml`` detector block for a compiled Hailo model.

    ``min_confidence`` is Frigate's detector-wide confidence floor
    (``detectors.<name>.min_confidence``), emitted only for a single-class
    model — a floor wide enough for one class would also raise it for every
    other class and cost real detections, so the caller passes ``None`` for a
    multi-class model even when only one of its classes produced advice. That
    advice is then rendered as commented ``objects:`` entries, because that is
    where Frigate gates a single class (``objects.<name>.min_score``: anything
    below it is dropped as a false positive), and because frigate-learn does not
    write Frigate's config.
    """
    num_classes = len(classes)
    lines = [
        "# --- frigate detectors section (paste under 'detectors:') ---",
        f"# model input: {imgsz}x{imgsz} (letterbox target shared by train/eval/export)",
        f"  {model_name}:",
        "    type: hailo",
        f"    hef_path: /usr/share/frigate/models/{hef_name}",
        f"    num_classes: {num_classes}",
    ]
    if min_confidence is not None:
        lines.append(f"    min_confidence: {min_confidence:.2f}")
    advice = dict(class_min_confidence or {})
    if advice:
        lines.append(
            "#"
        )
        lines.append(
            "# Per-class floors measured on mined background tiles"
            " (frigate-learn benchmark --background):"
        )
        lines.append("#   objects:")
        for label in sorted(advice):
            lines.append(f"#     {label}:")
            lines.append(f"#       min_score: {advice[label]:.2f}")
        lines.append(
            "# Anything below min_score is dropped before tracking, so this is the"
        )
        lines.append(
            "# per-class false-positive gate; the class keeps its own recall budget."
        )
    return "\n".join(lines) + "\n"


def render_frigate_models_config(
    model_name: str,
    hef_name: str,
    classes: Sequence[str],
    imgsz: int,
    *,
    labelmap_path: str,
    model_type: str = "yolo-generic",
    input_tensor: str = "nhwc",
    input_pixel_format: str = "rgb",
    input_dtype: str = "uint8",
) -> str:
    """Frigate 0.18 ``models:`` (top-level) entry for a custom trained model.

    Follows the exact contract Frigate uses for a locally-registered model: a
    per-model entry whose ``path`` points at the compiled weights artifact and
    a ``labelmap_path`` at the generated labelmap. ``width``/``height`` carry
    the letterbox input size shared by train/eval/export (the invariant the
    detector is fed at inference), and the tensor/pixel keys match the detector
    contract (``nhwc`` / ``rgb`` / ``uint8``).
    """
    num_classes = len(classes)
    lines = [
        "# --- frigate models section (paste under 'models:') ---",
        "# model input: {imgsz}x{imgsz} (letterbox target shared by train/eval/export)",
        f"-  name: {model_name}",
        f"   path: /usr/share/frigate/models/{hef_name}",
        f"   labelmap_path: {labelmap_path}",
        f"   num_classes: {num_classes}",
        f"   width: {imgsz}",
        f"   height: {imgsz}",
        f"   model_type: {model_type}",
        f"   input_tensor: {input_tensor}",
        f"   input_pixel_format: {input_pixel_format}",
        f"   input_dtype: {input_dtype}",
    ]
    return "\n".join(lines) + "\n"


def write_plus_model_pair(
    cache_dir: Path,
    model_name: str,
    hef_path: Path,
    label_paths: Sequence[Path],
    *,
    imgsz: int,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write a local ``plus://``-contract cache pair: ``<id>.hef`` + ``<id>.json``.

    This mirrors the two files that arrive in ``{CONFIG_DIR}/model_cache`` when
    Frigate resolves ``path: plus://<id>`` — the HEF weights plus the metadata
    JSON Frigate's model manager reads. Producing this pair locally is what lets
    frigate-learn register a trained model as a "Plus model" **without any Plus
    traffic**: drop both files into Frigate's ``model_cache`` volume and point
    the model config at ``plus://<id>`` (or the plain ``path``). ``label_paths``
    are the camera-side *.hef + *.json written by :ref:`render-plus-model-cache`.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    pair = _PlusContract.write_plus_pair(
        cache_dir, model_name, hef_path, label_paths, imgsz=imgsz, metadata=metadata
    )
    return pair


def deploy(
    config: AppConfig,
    db: Database,
    *,
    model_name: str,
    weights: Path,
    version: str = "",
    gate: GateResult | None = None,
    result=None,
    imgsz: int | None = None,
    dry_run: bool = False,
    out_dir: Path | None = None,
    calib_dir: Path | None = None,
    hw_arch: str | None = None,
    docker_image: str | None = None,
    calib_samples: int | None = None,
    interactive: bool | None = None,
) -> DeployOutcome:
    models_dir = out_dir or config.resolve(config.data.root, "models") / model_name
    models_dir.mkdir(parents=True, exist_ok=True)

    imgsz = imgsz or config.training.image_size
    hw_arch = hw_arch or config.hailo.hw_arch
    docker_image = docker_image if docker_image is not None else config.hailo.docker_image
    calib_samples = calib_samples or config.hailo.calib_samples
    interactive = interactive if interactive is not None else config.hailo.interactive
    if calib_dir is None and config.hailo.calib_images:
        calib_dir = config.resolve(config.hailo.calib_images)

    onnx_path: Path | None = None
    hef_path: Path | None = None
    info(
        "deploy started",
        model=model_name,
        version=version,
        imgsz=imgsz,
        hw_arch=hw_arch,
        dry_run=dry_run,
    )
    if weights.suffix == ".onnx":
        onnx_path = weights
    else:
        if dry_run:
            onnx_path = models_dir / f"{model_name}.onnx"
            onnx_path.write_text("# dry-run placeholder ONNX\n", encoding="utf-8")
        else:
            info("onnx export start", model=model_name, weights=str(weights))
            onnx_path = export_onnx(
                Path(weights), models_dir, imgsz=imgsz, name=model_name
            )
            info("onnx export done", model=model_name, onnx=onnx_path.name)
    model_classes = config.model_class_names()
    hef_path = compile_hailo(
        onnx_path,
        models_dir,
        dry_run=dry_run,
        calib_dir=calib_dir,
        hw_arch=hw_arch,
        docker_image=docker_image,
        calib_samples=calib_samples,
        interactive=interactive,
        imgsz=imgsz,
        num_classes=len(model_classes),
        meta_arch=config.hailo.nms_meta_arch,
    )
    advice = calibrated_min_confidence(config, model_name)

    manifest = models_dir / "manifest.json"
    manifest.write_text(
        "{\n"
        f'  "model_name": "{model_name}",\n'
        f'  "version": "{version}",\n'
        f'  "imgsz": {imgsz},\n'
        f'  "hw_arch": "{hw_arch}",\n'
        f'  "onnx": "{onnx_path.name}",\n'
        f'  "onnx_sha256": "{_sha256(onnx_path)}",\n'
        f'  "hef": "{hef_path.name}",\n'
        f'  "hef_sha256": "{_sha256(hef_path)}",\n'
        f'  "label_space": "{config.training.label_space}",\n'
        f'  "num_classes": {len(model_classes)},\n'
        f'  "class_min_confidence": {json.dumps(advice, sort_keys=True)},\n'
        f'  "dry_run": {"true" if dry_run else "false"},\n'
        f'  "hef_pending": {"true" if dry_run else "false"}\n'
        "}\n",
        encoding="utf-8",
    )

    snippet = render_frigate_detector_config(
        model_name,
        hef_path.name,
        model_classes,
        imgsz=imgsz,
        min_confidence=min(advice.values()) if advice and len(model_classes) == 1 else None,
        class_min_confidence=advice if len(model_classes) > 1 else None,
    )
    (models_dir / "frigate-detector.yml").write_text(snippet, encoding="utf-8")

    deployment_id = None
    if gate is not None:
        if result is None:
            from ..evaluation import benchmark as bench
            from ..evaluation.metrics import DetectionMetrics

            result = bench.CandidateResult(
                name=model_name,
                metrics=DetectionMetrics(
                    precision=0.0, recall=0.0, f1=0.0, map50=0.0, map50_95=0.0,
                    small_object_recall=0.0, false_positive_rate=0.0,
                ),
                version=version,
                kind="golden",
            )
        deployment_id = record_deployment(
            config,
            db,
            result=result,
            gate=gate,
            artifact_path=str(hef_path),
            artifact_hash=_sha256(hef_path),
            version=version,
            deployed=False,
        )
    else:
        deployment_id = record_artifact(
            config,
            db,
            model_name=model_name,
            version=version,
            hef_path=hef_path,
            hw_arch=hw_arch,
            dry_run=dry_run,
        )

    info("deploy manifest written", model=model_name, hef=hef_path.name)
    return DeployOutcome(
        model_name=model_name,
        version=version,
        onnx_path=onnx_path,
        hef_path=hef_path,
        manifest_path=manifest,
        config_snippet=snippet,
        dry_run=dry_run,
        hw_arch=hw_arch,
        deployment_id=deployment_id,
    )


__all__ = [
    "DeployOutcome",
    "HailoCompileError",
    "HailoCompilerMissing",
    "build_calibration_set",
    "calibrated_min_confidence",
    "compile_hailo",
    "deploy",
    "export_head_onnx",
    "export_onnx",
    "hef_embeds_nms",
    "render_frigate_detector_config",
    "write_nms_model_script",
]