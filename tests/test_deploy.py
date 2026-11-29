"""Deploy pipeline tests (Phase 12, dry-run + real-stage orchestration)."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from frigate_learn.deploy.hailo import (
    HailoCompileError,
    HailoCompilerMissing,
    compile_hailo,
    deploy,
    export_onnx,
    render_frigate_detector_config,
)
from frigate_learn.evaluation.benchmark import CandidateResult
from frigate_learn.evaluation.gate import evaluate_gate
from frigate_learn.evaluation.metrics import DetectionMetrics
from frigate_learn.models import Deployment


FAKE_HEF = (
    b"FAKE-HEF\n"
    b"HAILO_NET_FLOW_YOLOV8_NMS\n"
    b"yolov8_nms_postprocess\n"
)


def _write_script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _fake_hailo(bin_dir: Path, log_path: Path) -> Path:
    return _write_script(
        bin_dir / "hailo",
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "FAKE_HEF = b'FAKE-HEF\\nHAILO_NET_FLOW_YOLOV8_NMS\\nyolov8_nms_postprocess\\n'\n"
        f"log = pathlib.Path({str(log_path)!r})\n"
        "with log.open('a') as fh:\n"
        "    fh.write(' '.join(sys.argv[1:]) + '\\n')\n"
        "stage = sys.argv[1]\n"
        "if stage == 'parser':\n"
        "    net = sys.argv[sys.argv.index('--net-name') + 1]\n"
        "    pathlib.Path(net + '.har').write_bytes(b'har')\n"
        "elif stage == 'optimize':\n"
        "    out = sys.argv[sys.argv.index('--output-har-path') + 1]\n"
        "    pathlib.Path(out).write_bytes(b'har')\n"
        "elif stage == 'compiler':\n"
        "    outdir = sys.argv[sys.argv.index('--output-dir') + 1]\n"
        "    net = sys.argv[2].rsplit('_optimized', 1)[0]\n"
        "    pathlib.Path(outdir, net + '.hef').write_bytes(FAKE_HEF)\n"
        "else:\n"
        "    sys.exit(1)\n",
    )


def _fake_docker(bin_dir: Path, log_path: Path) -> Path:
    return _write_script(
        bin_dir / "docker",
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "FAKE_HEF = b'FAKE-HEF\\nHAILO_NET_FLOW_YOLOV8_NMS\\nyolov8_nms_postprocess\\n'\n"
        "args = sys.argv[1:]\n"
        "idx = args.index('-v')\n"
        "host_dir = args[idx + 1].rsplit(':', 1)[0]\n"
        "image = args[args.index('-w') + 2]\n"
        "argv = args[idx + 5:]\n"
        f"log = pathlib.Path({str(log_path)!r})\n"
        "with log.open('a') as fh:\n"
        "    fh.write('|'.join(args[:idx + 1]) + '|' + image + '|' + ' '.join(argv) + '\\n')\n"
        "os.chdir(host_dir)\n"
        "stage = argv[1]\n"
        "if stage == 'parser':\n"
        "    net = argv[argv.index('--net-name') + 1]\n"
        "    pathlib.Path(net + '.har').write_bytes(b'har')\n"
        "elif stage == 'optimize':\n"
        "    out = argv[argv.index('--output-har-path') + 1]\n"
        "    pathlib.Path(out).write_bytes(b'har')\n"
        "elif stage == 'compiler':\n"
        "    outdir = argv[argv.index('--output-dir') + 1]\n"
        "    net = argv[2].rsplit('_optimized', 1)[0]\n"
        "    pathlib.Path(outdir, net + '.hef').write_bytes(FAKE_HEF)\n"
        "else:\n"
        "    sys.exit(1)\n",
    )


def test_render_frigate_detector_config():
    snippet = render_frigate_detector_config(
        "yolov8n-custom", "yolov8n-custom.hef", ["person", "car"], imgsz=320
    )
    assert "type: hailo" in snippet
    assert snippet.find("hef_path: /usr/share/frigate/models/yolov8n-custom.hef") != -1
    assert "num_classes: 2" in snippet
    assert "model input: 320x320" in snippet


def test_export_onnx_requires_explicit_imgsz(tmp_path):
    onnx = Path("model.onnx")
    assert export_onnx(onnx, tmp_path, imgsz=320) == onnx
    with pytest.raises(TypeError):
        export_onnx(onnx, tmp_path)


def test_deploy_resolves_imgsz_from_training_config(config, db, tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_text("# fake weights", encoding="utf-8")

    outcome = deploy(
        config, db,
        model_name="yolov8n-nightly",
        weights=weights,
        version="v001",
        dry_run=True,
        out_dir=tmp_path / "models" / "yolov8n-nightly",
    )
    manifest = json.loads(outcome.manifest_path.read_text(encoding="utf-8"))
    assert manifest["imgsz"] == config.training.image_size
    assert f"model input: {config.training.image_size}x{config.training.image_size}" in outcome.config_snippet


def test_deploy_explicit_imgsz_override(config, db, tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_text("# fake weights", encoding="utf-8")

    outcome = deploy(
        config, db,
        model_name="yolov8n-nightly",
        weights=weights,
        version="v001",
        imgsz=640,
        dry_run=True,
        out_dir=tmp_path / "models" / "yolov8n-nightly",
    )
    manifest = json.loads(outcome.manifest_path.read_text(encoding="utf-8"))
    assert manifest["imgsz"] == 640


def test_compile_hailo_dry_run_writes_placeholder(tmp_path):
    onnx = tmp_path / "model.onnx"
    onnx.write_text("# fake onnx", encoding="utf-8")
    hef = compile_hailo(onnx, tmp_path / "out", dry_run=True)
    assert hef.exists()
    assert hef.suffix == ".hef"


def test_compile_hailo_without_binary_raises(tmp_path):
    onnx = tmp_path / "model.onnx"
    onnx.write_text("# fake onnx", encoding="utf-8")
    with pytest.raises(HailoCompilerMissing):
        compile_hailo(onnx, tmp_path / "out", dry_run=False)


def test_deploy_dry_run_writes_manifest_and_hef(config, db, tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_text("# fake weights", encoding="utf-8")

    outcome = deploy(
        config, db,
        model_name="yolov8n-nightly",
        weights=weights,
        version="v001",
        imgsz=640,
        dry_run=True,
        out_dir=tmp_path / "models" / "yolov8n-nightly",
    )
    assert outcome.dry_run is True
    assert outcome.onnx_path.exists()
    assert outcome.hef_path.exists()

    manifest = json.loads(outcome.manifest_path.read_text(encoding="utf-8"))
    assert manifest["model_name"] == "yolov8n-nightly"
    assert manifest["version"] == "v001"
    assert manifest["dry_run"] is True
    assert len(manifest["hef_sha256"]) == 64

    snippet = (outcome.manifest_path.parent / "frigate-detector.yml").read_text(encoding="utf-8")
    assert "type: hailo" in snippet


def test_render_coco80_num_classes_80(config):
    snippet = render_frigate_detector_config(
        "m", "m.hef", config.model_class_names(), imgsz=320
    )
    assert "num_classes: 80" in snippet


def test_deploy_manifest_label_space_and_num_classes(config, db, tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_text("# fake weights", encoding="utf-8")

    outcome = deploy(
        config, db,
        model_name="yolov8n-coco80",
        weights=weights,
        version="v001",
        dry_run=True,
        out_dir=tmp_path / "models" / "yolov8n-coco80",
    )
    manifest = json.loads(outcome.manifest_path.read_text(encoding="utf-8"))
    assert manifest["label_space"] == "coco80"
    assert manifest["num_classes"] == 80
    snippet = (outcome.manifest_path.parent / "frigate-detector.yml").read_text(encoding="utf-8")
    assert "num_classes: 80" in snippet


def test_deploy_subset_compact(config, db, tmp_path):
    config.training.label_space = "subset"
    weights = tmp_path / "best.pt"
    weights.write_text("# fake weights", encoding="utf-8")

    outcome = deploy(
        config, db,
        model_name="yolov8n-subset",
        weights=weights,
        version="v001",
        dry_run=True,
        out_dir=tmp_path / "models" / "yolov8n-subset",
    )
    manifest = json.loads(outcome.manifest_path.read_text(encoding="utf-8"))
    assert manifest["label_space"] == "subset"
    assert manifest["num_classes"] == len(config.classes)
    snippet = (outcome.manifest_path.parent / "frigate-detector.yml").read_text(encoding="utf-8")
    assert f"num_classes: {len(config.classes)}" in snippet


def test_deploy_records_deployment_row_when_gate_given(config, db, tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_text("# fake", encoding="utf-8")
    candidate = CandidateResult(
        name="yolov8n",
        metrics=DetectionMetrics(0.5, 0.6, 0.55, 0.6, 0.3, 0.1, 0.05, latency_ms=4.0),
        version="v001",
    )
    gate = evaluate_gate(candidate, config.deployment, None)
    outcome = deploy(
        config, db, model_name="yolov8n", weights=weights, version="v001",
        gate=gate, result=candidate, dry_run=True,
        out_dir=tmp_path / "models" / "yolov8n",
    )
    assert outcome.deployment_id is not None
    with db.session() as s:
        row = s.get(Deployment, outcome.deployment_id)
    assert row is not None
    assert row.verdict == "PASS"
    assert row.artifact_path == str(outcome.hef_path)


def test_deploy_real_manifest_records_hw_arch_and_hef_pending(config, db, tmp_path):
    config.hailo.hw_arch = "hailo8l"
    weights = tmp_path / "best.pt"
    weights.write_text("# fake", encoding="utf-8")

    outcome = deploy(
        config, db,
        model_name="yolov8n-nightly",
        weights=weights,
        version="v001",
        dry_run=True,
        out_dir=tmp_path / "models" / "yolov8n-nightly",
    )
    manifest = json.loads(outcome.manifest_path.read_text(encoding="utf-8"))
    assert manifest["hw_arch"] == "hailo8l"
    assert manifest["hef_pending"] is True
    assert len(manifest["onnx_sha256"]) == 64


def test_compile_hailo_runs_parser_optimize_compiler_natively(tmp_path, monkeypatch):
    onnx = tmp_path / "best.onnx"
    onnx.write_bytes(b"# fake onnx")
    bin_dir = tmp_path / "bin"
    log_path = tmp_path / "hailo.log"
    _fake_hailo(bin_dir, log_path)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    out_dir = tmp_path / "out"
    hef = compile_hailo(onnx, out_dir, dry_run=False, imgsz=320)
    assert hef == out_dir / "best.hef"
    assert hef.read_bytes() == FAKE_HEF

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("parser onnx best.onnx --net-name best --hw-arch hailo8")
    assert lines[0].endswith("-y")
    assert "--use-random-calib-set" in lines[1]
    assert "--output-dir" in lines[2]


def test_compile_hailo_uses_calibration_set_when_dir_given(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    onnx = tmp_path / "best.onnx"
    onnx.write_bytes(b"# fake onnx")
    calib = tmp_path / "calib"
    nested = calib / "20260909" / "drive_way_west"
    nested.mkdir(parents=True)
    from PIL import Image

    Image.new("RGB", (24, 18), (90, 120, 200)).save(nested / "frame.jpg")
    Image.new("RGB", (20, 20), (10, 10, 10)).save(nested / "frame2.png")

    bin_dir = tmp_path / "bin"
    log_path = tmp_path / "hailo.log"
    _fake_hailo(bin_dir, log_path)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    out_dir = tmp_path / "out"
    compile_hailo(onnx, out_dir, dry_run=False, calib_dir=calib, imgsz=320, calib_samples=8)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert "--calib-set-path calib.npy" in lines[1]
    npy = out_dir / "calib.npy"
    assert npy.exists()
    import numpy as np

    data = np.load(npy)
    assert data.shape == (2, 320, 320, 3)
    assert data.dtype == np.float32
    assert data.min() >= 0.0 and data.max() <= 1.0


def test_compile_hailo_dispatches_to_docker_on_macos(tmp_path, monkeypatch):
    onnx = tmp_path / "best.onnx"
    onnx.write_bytes(b"# fake onnx")
    bin_dir = tmp_path / "bin"
    log_path = tmp_path / "docker.log"
    _fake_docker(bin_dir, log_path)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setattr(sys, "platform", "darwin")

    out_dir = tmp_path / "out"
    hef = compile_hailo(
        onnx, out_dir, dry_run=False, imgsz=320,
        docker_image="frigate-learn-hailo-dfc:3.34.0",
    )
    assert hef.read_bytes() == FAKE_HEF

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert "--platform|--rm" in lines[0] or "linux/amd64" in lines[0]
    assert "frigate-learn-hailo-dfc:3.34.0" in lines[0]
    assert lines[0].endswith("hailo parser onnx best.onnx --net-name best --hw-arch hailo8 -y")


def test_compile_hailo_docker_mounts_absolute_host_path(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mount_log = tmp_path / "mount.log"
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "FAKE_HEF = b'FAKE-HEF\\nHAILO_NET_FLOW_YOLOV8_NMS\\nyolov8_nms_postprocess\\n'\n"
        "args = sys.argv[1:]\n"
        "idx = args.index('-v')\n"
        "host_dir = args[idx + 1].rsplit(':', 1)[0]\n"
        f"pathlib.Path({str(mount_log)!r}).write_text(host_dir)\n"
        "argv = args[idx + 5:]\n"
        "os.chdir(host_dir)\n"
        "stage = argv[1]\n"
        "if stage == 'parser':\n"
        "    net = argv[argv.index('--net-name') + 1]\n"
        "    pathlib.Path(net + '.har').write_bytes(b'har')\n"
        "elif stage == 'optimize':\n"
        "    out = argv[argv.index('--output-har-path') + 1]\n"
        "    pathlib.Path(out).write_bytes(b'har')\n"
        "elif stage == 'compiler':\n"
        "    outdir = argv[argv.index('--output-dir') + 1]\n"
        "    net = argv[2].rsplit('_optimized', 1)[0]\n"
        "    pathlib.Path(outdir, net + '.hef').write_bytes(FAKE_HEF)\n"
        "else:\n"
        "    sys.exit(1)\n",
        encoding="utf-8",
    )
    docker.chmod(docker.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.chdir(tmp_path)

    out_dir = Path("out")
    out_dir.mkdir()
    (out_dir / "best.onnx").write_bytes(b"# fake onnx")
    compile_hailo(
        out_dir / "best.onnx", out_dir, dry_run=False, imgsz=320,
        docker_image="frigate-learn-hailo-dfc:3.34.0",
    )

    host_side = mount_log.read_text(encoding="utf-8")
    assert Path(host_side).is_absolute(), (
        f"docker -v needs an absolute host path, got {host_side!r}"
    )


def test_compile_hailo_docker_requires_docker_binary(tmp_path, monkeypatch):
    onnx = tmp_path / "best.onnx"
    onnx.write_bytes(b"# fake onnx")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        "frigate_learn.deploy.hailo.shutil.which", lambda name: None
    )
    with pytest.raises(HailoCompilerMissing, match="hailo.docker_image"):
        compile_hailo(onnx, tmp_path / "out", dry_run=False, docker_image="img:tag")


def test_compile_hailo_reports_stage_failure(tmp_path, monkeypatch):
    onnx = tmp_path / "best.onnx"
    onnx.write_bytes(b"# fake onnx")
    bin_dir = tmp_path / "bin"
    _write_script(
        bin_dir / "hailo",
        "#!/usr/bin/env python3\nimport sys\nsys.stderr.write('boom')\nsys.exit(3)\n",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    with pytest.raises(HailoCompileError, match="boom"):
        compile_hailo(onnx, tmp_path / "out", dry_run=False, imgsz=320)

def test_compile_hailo_injects_nms_model_script_at_optimize(tmp_path, monkeypatch):
    """The NMS must reach `hailo optimize`.

    `-y` only auto-answers the parser's prompts, so relying on it left the v005
    HEF with raw head tensors: two UINT8 outputs, no postprocess, and a Frigate
    that logged nothing while detecting nothing.
    """
    onnx = tmp_path / "best.onnx"
    onnx.write_bytes(b"# fake onnx")
    bin_dir = tmp_path / "bin"
    log_path = tmp_path / "hailo.log"
    _fake_hailo(bin_dir, log_path)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    out_dir = tmp_path / "out"
    compile_hailo(onnx, out_dir, dry_run=False, imgsz=320, num_classes=80)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert lines[1].startswith("optimize ")
    assert "--model-script nms.alls" in lines[1]
    assert (out_dir / "nms.alls").read_text(encoding="utf-8") == (
        'nms_postprocess("nms_config.json", meta_arch=yolov8)\n'
    )
    config = json.loads((out_dir / "nms_config.json").read_text(encoding="utf-8"))
    assert config["image_dims"] == [320, 320]
    assert config["classes"] == 80
    assert config["regression_length"] == 16
    assert [d["stride"] for d in config["bbox_decoders"]] == [8, 16, 32]


def test_compile_hailo_rejects_hef_without_embedded_nms(tmp_path, monkeypatch):
    """A raw-tensor HEF must never leave the build.

    Frigate's plugin iterates the outputs, gets a dict of two streams, and
    returns zeros for every frame without logging — so the acceptance check has
    to fail loudly here instead.
    """
    onnx = tmp_path / "best.onnx"
    onnx.write_bytes(b"# fake onnx")
    bin_dir = tmp_path / "bin"
    _write_script(
        bin_dir / "hailo",
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "stage = sys.argv[1]\n"
        "if stage == 'parser':\n"
        "    pathlib.Path(sys.argv[sys.argv.index('--net-name') + 1] + '.har').write_bytes(b'har')\n"
        "elif stage == 'optimize':\n"
        "    pathlib.Path(sys.argv[sys.argv.index('--output-har-path') + 1]).write_bytes(b'har')\n"
        "elif stage == 'compiler':\n"
        "    pathlib.Path(sys.argv[sys.argv.index('--output-dir') + 1], 'best.hef').write_bytes(b'raw head tensors')\n",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    with pytest.raises(HailoCompileError, match="embedded NMS"):
        compile_hailo(onnx, tmp_path / "out", dry_run=False, imgsz=320)


def test_hef_embeds_nms_separates_nms_hef_from_raw_tensor_hef(tmp_path):
    """The host-side acceptance check: the net-flow marker (or the output name
    HailoRT exposes) is present only when the NMS was embedded at optimize.

    The shapes below are the real ones: v005's broken HEF had two raw UINT8
    outputs and no marker; the known-good one has both.
    """
    from frigate_learn.deploy.hailo import hef_embeds_nms

    with_nms = tmp_path / "nms.hef"
    with_nms.write_bytes(b"HAILO_NET_FLOW_YOLOV8_NMS\nmodel_22_yolov8_nms_postprocess\n")
    raw = tmp_path / "raw.hef"
    raw.write_bytes(b"yolov8s-v005/activation1 (1,2100,80) yolov8s-v005/depth_to_space1 (16,2100,4)")
    assert hef_embeds_nms(with_nms)
    assert not hef_embeds_nms(raw)


def test_num_classes_is_read_from_the_onnx_head(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    from frigate_learn.deploy.hailo import _num_classes_from_onnx

    output = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, 2100])
    graph = helper.make_graph([], "yolo", [], [output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    path = tmp_path / "model.onnx"
    onnx.save(model, str(path))
    assert _num_classes_from_onnx(path) == 80
    assert _num_classes_from_onnx(tmp_path / "absent.onnx") is None
    placeholder = tmp_path / "placeholder.onnx"
    placeholder.write_text("# placeholder\n", encoding="utf-8")
    assert _num_classes_from_onnx(placeholder) is None


def test_detector_config_omits_confidence_without_advice():
    from frigate_learn.deploy.hailo import render_frigate_detector_config

    snippet = render_frigate_detector_config("fl", "fl.hef", ["person"], 320)
    assert "min_confidence" not in snippet
    assert "min_score" not in snippet


def test_detector_config_single_class_uses_detector_floor():
    from frigate_learn.deploy.hailo import render_frigate_detector_config

    snippet = render_frigate_detector_config("fl", "fl.hef", ["cat"], 320, min_confidence=0.4)
    assert "    min_confidence: 0.40" in snippet
    assert "min_score" not in snippet


def test_detector_config_per_class_block_is_never_live_yaml():
    from frigate_learn.deploy.hailo import render_frigate_detector_config

    snippet = render_frigate_detector_config(
        "fl", "fl.hef", ["cat"], 320, min_confidence=0.4, class_min_confidence={"cat": 0.4}
    )
    for line in snippet.splitlines():
        if "min_score" in line:
            assert line.lstrip().startswith("#")


def test_detector_config_multiple_classes_render_commented_per_class():
    from frigate_learn.deploy.hailo import render_frigate_detector_config

    snippet = render_frigate_detector_config(
        "fl", "fl.hef", ["person", "cat"], 320,
        class_min_confidence={"cat": 0.4, "person": 0.6},
    )
    # no detector-wide floor: it would also gate the classes that need no help
    assert "\n    min_confidence" not in snippet
    assert "#       min_score: 0.40" in snippet
    assert "#       min_score: 0.60" in snippet
    for line in snippet.splitlines():
        if "min_score" in line:
            assert line.lstrip().startswith("#"), "uncommented key frigate-learn must not emit"


def test_calibrated_min_confidence_reads_results_file(config, tmp_path):
    from frigate_learn.deploy.hailo import calibrated_min_confidence
    from frigate_learn.evaluation.background import (
        BackgroundMetrics,
        ThresholdAdvice,
        results_to_json,
    )

    metrics = BackgroundMetrics(
        name="yolov8s", version="background", images=10, conf_floor=0.05,
        total_detections=3, per_class={"cat": 3},
        thresholds={"cat": ThresholdAdvice("cat", 0.4, 3, 0.99, 0.98, 0.01, True)},
    )
    out = config.resolve(config.data.root, "background-results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    results_to_json([metrics], out)
    assert calibrated_min_confidence(config, "yolov8s") == {"cat": 0.4}


def test_calibrated_min_confidence_ignores_out_of_budget(config, tmp_path):
    from frigate_learn.deploy.hailo import calibrated_min_confidence
    from frigate_learn.evaluation.background import (
        BackgroundMetrics,
        ThresholdAdvice,
        results_to_json,
    )

    metrics = BackgroundMetrics(
        name="yolov8s", version="background", images=10, conf_floor=0.05,
        total_detections=3, per_class={"cat": 3},
        thresholds={"cat": ThresholdAdvice("cat", 0.95, 3, 0.99, 0.10, 0.89, False)},
    )
    out = config.resolve(config.data.root, "background-results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    results_to_json([metrics], out)
    assert calibrated_min_confidence(config, "yolov8s") == {}


def test_calibrated_min_confidence_without_file(config):
    from frigate_learn.deploy.hailo import calibrated_min_confidence

    assert calibrated_min_confidence(config, "yolov8s") == {}


def test_confidence_override_replaces_calibration_per_class(config):
    """An explicit `hailo.class_min_confidence` floor wins over the calibrated
    one for that class and leaves every other class on its measurement."""
    from frigate_learn.deploy.hailo import calibrated_min_confidence
    from frigate_learn.evaluation.background import (
        BackgroundMetrics,
        ThresholdAdvice,
        results_to_json,
    )

    metrics = BackgroundMetrics(
        name="yolov8s", version="background", images=10, conf_floor=0.05,
        total_detections=3, per_class={"cat": 3},
        thresholds={"cat": ThresholdAdvice("cat", 0.4, 3, 0.99, 0.98, 0.01, True)},
    )
    out = config.resolve(config.data.root, "background-results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    results_to_json([metrics], out)

    config.hailo.class_min_confidence = {"person": 0.65}
    assert calibrated_min_confidence(config, "yolov8s") == {"cat": 0.4, "person": 0.65}

    config.hailo.class_min_confidence = None
    assert calibrated_min_confidence(config, "yolov8s") == {"cat": 0.4}


def test_confidence_override_is_written_to_the_manifest(config, db, tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_text("# fake weights", encoding="utf-8")
    config.hailo.class_min_confidence = {"person": 0.65}

    outcome = deploy(
        config, db,
        model_name="yolov8s-v020",
        weights=weights,
        version="v020",
        dry_run=True,
        out_dir=tmp_path / "models" / "yolov8s-v020",
    )
    manifest = json.loads(outcome.manifest_path.read_text(encoding="utf-8"))
    assert manifest["class_min_confidence"] == {"person": 0.65}
    snippet = (outcome.manifest_path.parent / "frigate-detector.yml").read_text(encoding="utf-8")
    assert "#       min_score: 0.65" in snippet


def test_export_onnx_uses_the_model_name_for_the_artifact(tmp_path, monkeypatch):
    """The dry run writes `<model>.onnx`; a real run must write the same name or
    the placeholder survives next to the real artifact and looks deployable."""
    from pathlib import Path as _Path

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x")
    produced = weights.with_suffix(".onnx")
    produced.write_bytes(b"onnx-bytes")

    class _YOLO:
        def __init__(self, path):
            self.path = path

        def export(self, **kwargs):
            assert produced.is_file()

    monkeypatch.setitem(
        __import__("sys").modules, "ultralytics", type("M", (), {"YOLO": _YOLO})
    )
    out = export_onnx(weights, tmp_path / "models", imgsz=320, name="yolov8s-v005")
    assert out.name == "yolov8s-v005.onnx"
    assert out.read_bytes() == b"onnx-bytes"
    # without a name the weights' own stem is used, as before
    plain = export_onnx(weights, tmp_path / "models2", imgsz=320)
    assert plain.name == "best.onnx"
    assert _Path(plain).is_file()
