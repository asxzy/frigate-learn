"""Trainer before/after golden evaluation tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from frigate_learn.evaluation.benchmark import CandidateResult
from frigate_learn.evaluation.metrics import DetectionMetrics
from frigate_learn.training.device import TorchProbe, resolve_device
from frigate_learn.training.trainer import (
    MIN_BATCH_FOR_GATE,
    Trainer,
    _safe_before_after,
    _warn_small_batch,
    _write_before_after,
    evaluate_on_golden,
)


def test_evaluate_on_golden_missing_golden_dir_returns_none(config):
    assert evaluate_on_golden(config, "/nonexistent/weights.pt", name="yolov8n-v001") is None


def test_evaluate_on_golden_returns_metrics(config, monkeypatch):
    golden = config.golden_dir() / config.evaluation.golden_dataset
    golden.mkdir(parents=True)

    from frigate_learn.evaluation import backends, golden as golden_mod

    class DummyBackend:
        def __init__(self, weights, *, imgsz, device=None, name=None):
            self._name = name or weights

        @property
        def name(self):
            return self._name

        def predict(self, image_path, confidence=0.25):
            return []

    class FakeGolden:
        def samples(self):
            return []

    monkeypatch.setattr(golden_mod.GoldenDataset, "load", lambda path: FakeGolden())
    monkeypatch.setattr(backends, "UltralyticsBackend", DummyBackend)
    monkeypatch.setattr(
        "frigate_learn.evaluation.benchmark.golden_to_examples",
        lambda golden, classes, limit=None: [object()],
    )
    monkeypatch.setattr(
        "frigate_learn.evaluation.benchmark.benchmark_candidate",
        lambda backend, examples, *, version, kind="golden", config=None, evaluator=None: (
            CandidateResult(
                name=backend.name,
                metrics=DetectionMetrics(
                    precision=0.9, recall=0.85, f1=0.87, map50=0.91, map50_95=0.5,
                    small_object_recall=0.8, false_positive_rate=0.1,
                ),
                version=version,
                kind=kind,
            )
        ),
    )
    result = evaluate_on_golden(config, "/w.pt", name="yolov8n-v001")
    assert result == {"name": "yolov8n-v001", "map50": 0.91, "recall": 0.85, "latency_ms": None}


def test_write_before_after_writes_json(config, tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "x"
    run_dir.mkdir(parents=True)
    monkeypatch.setattr(
        "frigate_learn.training.trainer.evaluate_on_golden",
        lambda config, weights, *, name: (
            {"name": name, "map50": 0.5, "recall": 0.4, "latency_ms": 12.0}
            if name.endswith("-before")
            else {"name": name, "map50": 0.8, "recall": 0.7, "latency_ms": 10.0}
        ),
    )
    ok = _write_before_after(config, "b.pt", "a.pt", run_dir, name="yolov8n-v003")
    assert ok is True
    payload = json.loads((run_dir / "before_after.json").read_text(encoding="utf-8"))
    assert payload["delta"] == {"map50": 0.3, "recall": 0.3}
    assert payload["before"]["name"] == "yolov8n-v003-before"
    assert payload["after"]["name"] == "yolov8n-v003"


def test_write_before_after_missing_golden_returns_false(config, tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "x"
    run_dir.mkdir(parents=True)
    monkeypatch.setattr(
        "frigate_learn.training.trainer.evaluate_on_golden",
        lambda config, weights, *, name: None,
    )
    assert _write_before_after(config, "b.pt", "a.pt", run_dir, name="y") is False
    assert not (run_dir / "before_after.json").exists()


def test_safe_before_after_survives_golden_failure(config, tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "x"
    run_dir.mkdir(parents=True)

    def _boom(config, weights, *, name):
        raise RuntimeError("corrupt golden")

    monkeypatch.setattr("frigate_learn.training.trainer.evaluate_on_golden", _boom)
    assert _safe_before_after(config, "b.pt", "a.pt", run_dir, name="y") is False
    assert not (run_dir / "before_after.json").exists()


def _stub_dataset(config):
    dataset_yaml = config.datasets_dir() / "v001" / "dataset.yaml"
    dataset_yaml.parent.mkdir(parents=True)
    dataset_yaml.write_text("names:\n  0: person\n", encoding="utf-8")
    return dataset_yaml


class _FakeMaskedTrainer:
    instances = []

    def __init__(self, overrides, trainable):
        self.overrides = overrides
        self.trainable = trainable
        self._run_dir = Path(overrides["project"]) / overrides["name"]
        _FakeMaskedTrainer.instances.append(self)

    def train(self):
        best = self._run_dir / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(b"stub")
        self.best = best
        self.metrics = {"mAP50(B)": 0.9}


def test_train_coco80_uses_masked_trainer(config, db, monkeypatch):
    _stub_dataset(config)
    _FakeMaskedTrainer.instances.clear()
    monkeypatch.setattr(
        "frigate_learn.training.masked.MaskedDetectionTrainer", _FakeMaskedTrainer
    )
    result = Trainer(config, db).train("yolov8n", "v001")
    fake = _FakeMaskedTrainer.instances[0]
    overrides = fake.overrides
    dataset_yaml = config.datasets_dir() / "v001" / "dataset.yaml"
    assert overrides["data"] == str(dataset_yaml)
    assert overrides["name"] == "yolov8n-v001"
    assert overrides["imgsz"] == config.training.image_size
    assert overrides["model"] == "yolov8n.pt"
    assert overrides["seed"] == config.training.seed
    assert fake.trainable == config.trainable_class_mask()
    project = config.resolve(config.data.root, "training")
    assert result.weights_path == project / "yolov8n-v001" / "weights" / "best.pt"
    assert result.metrics == {"mAP50(B)": 0.9}


def test_train_coco80_forwards_lr_and_freeze(config, db, monkeypatch):
    config.training.lr0 = 0.001
    config.training.lrf = 0.05
    config.training.freeze = 10
    config.training.device = "cpu"
    _stub_dataset(config)
    _FakeMaskedTrainer.instances.clear()
    monkeypatch.setattr(
        "frigate_learn.training.masked.MaskedDetectionTrainer", _FakeMaskedTrainer
    )
    Trainer(config, db).train("yolov8n", "v001")
    overrides = _FakeMaskedTrainer.instances[0].overrides
    assert overrides["lr0"] == config.training.lr0
    assert overrides["lrf"] == config.training.lrf
    assert overrides["freeze"] == config.training.freeze
    assert overrides["device"] == config.training.device


def test_train_coco80_omits_none_overrides(config, db, monkeypatch):
    _stub_dataset(config)
    _FakeMaskedTrainer.instances.clear()
    monkeypatch.setattr(
        "frigate_learn.training.masked.MaskedDetectionTrainer", _FakeMaskedTrainer
    )
    Trainer(config, db).train("yolov8n", "v001")
    overrides = _FakeMaskedTrainer.instances[0].overrides
    assert "lr0" not in overrides
    assert "lrf" not in overrides
    assert "freeze" not in overrides
    assert overrides["device"] == resolve_device(config.training.device)
    assert overrides["seed"] == config.training.seed


def test_train_subset_keeps_yolo_path(config, db, monkeypatch):
    config.training.label_space = "subset"
    _stub_dataset(config)
    captured = {}

    class FakeObs:
        pass

    class FakeYOLO:
        def __init__(self, weights):
            captured.setdefault("weights", weights)

        def train(self, **kwargs):
            captured["kwargs"] = kwargs
            save_dir = Path(kwargs["project"]) / kwargs["name"]
            best = save_dir / "weights" / "best.pt"
            best.parent.mkdir(parents=True)
            best.write_bytes(b"stub")
            results = FakeObs()
            results.save_dir = save_dir
            results.results_dict = {"mAP50(B)": 0.8}
            return results

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    result = Trainer(config, db).train("yolov8n", "v001")
    kwargs = captured["kwargs"]
    dataset_yaml = config.datasets_dir() / "v001" / "dataset.yaml"
    assert captured["weights"] == "yolov8n.pt"
    assert kwargs["data"] == str(dataset_yaml)
    assert kwargs["epochs"] == config.training.epochs
    assert kwargs["imgsz"] == config.training.image_size
    assert kwargs["batch"] == config.training.batch
    assert kwargs["project"] == str(config.resolve(config.data.root, "training"))
    assert kwargs["name"] == "yolov8n-v001"
    assert kwargs["exist_ok"] is True
    assert kwargs["seed"] == config.training.seed
    assert kwargs["device"] == resolve_device(config.training.device)
    assert "freeze" not in kwargs
    assert result.metrics == {"mAP50(B)": 0.8}
    expected_best = Path(kwargs["project"]) / "yolov8n-v001" / "weights" / "best.pt"
    assert result.weights_path == expected_best


def test_augment_overrides_pass_through(config):
    from frigate_learn.training.trainer import _augment_overrides

    config.training.augment = {
        "cutmix": 0.3, "scale": 0.7, "translate": 0.2, "degrees": "5.0",
        "hsv_h": 0.02, "weight_decay": 0.001, "close_mosaic": 15,
    }
    assert _augment_overrides(config) == {
        "cutmix": 0.3, "scale": 0.7, "translate": 0.2, "degrees": 5.0,
        "hsv_h": 0.02, "weight_decay": 0.001, "close_mosaic": 15,
    }


def test_augment_overrides_reject_unknown_and_noop_keys(config):
    from frigate_learn.training.trainer import _augment_overrides

    config.training.augment = {
        "mixup": 0.1,
        "typo_scale": 0.5,
        "copy_paste": 0.5,
        "erasing": 0.4,
        "auto_augment": "rand-m9-mstd0.5",
        "scale": "not-a-number",
    }
    assert _augment_overrides(config) == {"mixup": 0.1}


def test_augment_overrides_empty_by_default(config):
    from frigate_learn.training.trainer import _augment_overrides

    assert _augment_overrides(config) == {}


def test_train_forwards_augment_overrides(config, db, monkeypatch):
    config.training.augment = {"cutmix": 0.3, "close_mosaic": 15, "typo": 1.0}
    _stub_dataset(config)
    _FakeMaskedTrainer.instances.clear()
    monkeypatch.setattr(
        "frigate_learn.training.masked.MaskedDetectionTrainer", _FakeMaskedTrainer
    )
    Trainer(config, db).train("yolov8n", "v001")
    overrides = _FakeMaskedTrainer.instances[0].overrides
    assert overrides["cutmix"] == 0.3
    assert overrides["close_mosaic"] == 15
    assert "typo" not in overrides


def _run_with_probe(config, db, monkeypatch, probe, *, device=None):
    _stub_dataset(config)
    _FakeMaskedTrainer.instances.clear()
    monkeypatch.setattr(
        "frigate_learn.training.masked.MaskedDetectionTrainer", _FakeMaskedTrainer
    )
    monkeypatch.setattr("frigate_learn.training.device.probe_torch", lambda: probe)
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    Trainer(config, db).train("yolov8n", "v001", device=device)
    return _FakeMaskedTrainer.instances[0].overrides


def test_train_auto_resolves_mps_on_apple_silicon(config, db, monkeypatch):
    overrides = _run_with_probe(
        config, db, monkeypatch, TorchProbe(mps=True, mps_built=True)
    )
    assert overrides["device"] == "mps"
    import os

    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"


def test_train_auto_prefers_cuda(config, db, monkeypatch):
    probe = TorchProbe(cuda=True, cuda_count=1, mps=True, mps_built=True)
    overrides = _run_with_probe(config, db, monkeypatch, probe)
    assert overrides["device"] == "cuda:0"


def test_train_mps_flag_falls_back_when_absent(config, db, monkeypatch):
    overrides = _run_with_probe(config, db, monkeypatch, TorchProbe(), device="mps")
    assert overrides["device"] == "cpu"


def test_train_cuda_request_falls_back_to_mps(config, db, monkeypatch):
    probe = TorchProbe(mps=True, mps_built=True)
    overrides = _run_with_probe(config, db, monkeypatch, probe, device="cuda:0")
    assert overrides["device"] == "mps"


def test_train_omits_device_when_torch_absent(config, db, monkeypatch):
    overrides = _run_with_probe(config, db, monkeypatch, None)
    assert "device" not in overrides


def test_dry_run_never_probes_torch(config, db, monkeypatch):
    _stub_dataset(config)

    def _boom():
        raise AssertionError("a dry run must not need torch")

    monkeypatch.setattr("frigate_learn.training.device.probe_torch", _boom)
    result = Trainer(config, db).train("yolov8n", "v001", dry_run=True)
    assert result.dry_run is True


def test_train_logs_the_resolved_device(config, db, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="frigate_learn")
    _run_with_probe(config, db, monkeypatch, TorchProbe(mps=True, mps_built=True))
    lines = [r.getMessage() for r in caplog.records if r.name == "frigate_learn"]
    assert any("training device device=mps requested=auto" in line for line in lines)


def test_warn_small_batch_flags_a_batch_4_run(caplog):
    caplog.set_level(logging.WARNING, logger="frigate_learn")
    _warn_small_batch(4, 30)
    messages = [r.getMessage() for r in caplog.records if r.name == "frigate_learn"]
    assert any("small batch size" in m and "batch=4" in m for m in messages)
    assert any("epochs_suggested=60" in m for m in messages)


def test_warn_small_batch_is_silent_at_the_gate_batch(caplog):
    caplog.set_level(logging.WARNING, logger="frigate_learn")
    _warn_small_batch(MIN_BATCH_FOR_GATE, 30)
    assert not [r for r in caplog.records if r.name == "frigate_learn"]
