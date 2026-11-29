"""Recovery tests: atomicity, corruption, resume equivalence, consumer compat.

Each test here corresponds to a real failure mode: a crash mid-write, a
truncated file on disk, a deleted artifact, a config change between runs, and
the one thing that must never break — ``ultralytics.YOLO(best.pt)`` loading and
predicting.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

import torch.nn as nn

from new_training.engine import checkpoint as ckpt
from new_training.engine import resume as resume_mod
from new_training.engine.checkpoint import (
    CheckpointIntegrityError,
    CheckpointMissingError,
    RESULTS_HEADER,
    atomic_torch_save,
    load_checkpoint,
    save_deployment_checkpoint,
    save_resume_state,
)
from new_training.engine.resume import (
    ResumeMismatchError,
    read_resume_state,
    restore_into,
    validate_resume,
    write_resume_state,
)
from new_training.engine.state import TrainingState
from new_training.interfaces import RunPaths
from new_training.logging import artifacts


class TinyModel(nn.Module):
    def __init__(self, width: int = 4) -> None:
        super().__init__()
        self.linear = nn.Linear(width, 2)
        self.bn = nn.BatchNorm1d(2)

    def forward(self, x):
        return self.bn(self.linear(x))


def _build_payload() -> dict:
    torch.manual_seed(0)
    return {
        "model": TinyModel().state_dict(),
        "optimizer": {"state": {}, "param_groups": [{"lr": 0.01}]},
        "epoch": 3,
        "marker": torch.arange(4),
    }


class StubConfig:
    model = "yolov8n"
    dataset_version = "v001"
    epochs = 5
    imgsz = 320
    batch = 4
    device = None
    label_space = "coco80"
    freeze = None
    tag = None
    seed = 1234
    model_classes: tuple[str, ...] = ()
    evaluation = None

    class _New:
        seed = 1234
        deterministic = True
        amp = True
        grad_accum = 1
        ema = True

        class sampling:
            mode = "camera_balanced"
            max_camera_share = 0.25
            class_power = 0.5
            size_balanced = False

        class replay:
            dataset = None
            ratio = 0.0

        class distillation:
            enabled = True
            teacher = None
            cls_weight = 1.0
            obj_weight = 0.5
            box_weight = 0.5
            temperature = 2.0

        class l2_sp:
            enabled = True
            weight = 1e-4

        class fn_auxiliary:
            enabled = False
            weight = 0.1
            pos_iou = 0.5

        class optimizer:
            name = "adamw"
            lr0 = 0.001
            lrf = 0.01
            weight_decay = 0.0005
            warmup_epochs = 3.0
            momentum = 0.9

        class scheduler:
            name = "linear"

        class early_stopping:
            patience = 0

        class checkpointing:
            save_period = -1
            keep_periodic = 3

    new = _New()

    def __init__(self, run_dir: Path | None = None) -> None:
        self.run_dir = run_dir or Path(".")

    def to_dict(self) -> dict:
        return {"model": self.model, "epochs": self.epochs, "imgsz": self.imgsz}

    def config_hash(self) -> str:
        return "hash-v1"


def _resume_meta(**overrides) -> dict:
    return resume_mod.meta_from_config(
        StubConfig(),
        dataset_signature=overrides.get("dataset_signature", "sig-1"),
        arch_hash=overrides.get("arch_hash", "arch-1"),
    )


def _write_state(path: Path, *, model=None, ema=None, state=None, meta=None):
    model = model or TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, total_iters=10)
    return write_resume_state(
        path,
        model=model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        state=state or TrainingState(epoch=2, global_step=40),
        meta=meta or _resume_meta(),
    )


def test_atomic_save_leaves_old_content_when_verification_fails(tmp_path, monkeypatch):
    path = tmp_path / "checkpoints" / "best.pt"
    old = _build_payload()
    atomic_torch_save(old, path, expected_keys=["model", "optimizer", "epoch", "marker"])
    before_bytes = path.read_bytes()

    def explode(*args, **kwargs):
        raise RuntimeError("simulated crash during verification")

    monkeypatch.setattr(ckpt, "_verify_torch_file", explode)
    with pytest.raises(RuntimeError):
        atomic_torch_save(
            _build_payload(),
            path,
            expected_keys=["model", "optimizer", "epoch", "marker"],
        )
    assert path.read_bytes() == before_bytes
    assert list(path.parent.glob(".best.pt.tmp-*")) == []
    assert [p.name for p in path.parent.iterdir()] == ["best.pt"]


def test_atomic_save_leaves_nothing_when_target_is_new(tmp_path, monkeypatch):
    path = tmp_path / "checkpoints" / "last.pt"

    def explode(*args, **kwargs):
        raise RuntimeError("simulated crash before replace")

    monkeypatch.setattr(ckpt, "_verify_torch_file", explode)
    with pytest.raises(RuntimeError):
        atomic_torch_save(_build_payload(), path)
    assert not path.exists()
    assert list(path.parent.glob("*")) == []


def test_atomic_save_crash_after_replace_keeps_new_file(tmp_path, monkeypatch):
    path = tmp_path / "best.pt"
    atomic_torch_save(_build_payload(), path)
    marker = torch.tensor([9, 9, 9])

    def explode(directory):
        raise RuntimeError("simulated crash during directory fsync")

    monkeypatch.setattr(ckpt, "_fsync_dir", explode)
    with pytest.raises(RuntimeError):
        atomic_torch_save({**_build_payload(), "marker": marker}, path)
    loaded = load_checkpoint(path)
    assert torch.equal(loaded["marker"], marker)
    assert list(tmp_path.glob(".best.pt.tmp-*")) == []


def test_atomic_save_is_deterministic_across_two_writes(tmp_path):
    payload = _build_payload()
    first = atomic_torch_save(payload, tmp_path / "a.pt")
    second = atomic_torch_save(payload, tmp_path / "b.pt")
    left = load_checkpoint(first)
    right = load_checkpoint(second)
    assert set(left) == set(right)
    assert torch.equal(left["marker"], right["marker"])
    for key, value in left["model"].items():
        assert torch.equal(value, right["model"][key])
    assert left["optimizer"] == right["optimizer"]


def test_truncated_checkpoint_raises_integrity_error(tmp_path):
    path = tmp_path / "resume_state.pt"
    _write_state(path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(CheckpointIntegrityError) as excinfo:
        read_resume_state(path)
    assert "truncated" in str(excinfo.value).lower() or "loadable" in str(excinfo.value).lower()


def test_garbage_checkpoint_raises_integrity_error(tmp_path):
    path = tmp_path / "resume_state.pt"
    path.write_bytes(b"this is not a torch file at all")
    with pytest.raises(CheckpointIntegrityError) as excinfo:
        read_resume_state(path)
    assert "not loadable" in str(excinfo.value)
    assert path.name in str(excinfo.value)


def test_checkpoint_with_wrong_keys_raises_integrity_error(tmp_path):
    path = tmp_path / "resume_state.pt"
    atomic_torch_save({"model": {}, "unrelated": 1}, path)
    with pytest.raises(CheckpointIntegrityError) as excinfo:
        read_resume_state(path)
    assert "missing required keys" in str(excinfo.value)


def test_resume_state_with_wrong_architecture_raises(tmp_path):
    path = tmp_path / "resume_state.pt"
    _write_state(path, model=TinyModel(width=8))
    with pytest.raises(CheckpointIntegrityError) as excinfo:
        read_resume_state(path, expected_model_keys=resume_mod.shapes_for(TinyModel(width=4)))
    assert "architecture changed" in str(excinfo.value) or "shape" in str(excinfo.value)


def test_missing_resume_state_raises_typed_error(tmp_path):
    with pytest.raises(CheckpointMissingError) as excinfo:
        read_resume_state(tmp_path / "checkpoints" / "resume_state.pt")
    assert isinstance(excinfo.value, FileNotFoundError)
    assert "does not exist" in str(excinfo.value)
    with pytest.raises(CheckpointIntegrityError):
        load_checkpoint(tmp_path / "nope.pt")


def test_save_resume_state_refuses_incomplete_payload(tmp_path):
    with pytest.raises(CheckpointIntegrityError) as excinfo:
        save_resume_state({"model": {}}, tmp_path / "resume_state.pt")
    assert "optimizer" in str(excinfo.value)
    assert not (tmp_path / "resume_state.pt").exists()

    payload = {key: {} for key in ckpt.RESUME_REQUIRED_KEYS}
    payload["optimizer"] = None
    with pytest.raises(CheckpointIntegrityError):
        save_resume_state(payload, tmp_path / "resume_state.pt")


def test_restore_requires_optimizer_and_scheduler(tmp_path):
    path = tmp_path / "resume_state.pt"
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer)
    write_resume_state(
        path,
        model=model,
        ema=None,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        state=TrainingState(epoch=1),
        meta=_resume_meta(),
    )
    payload = read_resume_state(path)
    del payload["optimizer"]
    target = TinyModel()
    with pytest.raises(CheckpointIntegrityError) as excinfo:
        restore_into(
            payload,
            model=target,
            optimizer=torch.optim.AdamW(target.parameters(), lr=1e-3),
            scheduler=torch.optim.lr_scheduler.LinearLR(torch.optim.AdamW(target.parameters(), lr=1e-3)),
        )
    assert "optimizer" in str(excinfo.value)


def test_restore_requires_rng_snapshot(tmp_path):
    path = tmp_path / "resume_state.pt"
    _write_state(path)
    payload = read_resume_state(path)
    payload["rng"] = {}
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer)
    with pytest.raises(CheckpointIntegrityError) as excinfo:
        restore_into(payload, model=model, optimizer=optimizer, scheduler=scheduler)
    assert "RNG" in str(excinfo.value)


def test_resume_roundtrip_is_bit_exact_and_rng_continues(tmp_path):
    torch.manual_seed(7)
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, total_iters=5)
    ema = TinyModel()
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    state = TrainingState(epoch=2, global_step=40, best_fitness=0.31, best_epoch=1)
    state.sampler = {"epoch": 2, "offset": 13}

    x = torch.randn(6, 4)
    optimizer.zero_grad()
    model(x).sum().backward()
    optimizer.step()
    scheduler.step()

    path = tmp_path / "resume_state.pt"
    write_resume_state(
        path,
        model=model,
        ema=ema,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        state=state,
        meta=_resume_meta(),
    )
    saved_draw = torch.rand(3)

    torch.manual_seed(1234)
    fresh_model = TinyModel()
    fresh_optimizer = torch.optim.AdamW(fresh_model.parameters(), lr=1e-3)
    fresh_scheduler = torch.optim.lr_scheduler.LinearLR(
        fresh_optimizer, start_factor=1.0, total_iters=5
    )
    fresh_ema = TinyModel()
    fresh_scaler = torch.amp.GradScaler("cpu", enabled=True)

    payload = read_resume_state(path, expected_model_keys=resume_mod.shapes_for(model))
    restored = restore_into(
        payload,
        model=fresh_model,
        ema=fresh_ema,
        optimizer=fresh_optimizer,
        scheduler=fresh_scheduler,
        scaler=fresh_scaler,
    )

    for key, value in model.state_dict().items():
        assert torch.equal(value, fresh_model.state_dict()[key]), key
    for key, value in ema.state_dict().items():
        assert torch.equal(value, fresh_ema.state_dict()[key]), key
    assert fresh_scaler.state_dict()["scale"] == scaler.state_dict()["scale"]
    assert fresh_scheduler.state_dict() == scheduler.state_dict()

    original = optimizer.state_dict()
    restored_opt = fresh_optimizer.state_dict()
    assert set(original["state"]) == set(restored_opt["state"])
    for index in original["state"]:
        for key, value in original["state"][index].items():
            other = restored_opt["state"][index][key]
            if torch.is_tensor(value):
                assert torch.equal(value, other), (index, key)
            else:
                assert value == other

    assert restored.epoch == 2
    assert restored.global_step == 40
    assert restored.best_fitness == pytest.approx(0.31)
    assert restored.sampler == {"epoch": 2, "offset": 13}

    resumed_draw = torch.rand(3)
    assert torch.equal(saved_draw, resumed_draw)

    python_draw = random.random()
    random.seed(0)
    expected_python = random.random()
    random.seed(0)
    assert python_draw != expected_python


def test_rng_restore_continues_uninterrupted_sequence(tmp_path):
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer)

    torch.manual_seed(99)
    random.seed(99)
    torch.rand(5)
    random.random()
    path = tmp_path / "resume_state.pt"
    write_resume_state(
        path,
        model=model,
        ema=None,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        state=TrainingState(epoch=0),
        meta=_resume_meta(),
    )
    expected_torch = torch.rand(4)
    expected_python = random.random()

    torch.manual_seed(4242)
    random.seed(4242)
    assert not torch.equal(torch.rand(4), expected_torch)
    assert random.random() != expected_python

    payload = read_resume_state(path)
    target = TinyModel()
    target_optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
    restore_into(
        payload,
        model=target,
        optimizer=target_optimizer,
        scheduler=torch.optim.lr_scheduler.LinearLR(target_optimizer),
    )
    assert torch.equal(torch.rand(4), expected_torch)
    assert random.random() == expected_python


def test_validate_resume_warns_for_safe_change():
    payload = {"meta": _resume_meta()}
    warnings = validate_resume(
        payload,
        current_config_hash="different-hash",
        current_dataset_signature="sig-1",
        current_arch_hash="arch-1",
        safe_overrides={"epochs": 50, "workers": 4},
    )
    text = " ".join(warnings)
    assert "epochs changed" in text
    assert "safe because" in text
    assert "config_hash changed" in text


def test_validate_resume_unchanged_is_quiet():
    payload = {"meta": _resume_meta()}
    warnings = validate_resume(
        payload,
        current_config_hash="hash-v1",
        current_dataset_signature="sig-1",
        current_arch_hash="arch-1",
        safe_overrides={"epochs": 5},
    )
    assert warnings == ["config_hash unchanged"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"dataset_signature": "sig-2"},
        {"arch_hash": "arch-2"},
        {"imgsz": 640},
        {"batch": 8},
        {"seed": 7},
        {"label_space": "subset"},
        {"optimizer": "sgd"},
        {"lr0": 0.1},
        {"lrf": 0.2},
        {"weight_decay": 0.1},
        {"momentum": 0.5},
        {"warmup_epochs": 0.0},
        {"scheduler": "cosine"},
        {"grad_accum": 4},
        {"amp": False},
        {"deterministic": False},
        {"freeze": 4},
        {"sampling": {"mode": "uniform"}},
        {"sampling_mode": "uniform"},
        {"max_camera_share": 0.5},
        {"class_power": 0.0},
        {"size_balanced": True},
        {"replay": {"dataset": "x", "ratio": 0.3}},
        {"replay_ratio": 0.3},
        {"replay_dataset": "x"},
        {"distillation": {"cls_weight": 0.0}},
        {"l2_sp": {"weight": 0.0}},
        {"fn_auxiliary": {"enabled": True}},
        {"classes": ["person"]},
        {"nc": 3},
        {"class_names": ["person"]},
        {"model": "yolov8s"},
        {"loss_weights": {"box": 1.0}},
        {"box": 1.0},
        {"cls": 1.0},
        {"dfl": 1.0},
    ],
)
def test_every_documented_unsafe_change_raises(overrides):
    payload = {"meta": _resume_meta()}
    current = {"epochs": 5, **overrides}
    if "dataset_signature" in overrides:
        with pytest.raises(ResumeMismatchError):
            validate_resume(
                payload,
                current_config_hash="hash-v1",
                current_dataset_signature=overrides["dataset_signature"],
                current_arch_hash="arch-1",
                safe_overrides=current,
            )
        return
    if "arch_hash" in overrides:
        with pytest.raises(ResumeMismatchError):
            validate_resume(
                payload,
                current_config_hash="hash-v1",
                current_dataset_signature="sig-1",
                current_arch_hash=overrides["arch_hash"],
                safe_overrides=current,
            )
        return
    with pytest.raises(ResumeMismatchError) as excinfo:
        validate_resume(
            payload,
            current_config_hash="hash-v1",
            current_dataset_signature="sig-1",
            current_arch_hash="arch-1",
            safe_overrides=current,
        )
    key = next(iter(overrides))
    assert key in str(excinfo.value), (key, str(excinfo.value))


def test_unsafe_key_cannot_be_declared_safe():
    payload = {"meta": _resume_meta()}
    with pytest.raises(ResumeMismatchError) as excinfo:
        validate_resume(
            payload,
            current_config_hash="hash-v1",
            current_dataset_signature="sig-1",
            current_arch_hash="arch-1",
            safe_overrides=["imgsz"],
        )
    assert "cannot be declared safe" in str(excinfo.value)


def test_unknown_knob_in_overrides_raises():
    payload = {"meta": _resume_meta()}
    with pytest.raises(ValueError):
        validate_resume(
            payload,
            current_config_hash="hash-v1",
            current_dataset_signature="sig-1",
            current_arch_hash="arch-1",
            safe_overrides={"epohcs": 3},
        )


def test_changed_config_hash_without_overrides_raises():
    payload = {"meta": _resume_meta()}
    with pytest.raises(ResumeMismatchError) as excinfo:
        validate_resume(
            payload,
            current_config_hash="other",
            current_dataset_signature="sig-1",
            current_arch_hash="arch-1",
        )
    assert "cannot be classified" in str(excinfo.value)


def test_payload_without_meta_cannot_be_validated():
    with pytest.raises(ResumeMismatchError):
        validate_resume(
            {"model": {}},
            current_config_hash=None,
            current_dataset_signature=None,
            current_arch_hash=None,
        )


def _yolo_model():
    from ultralytics import YOLO

    model = YOLO("yolov8n.yaml").model
    return model


def test_deployment_checkpoint_loads_and_predicts_with_yolo(tmp_path):
    import numpy as np
    from ultralytics import YOLO

    model = _yolo_model()
    path = tmp_path / "weights" / "best.pt"
    save_deployment_checkpoint(
        model,
        path=path,
        epoch=3,
        best_fitness=0.42,
        train_args={"task": "detect", "model": "yolov8n.yaml", "imgsz": 320},
        metrics={"metrics/mAP50(B)": 0.5, "metrics/mAP50-95(B)": 0.42},
    )
    raw = torch.load(path, map_location="cpu", weights_only=False)
    for key in ckpt.ULTRALYTICS_CHECKPOINT_KEYS:
        assert key in raw, key
    assert raw["optimizer"] is None
    assert raw["scaler"] is None
    assert raw["ema"] is None
    assert raw["epoch"] == -1
    assert raw["train_metrics"]["best_epoch"] == 3
    assert isinstance(raw["model"], nn.Module)

    loaded = YOLO(str(path))
    image = np.zeros((320, 320, 3), dtype=np.uint8)
    results = loaded.predict(image, imgsz=320, conf=0.9, verbose=False)
    assert len(results) == 1
    assert results[0].boxes is not None


def test_unstripped_deployment_checkpoint_keeps_epoch(tmp_path):
    model = _yolo_model()
    path = tmp_path / "checkpoints" / "last.pt"
    save_deployment_checkpoint(
        model,
        path=path,
        epoch=2,
        best_fitness=0.1,
        train_args={"task": "detect"},
        strip=False,
    )
    raw = load_checkpoint(path, expect=ckpt.ULTRALYTICS_CHECKPOINT_KEYS)
    assert raw["epoch"] == 2
    assert raw["best_fitness"] == pytest.approx(0.1)
    assert raw["model"] is not None


def test_periodic_pruning_after_deployment_saves(tmp_path):
    model = _yolo_model()
    paths = RunPaths.under(tmp_path / "run").create()
    for epoch in (1, 2, 3, 4):
        save_deployment_checkpoint(
            model,
            path=paths.periodic / f"epoch{epoch}.pt",
            epoch=epoch,
            best_fitness=0.1 * epoch,
            train_args={"task": "detect"},
        )
    removed = ckpt.prune_periodic(paths.periodic, 2)
    assert len(removed) == 2
    assert sorted(path.name for path in paths.periodic.glob("*.pt")) == [
        "epoch3.pt",
        "epoch4.pt",
    ]


def test_run_directory_end_to_end(tmp_path):
    config = StubConfig(tmp_path / "run")
    paths = artifacts.prepare_run(tmp_path / "run", config=config)
    ckpt.append_results_row(paths.root / "results.csv", {"epoch": 1, "time": 1.0})
    ckpt.append_results_row(paths.root / "results.csv", {"epoch": 2, "time": 2.0})
    artifacts.update_run_status(paths, "completed")

    csv_text = (paths.root / "results.csv").read_text(encoding="utf-8")
    assert csv_text.splitlines()[0] == RESULTS_HEADER
    assert len(csv_text.splitlines()) == 3
    run = json.loads((paths.root / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed"
    assert run["completed_at"]
    assert os.path.getsize(paths.root / "run.json") > 0
