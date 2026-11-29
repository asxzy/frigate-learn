"""Unit tests for the pipeline foundation: compat gate, config, seed, interfaces."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from new_training import compat, config, interfaces, seed


class TestCompat:
    def test_check_versions_accepts_tested_version(self, monkeypatch):
        monkeypatch.setattr(
            compat, "versions", lambda: compat.Versions("8.4.220", "2.15.0", "3.11.12")
        )
        found = compat.check_versions()
        assert found.ultralytics == "8.4.220"

    def test_check_versions_rejects_out_of_range(self, monkeypatch):
        monkeypatch.setattr(
            compat, "versions", lambda: compat.Versions("9.0.0", "2.15.0", "3.11.12")
        )
        with pytest.raises(compat.CompatError, match="outside the supported range"):
            compat.check_versions()

    def test_check_versions_rejects_too_old(self, monkeypatch):
        monkeypatch.setattr(
            compat, "versions", lambda: compat.Versions("8.1.0", "2.15.0", "3.11.12")
        )
        with pytest.raises(compat.CompatError):
            compat.check_versions()

    def test_untested_in_range_requires_opt_in(self, monkeypatch):
        monkeypatch.setattr(
            compat, "versions", lambda: compat.Versions("8.5.0", "2.15.0", "3.11.12")
        )
        with pytest.raises(compat.CompatError, match="untested"):
            compat.check_versions()
        assert compat.check_versions(allow_untested=True).ultralytics == "8.5.0"

    def test_missing_ml_raises_install_hint(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name in {"torch", "ultralytics"}:
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(RuntimeError, match=r"\.\[ml\]"):
            compat.require_ml()

    def test_describe_without_ml(self, monkeypatch):
        monkeypatch.setattr(
            compat, "versions", lambda: (_ for _ in ()).throw(RuntimeError("no ml"))
        )
        described = compat.describe()
        assert described["available"] is False
        assert "no ml" in described["reason"]

    def test_probe_apis_lists_every_symbol(self):
        pytest.importorskip("ultralytics")
        found = compat.probe_apis()
        for name in (
            "YOLO",
            "v8DetectionLoss",
            "build_yolo_dataset",
            "YOLODataset",
            "DetectionValidator",
            "ModelEMA",
            "strip_optimizer",
            "get_cfg",
        ):
            assert name in found


class TestNewTrainingConfig:
    def test_defaults_are_valid(self):
        settings = config.parse_new_training(None)
        settings.validate()
        assert settings.distillation.enabled is True
        assert settings.l2_sp.enabled is True
        assert settings.fn_auxiliary.enabled is False
        assert settings.replay.ratio == 0.0

    def test_replay_ratio_without_dataset_rejected(self):
        with pytest.raises(config.ConfigError, match="requires new_training.replay.dataset"):
            config.parse_new_training({"replay": {"ratio": 0.3}})

    def test_replay_default_ratio_when_dataset_given(self):
        settings = config.parse_new_training({"replay": {"dataset": "data/replay"}})
        assert settings.replay.ratio == pytest.approx(0.30)

    def test_replay_ratio_zero_allowed_without_dataset(self):
        settings = config.parse_new_training({"replay": {"ratio": 0.0}})
        assert settings.replay.ratio == 0.0

    def test_invalid_sampling_mode_rejected(self):
        with pytest.raises(config.ConfigError, match="sampling.mode"):
            config.parse_new_training({"sampling": {"mode": "nope"}})

    def test_infeasible_camera_share_rejected(self):
        with pytest.raises(config.ConfigError, match="max_camera_share"):
            config.parse_new_training({"sampling": {"max_camera_share": 1.5}})

    def test_distillation_all_zero_weights_rejected(self):
        with pytest.raises(config.ConfigError, match="does nothing"):
            config.parse_new_training(
                {
                    "distillation": {
                        "enabled": True,
                        "cls_weight": 0,
                        "obj_weight": 0,
                        "box_weight": 0,
                    }
                }
            )

    def test_disabled_distillation_may_have_zero_weights(self):
        settings = config.parse_new_training(
            {
                "distillation": {
                    "enabled": False,
                    "cls_weight": 0,
                    "obj_weight": 0,
                    "box_weight": 0,
                }
            }
        )
        assert settings.distillation.enabled is False

    def test_grad_accum_must_be_positive(self):
        with pytest.raises(config.ConfigError, match="grad_accum"):
            config.parse_new_training({"grad_accum": 0})

    def test_nested_sections_parsed(self):
        settings = config.parse_new_training(
            {
                "sampling": {"mode": "hybrid", "max_camera_share": 0.4, "class_power": 0.7},
                "l2_sp": {"enabled": True, "weight": 0.002},
                "fn_auxiliary": {"enabled": True, "weight": 0.05},
                "optimizer": {"name": "sgd", "lr0": 0.01},
                "scheduler": {"name": "cosine"},
                "early_stopping": {"patience": 5},
                "checkpointing": {"save_period": 2},
            }
        )
        assert settings.sampling.mode == "hybrid"
        assert settings.sampling.max_camera_share == 0.4
        assert settings.l2_sp.weight == 0.002
        assert settings.fn_auxiliary.enabled is True
        assert settings.optimizer.name == "sgd"
        assert settings.optimizer.lr0 == 0.01
        assert settings.scheduler.name == "cosine"
        assert settings.early_stopping.patience == 5
        assert settings.checkpointing.save_period == 2


class TestAugmentFiltering:
    def test_unknown_and_inert_keys_dropped(self):
        augment = {"scale": 0.7, "copy_paste": 0.3, "bogus": 1, "mosaic": 1.0}
        assert config.filter_augment(augment) == {"scale": 0.7, "mosaic": 1.0}
        assert config.dropped_augment_keys(augment) == ["bogus", "copy_paste"]

    def test_bool_and_str_keys_preserved(self):
        augment = {"rect": True, "cache": False}
        assert config.filter_augment(augment) == {"rect": True, "cache": False}

    def test_non_numeric_value_dropped_not_raised(self):
        assert config.filter_augment({"scale": "not-a-number"}) == {}


class TestConfigHash:
    def _config(self, tmp_path: Path, **overrides) -> config.TrainingConfig:
        base = dict(
            model="yolov8n",
            dataset_version="v001",
            dataset_yaml=tmp_path / "dataset.yaml",
            run_dir=tmp_path / "run",
            project=tmp_path,
            epochs=10,
            imgsz=320,
            batch=4,
            seed=1234,
            device=None,
            freeze=None,
            label_space="coco80",
            classes=("person", "cat"),
            model_classes=("person", "cat"),
            lr0=None,
            lrf=None,
            augment={},
            new=config.NewTrainingSettings(),
            evaluation=interfaces.EvaluationSettings(),
        )
        base.update(overrides)
        return config.TrainingConfig(**base)

    def test_hash_stable_across_run_dir(self, tmp_path):
        a = self._config(tmp_path, run_dir=tmp_path / "a")
        b = self._config(tmp_path, run_dir=tmp_path / "b")
        assert a.config_hash() == b.config_hash()

    def test_hash_changes_with_recipe(self, tmp_path):
        a = self._config(tmp_path)
        b = self._config(tmp_path, epochs=11)
        assert a.config_hash() != b.config_hash()

    def test_hash_changes_with_loss_weights(self, tmp_path):
        a = self._config(tmp_path)
        settings = config.NewTrainingSettings()
        settings.l2_sp.weight = 0.5
        b = self._config(tmp_path, new=settings)
        assert a.config_hash() != b.config_hash()

    def test_to_dict_is_json_serialisable(self, tmp_path):
        payload = self._config(tmp_path).to_dict()
        assert json.loads(json.dumps(payload, default=str))["epochs"] == 10


class TestSeed:
    def test_seed_everything_is_deterministic(self):
        pytest.importorskip("torch")
        import torch

        seed.seed_everything(7)
        first = torch.rand(3)
        seed.seed_everything(7)
        second = torch.rand(3)
        assert torch.equal(first, second)

    def test_capture_restore_continues_stream(self):
        pytest.importorskip("torch")
        import random

        import numpy as np
        import torch

        seed.seed_everything(3)
        torch.rand(1)
        random.random()
        np.random.rand()
        snapshot = seed.capture_rng()
        expected_torch = torch.rand(2)
        expected_python = random.random()
        expected_numpy = float(np.random.rand())

        seed.restore_rng(snapshot)
        assert torch.equal(torch.rand(2), expected_torch)
        assert random.random() == expected_python
        assert float(np.random.rand()) == expected_numpy

    def test_restore_without_state_returns_false(self):
        assert seed.restore_rng(None) is False

    def test_seed_worker_reproducible(self):
        pytest.importorskip("torch")
        import numpy as np

        seed.seed_everything(11)
        seed.seed_worker(0)
        first = float(np.random.rand())
        seed.seed_everything(11)
        seed.seed_worker(0)
        assert float(np.random.rand()) == first


class TestInterfaces:
    def test_sample_signature_stable_and_order_independent(self, tmp_path):
        label = tmp_path / "a.txt"
        label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        one = interfaces.SampleMeta(
            sample_id="a", image_path=tmp_path / "a.jpg", label_path=label, split="train"
        )
        two = interfaces.SampleMeta(
            sample_id="b", image_path=tmp_path / "b.jpg", label_path=label, split="train"
        )
        assert interfaces.compute_signature([one, two]) == interfaces.compute_signature(
            [two, one]
        )

    def test_sample_signature_changes_with_label_content(self, tmp_path):
        label = tmp_path / "a.txt"
        label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        one = interfaces.SampleMeta(
            sample_id="a", image_path=tmp_path / "a.jpg", label_path=label, split="train"
        )
        before = interfaces.compute_signature([one])
        label.write_text("0 0.4 0.4 0.2 0.2\n", encoding="utf-8")
        assert interfaces.compute_signature([one]) != before

    def test_sample_signature_missing_label_is_not_fatal(self, tmp_path):
        missing = tmp_path / "missing.txt"
        one = interfaces.SampleMeta(
            sample_id="a", image_path=tmp_path / "a.jpg", label_path=missing, split="train"
        )
        assert len(interfaces.compute_signature([one])) == 64

    def test_sample_meta_roundtrip(self, tmp_path):
        meta = interfaces.SampleMeta(
            sample_id="a",
            image_path=tmp_path / "a.jpg",
            label_path=tmp_path / "a.txt",
            split="val",
            camera="cam",
            timestamp=1.0,
            labels=("person",),
            box_areas=(0.04,),
        )
        assert interfaces.SampleMeta.from_dict(meta.to_dict()) == meta

    def test_sample_set_by_split(self):
        samples = [
            interfaces.SampleMeta("a", Path("a"), Path("a"), "train"),
            interfaces.SampleMeta("b", Path("b"), Path("b"), "val"),
        ]
        index = interfaces.SampleSet(samples=samples)
        assert [s.sample_id for s in index.by_split("train")] == ["a"]
        assert len(index) == 2

    def test_run_paths_creates_full_tree(self, tmp_path):
        paths = interfaces.RunPaths.under(tmp_path / "run").create()
        for directory in (
            paths.weights,
            paths.checkpoints,
            paths.periodic,
            paths.logs,
            paths.evaluation / "baseline",
            paths.evaluation / "validation",
            paths.evaluation / "final",
            paths.evaluation / "reports",
            paths.diagnostics / "dataset",
            paths.diagnostics / "sampling",
            paths.diagnostics / "false_negatives",
            paths.diagnostics / "confidence",
            paths.documentation,
        ):
            assert directory.is_dir(), directory

    def test_fn_categories_cover_required_taxonomy(self):
        values = {category.value for category in interfaces.FnCategory}
        assert values == {
            "detected",
            "no_candidate",
            "low_confidence",
            "poor_localization",
            "wrong_class",
        }


class TestResolveTrainingConfig:
    def _app(self, tmp_path):
        from frigate_learn.config import build_config

        dataset = tmp_path / "data" / "datasets" / "v001"
        dataset.mkdir(parents=True)
        (dataset / "dataset.yaml").write_text(
            "path: x\nnames: {0: person}\n", encoding="utf-8"
        )
        return build_config(
            {
                "classes": ["person"],
                "data": {"root": str(tmp_path / "data")},
                "training": {
                    "model": "yolov8n",
                    "epochs": 12,
                    "image_size": 256,
                    "batch": 8,
                },
            },
            tmp_path,
        )

    def test_legacy_defaults_carried_through(self, tmp_path):
        app = self._app(tmp_path)
        resolved = config.resolve_training_config(app, model="yolov8n", dataset_version="v001")
        assert resolved.epochs == 12
        assert resolved.imgsz == 256
        assert resolved.batch == 8
        assert resolved.run_dir == tmp_path / "data" / "training" / "yolov8n-v001"

    def test_the_resolved_optimizer_reports_the_weight_decay_in_force(self, tmp_path):
        """config_resolved.yaml must not document a value training ignores (KI-032).

        The legacy key is `training.augment.weight_decay`; the optimizer reads
        `new_training.optimizer.weight_decay`. Leaving the latter None while the
        optimizer fell back to its own 5e-4 default meant the artifact and the run
        disagreed, and nothing failed.
        """
        from frigate_learn.config import build_config

        dataset = tmp_path / "data" / "datasets" / "v001"
        dataset.mkdir(parents=True)
        (dataset / "dataset.yaml").write_text(
            "path: x\nnames: {0: person}\n", encoding="utf-8"
        )
        app = build_config(
            {
                "classes": ["person"],
                "data": {"root": str(tmp_path / "data")},
                "training": {
                    "model": "yolov8n",
                    "epochs": 12,
                    "image_size": 256,
                    "batch": 8,
                    "augment": {"weight_decay": 0.001},
                },
            },
            tmp_path,
        )
        resolved = config.resolve_training_config(app, model="yolov8n", dataset_version="v001")
        assert resolved.augment["weight_decay"] == 0.001
        assert resolved.new.optimizer.weight_decay == 0.001

    def test_an_explicit_optimizer_weight_decay_wins_over_the_legacy_key(self, tmp_path):
        from frigate_learn.config import build_config

        dataset = tmp_path / "data" / "datasets" / "v001"
        dataset.mkdir(parents=True)
        (dataset / "dataset.yaml").write_text(
            "path: x\nnames: {0: person}\n", encoding="utf-8"
        )
        app = build_config(
            {
                "classes": ["person"],
                "data": {"root": str(tmp_path / "data")},
                "training": {
                    "model": "yolov8n",
                    "epochs": 12,
                    "image_size": 256,
                    "batch": 8,
                    "augment": {"weight_decay": 0.001},
                },
            },
            tmp_path,
        )
        resolved = config.resolve_training_config(
            app,
            model="yolov8n",
            dataset_version="v001",
            new_training_raw={"optimizer": {"weight_decay": 0.02}},
        )
        assert resolved.new.optimizer.weight_decay == 0.02

    def test_cli_overrides_win(self, tmp_path):
        app = self._app(tmp_path)
        resolved = config.resolve_training_config(
            app,
            model="yolov8n",
            dataset_version="v001",
            epochs=3,
            imgsz=160,
            batch=2,
            tag="nightly",
        )
        assert (resolved.epochs, resolved.imgsz, resolved.batch) == (3, 160, 2)
        assert resolved.run_dir.name == "yolov8n-nightly"

    def test_missing_dataset_raises_like_legacy(self, tmp_path):
        app = self._app(tmp_path)
        with pytest.raises(FileNotFoundError, match="missing dataset.yaml"):
            config.resolve_training_config(app, model="yolov8n", dataset_version="v999")

    def test_zero_epochs_falls_through_like_legacy(self, tmp_path):
        app = self._app(tmp_path)
        resolved = config.resolve_training_config(
            app, model="yolov8n", dataset_version="v001", epochs=0
        )
        assert resolved.epochs == 12

    def test_explicit_pt_path_accepted_as_model(self, tmp_path):
        app = self._app(tmp_path)
        resolved = config.resolve_training_config(
            app, model="/tmp/custom.pt", dataset_version="v001"
        )
        assert resolved.weights == "/tmp/custom.pt"
        assert resolved.model == "/tmp/custom.pt"

    def test_new_training_block_applied(self, tmp_path):
        app = self._app(tmp_path)
        resolved = config.resolve_training_config(
            app,
            model="yolov8n",
            dataset_version="v001",
            new_training_raw={"l2_sp": {"weight": 0.02}, "sampling": {"mode": "uniform"}},
        )
        assert resolved.new.l2_sp.weight == 0.02
        assert resolved.new.sampling.mode == "uniform"
