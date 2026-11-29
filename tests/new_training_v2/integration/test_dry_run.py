"""Dry-run and configuration-resolution behaviour of ``train-v2``.

Dry run is the default, and it is the one path that must work on a machine with
no ``ml`` extra installed — it is how an operator checks a config before
committing a GPU-day to it. These tests therefore assert the *whole* dry-run
contract: the artifact, the absence of weights, and the stdout lines that
scripts parse.

The stdout contract is not cosmetic. The legacy command prints

    model=<name> version=<version>
    out=<run_dir>
    weights=<path>            (or "dry-run (no weights; install '.[ml]' to train)")

and existing operator scripts parse it, so ``train-v2`` must print the same
shape.
"""

from __future__ import annotations

import json

import pytest

from click.testing import CliRunner

pytest.importorskip("yaml")


def _config_file(tmp_path, dataset_root, **training_overrides):
    import yaml

    training = {
        "model": "yolov8n",
        "epochs": 7,
        "image_size": 256,
        "batch": 4,
        "label_space": "subset",
        "device": "cpu",
    }
    training.update(training_overrides)
    payload = {
        "classes": ["person", "cat"],
        "data": {"root": str(dataset_root)},
        "training": training,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def dataset_root(tmp_path, synthetic_dataset):
    return synthetic_dataset.parents[1]


def test_dry_run_writes_results_json_and_no_weights(tmp_path, dataset_root):
    from frigate_learn.cli import cli

    config = _config_file(tmp_path, dataset_root)
    runner = CliRunner()
    result = runner.invoke(
        cli, ["--config", str(config), "train-v2", "yolov8n", "v001"], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    assert "dry-run (no weights" in result.output
    run_dir = dataset_root / "training" / "yolov8n-v001"
    payload = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    assert payload["epochs"] == 7
    assert payload["imgsz"] == 256
    assert payload["batch"] == 4
    assert not (run_dir / "weights" / "best.pt").exists()


def test_dry_run_prints_the_legacy_stdout_lines(tmp_path, dataset_root):
    from frigate_learn.cli import cli

    config = _config_file(tmp_path, dataset_root)
    result = CliRunner().invoke(
        cli, ["--config", str(config), "train-v2", "yolov8n", "v001"], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    lines = result.output.strip().splitlines()
    assert lines[0] == "model=yolov8n version=v001"
    assert lines[1].startswith("out=")
    assert lines[1].endswith("yolov8n-v001")
    assert lines[2] == "dry-run (no weights; install '.[ml]' to train)"


def test_dry_run_cli_overrides_beat_config(tmp_path, dataset_root):
    from frigate_learn.cli import cli

    config = _config_file(tmp_path, dataset_root)
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(config),
            "train-v2",
            "yolov8n",
            "v001",
            "--epochs",
            "2",
            "--imgsz",
            "160",
            "--batch",
            "2",
            "--tag",
            "smoke",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    run_dir = dataset_root / "training" / "yolov8n-smoke"
    payload = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert (payload["epochs"], payload["imgsz"], payload["batch"]) == (2, 160, 2)


def test_dry_run_records_the_new_training_block(tmp_path, dataset_root):
    import yaml

    from frigate_learn.cli import cli

    config = _config_file(tmp_path, dataset_root)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["new_training"] = {
        "sampling": {"mode": "hybrid", "max_camera_share": 0.4},
        "l2_sp": {"weight": 0.005},
        "distillation": {"enabled": True, "temperature": 3.0},
    }
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    result = CliRunner().invoke(
        cli, ["--config", str(config), "train-v2", "yolov8n", "v001"], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(
        (dataset_root / "training" / "yolov8n-v001" / "results.json").read_text(encoding="utf-8")
    )
    block = payload["new_training"]
    assert block["sampling"]["mode"] == "hybrid"
    assert block["sampling"]["max_camera_share"] == 0.4
    assert block["l2_sp"]["weight"] == 0.005
    assert block["distillation"]["temperature"] == 3.0


def test_missing_dataset_version_fails_with_a_clear_message(tmp_path, dataset_root):
    from frigate_learn.cli import cli

    config = _config_file(tmp_path, dataset_root)
    result = CliRunner().invoke(
        cli, ["--config", str(config), "train-v2", "yolov8n", "v404"], catch_exceptions=False
    )
    assert result.exit_code != 0
    assert "v404" in result.output
    assert "dataset.yaml" in result.output


def test_invalid_new_training_block_is_rejected(tmp_path, dataset_root):
    import yaml

    from frigate_learn.cli import cli

    config = _config_file(tmp_path, dataset_root)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["new_training"] = {"replay": {"ratio": 0.3}}
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    result = CliRunner().invoke(
        cli, ["--config", str(config), "train-v2", "yolov8n", "v001"], catch_exceptions=False
    )
    assert result.exit_code != 0
    assert "replay" in result.output
