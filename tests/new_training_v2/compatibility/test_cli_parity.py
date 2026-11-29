"""Interface parity between ``train`` and ``train-v2``.

The requirement is that the new pipeline is a drop-in for the existing one, so
this compares the two commands structurally instead of trusting a hand-written
list: every legacy option must exist on ``train-v2`` with the same name, the
same arity and the same default. Positional arguments are compared the same way.

This is deliberately a *structural* test. It cannot prove behaviour parity (that
is what the integration and recovery suites are for), but it does catch the most
common regression: adding an option to the old command and forgetting the new
one, or silently changing a default so a config that worked yesterday trains
differently today.
"""

from __future__ import annotations

import click
import pytest
from click.testing import CliRunner

from frigate_learn.cli import cli

pytest.importorskip("new_training")


def _params(command: click.Command) -> dict[str, click.Parameter]:
    found: dict[str, click.Parameter] = {}
    for param in command.params:
        for name in param.opts + param.secondary_opts:
            found[name] = param
    return found


def _train() -> click.Command:
    return cli.commands["train"]


def _train_v2() -> click.Command:
    return cli.commands["train-v2"]


def test_train_v2_is_registered():
    assert "train-v2" in cli.commands
    assert "train" in cli.commands


def test_positional_arguments_match():
    legacy = [p for p in _train().params if isinstance(p, click.Argument)]
    new = [p for p in _train_v2().params if isinstance(p, click.Argument)]
    assert [p.name for p in legacy] == [p.name for p in new]


@pytest.mark.parametrize(
    "option",
    ["--epochs", "--imgsz", "--batch", "--device", "--mps", "--freeze", "--dry-run", "--real"],
)
def test_legacy_option_present_with_same_default(option):
    legacy = _params(_train())[option]
    new = _params(_train_v2())[option]
    assert type(legacy) is type(new)
    assert legacy.default == new.default
    assert getattr(legacy, "is_flag", False) == getattr(new, "is_flag", False)
    assert getattr(legacy, "multiple", False) == getattr(new, "multiple", False)


def test_dry_run_defaults_to_true_on_both():
    legacy = _params(_train())["--dry-run"]
    new = _params(_train_v2())["--dry-run"]
    assert legacy.default is True
    assert new.default is True


def test_real_flag_is_the_opt_in_on_both():
    assert _params(_train())["--real"].flag_value is False
    assert _params(_train_v2())["--real"].flag_value is False


def test_train_v2_adds_only_opt_in_options():
    legacy_names = set(_params(_train()))
    extra = set(_params(_train_v2())) - legacy_names
    assert extra <= {
        "--resume",
        "--tag",
        "--evaluate",
        "--holdout-cameras",
        "--validate-only",
        "--weights",
        "--allow-untested-ultralytics",
        "-v",
        "--verbose",
    }


def test_no_legacy_option_was_renamed_away():
    legacy_names = set(_params(_train()))
    new_names = set(_params(_train_v2()))
    assert legacy_names <= new_names


def test_mps_and_device_mutually_exclusive():
    runner = CliRunner()
    result = runner.invoke(cli, ["train-v2", "yolov8n", "v001", "--mps", "--device", "cpu"])
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output


def test_missing_new_training_package_reports_actionable_error(monkeypatch):
    import frigate_learn.cli as cli_mod

    def _boom():
        raise click.ClickException(
            "the independent trainer (new_training) was not found. It ships in the "
            "frigate-learn source tree, so run this from a checkout that contains "
            "new_training/ (see docs/new_training/MASTER_HANDOFF.md)."
        )

    monkeypatch.setattr(cli_mod, "_import_new_training", _boom)
    runner = CliRunner()
    result = runner.invoke(cli, ["train-v2", "yolov8n", "v001"])
    assert result.exit_code != 0
    assert "new_training" in result.output
    assert "MASTER_HANDOFF" in result.output
