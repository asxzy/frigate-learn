"""``--resume`` accepts the thing an operator actually has: a run directory.

The CLI documents ``--resume DIRECTORY`` and the run directory is what a person
copy-pastes from a log. The trainer needs the sidecar file inside it. Getting
that translation wrong is not a cosmetic bug — it makes a resume fail with
"checkpoint X does not exist" on a perfectly valid invocation, and the natural
next move for an operator is to drop ``--resume`` and start over, which silently
discards the run they meant to continue.

These tests pin the resolution rules, including the error message, because a
message that lists what was tried is the difference between a five-second fix and
a confused operator.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from new_training.engine.pipeline import resolve_resume_path
from new_training.engine.trainer import RESUME_FILE


def _sidecar(run_dir: Path) -> Path:
    target = run_dir / "checkpoints" / RESUME_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"stub")
    return target


def test_none_stays_none(tmp_path):
    assert resolve_resume_path(None, None) is None


def test_run_directory_resolves_to_its_sidecar(tmp_path):
    run_dir = tmp_path / "runs" / "yolov8n-v001"
    expected = _sidecar(run_dir)
    assert resolve_resume_path(run_dir, None) == expected


def test_sidecar_path_is_used_as_given(tmp_path):
    run_dir = tmp_path / "run"
    expected = _sidecar(run_dir)
    assert resolve_resume_path(expected, None) == expected


def test_a_moved_sidecar_still_works(tmp_path):
    """The sidecar is self-describing; it need not sit in a run tree."""
    loose = tmp_path / "elsewhere" / "resume_state.pt"
    loose.parent.mkdir(parents=True, exist_ok=True)
    loose.write_bytes(b"stub")
    assert resolve_resume_path(loose, None) == loose


def test_a_path_without_the_checkpoints_segment_still_resolves(tmp_path):
    """An operator may paste ``<run>/resume_state.pt`` minus ``checkpoints``."""
    run_dir = tmp_path / "run"
    expected = _sidecar(run_dir)
    assert resolve_resume_path(run_dir / RESUME_FILE, None) == expected


def test_string_input_is_accepted(tmp_path):
    run_dir = tmp_path / "run"
    expected = _sidecar(run_dir)
    assert resolve_resume_path(str(run_dir), None) == expected


def test_missing_state_names_every_path_tried(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(FileNotFoundError) as excinfo:
        resolve_resume_path(run_dir, None)
    message = str(excinfo.value)
    assert str(run_dir) in message
    assert RESUME_FILE in message
    assert "tried:" in message, (
        "the error must list the candidate paths; otherwise the operator has to "
        f"guess which layout the tool wanted: {message}"
    )


def test_missing_sidecar_path_is_not_silently_a_fresh_run(tmp_path):
    """The dangerous failure mode: a typo quietly starting from scratch."""
    with pytest.raises(FileNotFoundError):
        resolve_resume_path(tmp_path / "does-not-exist", None)
