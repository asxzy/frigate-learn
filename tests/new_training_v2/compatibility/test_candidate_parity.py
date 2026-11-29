"""Parity between the new candidate registry and the legacy one.

``new_training.candidates`` re-implements the registry (decision D-016) because
the independence rule forbids importing ``frigate_learn.training``. The data is
plain configuration, so the only real risk is drift: a candidate added to one
registry and not the other would make ``train`` and ``train-v2`` accept different
model names. This test pins them to each other.
"""

from __future__ import annotations

import pytest

from new_training import candidates as new_candidates

legacy = pytest.importorskip("frigate_learn.training.candidates")


def test_registry_names_match():
    assert set(new_candidates.CANDIDATE_WEIGHTS) == set(legacy.CANDIDATES)


@pytest.mark.parametrize("name", sorted(new_candidates.CANDIDATE_WEIGHTS))
def test_weights_match(name):
    assert new_candidates.resolve(name).weights == legacy.resolve(name).weights


@pytest.mark.parametrize("name", sorted(new_candidates.CANDIDATE_WEIGHTS))
def test_known_names_resolve_to_downloadable_ids(name):
    assert new_candidates.resolve(name).weights == f"{name}.pt"
    assert not new_candidates.resolve(name).is_path


@pytest.mark.parametrize("path", ["custom.pt", "runs/best.pt", "/abs/model.onnx"])
def test_explicit_paths_pass_through(path):
    resolved = new_candidates.resolve(path)
    assert resolved.weights == path
    assert resolved.is_path
    assert legacy.resolve(path).weights == path


def test_unknown_bare_name_raises_with_available_names():
    with pytest.raises(KeyError) as excinfo:
        new_candidates.resolve("yolov8q")
    message = str(excinfo.value)
    assert "yolov8q" in message
    assert "yolov8n" in message


def test_legacy_and_new_reject_the_same_bare_names():
    for name in ("yolov8q", "not-a-model", ""):
        with pytest.raises(KeyError):
            new_candidates.resolve(name)
        with pytest.raises(KeyError):
            legacy.resolve(name)


def test_weights_for_matches_resolve():
    assert new_candidates.weights_for("yolo11n") == new_candidates.resolve("yolo11n").weights
