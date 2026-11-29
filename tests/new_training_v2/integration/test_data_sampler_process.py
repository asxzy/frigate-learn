"""Integration: sampler determinism across processes and through a DataLoader.

The sampler promises the same order for the same ``(signature, seed, epoch)``
*across processes*, which rules out anything derived from ``hash()`` (salted per
process) or from a module-level RNG. A subprocess is the only way to prove it:
two in-process samplers share the salt.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from new_training.config import SamplingConfig
from new_training.data.metadata import build_sample_index
from new_training.data.sampler import CameraAwareSampler
from tests.new_training_v2 import synthetic_dataset  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[3]

_SCRIPT = """
import json, sys
sys.path.insert(0, {root!r})
from new_training.config import SamplingConfig
from new_training.data.metadata import build_sample_index
from new_training.data.sampler import CameraAwareSampler

index = build_sample_index({dataset!r})
sampler = CameraAwareSampler(
    index,
    sampling=SamplingConfig(mode="camera_balanced", max_camera_share=0.6, class_power=0.5),
    signature=index.signature(),
    seed=17,
)
sampler.set_epoch(2)
print(json.dumps([index.all()[i].sample_id for i in sampler]))
"""


def _subprocess_order(dataset: Path) -> list[str]:
    script = _SCRIPT.format(root=str(REPO_ROOT), dataset=str(dataset))
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(REPO_ROOT),
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_order_is_identical_across_processes(synthetic_dataset) -> None:
    first = _subprocess_order(synthetic_dataset)
    second = _subprocess_order(synthetic_dataset)

    index = build_sample_index(synthetic_dataset)
    sampler = CameraAwareSampler(
        index,
        sampling=SamplingConfig(mode="camera_balanced", max_camera_share=0.6, class_power=0.5),
        signature=index.signature(),
        seed=17,
    )
    sampler.set_epoch(2)
    in_process = [index.all()[i].sample_id for i in sampler]

    assert first == second == in_process


def test_epoch_order_differs_between_epochs_across_processes(synthetic_dataset) -> None:
    epoch_two = _subprocess_order(synthetic_dataset)
    script = _SCRIPT.format(root=str(REPO_ROOT), dataset=str(synthetic_dataset))
    script = script.replace("set_epoch(2)", "set_epoch(3)")
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(REPO_ROOT),
    )
    epoch_three = json.loads(result.stdout.strip().splitlines()[-1])
    assert epoch_two != epoch_three
    assert sorted(epoch_two) == sorted(epoch_three)


def test_camera_cap_holds_for_a_real_epoch(synthetic_dataset) -> None:
    index = build_sample_index(synthetic_dataset)
    train = index.by_split("train")
    sampler = CameraAwareSampler(
        train,
        sampling=SamplingConfig(mode="camera_balanced", max_camera_share=0.5, class_power=0.5),
        signature=index.signature(),
        seed=4,
        epoch_length=6,
    )
    per_camera = Counter(train[i].camera for i in sampler)
    assert max(per_camera.values()) <= 3
    assert set(per_camera) == {"cam-a", "cam-b", "cam-c"}
