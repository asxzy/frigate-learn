"""Unit tests: replay mixing.

Pure Python. Class-space compatibility and the deterministic epoch share are the
two behaviours that matter; both are asserted against the sampler that consumes
the mixed set, so the helper and the sampler cannot drift.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest
import yaml

from new_training.config import ConfigError, SamplingConfig
from new_training.data.metadata import build_sample_index
from new_training.data.replay import (
    REPLAY_ID_PREFIX,
    REPLAY_SOURCE,
    check_class_space,
    mix_replay,
    replay_counts,
    replay_fraction,
)
from new_training.data.sampler import CAMERA_BALANCED, CameraAwareSampler
from new_training.interfaces import SampleMeta, SampleSet
from tests.new_training_v2 import synthetic_dataset, synthetic_dataset_no_manifest  # noqa: F401


def _write_replay(root, names, rows, *, manifest_camera="cam-r") -> None:
    """rows: (sample_id, split, labels_body)."""
    from tests.new_training_v2.plugin import _write_image

    records = []
    for index, (sample_id, split, body) in enumerate(rows):
        image = root / "images" / split / f"{sample_id}.jpg"
        _write_image(image)
        image.write_bytes(f"replay-{sample_id}-{index}".encode() * 8)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split / f"{sample_id}.txt").write_text(body, encoding="utf-8")
        records.append(
            {
                "sample_id": sample_id,
                "image": f"{sample_id}.jpg",
                "camera": manifest_camera,
                "timestamp": 1_600_000_000.0 + index * 3600,
                "split": split,
                "source": "frigate",
            }
        )
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "names": names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n", encoding="utf-8"
    )


def _replay_set(tmp_path, names=None, rows=None):
    names = names or {0: "person", 1: "cat"}
    rows = rows or [
        (f"r{i}", "train", "0 0.5 0.5 0.2 0.2\n" if i % 2 else "1 0.5 0.5 0.2 0.2\n")
        for i in range(10)
    ]
    root = tmp_path / "replay"
    _write_replay(root, names, rows)
    return build_sample_index(root)


def test_replay_samples_are_train_only_and_identifiable(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path)
    mixed = mix_replay(base, replay, 0.3, model_classes=("person", "cat"))

    replay_samples = [s for s in mixed.all() if s.source == REPLAY_SOURCE]
    assert len(replay_samples) == 10
    assert all(s.split == "train" for s in replay_samples)
    assert all(s.sample_id.startswith(REPLAY_ID_PREFIX) for s in replay_samples)
    assert all(
        not any(other.sample_id == s.sample_id for other in base.all())
        for s in replay_samples
    )
    assert mixed.replay_ratio == pytest.approx(0.3)
    assert len(mixed) == len(base) + 10


def test_replay_ratio_zero_contributes_nothing(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path)
    mixed = mix_replay(base, replay, 0.0, model_classes=("person", "cat"))
    assert [s.sample_id for s in mixed.all()] == [s.sample_id for s in base.all()]
    assert mixed.replay_ratio == 0.0


def test_replay_ratio_honoured_within_tolerance(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path)
    mixed = mix_replay(base, replay, 0.3, model_classes=("person", "cat"))

    sampler = CameraAwareSampler(
        mixed,
        sampling=SamplingConfig(mode=CAMERA_BALANCED, max_camera_share=0.6, class_power=0.5),
        signature=mixed.signature(),
        seed=5,
    )
    counts = Counter(mixed.all()[i].source for i in sampler)
    epoch = sum(counts.values())
    observed = counts[REPLAY_SOURCE] / epoch
    assert observed == pytest.approx(0.3, abs=0.03)
    assert replay_counts(mixed, 0.3)["replay"] == round(0.3 * len(mixed))
    assert replay_fraction(mixed, 0.3) == pytest.approx(0.3, abs=1.0 / len(mixed))


def test_replay_mix_is_deterministic(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path)
    first = mix_replay(base, replay, 0.3, model_classes=("person", "cat"))
    second = mix_replay(base, replay, 0.3, model_classes=("person", "cat"))
    assert [s.sample_id for s in first.all()] == [s.sample_id for s in second.all()]
    assert first.signature() == second.signature()

    sampler_one = CameraAwareSampler(
        first,
        sampling=SamplingConfig(max_camera_share=0.6, class_power=0.5),
        signature=first.signature(),
        seed=2,
    )
    sampler_two = CameraAwareSampler(
        second,
        sampling=SamplingConfig(max_camera_share=0.6, class_power=0.5),
        signature=second.signature(),
        seed=2,
    )
    assert list(sampler_one) == list(sampler_two)


def test_class_space_mismatch_raises_config_error(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path, names={0: "person", 1: "dog"})
    with pytest.raises(ConfigError, match="does not map onto the model class space"):
        mix_replay(base, replay, 0.3, model_classes=("person", "cat"))


def test_class_space_unknown_name_raises_config_error(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path, names={0: "person", 1: "elephant"})
    with pytest.raises(ConfigError, match="absent from the model"):
        mix_replay(base, replay, 0.3, model_classes=("person", "cat"))


def test_class_space_order_mismatch_raises(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path, names={0: "cat", 1: "person"})
    with pytest.raises(ConfigError, match="replay dataset class ids name different classes"):
        mix_replay(base, replay, 0.3, model_classes=("person", "cat"))


def test_replay_subset_of_model_space_is_allowed(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path, names={0: "person"})
    mixed = mix_replay(base, replay, 0.3, model_classes=("person", "cat"))
    assert mixed.replay_ratio == pytest.approx(0.3)


def test_replay_larger_space_than_model_raises(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path, names={0: "person", 1: "cat", 2: "dog"})
    with pytest.raises(ConfigError):
        mix_replay(base, replay, 0.3, model_classes=("person", "cat"))


def test_check_class_space_accepts_identical_and_prefix() -> None:
    check_class_space(["person", "cat"], ["person", "cat"])
    check_class_space(["person", "cat"], ["person"])


def test_invalid_ratio_raises() -> None:
    empty = SampleSet(samples=[])
    with pytest.raises(ConfigError, match="ratio"):
        mix_replay(empty, empty, 1.0)
    with pytest.raises(ConfigError, match="ratio"):
        replay_counts(empty, -0.1)


def test_mixed_set_keeps_base_class_space_and_notes(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path)
    mixed = mix_replay(base, replay, 0.3, model_classes=("person", "cat"))
    assert mixed.classes == ("person", "cat")
    assert mixed.dataset_dir == base.dataset_dir
    assert isinstance(mixed.notes, list)


def test_replay_without_camera_metadata_degrades(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    root = tmp_path / "replay-nomanifest"
    from tests.new_training_v2.plugin import _write_image

    for index in range(4):
        _write_image(root / "images" / "train" / f"r{index}.jpg")
        (root / "labels" / "train").mkdir(parents=True, exist_ok=True)
        (root / "labels" / "train" / f"r{index}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {"path": str(root), "train": "images/train", "names": {0: "person", 1: "cat"}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    replay = build_sample_index(root)
    mixed = mix_replay(base, replay, 0.3, model_classes=("person", "cat"))
    replay_samples = [s for s in mixed.all() if s.source == REPLAY_SOURCE]
    assert len(replay_samples) == 4
    assert all(s.camera is None for s in replay_samples)


def test_replay_counts_reports_availability(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path)
    mixed = mix_replay(base, replay, 0.3, model_classes=("person", "cat"))
    counts = replay_counts(mixed, 0.3)
    assert counts["epoch_length"] == len(mixed)
    assert counts["replay"] + counts["base"] == counts["epoch_length"]
    assert counts["replay_available"] == 10
    assert counts["base_available"] == len(base)


def test_replay_never_reaches_val_loader_split(synthetic_dataset, tmp_path) -> None:
    base = build_sample_index(synthetic_dataset)
    replay = _replay_set(tmp_path)
    mixed = mix_replay(base, replay, 0.3, model_classes=("person", "cat"))
    assert len(mixed.by_split("val")) == len(base.by_split("val"))
    assert all(s.split == "train" for s in mixed.all() if s.source == REPLAY_SOURCE)
