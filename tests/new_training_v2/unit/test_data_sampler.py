"""Unit tests: deterministic camera/class-aware sampler.

Pure Python: the module deliberately does not import torch, so these tests
exercise it directly. ``SamplingConfig`` is the real config dataclass.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest

from new_training.config import SamplingConfig
from new_training.data.metadata import build_sample_index
from new_training.data.sampler import (
    CAMERA_BALANCED,
    CLASS_BALANCED,
    HYBRID,
    UNIFORM,
    CameraAwareSampler,
    sampling_report,
)
from new_training.interfaces import SampleMeta, SampleSet
from tests.new_training_v2 import synthetic_dataset, synthetic_dataset_no_manifest  # noqa: F401


def _sample(
    sample_id: str,
    *,
    camera: str | None,
    labels: tuple[str, ...] = (),
    split: str = "train",
    source: str = "frigate",
    timestamp: float | None = 1_700_000_000.0,
) -> SampleMeta:
    return SampleMeta(
        sample_id=sample_id,
        image_path=Path(f"/ds/images/{split}/{sample_id}.jpg"),
        label_path=Path(f"/ds/labels/{split}/{sample_id}.txt"),
        split=split,
        source=source,
        camera=camera,
        timestamp=timestamp,
        session=None,
        labels=labels,
        box_areas=tuple(0.01 for _ in labels),
    )


def _config(mode: str = CAMERA_BALANCED, **kwargs) -> SamplingConfig:
    base = {"mode": mode, "max_camera_share": 0.5, "class_power": 0.0}
    base.update(kwargs)
    config = SamplingConfig(**base)
    config.validate()
    return config


def _camera_class_set() -> SampleSet:
    """3 cameras, skewed class mix: cam-a is mostly `person`, cam-c is rare."""
    samples = []
    for index in range(20):
        samples.append(_sample(f"a{index:02d}", camera="cam-a", labels=("person",)))
    for index in range(6):
        samples.append(_sample(f"b{index:02d}", camera="cam-b", labels=("person",)))
    samples.append(_sample("b-cat", camera="cam-b", labels=("cat",)))
    for index in range(3):
        samples.append(_sample(f"c{index:02d}", camera="cam-c", labels=("cat",)))
    return SampleSet(samples=samples)


class TestDeterminism:
    def test_same_inputs_give_identical_order(self) -> None:
        data = _camera_class_set()
        first = CameraAwareSampler(
            data, sampling=_config(), signature="sig", seed=7
        )
        second = CameraAwareSampler(
            data, sampling=_config(), signature="sig", seed=7
        )
        first.set_epoch(3)
        second.set_epoch(3)
        assert list(first) == list(second)

    def test_different_epoch_gives_different_order(self) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(data, sampling=_config(), signature="sig", seed=7)
        sampler.set_epoch(0)
        epoch0 = list(sampler)
        sampler.set_epoch(1)
        epoch1 = list(sampler)
        assert epoch0 != epoch1
        assert sorted(epoch0) != sorted(epoch1) or epoch0 != epoch1

    def test_different_seed_gives_different_order(self) -> None:
        data = _camera_class_set()
        one = CameraAwareSampler(data, sampling=_config(), signature="sig", seed=1)
        other = CameraAwareSampler(data, sampling=_config(), signature="sig", seed=2)
        assert list(one) != list(other)

    def test_different_signature_gives_different_order(self) -> None:
        data = _camera_class_set()
        one = CameraAwareSampler(data, sampling=_config(), signature="sig-a", seed=1)
        other = CameraAwareSampler(data, sampling=_config(), signature="sig-b", seed=1)
        assert list(one) != list(other)

    def test_global_rng_is_not_consumed(self) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(data, sampling=_config(), signature="sig", seed=3)
        random.seed(999)
        before = random.getstate()
        list(sampler)
        assert random.getstate() == before

    def test_epoch_length_and_bounds(self) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(
            data, sampling=_config(), signature="sig", seed=1, epoch_length=10
        )
        order = list(sampler)
        assert len(order) == 10
        assert len(sampler) == 10
        assert all(0 <= index < len(data) for index in order)

    def test_repeated_iteration_same_epoch_is_stable(self) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(data, sampling=_config(), signature="sig", seed=1)
        sampler.set_epoch(4)
        assert list(sampler) == list(sampler)


class TestCameraCap:
    def test_max_camera_share_respected(self) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(
            data, sampling=_config(max_camera_share=0.4), signature="sig", seed=1
        )
        order = list(sampler)
        per_camera = Counter(data.all()[i].camera for i in order)
        length = len(order)
        assert max(per_camera.values()) <= int(0.4 * length) + 0
        report = sampler.report()
        assert report["camera_cap_respected"] is True
        assert report["max_camera_share_observed"] <= 0.4

    def test_camera_cap_beats_uniform_frequency(self) -> None:
        data = _camera_class_set()
        uniform = CameraAwareSampler(
            data, sampling=_config(UNIFORM, max_camera_share=0.5), signature="s", seed=1
        )
        balanced = CameraAwareSampler(
            data, sampling=_config(CAMERA_BALANCED, max_camera_share=0.5), signature="s", seed=1
        )
        uniform_counts = Counter(data.all()[i].camera for i in uniform)
        balanced_counts = Counter(data.all()[i].camera for i in balanced)
        assert uniform_counts["cam-a"] > balanced_counts["cam-a"]
        assert balanced_counts["cam-c"] >= 3

    def test_infeasible_cap_raises_with_explanation(self) -> None:
        samples = [
            _sample("a0", camera="cam-a", labels=("person",)),
            _sample("a1", camera="cam-a", labels=("person",)),
            _sample("b0", camera="cam-b", labels=("cat",)),
            _sample("b1", camera="cam-b", labels=("cat",)),
        ]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(max_camera_share=0.25),
            signature="sig",
            seed=1,
        )
        with pytest.raises(ValueError, match="infeasible"):
            list(sampler)

    def test_infeasible_cap_message_names_the_fix(self) -> None:
        samples = [
            _sample(f"a{i}", camera="cam-a", labels=("person",)) for i in range(4)
        ] + [_sample(f"b{i}", camera="cam-b", labels=("cat",)) for i in range(4)]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(max_camera_share=0.25),
            signature="sig",
            seed=1,
        )
        with pytest.raises(ValueError) as excinfo:
            list(sampler)
        message = str(excinfo.value)
        assert "smallest feasible share" in message
        assert "max_camera_share" in message

    def test_cap_too_small_for_one_sample_per_camera_raises(self) -> None:
        samples = [
            _sample(f"a{i}", camera="cam-a", labels=("person",)) for i in range(5)
        ] + [_sample(f"b{i}", camera="cam-b", labels=("cat",)) for i in range(5)]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(max_camera_share=0.05),
            signature="sig",
            seed=1,
            epoch_length=10,
        )
        with pytest.raises(ValueError, match="cannot contribute even one sample"):
            list(sampler)

    def test_single_camera_makes_the_cap_vacuous_not_an_error(self) -> None:
        """One camera cannot be capped below 100% without dropping samples, so the
        constraint is recorded as vacuous rather than raised."""
        samples = [
            _sample(f"a{i}", camera="cam-a", labels=("person",)) for i in range(10)
        ]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(max_camera_share=0.05),
            signature="sig",
            seed=1,
        )
        report = sampler.report()
        assert report["camera_cap"] == 10
        assert report["effective_epoch_length"] == 10
        assert any("vacuous" in note for note in report["notes"])

    def test_every_camera_is_covered_when_feasible(self) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(
            data,
            sampling=_config(max_camera_share=0.5),
            signature="sig",
            seed=1,
            epoch_length=12,
        )
        per_camera = Counter(data.all()[i].camera for i in sampler)
        assert set(per_camera) == {"cam-a", "cam-b", "cam-c"}
        assert min(per_camera.values()) >= 1


class TestClassWeights:
    def test_class_power_zero_is_uniform_weights(self) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(
            data, sampling=_config(CLASS_BALANCED, class_power=0.0), signature="s", seed=1
        )
        weights = sampler.sample_weights()
        assert max(weights) - min(weights) < 1e-9

    def test_class_power_one_upweights_rare_classes(self) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(
            data, sampling=_config(CLASS_BALANCED, class_power=1.0), signature="s", seed=1
        )
        weights = sampler.sample_weights()
        by_id = {sample.sample_id: weight for sample, weight in zip(data.all(), weights)}
        assert by_id["c00"] > by_id["a00"]
        assert by_id["b-cat"] > by_id["a00"]

    def test_rare_class_sample_appears_more_often(self) -> None:
        """Oversubscribed cameras: 10 samples each, epoch draws 15 per camera, so
        5 extra draws land on the highest-weight samples. Summed over 50 epochs
        the rare-class sample is drawn clearly more often than a common one, while
        class_power=0 makes the two indistinguishable."""
        samples = [
            _sample(f"a{i:02d}", camera="cam-a", labels=("person",)) for i in range(9)
        ]
        samples.append(_sample("a-cat", camera="cam-a", labels=("cat",)))
        samples += [_sample(f"b{i:02d}", camera="cam-b", labels=("person",)) for i in range(10)]
        data = SampleSet(samples=samples)

        def totals(class_power: float) -> tuple[int, int]:
            sampler = CameraAwareSampler(
                data,
                sampling=_config(CAMERA_BALANCED, class_power=class_power, max_camera_share=0.5),
                signature="sig",
                seed=11,
                epoch_length=30,
            )
            cat_index = 9
            person_index = 0
            cat = person = 0
            for epoch in range(50):
                sampler.set_epoch(epoch)
                counts = Counter(sampler)
                cat += counts[cat_index]
                person += counts[person_index]
            return cat, person

        rare_cat, common_person = totals(1.0)
        assert rare_cat > common_person

        flat_cat, flat_person = totals(0.0)
        assert abs(flat_cat - flat_person) <= max(3, 0.15 * max(flat_cat, flat_person))

    def test_class_weight_is_mean_of_inverse_frequency(self) -> None:
        samples = [
            _sample("a", camera="cam-a", labels=("person",)),
            _sample("b", camera="cam-a", labels=("person",)),
            _sample("c", camera="cam-a", labels=("person",)),
            _sample("d", camera="cam-b", labels=("cat",)),
        ]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(CLASS_BALANCED, class_power=1.0),
            signature="s",
            seed=1,
        )
        weights = sampler.sample_weights()
        labelled = weights[:4]
        mean = sum(labelled) / 4
        assert mean == pytest.approx(1.0)
        assert weights[3] / weights[0] == pytest.approx(3.0)

    def test_background_samples_get_the_median_weight(self) -> None:
        samples = [
            _sample("a", camera="cam-a", labels=("person",)),
            _sample("b", camera="cam-a", labels=("person",)),
            _sample("c", camera="cam-a", labels=("cat",)),
            _sample("bg", camera="cam-a", labels=()),
        ]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(CLASS_BALANCED, class_power=1.0),
            signature="s",
            seed=1,
        )
        weights = sampler.sample_weights()
        background = weights[3]
        labelled = sorted(weights[:3])
        assert background == pytest.approx(labelled[1])
        assert 0 < background < max(labelled)

    def test_background_samples_are_not_dropped(self) -> None:
        samples = [_sample(f"a{i}", camera="cam-a", labels=("person",)) for i in range(6)]
        samples.append(_sample("bg", camera="cam-a", labels=()))
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(CLASS_BALANCED, class_power=1.0),
            signature="s",
            seed=1,
            epoch_length=7,
        )
        assert 6 in list(sampler)

    def test_size_balancing_biases_toward_rare_bucket(self) -> None:
        samples = [
            _sample(f"big{i}", camera="cam-a", labels=("person",)) for i in range(8)
        ]
        small = SampleMeta(
            sample_id="small0",
            image_path=Path("/ds/images/train/small0.jpg"),
            label_path=Path("/ds/labels/train/small0.txt"),
            split="train",
            camera="cam-a",
            timestamp=1_700_000_000.0,
            labels=("person",),
            box_areas=(0.0001,),
        )
        samples.append(small)
        config = _config(CLASS_BALANCED, class_power=0.0, size_balanced=True)
        sampler = CameraAwareSampler(SampleSet(samples=samples), sampling=config, signature="s", seed=1)
        weights = sampler.sample_weights()
        assert weights[-1] > weights[0]


class TestShortcutAvoidance:
    def test_weights_ignore_camera_class_cooccurrence(self) -> None:
        """Two datasets with the same marginals but different co-occurrence must
        produce identical per-sample weights: a product of marginals cannot encode
        an interaction term."""
        correlated = []
        for index in range(8):
            correlated.append(_sample(f"a{index}", camera="cam-a", labels=("person",)))
            correlated.append(_sample(f"b{index}", camera="cam-b", labels=("cat",)))

        decorrelated = []
        for index in range(8):
            decorrelated.append(
                _sample(
                    f"a{index}",
                    camera="cam-a",
                    labels=("person",) if index % 2 else ("cat",),
                )
            )
            decorrelated.append(
                _sample(
                    f"b{index}",
                    camera="cam-b",
                    labels=("person",) if index % 2 else ("cat",),
                )
            )

        config = _config(CAMERA_BALANCED, class_power=0.5)
        first = CameraAwareSampler(
            SampleSet(samples=correlated), sampling=config, signature="s", seed=1
        ).sample_weights()
        second = CameraAwareSampler(
            SampleSet(samples=decorrelated), sampling=config, signature="s", seed=1
        ).sample_weights()

        assert first == pytest.approx(second)

    def test_same_camera_relative_weights_are_camera_independent(self) -> None:
        samples = [
            _sample("a-person", camera="cam-a", labels=("person",)),
            _sample("a-cat", camera="cam-a", labels=("cat",)),
            _sample("b-person", camera="cam-b", labels=("person",)),
            _sample("b-cat", camera="cam-b", labels=("cat",)),
        ]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(CAMERA_BALANCED, class_power=1.0),
            signature="s",
            seed=1,
        )
        weights = sampler.sample_weights()
        assert weights[1] / weights[0] == pytest.approx(weights[3] / weights[2])

    def test_camera_quotas_depend_only_on_camera_marginals(self) -> None:
        """Same camera sizes, different class composition => identical quotas."""
        correlated = [
            _sample(f"a{i}", camera="cam-a", labels=("person",)) for i in range(6)
        ] + [_sample(f"b{i}", camera="cam-b", labels=("cat",)) for i in range(2)]
        decorrelated = [
            _sample(f"a{i}", camera="cam-a", labels=("person",) if i % 2 else ("cat",))
            for i in range(6)
        ] + [
            _sample(f"b{i}", camera="cam-b", labels=("cat",) if i % 2 else ("person",))
            for i in range(2)
        ]
        config = _config(CAMERA_BALANCED, class_power=0.5, max_camera_share=0.6)
        first = CameraAwareSampler(
            SampleSet(samples=correlated), sampling=config, signature="s", seed=1
        ).plan().camera_quotas
        second = CameraAwareSampler(
            SampleSet(samples=decorrelated), sampling=config, signature="s", seed=1
        ).plan().camera_quotas
        assert first == second

    def test_camera_cap_redistributes_to_the_smaller_camera(self) -> None:
        samples = [
            _sample(f"a{i}", camera="cam-a", labels=("person",)) for i in range(6)
        ] + [_sample(f"b{i}", camera="cam-b", labels=("cat",)) for i in range(2)]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(CAMERA_BALANCED, class_power=0.0, max_camera_share=0.6),
            signature="s",
            seed=1,
        )
        quotas = sampler.plan().camera_quotas
        assert quotas == {"cam-a": 4, "cam-b": 4}
        assert sum(quotas.values()) == 8


class TestDegradation:
    def test_missing_camera_metadata_degrades_to_class_balanced(
        self, synthetic_dataset_no_manifest
    ) -> None:
        index = build_sample_index(synthetic_dataset_no_manifest)
        sampler = CameraAwareSampler(
            index, sampling=_config(CAMERA_BALANCED), signature=index.signature(), seed=1
        )
        report = sampler.report()
        assert report["mode_requested"] == CAMERA_BALANCED
        assert report["mode_used"] == CLASS_BALANCED
        assert report["metadata_absent"] is True
        assert report["camera_cap"] is None
        assert any("camera metadata absent" in note for note in report["notes"])
        assert len(list(sampler)) == len(index.by_split("train"))

    def test_metadata_present_keeps_camera_balanced(self, synthetic_dataset) -> None:
        index = build_sample_index(synthetic_dataset)
        sampler = CameraAwareSampler(
            index,
            sampling=_config(CAMERA_BALANCED, max_camera_share=0.6),
            signature=index.signature(),
            seed=1,
        )
        report = sampler.report()
        assert report["mode_used"] == CAMERA_BALANCED
        assert report["metadata_absent"] is False
        assert report["camera_cap"] is not None


class TestReplayExemption:
    def test_replay_group_is_not_capped(self) -> None:
        """A replay camera can exceed ``max_camera_share`` on its own: the cap
        exists to counteract the collection's structural imbalance, not to fight
        the operator's explicit replay ratio."""
        samples = [_sample(f"a{i}", camera="cam-a", labels=("person",)) for i in range(6)]
        samples += [_sample(f"b{i}", camera="cam-b", labels=("person",)) for i in range(6)]
        samples += [
            _sample(f"r{i}", camera="replay-cam", labels=("person",), source="replay")
            for i in range(20)
        ]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(CAMERA_BALANCED, max_camera_share=0.5),
            signature="s",
            seed=1,
            epoch_length=16,
            replay_ratio=0.75,
        )
        plan = sampler.plan()
        assert plan.group_lengths == {"base": 4, "replay": 12}
        assert plan.group_camera_quotas["replay"] == {"replay-cam": 12}
        assert sum(plan.group_camera_quotas["base"].values()) == 4
        assert any("exempt" in note for note in plan.notes)
        report = sampler.report()
        assert report["per_source"]["replay"] == 12
        assert report["camera_cap_respected"] is True
        assert report["max_camera_share_observed"] == pytest.approx(0.75)
        assert report["max_base_camera_share_observed"] <= 0.5


class TestModesAndReport:
    @pytest.mark.parametrize("mode", [UNIFORM, CLASS_BALANCED, CAMERA_BALANCED, HYBRID])
    def test_every_mode_yields_a_full_epoch(self, mode: str) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(
            data,
            sampling=_config(mode, max_camera_share=0.5, class_power=0.5),
            signature="s",
            seed=1,
        )
        order = list(sampler)
        assert len(order) == len(data)
        assert all(0 <= index < len(data) for index in order)

    def test_unknown_mode_raises(self) -> None:
        config = SamplingConfig(mode="camera_balanced")
        object.__setattr__(config, "mode", "nonsense")
        with pytest.raises(ValueError, match="unknown sampling mode"):
            CameraAwareSampler(_camera_class_set(), sampling=config, signature="s")

    def test_invalid_parameters_raise(self) -> None:
        with pytest.raises(ValueError, match="max_camera_share"):
            CameraAwareSampler(
                _camera_class_set(),
                sampling=_config(max_camera_share=0.0),
                signature="s",
            )
        with pytest.raises(ValueError, match="class_power"):
            CameraAwareSampler(
                _camera_class_set(),
                sampling=_config(class_power=1.5),
                signature="s",
            )

    def test_report_fields(self) -> None:
        data = _camera_class_set()
        sampler = CameraAwareSampler(
            data, sampling=_config(CAMERA_BALANCED, class_power=0.5), signature="sig", seed=5
        )
        sampler.set_epoch(2)
        report = sampler.report()
        assert report["mode_used"] == CAMERA_BALANCED
        assert report["epoch"] == 2
        assert report["seed"] == 5
        assert report["dataset_signature"] == "sig"
        assert report["effective_epoch_length"] == len(data)
        assert set(report["per_camera"]) == {"cam-a", "cam-b", "cam-c"}
        assert sum(report["per_camera"].values()) == len(data)
        assert sum(report["per_class"].values()) == sum(
            len(data.all()[i].labels) for i in range(len(data))
        )
        assert report["per_source"] == {"frigate": len(data)}
        assert report["camera_cap_respected"] is True

    def test_sampling_report_helper(self) -> None:
        data = _camera_class_set()
        report = sampling_report(
            data, sampling=_config(CAMERA_BALANCED), signature="sig", seed=3, epoch=1
        )
        assert report["epoch"] == 1
        assert report["effective_epoch_length"] == len(data)
        assert isinstance(report["per_camera_share"], dict)

    def test_empty_dataset_yields_empty_epoch(self) -> None:
        sampler = CameraAwareSampler(SampleSet(samples=[]), sampling=_config(), signature="s")
        assert list(sampler) == []
        assert len(sampler) == 0
        assert sampler.report()["effective_epoch_length"] == 0

    def test_epoch_length_larger_than_dataset_cycles(self) -> None:
        samples = [_sample(f"a{i}", camera="cam-a", labels=("person",)) for i in range(3)]
        sampler = CameraAwareSampler(
            SampleSet(samples=samples),
            sampling=_config(CLASS_BALANCED),
            signature="s",
            epoch_length=9,
        )
        order = list(sampler)
        assert len(order) == 9
        assert set(order) == {0, 1, 2}
