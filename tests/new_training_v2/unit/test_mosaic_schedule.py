"""The mosaic schedule must be executed, not merely accepted.

KI-031: ``training.augment.close_mosaic`` was whitelisted by ``filter_augment``,
copied into the ultralytics hyperparameter namespace, written into the resolved
config, and then never read by any code. Every production run therefore trained
with ``mosaic = 1.0`` for its entire duration, and the resolved config claimed a
schedule that never ran.

A setting that looks applied and is not is the same failure shape as KI-030, so
the fix is pinned the same way: a test that fails if the schedule stops being
driven. The bug had no failing test, which is why it survived a 50-epoch run.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from pathlib import Path

import yaml

from new_training.config import ConfigError, SamplingConfig, filter_augment
from new_training.data.loader import DEFAULT_MOSAIC, MosaicSchedule, build_loaders
from new_training.data.metadata import build_sample_index


def _walk(transform):
    yield transform
    for inner in getattr(transform, "transforms", ()) or ():
        yield from _walk(inner)


def _find(dataset, name: str):
    return [
        transform
        for transform in _walk(dataset.transforms)
        if type(transform).__name__ == name
    ]


def _mosaic_p(dataset) -> float | None:
    """The probability on the dataset's actual Mosaic transform.

    Reads the built transform rather than the hyperparameters: the whole bug was
    that the hyperparameter was correct while the transform was not.
    """
    found = _find(dataset, "Mosaic")
    return found[0].p if found else None


def _hyper() -> object:
    from copy import copy

    from ultralytics.utils import DEFAULT_CFG

    return copy(DEFAULT_CFG)


def _dataset(root: Path, *, per_split: int = 4) -> Path:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(3)
    records = []
    for split in ("train", "val"):
        for offset in range(per_split):
            sample_id = f"cam-{split}-{offset}"
            image = root / "images" / split / f"{sample_id}.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)).save(image)
            label = root / "labels" / split / f"{sample_id}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(f"{offset % 2} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            records.append(
                {
                    "sample_id": sample_id,
                    "image": image.name,
                    "camera": "cam",
                    "timestamp": 1_700_000_000.0 + len(records),
                    "split": split,
                    "source": "frigate",
                }
            )
    (root / "dataset.yaml").write_text(
        yaml.safe_dump({"names": {0: "person", 1: "car"}, "nc": 2}), encoding="utf-8"
    )
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )
    return root


class TestScheduleArithmetic:
    def test_mosaic_closes_for_exactly_the_final_epochs(self):
        schedule = MosaicSchedule(
            hyp=_hyper(), mosaic=1.0, close_mosaic=15, total_epochs=50
        )
        assert schedule.closes_at() == 35
        assert schedule.mosaic_for(34) == 1.0
        assert schedule.mosaic_for(35) == 0.0
        assert schedule.mosaic_for(49) == 0.0

    def test_no_close_mosaic_keeps_it_on_to_the_end(self):
        schedule = MosaicSchedule(
            hyp=_hyper(), mosaic=1.0, close_mosaic=0, total_epochs=50
        )
        assert schedule.closes_at() is None
        assert schedule.mosaic_for(49) == 1.0

    def test_the_default_is_off(self):
        schedule = MosaicSchedule(
            hyp=_hyper(), mosaic=DEFAULT_MOSAIC, close_mosaic=15, total_epochs=50
        )
        assert DEFAULT_MOSAIC == 0.0
        assert schedule.mosaic_for(0) == 0.0
        assert schedule.changes() is False

    def test_a_close_window_wider_than_the_run_starts_closed(self):
        schedule = MosaicSchedule(
            hyp=_hyper(), mosaic=1.0, close_mosaic=50, total_epochs=50
        )
        assert schedule.closes_at() == 0
        assert schedule.mosaic_for(0) == 0.0

    def test_changes_reports_whether_workers_may_persist(self):
        closing = MosaicSchedule(
            hyp=_hyper(), mosaic=1.0, close_mosaic=15, total_epochs=50
        )
        steady = MosaicSchedule(
            hyp=_hyper(), mosaic=1.0, close_mosaic=0, total_epochs=50
        )
        assert closing.changes() is True
        assert steady.changes() is False


class TestScheduleIsExecuted:
    def test_the_built_transform_actually_loses_mosaic(self, tmp_path: Path):
        root = _dataset(tmp_path / "ds")
        index = build_sample_index(root)
        bundle = build_loaders(
            index,
            data_yaml=yaml.safe_load((root / "dataset.yaml").read_text()),
            imgsz=64,
            batch=2,
            workers=0,
            seed=1,
            sampling=SamplingConfig(),
            augment_hyp={"mosaic": 1.0, "cutmix": 0.3},
            mosaic=1.0,
            close_mosaic=1,
            total_epochs=3,
        )

        dataset = bundle.train.dataset
        assert _mosaic_p(dataset) == 1.0

        bundle.set_epoch(1)
        assert _mosaic_p(dataset) == 1.0

        bundle.set_epoch(2)
        assert _mosaic_p(dataset) == 0.0

    def test_the_schedule_is_recorded_for_the_run_manifest(self, tmp_path: Path):
        root = _dataset(tmp_path / "ds")
        index = build_sample_index(root)
        bundle = build_loaders(
            index,
            data_yaml=yaml.safe_load((root / "dataset.yaml").read_text()),
            imgsz=64,
            batch=2,
            workers=0,
            seed=1,
            sampling=SamplingConfig(),
            mosaic=1.0,
            close_mosaic=2,
            total_epochs=10,
        )
        recorded = bundle.report.sampling["mosaic"]
        assert recorded == {
            "mosaic": 1.0,
            "close_mosaic": 2,
            "total_epochs": 10,
            "closes_at": 8,
        }

    def test_a_bundle_without_a_schedule_still_sets_the_epoch(self):
        from new_training.interfaces import LoaderBundle

        class _Sampler:
            epoch = None

            def set_epoch(self, epoch):
                self.epoch = epoch

        sampler = _Sampler()
        bundle = LoaderBundle(
            train=type("L", (), {"sampler": sampler})(),
            val=None,
            len_train=1,
            len_val=0,
            batches_per_epoch=1,
        )
        bundle.set_epoch(7)
        assert sampler.epoch == 7


class TestCompositeDefaults:
    def test_mosaic_off_clears_the_composites_that_build_on_it(self, tmp_path: Path):
        root = _dataset(tmp_path / "ds")
        index = build_sample_index(root)
        bundle = build_loaders(
            index,
            data_yaml=yaml.safe_load((root / "dataset.yaml").read_text()),
            imgsz=64,
            batch=2,
            workers=0,
            seed=1,
            sampling=SamplingConfig(),
            augment_hyp={"cutmix": 0.3},
        )
        assert _mosaic_p(bundle.train.dataset) == 0.0
        assert _find(bundle.train.dataset, "Mosaic")
        assert _find(bundle.train.dataset, "Mosaic")[0].p == 0.0

    def test_an_explicit_composite_survives_mosaic_being_off(self, tmp_path: Path):
        root = _dataset(tmp_path / "ds")
        index = build_sample_index(root)
        bundle = build_loaders(
            index,
            data_yaml=yaml.safe_load((root / "dataset.yaml").read_text()),
            imgsz=64,
            batch=2,
            workers=0,
            seed=1,
            sampling=SamplingConfig(),
            augment_hyp={"cutmix": 0.5, "mosaic": 0.0},
        )
        cutmix = _find(bundle.train.dataset, "CutMix")
        assert cutmix and cutmix[0].p == 0.5

    def test_an_explicit_composite_survives_a_schedule_rebuild(self, tmp_path: Path):
        """The rebuild must not undo what the operator asked for.

        `apply()` used to clear mixup/cutmix/copy_paste unconditionally, which
        silently wiped an explicit `cutmix` at the first `set_epoch`. The earlier
        test missed it by reading the transform before any rebuild ran.
        """
        root = _dataset(tmp_path / "ds")
        index = build_sample_index(root)
        bundle = build_loaders(
            index,
            data_yaml=yaml.safe_load((root / "dataset.yaml").read_text()),
            imgsz=64,
            batch=2,
            workers=0,
            seed=1,
            sampling=SamplingConfig(),
            augment_hyp={"cutmix": 0.5, "mosaic": 1.0},
            mosaic=1.0,
            close_mosaic=1,
            total_epochs=3,
        )
        bundle.set_epoch(0)
        cutmix = _find(bundle.train.dataset, "CutMix")
        assert cutmix and cutmix[0].p == 0.5, "explicit cutmix lost at epoch 0"
        bundle.set_epoch(2)
        assert _mosaic_p(bundle.train.dataset) == 0.0
        cutmix = _find(bundle.train.dataset, "CutMix")
        assert cutmix and cutmix[0].p == 0.5, "explicit cutmix lost when mosaic closed"


class TestConfigIsValidated:
    def test_close_mosaic_survives_filtering(self):
        assert filter_augment({"close_mosaic": 15}) == {"close_mosaic": 15}

    def test_mosaic_survives_filtering(self):
        assert filter_augment({"mosaic": 0.5}) == {"mosaic": 0.5}

    def test_a_negative_close_mosaic_is_rejected(self):
        with pytest.raises(ConfigError, match="close_mosaic"):
            filter_augment({"close_mosaic": -1})

    def test_an_out_of_range_mosaic_is_rejected(self):
        with pytest.raises(ConfigError, match="mosaic"):
            filter_augment({"mosaic": 1.5})


class TestTheOriginalBug:
    """The exact shape of KI-031, asserted so it cannot come back.

    The production config set ``close_mosaic: 15`` and relied on it. Before the
    fix the value reached the resolved config and stopped there, so the run
    trained on composites throughout. This test walks the whole path a config
    value takes and fails if any link drops it.
    """

    def test_close_mosaic_from_yaml_reaches_the_built_transform(self, tmp_path: Path):
        root = _dataset(tmp_path / "ds", per_split=6)
        index = build_sample_index(root)
        augment = filter_augment(
            {"cutmix": 0.3, "scale": 0.7, "close_mosaic": 2, "mosaic": 1.0}
        )
        bundle = build_loaders(
            index,
            data_yaml=yaml.safe_load((root / "dataset.yaml").read_text()),
            imgsz=64,
            batch=2,
            workers=0,
            seed=1,
            sampling=SamplingConfig(),
            augment_hyp=augment,
            mosaic=augment.get("mosaic"),
            close_mosaic=augment["close_mosaic"],
            total_epochs=4,
        )

        dataset = bundle.train.dataset
        assert _mosaic_p(dataset) == 1.0
        bundle.set_epoch(0)
        assert _mosaic_p(dataset) == 1.0
        bundle.set_epoch(1)
        assert _mosaic_p(dataset) == 1.0
        bundle.set_epoch(2)
        assert _mosaic_p(dataset) == 0.0
        bundle.set_epoch(3)
        assert _mosaic_p(dataset) == 0.0


class TestBehaviourChangeIsDeliberate:
    """A config that never mentioned mosaic used to run with it at 1.0.

    That is a silent behaviour change for every existing config, so it is
    asserted rather than left to chance: a future change that quietly restores
    the ultralytics default will fail here and have to argue for itself.
    """

    def test_a_config_silent_about_mosaic_gets_it_off(self, tmp_path: Path):
        root = _dataset(tmp_path / "ds")
        index = build_sample_index(root)
        bundle = build_loaders(
            index,
            data_yaml=yaml.safe_load((root / "dataset.yaml").read_text()),
            imgsz=64,
            batch=2,
            workers=0,
            seed=1,
            sampling=SamplingConfig(),
            augment_hyp={"cutmix": 0.3, "scale": 0.7},
            total_epochs=12,
        )
        assert _mosaic_p(bundle.train.dataset) == 0.0
        assert bundle.mosaic_schedule.closes_at() == 0

    def test_an_opt_in_restores_mosaic(self, tmp_path: Path):
        root = _dataset(tmp_path / "ds")
        index = build_sample_index(root)
        bundle = build_loaders(
            index,
            data_yaml=yaml.safe_load((root / "dataset.yaml").read_text()),
            imgsz=64,
            batch=2,
            workers=0,
            seed=1,
            sampling=SamplingConfig(),
            augment_hyp={"mosaic": 1.0},
            mosaic=1.0,
            close_mosaic=0,
            total_epochs=12,
        )
        assert _mosaic_p(bundle.train.dataset) == 1.0
