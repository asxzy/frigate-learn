"""General replay dataset mixing (anti-forgetting).

Fine-tuning on a narrow crop domain makes a detector forget everything it knew
about the general domain. Replay mixes a fraction of a *general* dataset back
into each epoch so the shared class columns keep receiving gradient. It is a
data-side mechanism only: no loss term is involved.

Three rules, each of which exists because the alternative is a silent bug:

1. **Train-only.** Every replay sample enters with ``split="train"``. A replay
   image in val would be scored by a validator whose class space and domain it
   does not belong to, and its metrics would be meaningless.
2. **Identifiable.** Every replay sample carries ``source="replay"`` so the
   sampler can quota it separately, the inspector can count it, and the run
   manifest can prove how much replay was in the epoch. Sample ids are prefixed
   ``replay:`` to guarantee no collision with a base sample id (both datasets are
   keyed by image stem, and stems do collide across datasets).
3. **Class-space compatible.** The replay ``dataset.yaml`` names must map onto
   the model class space: every replay class name must exist in the model class
   space. Extra *model* classes are fine (the base dataset does not have to use
   every column), but a replay name the model does not know cannot be expressed
   as a label at all and raises :class:`~new_training.config.ConfigError`.

The mix is deterministic: base samples keep their relative order, replay samples
keep theirs, and the replay group is appended. Composition (how many of each per
epoch) is decided later by the sampler from ``replay_ratio``, so this function
only has to produce a stable, correctly-tagged union.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

from ..config import ConfigError
from ..interfaces import SampleMeta, SampleSet
from .metadata import DatasetSampleSet

REPLAY_SOURCE = "replay"
REPLAY_ID_PREFIX = "replay:"


def check_class_space(
    model_classes: Sequence[str], replay_classes: Sequence[str], *, replay_dir: Any = None
) -> None:
    """Raise ``ConfigError`` unless replay class ids mean the same thing to the model.

    The check is positional, not set-based, because that is the only safe rule:
    a replay label file stores class *ids*, so replay id ``i`` must name the same
    class as model id ``i``. A replay set that merely contains known names in a
    different order is still wrong — its label ``1`` would be read as the model's
    class 1.
    """
    model = list(model_classes)
    replay = list(replay_classes)
    where = f" (replay dataset: {replay_dir})" if replay_dir is not None else ""

    unknown = [name for name in replay if name not in set(model)]
    if unknown:
        raise ConfigError(
            "replay dataset class space does not map onto the model class space: "
            f"replay classes absent from the model are {unknown}; "
            f"model classes are {model}{where}"
        )

    mismatches = [
        {"class_id": index, "replay": replay[index], "model": model[index]}
        for index in range(min(len(model), len(replay)))
        if replay[index] != model[index]
    ]
    if mismatches:
        raise ConfigError(
            "replay dataset class ids name different classes than the model's: "
            f"{mismatches}; a replay label stores ids, so replay id i must name the same "
            f"class as model id i. Remap the replay dataset to the model class order "
            f"{model}{where}"
        )
    if len(replay) > len(model):
        raise ConfigError(
            f"replay dataset declares {len(replay)} classes but the model has "
            f"{len(model)}{where}"
        )


def replay_classes(sample_set: Any) -> tuple[str, ...]:
    """The class space a replay set was built with, from the names it references."""
    if isinstance(sample_set, DatasetSampleSet) and sample_set.classes:
        return tuple(sample_set.classes)
    return tuple(sorted({label for sample in sample_set.all() for label in sample.labels}))


def mix_replay(
    base: SampleSet,
    replay: SampleSet,
    ratio: float,
    *,
    model_classes: Sequence[str] | None = None,
) -> DatasetSampleSet:
    """Union ``base`` with train-only, replay-tagged ``replay`` samples.

    ``ratio`` is validated here (``[0, 1)``) and stored on the returned set for
    the sampler; with ``ratio == 0`` the base set is returned unchanged except
    for the recorded ratio, so a configured-but-disabled replay cannot alter an
    epoch.
    """
    if not 0.0 <= ratio < 1.0:
        raise ConfigError(f"new_training.replay.ratio must be in [0, 1), got {ratio}")

    classes = tuple(model_classes) if model_classes else replay_classes(base)
    replay_space = replay_classes(replay)
    check_class_space(classes, replay_space, replay_dir=getattr(replay, "dataset_dir", None))

    base_samples = list(base.all())
    replay_samples = [_as_train_replay(sample) for sample in replay.all()]

    if ratio == 0.0:
        replay_samples = []

    samples = base_samples + replay_samples
    notes = list(getattr(base, "notes", []) or [])
    if not replay_samples and ratio > 0:
        notes.append("replay ratio > 0 but the replay dataset contributed no samples")

    return DatasetSampleSet(
        samples=samples,
        dataset_dir=getattr(base, "dataset_dir", None),
        classes=classes,
        replay_ratio=float(ratio),
        notes=notes,
    )


def _as_train_replay(sample: SampleMeta) -> SampleMeta:
    sample_id = sample.sample_id
    if not sample_id.startswith(REPLAY_ID_PREFIX):
        sample_id = f"{REPLAY_ID_PREFIX}{sample_id}"
    return replace(sample, sample_id=sample_id, split="train", source=REPLAY_SOURCE)


def replay_counts(
    sample_set: Any, ratio: float, epoch_length: int | None = None
) -> dict[str, int]:
    """How many base and replay samples one epoch of ``sample_set`` will contain.

    Uses the sampler's integer rule (``round(ratio * L)`` replay, the remainder
    base) so the caller's expectation and the sampler's behaviour cannot drift.
    """
    if not 0.0 <= ratio < 1.0:
        raise ConfigError(f"new_training.replay.ratio must be in [0, 1), got {ratio}")
    all_samples = list(sample_set.all())
    total = int(epoch_length if epoch_length is not None else len(all_samples))
    available = sum(1 for sample in all_samples if sample.source == REPLAY_SOURCE)
    base_available = sum(1 for sample in all_samples if sample.source != REPLAY_SOURCE)
    if available == 0 or ratio <= 0 or total == 0:
        return {
            "epoch_length": total,
            "replay": 0,
            "base": total,
            "replay_available": available,
            "base_available": base_available,
        }
    replay_count = int(round(ratio * total))
    replay_count = max(0, min(total, replay_count))
    if replay_count == 0:
        replay_count = 1
    return {
        "epoch_length": total,
        "replay": replay_count,
        "base": total - replay_count,
        "replay_available": available,
        "base_available": base_available,
    }


def replay_fraction(sample_set: Any, ratio: float) -> float:
    """Expected replay share of an epoch, for a log line or a manifest field."""
    counts = replay_counts(sample_set, ratio)
    return counts["replay"] / counts["epoch_length"] if counts["epoch_length"] else 0.0


__all__ = [
    "REPLAY_ID_PREFIX",
    "REPLAY_SOURCE",
    "check_class_space",
    "mix_replay",
    "replay_classes",
    "replay_counts",
    "replay_fraction",
]
