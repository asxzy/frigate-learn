"""Deterministic camera-aware, class-aware sampler.

Why this module exists
----------------------
Collection is structurally imbalanced: a few cameras produce most events, and a
few classes dominate most boxes. Uniform sampling therefore trains mostly on
the busiest camera's most common class, and a detector that learns "camera A =>
cat" scores well on a val split drawn from the same camera. The sampler is the
one place where camera identity is allowed to act (architecture §5); it must
balance the axes *without* teaching the model a camera–class shortcut.

Weight definition
-----------------
For a training set of ``N`` samples, let

* ``n_c`` = number of samples whose labels contain class ``c``,
* ``n_b`` = number of boxes in size bucket ``b`` (small/medium/large),
* ``p``  = ``class_power``, ``q`` = ``size_power``.

Per-class weight ``u_c = (n_c / N) ** (-p)``, rescaled so the mean over samples
is 1. Per-bucket weight ``v_b = (n_b / B) ** (-q)``, rescaled the same way.
A sample's weight is the *product of separable marginal factors*::

    w_i = mean_{c in labels(i)} u_c   *   v_{bucket(i)}

with ``w_i = median_j(w_j)`` for a sample with no labels, so a background
negative is neither dropped nor over-sampled (its weight is the typical one,
not zero and not the maximum a rare class would earn).

``class_power = 0`` makes every ``u_c = 1``, i.e. uniform weights; ``1`` is full
inverse frequency. ``size_power`` defaults to ``class_power`` (and to ``1`` when
``size_balanced`` is on but ``class_power`` is 0, because an explicit request to
balance sizes must not silently do nothing).

Camera share cap
----------------
``camera_balanced``/``hybrid`` cap how much of an epoch a single camera may
contribute. With epoch length ``L`` and ``K`` cameras the cap is
``cap = floor(max_camera_share * L)`` samples per camera. Quotas are assigned by
water-filling: each camera first receives a share proportional to its total
sample weight, cameras that would exceed the cap are pinned at the cap, and the
freed mass is redistributed among the rest until every camera is under the cap.
Largest-remainder rounding then makes the counts integral, and every camera is
guaranteed at least one sample (broad coverage) whenever the cap allows it.

The cap is *infeasible* — and this raises ``ValueError`` instead of being
silently violated — when ``cap < 1`` (an epoch too short to give each camera a
sample) or when ``K * cap < L`` (``K`` cameras cannot fill the epoch). Two
cameras with ``max_camera_share=0.25`` is the textbook case: ``2 * 0.25 * L =
0.5 L``. The error reports the smallest feasible share (``ceil(L/K) / L``). A
group with a *single* camera is the one exception: capping it would only drop
samples, so the constraint is recorded as vacuous in the plan's ``notes`` rather
than raised, which keeps a one-camera deployment from being blocked by a config
written for many.

Replay composition
------------------
When the sample set carries replay samples (``source == "replay"``) and a
``replay_ratio``, the epoch is split into two groups with fixed integer sizes
(``round(ratio * L)`` replay, the rest base), each quota-balanced internally.
The camera cap is applied to the base group only: replay composition is an
explicit operator choice, whereas the cap exists to counteract the *collection's*
structural imbalance. Replay samples are therefore reported separately and
flagged as exempt, so the exemption is visible rather than assumed.

Eligibility
-----------
Only ``split == "train"`` samples are ever drawn (a sample set handed to the
sampler may legitimately still carry val/test rows, e.g. straight from
``build_sample_index``). ``epoch_length`` defaults to the number of eligible
samples, and an explicit length longer than that cycles with replacement.

Shortcut avoidance (the argument)
---------------------------------
A sample's sampling probability factorises as::

    P(i) ∝ χ(camera_i) · φ(class_i) · ψ(size_i) / |camera_i|

where ``χ`` comes from the camera quota (a function of camera marginals only),
``φ`` from global class frequencies and ``ψ`` from global bucket frequencies. A
product of marginal factors cannot represent an interaction term
``χ(camera, class)``: two datasets with identical camera marginals, identical
class marginals and *different* co-occurrence structure yield **identical
per-sample weights** and identical quotas — this is asserted in the tests. The
relative weight of two samples from the same camera does not depend on which
camera they are in, so the order within a camera carries no camera-specific
class preference. Camera identity therefore only changes *how many* samples a
camera contributes, never *which kind* of sample is favoured inside it, and it
never reaches the model.

Determinism
-----------
The index order is a pure function of ``(dataset signature, seed, epoch)``: the
RNG is a local ``random.Random`` seeded from
``sha256(signature | seed | epoch)``, never the global RNG, never ``hash()``
(which is salted per process). Two processes, two machines and a resumed run
therefore reproduce the same order for the same epoch. Weighted permutations use
the Efraimidis–Spirakis key ``u ** (1 / w)``, sorted descending, which is a
deterministic weighted sampling without replacement within one pass; when a
camera's quota exceeds its sample count the passes are concatenated.

The class is a duck-typed ``torch.utils.data.Sampler``: it stores
``data_source`` and implements ``__len__``/``__iter__``, which is all
``DataLoader`` requires (verified with ``num_workers`` 0 and > 0). It does not
subclass ``torch.utils.data.Sampler`` so that this module stays importable
without torch, which the pure-Python tests rely on.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ..interfaces import SampleMeta
from .metadata import SIZE_BUCKETS, UNKNOWN_CAMERA, sample_size_bucket

REPLAY_SOURCE = "replay"
BASE_GROUP = "base"
UNIFORM = "uniform"
CLASS_BALANCED = "class_balanced"
CAMERA_BALANCED = "camera_balanced"
HYBRID = "hybrid"
MODES = (UNIFORM, CLASS_BALANCED, CAMERA_BALANCED, HYBRID)


@dataclass(frozen=True)
class SamplingPlan:
    """Epoch-composition decisions, independent of the epoch number."""

    mode_requested: str
    mode_used: str
    epoch_length: int
    camera_quotas: dict[str, int]
    camera_samples_available: dict[str, int]
    camera_cap: int | None
    max_camera_share: float
    class_power: float
    size_power: float
    class_weighting: bool
    size_weighting: bool
    metadata_absent: bool
    group_lengths: dict[str, int]
    group_camera_quotas: dict[str, dict[str, int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_requested": self.mode_requested,
            "mode_used": self.mode_used,
            "epoch_length": self.epoch_length,
            "camera_quotas": dict(self.camera_quotas),
            "camera_samples_available": dict(self.camera_samples_available),
            "camera_cap": self.camera_cap,
            "max_camera_share": self.max_camera_share,
            "class_power": self.class_power,
            "size_power": self.size_power,
            "class_weighting": self.class_weighting,
            "size_weighting": self.size_weighting,
            "metadata_absent": self.metadata_absent,
            "group_lengths": dict(self.group_lengths),
            "group_camera_quotas": {k: dict(v) for k, v in self.group_camera_quotas.items()},
            "notes": list(self.notes),
        }


class CameraAwareSampler:
    """Epoch order for a sample set, balanced over cameras/classes deterministically."""

    def __init__(
        self,
        data_source: Any,
        *,
        sampling: Any,
        signature: str = "",
        seed: int = 1234,
        epoch_length: int | None = None,
        replay_ratio: float | None = None,
        size_power: float | None = None,
        notes: Iterable[str] = (),
    ) -> None:
        self.data_source = data_source
        self.samples: list[SampleMeta] = _as_samples(data_source)
        self.signature = signature or getattr(data_source, "signature", lambda: "")()
        self.seed = int(seed)
        self.mode = str(getattr(sampling, "mode", CAMERA_BALANCED))
        if self.mode not in MODES:
            raise ValueError(f"unknown sampling mode {self.mode!r}; expected one of {list(MODES)}")
        self.max_camera_share = float(getattr(sampling, "max_camera_share", 0.25))
        self.class_power = float(getattr(sampling, "class_power", 0.5))
        self.size_balanced = bool(getattr(sampling, "size_balanced", False))
        if not 0.0 < self.max_camera_share <= 1.0:
            raise ValueError("max_camera_share must be in (0, 1]")
        if not 0.0 <= self.class_power <= 1.0:
            raise ValueError("class_power must be in [0, 1]")
        self._eligible = self._eligible_indices()
        self.epoch_length = int(
            epoch_length if epoch_length is not None else len(self._eligible)
        )
        if self.epoch_length < 0:
            raise ValueError("epoch_length must be >= 0")
        if replay_ratio is None:
            replay_ratio = float(getattr(data_source, "replay_ratio", 0.0) or 0.0)
        self.replay_ratio = float(replay_ratio)
        if not 0.0 <= self.replay_ratio < 1.0:
            raise ValueError("replay_ratio must be in [0, 1)")
        if size_power is None:
            size_power = (
                self.class_power if self.class_power > 0 else (1.0 if self.size_balanced else 0.0)
            )
        self.size_power = float(size_power)
        self.epoch = 0
        self._extra_notes = list(notes)
        self._weights: list[float] | None = None
        self._plan: SamplingPlan | None = None
        self._order_cache: dict[int, list[int]] = {}


    def __len__(self) -> int:
        return self.epoch_length

    def __iter__(self) -> Any:
        return iter(self.indices_for_epoch(self.epoch))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


    def sample_weights(self) -> list[float]:
        """Per-sample sampling weight, in ``data_source`` order."""
        if self._weights is None:
            self._weights = _sample_weights(
                self.samples,
                class_power=self.class_power if self._class_weighting else 0.0,
                size_power=self.size_power if self._size_weighting else 0.0,
            )
        return list(self._weights)

    @property
    def _camera_quota_enabled(self) -> bool:
        return self.mode in (CAMERA_BALANCED, HYBRID) and not self.metadata_absent

    @property
    def metadata_absent(self) -> bool:
        return not any(sample.camera for sample in self.samples)

    @property
    def _class_weighting(self) -> bool:
        return self.mode != UNIFORM and self.class_power > 0 and bool(self.samples)

    @property
    def _size_weighting(self) -> bool:
        if not self.samples:
            return False
        if self.mode == UNIFORM:
            return False
        return self.size_balanced or self.mode == HYBRID


    def plan(self) -> SamplingPlan:
        if self._plan is not None:
            return self._plan
        notes = list(self._extra_notes)
        mode_used = self.mode
        if self.mode in (CAMERA_BALANCED, HYBRID) and self.metadata_absent:
            mode_used = CLASS_BALANCED
            notes.append(
                "camera metadata absent: camera_balanced degraded to class_balanced "
                "(no camera column in the manifest and no manifest at all)"
            )
        if self.mode == UNIFORM and self.class_power > 0:
            notes.append("mode=uniform ignores class_power by definition")

        weights = self.sample_weights()
        groups = self._groups()
        group_lengths = self._group_lengths()
        camera_cap: int | None = None
        group_quotas: dict[str, dict[str, int]] = {}

        if self._camera_quota_enabled:
            base_length = group_lengths.get(BASE_GROUP, 0)
            base_cameras = self._base_cameras()
            if len(set(base_cameras)) == 1 and base_cameras:
                notes.append(
                    "only one camera contributes to this epoch, so the camera cap is vacuous "
                    f"(max_camera_share={self.max_camera_share} cannot be enforced against a "
                    "single camera without dropping samples)"
                )
            camera_cap = self._cap_for(base_length, base_cameras)
            for group, indices in groups.items():
                length = group_lengths.get(group, 0)
                if length <= 0 or not indices:
                    group_quotas[group] = {}
                    continue
                if group == REPLAY_SOURCE:
                    cap = length
                else:
                    cap = self._cap_for(length, [self._camera_of(i) for i in indices])
                quotas = _allocate_quotas(
                    indices,
                    weights,
                    camera_of=self._camera_of,
                    total=length,
                    cap=cap,
                    max_camera_share=self.max_camera_share,
                )
                group_quotas[group] = quotas
            if REPLAY_SOURCE in groups and groups[REPLAY_SOURCE]:
                notes.append(
                    "replay samples are exempt from the camera cap: the cap protects against "
                    "the collection's structural camera imbalance, replay composition is an "
                    "explicit configuration choice"
                )

        quotas: dict[str, int] = {}
        for per_group in group_quotas.values():
            for camera, count in per_group.items():
                quotas[camera] = quotas.get(camera, 0) + count

        self._plan = SamplingPlan(
            mode_requested=self.mode,
            mode_used=mode_used,
            epoch_length=self.epoch_length,
            camera_quotas=dict(sorted(quotas.items())),
            camera_samples_available=dict(
                sorted(Counter(self._camera_of(i) for i in self._eligible).items())
            ),
            camera_cap=camera_cap,
            max_camera_share=self.max_camera_share,
            class_power=self.class_power,
            size_power=self.size_power,
            class_weighting=self._class_weighting,
            size_weighting=self._size_weighting,
            metadata_absent=self.metadata_absent,
            group_lengths=dict(group_lengths),
            group_camera_quotas={k: dict(sorted(v.items())) for k, v in group_quotas.items()},
            notes=notes,
        )
        return self._plan

    def _cap_for(self, length: int, cameras: Sequence[str]) -> int:
        """Validate the camera cap for one group and return the per-camera sample cap.

        A group with a single camera cannot be balanced at all: capping it at
        ``max_camera_share < 1`` would only shorten the epoch, and the honest
        reading of "no camera may exceed this share" for one camera is that the
        constraint is vacuous. That case returns the full length and the plan
        records a note, so a one-camera deployment is not blocked by a config
        written for many cameras.
        """
        if length <= 0:
            return 0
        distinct = sorted(set(cameras))
        if not distinct:
            return 0
        if len(distinct) == 1:
            return length
        cap = int(math.floor(self.max_camera_share * length))
        if cap < 1:
            minimum = 1.0 / length
            raise ValueError(
                f"max_camera_share={self.max_camera_share} is infeasible: an epoch of {length} "
                f"samples allows floor({self.max_camera_share}*{length})={cap} samples per camera, "
                f"so a camera cannot contribute even one sample while {len(distinct)} cameras must "
                f"be covered. The smallest feasible share is {minimum:.4f} "
                f"(epoch length >= {math.ceil(1.0 / self.max_camera_share)})."
            )
        if len(distinct) * cap < length:
            minimum = math.ceil(length / len(distinct)) / length
            raise ValueError(
                f"max_camera_share={self.max_camera_share} is infeasible for {len(distinct)} "
                f"cameras and an epoch of {length} samples: each camera may contribute at most "
                f"floor({self.max_camera_share}*{length})={cap} samples, so {len(distinct)} cameras "
                f"cover at most {len(distinct) * cap} < {length} samples. The smallest feasible "
                f"share is {minimum:.4f} (equal shares). Raise max_camera_share or shorten the epoch."
            )
        return cap

    def _camera_of(self, index: int) -> str:
        return self.samples[index].camera or UNKNOWN_CAMERA

    def _eligible_indices(self) -> list[int]:
        """Indices this sampler may draw: the train split, else everything.

        Val/test samples must never enter a training epoch, so a sample set that
        carries them is filtered here once. Replay samples are tagged
        ``split="train"`` by ``mix_replay``, so they survive the filter.
        """
        if any(sample.split == "train" for sample in self.samples):
            return [index for index, sample in enumerate(self.samples) if sample.split == "train"]
        return list(range(len(self.samples)))

    def _base_cameras(self) -> list[str]:
        return [
            self._camera_of(i)
            for i in self._eligible
            if self.samples[i].source != REPLAY_SOURCE
        ]

    def _groups(self) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = defaultdict(list)
        for index in self._eligible:
            sample = self.samples[index]
            groups[BASE_GROUP if sample.source != REPLAY_SOURCE else REPLAY_SOURCE].append(index)
        return dict(groups)

    def _group_lengths(self) -> dict[str, int]:
        total = self.epoch_length
        replay_available = sum(
            1 for i in self._eligible if self.samples[i].source == REPLAY_SOURCE
        )
        if replay_available == 0 or self.replay_ratio <= 0 or total == 0:
            return {BASE_GROUP: total} if total else {}
        replay_count = int(round(self.replay_ratio * total))
        replay_count = max(0, min(total, replay_count))
        if replay_count == 0 and self.replay_ratio > 0 and total > 0:
            replay_count = 1
        return {BASE_GROUP: total - replay_count, REPLAY_SOURCE: replay_count}

    def indices_for_epoch(self, epoch: int) -> list[int]:
        """Index order for one epoch: pure function of (signature, seed, epoch)."""
        if epoch in self._order_cache:
            return list(self._order_cache[epoch])
        if not self.samples or self.epoch_length == 0:
            return []
        plan = self.plan()
        rng = random.Random(_epoch_seed(self.signature, self.seed, epoch))
        weights = self.sample_weights()
        groups = self._groups()
        order: list[int] = []
        for group, indices in sorted(groups.items()):
            length = plan.group_lengths.get(group, 0)
            if length <= 0:
                continue
            if plan.group_camera_quotas.get(group):
                order.extend(
                    _draw_group(
                        indices,
                        weights,
                        quotas=plan.group_camera_quotas[group],
                        camera_of=self._camera_of,
                        rng=rng,
                    )
                )
            else:
                order.extend(_weighted_permutation(indices, weights, rng)[:length])
        if len(order) < self.epoch_length:
            pool = list(self._eligible)
            filler = _weighted_permutation(pool, weights, rng)
            position = 0
            while len(order) < self.epoch_length and filler:
                order.append(filler[position % len(filler)])
                position += 1
        order = order[: self.epoch_length]
        rng.shuffle(order)
        self._order_cache = {epoch: order}
        return list(order)

    def report(self, epoch: int | None = None) -> dict[str, Any]:
        plan = self.plan()
        order = self.indices_for_epoch(self.epoch if epoch is None else epoch)
        per_camera = Counter(self._camera_of(i) for i in order)
        base_camera = Counter(
            self._camera_of(i) for i in order if self.samples[i].source != REPLAY_SOURCE
        )
        per_class = Counter(label for i in order for label in self.samples[i].labels)
        per_source = Counter(self.samples[i].source for i in order)
        sizes = Counter(bucket for i in order for bucket in _buckets(self.samples[i]))
        length = len(order) or 1
        if plan.camera_cap is None:
            cap_respected = True
        else:
            cap_respected = max(base_camera.values(), default=0) <= plan.camera_cap
        return {
            **plan.to_dict(),
            "epoch": self.epoch if epoch is None else epoch,
            "dataset_signature": self.signature,
            "seed": self.seed,
            "effective_epoch_length": len(order),
            "unique_samples": len(set(order)),
            "per_camera": dict(sorted(per_camera.items())),
            "per_camera_share": {
                camera: count / length for camera, count in sorted(per_camera.items())
            },
            "per_class": dict(sorted(per_class.items())),
            "per_source": dict(sorted(per_source.items())),
            "per_size": {bucket: sizes.get(bucket, 0) for bucket in SIZE_BUCKETS},
            "max_camera_share_observed": (
                max(per_camera.values()) / length if per_camera else 0.0
            ),
            "max_base_camera_share_observed": (
                max(base_camera.values()) / length if base_camera else 0.0
            ),
            "camera_cap_respected": cap_respected,
            "replay_fraction_observed": per_source.get(REPLAY_SOURCE, 0) / length,
        }


def sampling_report(
    data_source: Any,
    *,
    sampling: Any,
    signature: str = "",
    seed: int = 1234,
    epoch: int = 0,
    epoch_length: int | None = None,
    replay_ratio: float | None = None,
) -> dict[str, Any]:
    """Effective distribution for one epoch of ``data_source`` (JSON-serialisable)."""
    sampler = CameraAwareSampler(
        data_source,
        sampling=sampling,
        signature=signature,
        seed=seed,
        epoch_length=epoch_length,
        replay_ratio=replay_ratio,
    )
    sampler.set_epoch(epoch)
    return sampler.report(epoch)


def _buckets(sample: SampleMeta) -> list[str]:
    bucket = sample_size_bucket(sample)
    return [bucket] if bucket else []


def _as_samples(data_source: Any) -> list[SampleMeta]:
    if hasattr(data_source, "all"):
        return list(data_source.all())
    return list(data_source)


def _epoch_seed(signature: str, seed: int, epoch: int) -> int:
    digest = hashlib.sha256(f"{signature}|{int(seed)}|{int(epoch)}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _sample_weights(
    samples: Sequence[SampleMeta], *, class_power: float, size_power: float
) -> list[float]:
    """Separable marginal weights; background samples get the median weight."""
    count = len(samples)
    if count == 0:
        return []
    weights = [1.0] * count

    if class_power > 0:
        class_counts = Counter(label for sample in samples for label in set(sample.labels))
        raw = {
            label: (hits / count) ** (-class_power)
            for label, hits in class_counts.items()
            if hits > 0
        }
        per_sample = [
            sum(raw[label] for label in set(sample.labels)) / len(set(sample.labels))
            if sample.labels
            else None
            for sample in samples
        ]
        labelled = [value for value in per_sample if value is not None]
        if labelled:
            scale = sum(labelled) / len(labelled)
            per_sample = [None if value is None else value / scale for value in per_sample]
            background = _median(labelled) / scale
            weights = [background if value is None else value for value in per_sample]

    if size_power > 0:
        buckets = [sample_size_bucket(sample) for sample in samples]
        bucket_counts = Counter(bucket for bucket in buckets if bucket is not None)
        total_boxes = sum(bucket_counts.values())
        if total_boxes:
            raw_bucket = {
                bucket: (hits / total_boxes) ** (-size_power)
                for bucket, hits in bucket_counts.items()
            }
            expected = sum(
                hits / total_boxes * raw_bucket[bucket] for bucket, hits in bucket_counts.items()
            )
            normalised = {bucket: value / expected for bucket, value in raw_bucket.items()}
            weights = [
                weight * normalised[bucket] if bucket is not None else weight
                for weight, bucket in zip(weights, buckets)
            ]

    return weights


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _weighted_permutation(
    indices: Sequence[int], weights: Sequence[float], rng: random.Random
) -> list[int]:
    """Efraimidis–Spirakis weighted permutation, descending key order."""
    keyed = []
    for index in indices:
        weight = weights[index] if weights[index] > 0 else 1e-12
        keyed.append((rng.random() ** (1.0 / weight), index))
    keyed.sort(key=lambda item: (-item[0], item[1]))
    return [index for _, index in keyed]


def _draw_group(
    indices: Sequence[int],
    weights: Sequence[float],
    *,
    quotas: Mapping[str, int],
    camera_of: Any,
    rng: random.Random,
) -> list[int]:
    """Fill each camera's quota with weighted passes over that camera's samples."""
    by_camera: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        by_camera[camera_of(index)].append(index)
    drawn: list[int] = []
    for camera in sorted(quotas):
        need = quotas[camera]
        pool = by_camera.get(camera, [])
        if need <= 0 or not pool:
            continue
        while need > 0:
            pass_indices = _weighted_permutation(pool, weights, rng)
            take = pass_indices[:need]
            drawn.extend(take)
            need -= len(take)
    return drawn


def _allocate_quotas(
    indices: Sequence[int],
    weights: Sequence[float],
    *,
    camera_of: Any,
    total: int,
    cap: int,
    max_camera_share: float,
) -> dict[str, int]:
    """Water-filling allocation with integral largest-remainder rounding."""
    by_camera: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        by_camera[camera_of(index)].append(index)
    cameras = sorted(by_camera)
    if not cameras or total <= 0:
        return {}
    if len(cameras) * cap < total:
        minimum = math.ceil(total / len(cameras)) / total
        raise ValueError(
            f"max_camera_share={max_camera_share} is infeasible for {len(cameras)} cameras and "
            f"an epoch of {total} samples: {len(cameras)} x {cap} < {total}. "
            f"The smallest feasible share is {minimum:.4f}."
        )

    mass = {camera: sum(weights[i] for i in by_camera[camera]) for camera in cameras}
    exact = _water_fill(mass, total=total, cap=cap)
    return _integerise(exact, total=total, cap=cap)


def _water_fill(mass: Mapping[str, float], *, total: int, cap: int) -> dict[str, float]:
    active = list(mass)
    allocation: dict[str, float] = {}
    remaining = float(total)
    while active:
        pool = sum(mass[camera] for camera in active)
        if pool <= 0:
            share = remaining / len(active)
            shares = {camera: share for camera in active}
        else:
            shares = {camera: remaining * mass[camera] / pool for camera in active}
        pinned = [camera for camera in active if shares[camera] > cap]
        if not pinned:
            allocation.update(shares)
            break
        for camera in pinned:
            allocation[camera] = float(cap)
            remaining -= cap
            active.remove(camera)
        if remaining <= 0:
            for camera in active:
                allocation[camera] = 0.0
            break
    return allocation


def _integerise(exact: Mapping[str, float], *, total: int, cap: int) -> dict[str, int]:
    """Turn exact quotas into integers that sum to ``total`` and respect ``cap``.

    Largest-remainder rounding, then two repairs that the pure rounding cannot
    guarantee: every camera gets at least one sample (broad coverage) when the
    cap leaves room, and the total is exact. Both repairs move single units
    between cameras, so the cap and the total stay satisfied by construction.
    """
    cameras = sorted(exact)
    base = {camera: int(math.floor(exact[camera])) for camera in cameras}
    remainders = {camera: exact[camera] - base[camera] for camera in cameras}

    order = sorted(cameras, key=lambda camera: (-remainders[camera], camera))
    deficit = total - sum(base.values())
    guard = 0
    while deficit > 0 and order and guard < 10_000:
        for camera in order:
            if deficit <= 0:
                break
            if base[camera] < cap:
                base[camera] += 1
                deficit -= 1
        guard += 1

    for camera in cameras:
        if base[camera] > 0:
            continue
        donors = [other for other in cameras if base[other] > 1]
        if donors:
            donor = max(donors, key=lambda other: (base[other], other))
            base[donor] -= 1
            base[camera] = 1
        else:
            base[camera] = 1

    guard = 0
    while sum(base.values()) > total and guard < 10_000:
        donors = [camera for camera in cameras if base[camera] > 1]
        if not donors:
            break
        donor = max(donors, key=lambda camera: (base[camera], camera))
        base[donor] -= 1
        guard += 1
    guard = 0
    while sum(base.values()) < total and guard < 10_000:
        takers = [camera for camera in cameras if base[camera] < cap]
        if not takers:
            break
        taker = min(takers, key=lambda camera: (base[camera], camera))
        base[taker] += 1
        guard += 1

    for camera, count in base.items():
        if count > cap:
            raise ValueError(
                f"internal allocation error: camera {camera!r} assigned {count} > cap {cap}"
            )
    return base


__all__ = [
    "BASE_GROUP",
    "CAMERA_BALANCED",
    "CLASS_BALANCED",
    "CameraAwareSampler",
    "HYBRID",
    "MODES",
    "REPLAY_SOURCE",
    "SamplingPlan",
    "UNIFORM",
    "sampling_report",
]
