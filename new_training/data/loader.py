"""Own ``DataLoader`` construction: ultralytics dataset, our sampler.

Why not ``build_yolo_dataset``/``build_dataloader``
--------------------------------------------------
``build_yolo_dataset`` discovers images by walking a directory (or reading a
``.txt`` list) and sorts them, and ``build_dataloader`` supports only
``shuffle`` or a ``DistributedSampler`` — there is no seam for a custom sampler
(verified against 8.4.220, architecture §8). Our epoch order is a function of
``(dataset signature, seed, epoch)``, so we must own both halves.

What is verified empirically (``tests/new_training_v2/integration``):

* ``YOLODataset(img_path=[...])`` accepts an **explicit list of image paths**.
  ``BaseDataset.get_img_files`` treats each entry as a file, keeps the list
  order, then sorts the collected paths — so the dataset's ``im_files`` is the
  sorted image list, *not* our index order. Index ``i`` in the dataset is
  therefore the ``i``-th path of the sorted list, which is why
  :func:`build_loaders` sorts the paths itself and keeps a matching
  ``index -> SampleMeta`` list: the sampler's indices and the dataset's indices
  then refer to the same sample.
* Labels are found beside the images without any extra wiring:
  ``img2label_paths`` replaces the last ``images`` path component with
  ``labels`` and the extension with ``.txt``, which is exactly the builder's
  ``labels/<split>/<stem>.txt`` layout.
* ``YOLODataset.collate_fn`` is a ``staticmethod`` and usable directly as
  ``collate_fn``; it returns ``{img: (B,3,H,W) uint8, cls, bboxes, batch_idx, ...}``.
* A ``DataLoader`` accepts a duck-typed sampler (``__len__``/``__iter__``) with
  ``num_workers`` 0 and > 0. With workers > 0 the sampler's ``__iter__`` runs in
  the main process, so ``set_epoch`` before iterating is what makes the epoch
  order effective; ``worker_init_fn`` only seeds augmentation RNGs.

Validation loader
-----------------
``augment=False`` gives ultralytics' evaluation pipeline (``LetterBox`` with
``scaleup=False`` plus ``Format``), which is what the repo's ``DetectionValidator``
expects; ``rect`` stays off so batches are square and ``pad=0.5``. Its sampler is
:class:`SequentialSampler` over the same sorted order — deterministic by
construction, no epoch dependence.

An empty val split is not an error: ``LoaderBundle.val`` is ``None`` and
``len_val`` is 0, and the trainer records ``validation=skipped(no val samples)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from ..interfaces import LoaderBundle, SampleMeta
from .metadata import SPLITS
from .sampler import CameraAwareSampler

IMGSZ_STRIDE = 32
DEFAULT_MOSAIC = 0.0


@dataclass
class MosaicSchedule:
    """Epoch-indexed mosaic policy, equivalent to ultralytics' ``close_mosaic``.

    Ultralytics disables mosaic for the final ``close_mosaic`` epochs because
    mosaic-composed images hurt the last stretch of fine-tuning. This pipeline
    previously copied ``close_mosaic`` into the hyperparameters and never read
    it, so every run trained on composites for its whole duration (KI-031).

    The schedule also decides *whether* mosaic is on at all. ``DEFAULT_MOSAIC``
    is ``0.0``: mosaic pastes four images into one, which is not the single
    cropped region Frigate's detector receives, so it is opt-in here rather than
    inherited from ultralytics' default of ``1.0``.
    """

    hyp: Any
    mosaic: float
    close_mosaic: int
    total_epochs: int | None
    applied: float | None = None

    def closes_at(self) -> int | None:
        """First epoch that runs without mosaic, or ``None`` if it never closes."""
        if self.mosaic <= 0.0:
            return 0
        if self.close_mosaic <= 0 or not self.total_epochs:
            return None
        return max(0, int(self.total_epochs) - int(self.close_mosaic))

    def changes(self) -> bool:
        """Whether the effective mosaic value varies across this run.

        When it does, worker processes must not be persistent: they fork a copy
        of the dataset, so a transform rebuilt in the main process would never
        reach them and mosaic would stay on for the whole run while the log
        claimed otherwise.
        """
        closes = self.closes_at()
        return closes is not None and 0 < closes < int(self.total_epochs or 0)

    def mosaic_for(self, epoch: int) -> float:
        closes = self.closes_at()
        if closes is None:
            return float(self.mosaic)
        return 0.0 if int(epoch) >= closes else float(self.mosaic)

    def apply(self, epoch: int, dataset: Any) -> float:
        """Rebuild the dataset's train transforms for ``epoch``.

        Only rebuilds when the effective value changes, so a run that never
        closes mosaic pays nothing and worker-visible transform objects stay
        stable for the whole run. Returns the value now in force.
        """
        target = self.mosaic_for(epoch)
        if self.applied == target:
            return target
        from copy import copy

        local = copy(self.hyp)
        local.mosaic = target
        if target <= 0.0:
            local.mixup = 0.0
            local.cutmix = 0.0
            local.copy_paste = 0.0
        dataset.transforms = dataset.build_transforms(local)
        self.applied = target
        return target

    def to_dict(self) -> dict[str, Any]:
        return {
            "mosaic": float(self.mosaic),
            "close_mosaic": int(self.close_mosaic),
            "total_epochs": self.total_epochs,
            "closes_at": self.closes_at(),
        }


def _apply_composite_defaults(hyp: Any, mosaic: float, explicit: set[str]) -> None:
    """Set the mosaic value, and clear composites that mosaic was carrying.

    ``mixup``/``cutmix``/``copy_paste`` build on the mosaic pipeline and, like
    mosaic, compose several images into one. When mosaic is off they would still
    fire on their own, so they are cleared with it — unless the operator set
    them explicitly, which is a deliberate choice this function must not undo.
    """
    hyp.mosaic = float(mosaic)
    if mosaic > 0.0:
        return
    for name in ("mixup", "cutmix", "copy_paste"):
        if name not in explicit:
            setattr(hyp, name, 0.0)


@dataclass
class LoaderReport:
    """What was built, for the run manifest and the sampling diagnostics."""

    train_images: int
    val_images: int
    batches_per_epoch: int
    train_paths: list[str]
    val_paths: list[str]
    sampling: dict[str, Any]
    data_yaml: dict[str, Any]


def build_loaders(
    sample_set: Any,
    *,
    data_yaml: dict[str, Any],
    imgsz: int,
    batch: int,
    workers: int,
    seed: int,
    sampling: Any,
    augment_hyp: Any = None,
    mode: str = "train",
    epoch_length: int | None = None,
    drop_last: bool = False,
    cache: bool | str | None = None,
    pin_memory: bool | None = None,
    device: str | None = None,
    replay_ratio: float | None = None,
    mosaic: float | None = None,
    close_mosaic: int = 0,
    total_epochs: int | None = None,
) -> LoaderBundle:
    """Build the train (and, when non-empty, val) loaders for one sample set.

    ``mode`` is accepted for interface parity with the legacy call sites; the
    train loader is always the augmented one and the val loader is always the
    evaluation one, because mixing them is the failure this function exists to
    prevent. ``data_yaml`` is the parsed ``dataset.yaml`` (it must carry
    ``names``; ``nc`` is derived when absent).

    ``mosaic``/``close_mosaic``/``total_epochs`` build a
    :class:`MosaicSchedule`, which the trainer drives once per epoch through
    ``LoaderBundle.set_epoch``. ``mosaic`` defaults to ``DEFAULT_MOSAIC``
    (``0.0``) rather than ultralytics' ``1.0`` because mosaic composites are not
    the single cropped region the deployed detector sees.
    """
    torch, dataset_cls, sampler_cls = _torch_stack()
    hyp = _hyperparameters(augment_hyp, train=True)
    explicit = set(augment_hyp) if isinstance(augment_hyp, dict) else set()
    schedule = MosaicSchedule(
        hyp=hyp,
        mosaic=DEFAULT_MOSAIC if mosaic is None else float(mosaic),
        close_mosaic=int(close_mosaic or 0),
        total_epochs=total_epochs,
    )
    _apply_composite_defaults(hyp, schedule.mosaic, explicit)
    names = _names_from(data_yaml)
    data = _dataset_dict(data_yaml, names)

    train_samples = _sort_samples(sample_set.by_split("train"))
    val_samples = _sort_samples(sample_set.by_split("val"))
    if not train_samples:
        raise ValueError(
            "the train split is empty; refusing to build a training loader "
            f"(splits present: {_splits_present(sample_set)})"
        )

    train_paths = [str(sample.image_path) for sample in train_samples]
    train_dataset = _make_dataset(
        dataset_cls,
        paths=train_paths,
        imgsz=imgsz,
        batch=batch,
        data=data,
        hyp=hyp,
        augment=True,
        rect=False,
        cache=cache,
        prefix="train: ",
    )

    signature = sample_set.signature()
    if replay_ratio is None:
        replay_ratio = float(getattr(sample_set, "replay_ratio", 0.0) or 0.0)
    sampler = CameraAwareSampler(
        train_samples,
        sampling=sampling,
        signature=signature,
        seed=seed,
        epoch_length=epoch_length,
        replay_ratio=replay_ratio,
        notes=getattr(sample_set, "notes", ()) or (),
    )
    sampler.set_epoch(0)
    plan = sampler.plan()

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    pin = _pin_memory(torch, pin_memory, device)

    train_loader = _data_loader(
        torch,
        train_dataset,
        batch=batch,
        workers=workers,
        sampler=sampler,
        generator=generator,
        seed=seed,
        pin_memory=pin,
        drop_last=drop_last,
        collate=dataset_cls.collate_fn,
        persistent=not schedule.changes(),
    )

    val_loader = None
    val_paths: list[str] = []
    if val_samples:
        val_paths = [str(sample.image_path) for sample in val_samples]
        val_dataset = _make_dataset(
            dataset_cls,
            paths=val_paths,
            imgsz=imgsz,
            batch=batch,
            data=data,
            hyp=_hyperparameters(augment_hyp, train=False),
            augment=False,
            rect=False,
            cache=cache,
            prefix="val: ",
        )
        val_generator = torch.Generator()
        val_generator.manual_seed(int(seed))
        val_loader = _data_loader(
            torch,
            val_dataset,
            batch=batch,
            workers=workers,
            sampler=sampler_cls(val_dataset),
            generator=val_generator,
            seed=seed,
            pin_memory=pin,
            drop_last=False,
            collate=dataset_cls.collate_fn,
        )

    len_train = len(sampler)
    if not batch:
        batches = 0
    elif drop_last:
        batches = len_train // batch
    else:
        batches = (len_train + batch - 1) // batch
    bundle = LoaderBundle(
        train=train_loader,
        val=val_loader,
        len_train=len_train,
        len_val=len(val_samples),
        batches_per_epoch=batches,
        sampling_report=sampler.report(0),
    )
    bundle.report = LoaderReport(
        train_images=len(train_samples),
        val_images=len(val_samples),
        batches_per_epoch=batches,
        train_paths=train_paths,
        val_paths=val_paths,
        sampling={
            **plan.to_dict(),
            "dataset_signature": signature,
            "seed": seed,
            "mosaic": schedule.to_dict(),
        },
        data_yaml=data,
    )
    bundle.sampler = sampler
    bundle.train_dataset = train_dataset
    bundle.val_dataset = val_loader.dataset if val_loader is not None else None
    bundle.mosaic_schedule = schedule
    return bundle


def _torch_stack() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch.utils.data import SequentialSampler
        from ultralytics.data.dataset import YOLODataset
    except ImportError as exc:  # pragma: no cover - exercised only without the ml extra
        raise RuntimeError(
            "training loaders need torch and ultralytics; install the '.[ml]' extra"
        ) from exc
    return torch, YOLODataset, SequentialSampler


def _hyperparameters(augment_hyp: Any, *, train: bool) -> Any:
    """Ultralytics hyperparameters, seeded from ``DEFAULT_CFG`` and overridden.

    A plain ``dict`` is accepted (that is what ``filter_augment`` produces), so
    callers never have to construct an ``IterableSimpleNamespace``.
    """
    from copy import copy

    from ultralytics.utils import DEFAULT_CFG

    hyp = copy(DEFAULT_CFG)
    if isinstance(augment_hyp, dict):
        for key, value in augment_hyp.items():
            if hasattr(hyp, key):
                setattr(hyp, key, value)
    elif augment_hyp is not None:
        for key in dir(augment_hyp):
            if key.startswith("_"):
                continue
            try:
                value = getattr(augment_hyp, key)
            except AttributeError:
                continue
            if not callable(value) and hasattr(hyp, key):
                setattr(hyp, key, value)
    if not train:
        hyp.mosaic = 0.0
        hyp.mixup = 0.0
        hyp.cutmix = 0.0
        hyp.copy_paste = 0.0
        hyp.erasing = 0.0
        hyp.scale = 0.0
        hyp.degrees = 0.0
        hyp.translate = 0.0
        hyp.shear = 0.0
        hyp.perspective = 0.0
        hyp.flipud = 0.0
        hyp.fliplr = 0.0
        hyp.hsv_h = 0.0
        hyp.hsv_s = 0.0
        hyp.hsv_v = 0.0
        hyp.bgr = 0.0
    return hyp


def _names_from(data_yaml: dict[str, Any]) -> dict[int, str]:
    raw = dict(data_yaml).get("names")
    if isinstance(raw, dict):
        return {int(key): str(value) for key, value in raw.items()}
    if isinstance(raw, (list, tuple)):
        return {index: str(value) for index, value in enumerate(raw)}
    raise ValueError("data_yaml must carry a 'names' mapping or list")


def _dataset_dict(data_yaml: dict[str, Any], names: dict[int, str]) -> dict[str, Any]:
    data = {key: value for key, value in dict(data_yaml).items() if key != "names"}
    data["names"] = names
    data["nc"] = int(data.get("nc") or len(names))
    data.setdefault("channels", 3)
    data.setdefault("task", "detect")
    return data


def _sort_samples(samples: Iterable[SampleMeta]) -> list[SampleMeta]:
    return sorted(samples, key=lambda sample: str(sample.image_path))


def _splits_present(sample_set: Any) -> dict[str, int]:
    return {split: len(sample_set.by_split(split)) for split in SPLITS}


def _make_dataset(
    dataset_cls: Any,
    *,
    paths: Sequence[str],
    imgsz: int,
    batch: int,
    data: dict[str, Any],
    hyp: Any,
    augment: bool,
    rect: bool,
    cache: bool | str | None,
    prefix: str,
) -> Any:
    """One ``YOLODataset`` over an explicit path list (signature read from 8.4.220)."""
    if not paths:
        raise ValueError("cannot build a YOLODataset from an empty image list")
    return dataset_cls(
        img_path=list(paths),
        imgsz=imgsz,
        batch_size=batch,
        augment=augment,
        hyp=hyp,
        rect=rect,
        cache=cache or None,
        single_cls=False,
        stride=IMGSZ_STRIDE,
        pad=0.0 if augment else 0.5,
        prefix=prefix,
        task="detect",
        classes=None,
        data=data,
        fraction=1.0,
        tile=False,
    )


def _data_loader(
    torch: Any,
    dataset: Any,
    *,
    batch: int,
    workers: int,
    sampler: Any,
    generator: Any,
    seed: int,
    pin_memory: bool,
    drop_last: bool,
    collate: Any,
    persistent: bool = True,
) -> Any:
    from torch.utils.data import DataLoader

    from ..seed import seed_worker

    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch,
        "sampler": sampler,
        "num_workers": int(workers),
        "collate_fn": collate,
        "pin_memory": bool(pin_memory),
        "drop_last": bool(drop_last),
        "generator": generator,
    }
    if workers > 0:
        kwargs["worker_init_fn"] = seed_worker
        kwargs["persistent_workers"] = bool(persistent)
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


def _pin_memory(torch: Any, pin_memory: bool | None, device: str | None) -> bool:
    if pin_memory is not None:
        return bool(pin_memory)
    if device is None:
        return False
    try:
        return bool(torch.device(device).type == "cuda" and torch.cuda.is_available())
    except (RuntimeError, ValueError):
        return False


__all__ = ["IMGSZ_STRIDE", "DEFAULT_MOSAIC", "LoaderReport", "MosaicSchedule", "build_loaders"]
