"""Freezing unconfigured class columns in an 80-class head.

Why this exists
---------------
The deployment default is ``label_space = "coco80"``: the model keeps its full
80-class head, but the operator only configured a handful of classes. The other
columns are not dead weight — Frigate may still report them, and a deployment
checkpoint whose COCO columns have been fine-tuned into noise can start emitting
garbage labels for objects this deployment never intended to track.

So those columns must be frozen *in the loss*, not merely absent from the
training data. Simply not feeding examples of class 73 does not protect it: the
classification term is a per-anchor, per-class binary cross-entropy against a
target vector that is zero for every unconfigured class, so every unconfigured
column receives a steady gradient pushing its logits down. A run that trains
only "person" and "cat" would, without masking, teach the model that a bus is
not a bus.

The measured consequence on unmasked ``yolov8n`` (80-class head, two-class
dataset, one backward pass):

```console
model.22.cv3.2.0.conv.weight  classes 0,1 grad  102.4, 114.3
                              classes 2..79 grad sum  5053.4
```

The frozen columns received *more* total gradient than the trained ones, because
there are 78 of them. That is the bug this module prevents.

A note on the word "column", which is about the *score* tensor, not the weight
tensor. Inside the loss, ``scores`` has shape ``(batch, nc, anchors)``, so a class
is indeed a column of that tensor and ``mask_cls_loss`` works on that axis. In the
*final class convolution* (``model.22.cv3.<level>.2``) the weight is
``(nc, hidden, 1, 1)``, so a class is an output **row** there, and code that reads
raw weight gradients must index ``weight[class_index]``. Both spellings appear in
this module and in the docs; they are the same class, seen through two tensors
whose axes differ. Reading ``weight[:, frozen]`` instead measures hidden-feature
columns, which legitimately receive gradient from every class — that is a
measurement error, not a leak.

What "masked" means precisely
-----------------------------
Two things, and both are required:

1. **Zero contribution.** The BCE element for an unconfigured column is
   multiplied by 0, so it cannot contribute to the loss value and therefore
   cannot contribute gradient.
2. **Correct denominator.** The normalisation divides by the sum of
   *trainable* target scores, not by all of them. Without this, the surviving
   columns' loss would be scaled down by the frozen columns' (zero) targets,
   which changes the effective learning rate of the class term depending on how
   many classes happen to be configured.

This mirrors ``frigate_learn.training.masked.mask_cls_loss`` exactly, which is
re-implemented here rather than imported because the new pipeline must not depend
on the legacy training package (D-001/D-005). The parity is pinned by
``tests/new_training_v2/compatibility/test_mask_parity.py``.

What this module deliberately does not do
-----------------------------------------
It does not touch the box or DFL terms. Box regression is class-agnostic — the
same ``cv2`` branch serves every class — so there is nothing to freeze there, and
masking it would break training for the configured classes.

It also does not zero the *weights* of frozen columns. The head still contains
them and must keep them for export and for inference; only their gradient is
suppressed. Zeroing the weights would produce a checkpoint that loads and then
predicts nothing.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from ..interfaces import MaskSpec

TRAINABLE = "trainable"
FROZEN = "frozen"


class MaskError(ValueError):
    """The requested class space cannot be masked as asked."""


def to_indices(trainable: Iterable[int] | Iterable[bool] | None) -> list[int]:
    """Normalise a trainable specification into sorted class indices.

    Accepts an iterable of indices or a boolean mask, because the two are equally
    natural at call sites: ``classes=[0, 3]`` when the operator lists what they
    configured, ``classes=[True, False, False, True]`` when a builder already
    produced a per-class flag. A boolean list is detected by type rather than
    length so an 80-long index list is not misread as flags.
    """
    items = list(trainable) if trainable is not None else []
    if not items:
        raise MaskError("the trainable class set is empty; nothing would be learned")
    if all(isinstance(item, bool) for item in items):
        indices = [index for index, flag in enumerate(items) if flag]
    else:
        indices = [int(item) for item in items]
    if not indices:
        raise MaskError(
            "the trainable class set is empty after expanding the boolean mask; "
            "every class would be frozen"
        )
    if len(set(indices)) != len(indices):
        duplicates = sorted({index for index in indices if indices.count(index) > 1})
        raise MaskError(f"duplicate trainable class indices: {duplicates}")
    return sorted(indices)


def build_mask(trainable: Sequence[int], nc: int, *, device: Any = None) -> Any:
    """A ``(1, 1, nc)`` float mask that is 1 on trainable columns and 0 elsewhere.

    The shape matches the ``(batch, anchors, nc)`` BCE tensor so a single multiply
    broadcasts, which is what ``mask_cls_loss`` relies on.
    """
    import torch

    if nc <= 0:
        raise MaskError(f"nc must be positive, got {nc}")
    indices = to_indices(trainable)
    out_of_range = [index for index in indices if not 0 <= index < nc]
    if out_of_range:
        raise MaskError(
            f"trainable class indices must be within [0, {nc}); out of range: "
            f"{out_of_range}"
        )
    mask = torch.zeros(1, 1, int(nc), dtype=torch.float32, device=device)
    mask[:, :, list(indices)] = 1.0
    return mask


def mask_cls_loss(bce_loss: Any, target_scores: Any, mask: Any) -> Any:
    """Class loss over trainable columns only, with a trainable-only denominator.

    ``bce_loss`` and ``target_scores`` are ``(batch, anchors, nc)``; ``mask`` is
    ``(1, 1, nc)``. The numerator is the masked sum and the denominator is the
    masked target sum, floored at 1 so an image with no positives does not divide
    by zero (the same floor the native criterion uses).

    Note the denominator is *not* ``target_scores.sum()``. Using the full sum
    would divide by targets belonging to columns that were masked out of the
    numerator, shrinking the loss by exactly the fraction of the class space that
    is frozen — an 80-class head with 2 configured classes would train its class
    term at roughly 1/40th strength.
    """
    view = mask.view(1, 1, -1)
    numerator = (bce_loss * view).sum()
    denominator = (target_scores * view).sum().clamp(min=1)
    return numerator / denominator


def mask_cls_loss_supported(
    bce_loss: Any,
    target_scores: Any,
    mask: Any,
    supported: Any,
) -> Any:
    """Class loss that also silences columns with no positive support in a sample.

    ``mask`` is the run-wide ``(1, 1, nc)`` trainable-column mask. ``supported``
    is a per-image ``(batch, nc)`` flag tensor that is 1 for a class the sample
    actually contains, 0 otherwise.

    The gradient this removes is real and otherwise unavoidable. On a sample with
    no bicycle, every anchor's bicycle target is 0, so BCE pushes that logit down
    at all 2 100 anchors. Across a dataset with no bicycles at all, that is the
    entire signal the column ever receives, and the column collapses to the
    neutral point (measured: `v022s`, logit exactly `0.0000`, sigmoid `0.5000`,
    zero detections at any threshold — KI-026). A class the model cannot learn
    from positives must not be taught by negatives.

    The denominator is recomputed over the surviving entries so the class term's
    effective scale does not depend on how many columns a sample happened to
    support. A sample supporting nothing trainable contributes zero rather than
    dividing by zero; the caller's ``batch_size`` multiply and the ``clamp(min=1)``
    keep that well-defined.

    The anchor axis is *not* reduced per class: an anchor with a positive for a
    supported class keeps its full BCE over that class. Only whole columns are
    silenced, which is what makes this a class-support statement rather than a
    label-smoothing one.
    """
    view = mask.view(1, 1, -1)
    live = view * supported.to(view.dtype).view(supported.shape[0], 1, -1)
    numerator = (bce_loss * live).sum()
    denominator = (target_scores * live).sum().clamp(min=1)
    return numerator / denominator


def mask_from_names(
    names: Sequence[str] | None, model_names: Sequence[str], *, nc: int | None = None
) -> Any:
    """Build the mask for a *named* class subset of a wider model head.

    This is the convenient constructor for the ``coco80`` path, where the
    operator configured names and the head carries the full COCO list. Matching is
    by exact name, and a configured name that the head does not contain is an
    error rather than a silent skip: a typo would otherwise freeze the class the
    operator cared about and train nothing.
    """
    if names is None:
        raise MaskError("no configured class names were supplied")
    configured = [str(name) for name in names]
    if not configured:
        raise MaskError("the configured class name list is empty")
    lookup = {str(name): index for index, name in enumerate(model_names)}
    missing = [name for name in configured if name not in lookup]
    if missing:
        raise MaskError(
            f"configured classes {missing} are not present in the model's class "
            f"list; available names start with {list(model_names)[:8]}"
        )
    indices = sorted({lookup[name] for name in configured})
    return build_mask(indices, int(nc if nc is not None else len(model_names)))


def describe(mask: Any) -> dict[str, Any]:
    """Summarise a mask for the run log.

    Recorded on every run because "how many classes were actually trainable" is
    the kind of fact that is obvious when you set it and invisible three weeks
    later when a model mysteriously cannot detect something.
    """
    flat = mask.view(-1)
    trainable = int(flat.sum())
    total = int(flat.numel())
    return {
        "kind": "class_space_mask",
        "trainable_classes": trainable,
        "frozen_classes": total - trainable,
        "total_classes": total,
        "all_trainable": trainable == total,
    }


def supported_classes(
    classes: Sequence[str],
    support: Mapping[str, int],
    min_samples: int = 1,
) -> tuple[list[str], list[str]]:
    """Split configured classes into those the data can train and those it cannot.

    A class with no positives cannot be learned and, worse, is actively
    unlearned: with no positive anywhere the classification term only ever
    pushes its logit down, so the class collapses to the neutral point (KI-027 —
    ``bicycle`` went from 522 detections to zero). The mask is the only place
    that failure is structural rather than advisory: dropping the class from it
    freezes its row, and a frozen row keeps the pretrained behaviour.

    ``support`` maps class name to the number of training samples containing it.
    A configured class missing from ``support`` counts as zero — an unknown
    class must not be granted training just because it was never counted.

    Returns ``(kept, dropped)`` in the order the caller configured them, so the
    result reads like the config that produced it.
    """
    kept: list[str] = []
    dropped: list[str] = []
    for name in classes:
        count = int(support.get(name, 0))
        (kept if count >= min_samples else dropped).append(str(name))
    return kept, dropped


def spec_for(label_space: str, classes: Sequence[str], model_names: Sequence[str]) -> MaskSpec:
    """Decide whether a run needs a mask at all, and for which columns.

    ``subset`` means the head was built at the dataset's ``nc``, so every column
    is trainable and no mask is applied — masking there would be a no-op that
    costs a multiply per batch and, worse, would suggest the code path was
    exercised when it was not.

    ``coco80`` means the head is wider than the configured set, and the mask is
    the whole point of the mode.
    """
    space = str(label_space)
    if space == "subset":
        return MaskSpec(enabled=False, indices=tuple(range(len(classes))), reason="subset head")
    if space != "coco80":
        raise MaskError(
            f"unknown label_space {space!r}; expected 'coco80' or 'subset'"
        )
    lookup = {str(name): index for index, name in enumerate(model_names)}
    missing = [name for name in classes if name not in lookup]
    if missing:
        raise MaskError(
            f"coco80 label space requires every configured class to exist in the "
            f"COCO list; missing: {missing}"
        )
    indices = tuple(sorted({lookup[name] for name in classes}))
    return MaskSpec(
        enabled=True,
        indices=indices,
        reason=f"coco80 head with {len(indices)} of {len(model_names)} trainable",
    )


__all__ = [
    "FROZEN",
    "MaskError",
    "TRAINABLE",
    "build_mask",
    "describe",
    "mask_cls_loss",
    "mask_cls_loss_supported",
    "mask_from_names",
    "spec_for",
    "supported_classes",
    "to_indices",
]
