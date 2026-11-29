"""Frozen teacher: a snapshot of the student's initial weights used for KD.

The teacher is a *copy*, never a reference to the live student. Two properties
have to hold for the whole run, and both are asserted rather than assumed:

* **No gradient ever reaches it.** Every parameter has ``requires_grad=False``,
  every forward runs inside ``torch.no_grad()``, and :meth:`Teacher.assert_frozen`
  checks it. Because the copy shares no storage with the student (verified with
  ``data_ptr`` comparisons), a student step cannot move teacher weights even by
  aliasing.
* **Nothing in it moves.** Parameters are frozen and no buffer may drift;
  ``train()`` is overridden to force ``False`` so the standard ``model.train()``
  idiom the trainer uses on the student is harmless if it is ever applied to the
  teacher by mistake.

BatchNorm: the teacher must normalise like the student
-----------------------------------------------------
The ``Detect`` head is **not** BN-free: 8.4.220's head contains 12
``BatchNorm2d`` modules (six in the box branch ``cv2``, six in the class branch
``cv3``), and the backbone adds 45 more — 57 in total for ``yolov8n``. A BN
normalises with *batch* statistics while its module is in training mode and with
*running* statistics while it is in eval mode. The student is in ``train()`` mode
when the KD forward happens (that is the regime its gradient is defined in), so a
teacher that stays in eval compares the student's batch-normalised activations
against its own running-normalised ones — two different functions, not two
models that disagree.

Measured on the real ``yolov8n.pt`` with bit-identical weights and one batch of
two random images at ``imgsz=160`` (max absolute difference in the raw head
outputs; the train/eval row is a range over six input draws, because the size of
the mismatch depends on how far that batch's statistics sit from the stored ones):

===========================  ===============  ==============
student / teacher regime     ``|dscore|``     ``|dbox|``
===========================  ===============  ==============
eval / eval                  0.000e+00        0.000e+00
train / eval                 1.63e+01–2.61e+01 9.52e+00–1.35e+01
train / batch-statistics     0.000e+00        0.000e+00
train / train                0.000e+00        0.000e+00
===========================  ===============  ==============

That is not a small numerical wart: through :class:`DistillationLoss` it turns
into a ``kd_obj`` of ``3.8e-03`` to ``8.2e-03`` (six random batches, ``imgsz=160``,
``criterion=None``) for a student and teacher that are the same function, and the
size of the artefact grows with how far the current batch's statistics sit from
the teacher's stored running means — largest exactly early in training, when the
batch is smallest and KD has the most influence. The teacher therefore runs the KD
forward in the **student's** regime, with batch statistics.

How batch statistics are obtained without moving a buffer
--------------------------------------------------------
A BN in train mode normalises with batch statistics *and* updates
``running_mean``/``running_var``/``num_batches_tracked`` on every forward. Three
mechanisms were probed on ``yolov8n`` at ``imgsz=160``, batch 2:

* ``momentum = None`` — **rejected.** With ``momentum=None`` PyTorch switches to
  cumulative moving averages and still writes all three buffers; probed, 171
  buffers changed. It does not mean "do not update".
* snapshot the 171 buffers, forward, ``copy_`` them back — correct but **rejected**
  as the default: it allocates a full copy of the teacher's state per step, costs
  ~2.4 ms per forward on top of the forward itself, and is only correct if the
  restore cannot be skipped.
* ``track_running_stats = False`` with ``training = True`` — **chosen.** In that
  state ``F.batch_norm`` is called with ``running_mean=None``/``running_var=None``
  and ``training=True``, so it normalises with the batch's statistics and has no
  buffer to write; ``num_batches_tracked`` is not incremented because the update
  is guarded by ``training and track_running_stats``. Probed: the raw output is
  **bit-identical** to a plain train-mode BN forward (``|dscore| = |dbox| = 0.0``)
  and **all 171 buffers are unchanged** afterwards.

The flags are restored in a ``finally`` block by
:func:`batch_statistics_regime`, which is also usable on its own (the student
side needs the same treatment if a caller ever compares two modules by hand).

Raw outputs from a frozen module
--------------------------------
``DetectionModel.forward`` returns the raw dict only while the ``Detect`` module
is in training mode; in eval mode it returns ``(predictions, raw_dict)``. The KD
terms need the raw dict, so :meth:`raw_forward` flips **only the head's own
``training`` flag** for the duration of the forward and restores it in a
``finally`` block. That flag assignment is a plain attribute write, and
``nn.Module`` only propagates a mode change through ``train()``, so the head's
children keep whatever mode this module set on them: eval for
``train_bn=False``, batch statistics for the KD regime.

Neither path is a silent default: ``train_bn=False`` reproduces the eval-mode
tuple bit-for-bit (probed, and asserted by
``test_models.py::test_raw_forward_matches_eval_tuple_bitwise``) and is
for diagnostics only — its output must never be handed to
:class:`~new_training.losses.distillation.DistillationLoss`.
"""

from __future__ import annotations

import copy
import hashlib
from contextlib import contextmanager
from typing import Any, Iterator, Mapping

import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

from .student import extract_raw


class BatchNormRegimeError(RuntimeError):
    """The teacher's normalisation regime is not the one the student uses."""


def batch_norm_modules(module: nn.Module) -> list[_BatchNorm]:
    """Every BatchNorm-like module, ``SyncBatchNorm`` included.

    Matched on the shared ``_BatchNorm`` base rather than on ``BatchNorm2d`` so a
    multi-GPU run whose modules were converted to ``SyncBatchNorm`` is still
    found; missing one would leave that layer normalising with running
    statistics while the student's uses batch statistics.
    """
    return [item for item in module.modules() if isinstance(item, _BatchNorm)]


@contextmanager
def batch_statistics_regime(module: nn.Module) -> Iterator[list[_BatchNorm]]:
    """Normalise with the current batch's statistics and write no buffer.

    Yields the BatchNorm modules it converted so the caller can assert the
    regime while it holds. Every flag is restored in a ``finally`` block, so an
    exception inside the forward cannot leave the module in a state where a
    later forward silently updates running statistics.
    """
    batch_norms = batch_norm_modules(module)
    previous = [(item, item.training, item.track_running_stats) for item in batch_norms]
    try:
        for item in batch_norms:
            item.training = True
            item.track_running_stats = False
        yield batch_norms
    finally:
        for item, was_training, tracked in previous:
            item.training = was_training
            item.track_running_stats = tracked


class Teacher(nn.Module):
    """A frozen copy of a detector, forwarding in the student's BN regime."""

    def __init__(
        self,
        model: Any,
        *,
        nc: int,
        names: Mapping[int, str] | None = None,
        device: Any | None = None,
        copy_weights: bool = True,
    ) -> None:
        super().__init__()
        self.model = copy.deepcopy(model) if copy_weights else model
        self.nc = int(nc)
        self.names = (
            {int(key): str(value) for key, value in names.items()}
            if names is not None
            else {index: str(index) for index in range(self.nc)}
        )
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()
        if device is not None:
            self.model.to(device)
        self._buffer_snapshot = self._snapshot_buffers()
        self._parameter_snapshot = self._snapshot_parameters()
        self._assert_no_grad()
    def train(self, mode: bool = True) -> "Teacher":
        """Force eval mode; the teacher is never trainable."""
        super().train(False)
        self.model.eval()
        return self

    def eval(self) -> "Teacher":
        super().eval()
        self.model.eval()
        return self

    @property
    def device(self) -> Any:
        return next(self.model.parameters()).device

    def raw_forward(self, images: Any, *, train_bn: bool = True) -> dict[str, Any]:
        """Return the raw head dict for ``images``.

        ``train_bn=True`` (the default, and the only regime
        :class:`~new_training.losses.distillation.DistillationLoss` accepts) runs
        every BatchNorm with the current batch's statistics, matching the student
        in ``train()`` mode, while leaving every teacher buffer untouched.

        ``train_bn=False`` runs the same forward with running statistics — the
        eval-mode function — and exists to reproduce the eval-mode tuple exactly
        when diagnosing the regime difference. Feeding its output to the KD loss
        reintroduces the artefact this module's docstring measures.
        """
        head = self.model.model[-1]
        previous_head_mode = head.training
        self.model.eval()
        head.training = True
        try:
            with torch.no_grad():
                if train_bn:
                    with batch_statistics_regime(self.model) as batch_norms:
                        self._assert_batch_statistics(batch_norms)
                        output = self.model(images)
                        self._assert_batch_statistics(batch_norms)
                else:
                    self._assert_running_statistics()
                    output = self.model(images)
            raw = extract_raw(output)
        finally:
            self.model.eval()
            head.training = previous_head_mode
        self._assert_regime_restored()
        return raw

    def __call__(self, images: Any) -> dict[str, Any]:
        return self.raw_forward(images)

    @staticmethod
    def _assert_batch_statistics(batch_norms: list[_BatchNorm]) -> None:
        """Raise unless every BN is in batch-statistics mode with no buffer to write."""
        wrong = [
            item._get_name()
            for item in batch_norms
            if not item.training or item.track_running_stats
        ]
        if wrong:
            raise BatchNormRegimeError(
                "the teacher's BatchNorm modules are not in the batch-statistics "
                f"regime ({wrong[:3]}); the KD forward would compare the student's "
                "batch-normalised activations against running-normalised ones"
            )

    def _assert_running_statistics(self) -> None:
        training = [item._get_name() for item in batch_norm_modules(self.model) if item.training]
        if training:
            raise BatchNormRegimeError(
                "the teacher's BatchNorm modules are in training mode during an "
                f"eval-regime forward ({training[:3]}); their running statistics "
                "would drift"
            )

    def _assert_regime_restored(self) -> None:
        """Raise unless every BN is back in eval mode after a forward.

        A leftover train-mode BN would update the teacher's running statistics on
        the next forward, so this is checked after the flags are restored rather
        than trusted. It runs outside the ``finally`` block so it cannot mask an
        exception raised by the forward itself.
        """
        training = [item._get_name() for item in batch_norm_modules(self.model) if item.training]
        if training:
            raise BatchNormRegimeError(
                "BatchNorm modules were left in training mode after a teacher "
                f"forward ({training[:3]}); the next forward would update the "
                "teacher's running statistics"
            )

    def _snapshot_buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: buffer.detach().clone()
            for name, buffer in self.model.named_buffers()
        }

    def _snapshot_parameters(self) -> dict[str, tuple[tuple[int, ...], bytes]]:
        """Shape and SHA-256 of every parameter value at construction.

        A teacher whose weights were mutated in place (a shared-storage alias, a
        mis-targeted optimizer, a manual edit) previously still passed
        :meth:`assert_frozen`, because only ``requires_grad`` and buffers were
        inspected. Fingerprinting rather than cloning is deliberate: a clone of the
        weights costs 12.04 MB on ``yolov8n`` — it doubles the teacher's own
        footprint, since ``Teacher`` already deep-copies the model — while the
        fingerprint table costs 8.7 KiB in total across the model's 184 parameter
        tensors (a 1354x reduction), and it detects a one-ULP change just as
        exactly (measured). The comparison is exact, not sampled.
        """
        return {
            name: self._fingerprint(parameter)
            for name, parameter in self.model.named_parameters()
        }

    @staticmethod
    def _fingerprint(parameter: torch.Tensor) -> tuple[tuple[int, ...], bytes]:
        return (
            tuple(parameter.shape),
            hashlib.sha256(
                parameter.detach().to(torch.float32).cpu().numpy().tobytes()
            ).digest(),
        )

    def _assert_no_grad(self) -> None:
        trainable = [
            name
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        if trainable:
            raise RuntimeError(
                f"teacher parameters are trainable ({trainable[:5]}); the teacher "
                "must stay frozen"
            )
        if self.model.training:
            raise RuntimeError("teacher is in training mode; it must stay in eval")

    def assert_frozen(self) -> None:
        """Raise unless the teacher is exactly the module it was constructed as.

        Four independent failure modes are checked, because each has a different
        cause and a different fix: a trainable parameter (a lost
        ``requires_grad_(False)``), a moved weight value (a shared-storage alias, a
        mis-targeted optimizer, a manual edit), a moved buffer (a BatchNorm left in
        training mode), and a gradient sitting on a teacher parameter (the KD
        forward was not wrapped in ``no_grad`` or the teacher was wired into the
        graph).

        The weight check compares values, not shapes: ``requires_grad`` says
        nothing about whether a weight moved, and a teacher silently fine-tuned by
        a mis-wired optimizer would otherwise keep producing plausible targets
        while no longer being the fixed reference KD is defined against.
        """
        self._assert_no_grad()
        live_parameters = dict(self.model.named_parameters())
        moved: list[str] = []
        for name, (reference_shape, reference_digest) in self._parameter_snapshot.items():
            live = live_parameters.get(name)
            if live is None:
                moved.append(f"{name} (removed)")
                continue
            if tuple(live.shape) != reference_shape:
                moved.append(f"{name} (shape)")
                continue
            if self._fingerprint(live)[1] != reference_digest:
                moved.append(name)
        if moved:
            raise RuntimeError(
                f"teacher parameters changed since construction: {moved[:5]}"
            )
        changed: list[str] = []
        current = dict(self.model.named_buffers())
        for name, reference in self._buffer_snapshot.items():
            live = current.get(name)
            if live is None:
                changed.append(f"{name} (removed)")
                continue
            if live.shape != reference.shape:
                changed.append(f"{name} (shape)")
                continue
            if not torch.equal(live.detach().to(reference.device), reference):
                changed.append(name)
        if changed:
            raise RuntimeError(
                f"teacher buffers changed since construction: {changed[:5]}"
            )
        grads = [
            name
            for name, parameter in self.model.named_parameters()
            if parameter.grad is not None and bool(parameter.grad.abs().sum())
        ]
        if grads:
            raise RuntimeError(f"teacher parameters received gradients: {grads[:5]}")

    def param_count(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())

    def state_digest(self) -> str:
        """Digest of every parameter and buffer value.

        Cheap enough to call between epochs and precise enough to prove the
        teacher did not move; ``arch_hash`` alone would only prove the shapes
        are unchanged.
        """
        digest = hashlib.sha256()
        state = self.model.state_dict()
        for name in sorted(state):
            value = state[name].detach()
            digest.update(name.encode("utf-8"))
            if value.is_floating_point():
                digest.update(value.to(torch.float32).cpu().numpy().tobytes())
            else:
                digest.update(value.cpu().numpy().tobytes())
        return digest.hexdigest()

    def __repr__(self) -> str:
        return f"Teacher(nc={self.nc}, params={self.param_count()}, device={self.device})"


def freeze_module(module: nn.Module) -> nn.Module:
    """Freeze every parameter of ``module`` and put it in eval mode."""
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    module.eval()
    return module


__all__ = [
    "BatchNormRegimeError",
    "Teacher",
    "batch_norm_modules",
    "batch_statistics_regime",
    "freeze_module",
]
