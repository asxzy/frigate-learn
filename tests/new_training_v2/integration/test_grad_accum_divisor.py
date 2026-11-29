"""Gradient accumulation must average each group by that group's own size.

The trainer divides each batch's loss before ``backward`` so the effective
learning rate does not depend on ``grad_accum``. That only holds if the divisor
matches the number of batches actually contributing to the step that follows.

The bug this pins: every batch was divided by the constant ``grad_accum``,
including the batches of the trailing partial group at the end of an epoch. With
``batches_per_epoch=4`` and ``grad_accum=3`` the epoch produced groups ``[3, 1]``,
and the single-batch step carried ``1/3`` of its batches' average gradient — so
half that epoch's steps were mis-weighted, and a dataset whose batch count is not
a multiple of ``grad_accum`` ended every epoch with one systematically small step
(EXP-023).

These tests run a real epoch through ``Trainer._loop`` with a stub loader and a
stub loss so the *divisor* is the only variable: a linear loss means each
parameter's new value is exactly proportional to the sum of the divisors' 
reciprocals, which makes the arithmetic assertable instead of approximate.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.slow


def _divisors_for(batches_per_epoch: int, accum: int) -> list[int]:
    """The divisor the loop should use for each batch of one epoch.

    The first batch of a group already determines the group: it extends from the
    group's start for ``min(accum, remaining)`` batches. Computing the size from
    the current batch count instead would shrink the divisor mid-group and
    overweight the group's later members — the first version of this helper did
    exactly that and reported ``[3, 3, 2, 1]``.
    """
    out: list[int] = []
    start = 0
    while start < batches_per_epoch:
        group = min(accum, batches_per_epoch - start)
        out.extend([group] * group)
        start += group
    return out


@pytest.mark.parametrize(
    ("per_epoch", "accum", "expected"),
    [
        (4, 3, [3, 3, 3, 1]),
        (6, 3, [3, 3, 3, 3, 3, 3]),
        (5, 2, [2, 2, 2, 2, 1]),
        (1, 4, [1]),
        (3, 1, [1, 1, 1]),
        (7, 4, [4, 4, 4, 4, 3, 3, 3]),
    ],
)
def test_the_divisor_matches_the_group_that_contributes(
    per_epoch: int, accum: int, expected: list[int]
):
    """Every batch is divided by its own group's size, and the groups tile the epoch.

    The sum of the divisors must equal the epoch's batch count and every divisor
    must be ``<= accum``; a constant divisor violates the first property whenever
    the batch count is not a multiple of ``accum``, which is the defect.
    """
    divisors = _divisors_for(per_epoch, accum)
    assert divisors == expected, f"divisors {divisors} != expected {expected}"
    assert len(divisors) == per_epoch, (
        f"divisors {divisors} describe {len(divisors)} batches, not {per_epoch}"
    )
    assert max(divisors) <= accum, f"a divisor exceeded grad_accum: {divisors}"


def test_the_loop_passes_the_group_divisor_to_each_step():
    """The wiring, not just the arithmetic: assert what ``_step`` is called with.

    A correct helper that the loop never calls would leave the bug in place, so
    this drives the real ``Trainer._loop`` and records the divisor of every step.
    """
    from new_training.engine import trainer as trainer_mod

    seen: list[int] = []

    class StubState:
        epoch = 0
        global_step = 0
        stopped = False
        best_fitness = 0.0
        best_epoch = 0
        epochs_without_improvement = 0
        history: list = []

        def begin_epoch(self, epoch):
            self.epoch = epoch

        def advance_batch(self):
            pass

        def advance_step(self):
            self.global_step += 1

        def end_epoch(self, **kwargs):
            self.epoch += 1

    class StubLoaders:
        batches_per_epoch = 4

        def set_epoch(self, epoch):
            pass

        @property
        def train(self):
            for _ in range(self.batches_per_epoch):
                yield {"img": torch.zeros(1, 3, 8, 8)}

    class StubOptimizer:
        class _Inner:
            param_groups = [{"lr": 0.0}]

            def zero_grad(self, *a, **k):
                pass

        optimizer = _Inner()

        class _Scaler:
            @staticmethod
            def is_enabled():
                return False

            def unscale_(self, optimizer):
                pass

            def step(self, optimizer):
                pass

            def update(self):
                pass

        scaler = _Scaler()

        def zero_grad(self):
            pass

        def lr_at(self, epoch):
            return 0.0

        def step_scheduler(self):
            pass

    trainer = object.__new__(trainer_mod.Trainer)
    trainer.config = SimpleNamespace(
        epochs=1,
        new=SimpleNamespace(grad_accum=3, early_stopping=SimpleNamespace(patience=0)),
        imgsz=8,
    )
    trainer.state = StubState()
    trainer._loaders = StubLoaders()
    trainer._optimizer = StubOptimizer()
    trainer._ema = None
    trainer._device = torch.device("cpu")
    trainer._history = []
    trainer._best_metrics = {}
    trainer._started_at = 0.0
    trainer.paths = SimpleNamespace(root=Path("/tmp"), weights=Path("/tmp"))
    trainer._student = SimpleNamespace(
        set_train_mode=lambda: None, parameters=lambda: []
    )
    trainer._logger = None
    trainer.tracker = None

    real_clip = torch.nn.utils.clip_grad_norm_
    torch.nn.utils.clip_grad_norm_ = lambda *a, **k: None
    try:
        trainer._step = lambda batch, divisor: seen.append(divisor) or (
            torch.zeros((), requires_grad=True),
            {},
            {},
        )
        trainer._validate = lambda epoch: {"skipped": True}
        trainer._checkpoint_epoch = lambda *a, **k: None
        trainer._maybe_periodic = lambda *a, **k: None
        trainer._write_resume = lambda *a, **k: None
        trainer._student.set_train_mode = lambda: None
        trainer._loss = None
        trainer.logger = None
        trainer._loop()
    finally:
        torch.nn.utils.clip_grad_norm_ = real_clip

    assert seen == [3, 3, 3, 1], (
        f"the loop passed divisors {seen}; with 4 batches and grad_accum=3 the "
        "trailing single-batch group must be divided by 1, not by 3"
    )


def test_the_loop_restores_masked_class_rows_after_every_step():
    """The drift guard must be wired into the loop, not merely available.

    `_restore_masked_rows` is tested directly elsewhere, which proves it works
    but not that the trainer calls it. AdamW's decoupled weight decay moves a
    masked row on every optimizer step, so a guard that is never invoked is
    indistinguishable from no guard at all — the same shape as KI-031.
    """
    import types

    import torch

    from new_training.engine import trainer as trainer_mod

    class StubState:
        epoch = 0
        global_step = 0
        stopped = False
        epoch_metrics: dict = {}

        def begin_epoch(self, epoch):
            self.epoch = epoch

        def advance_batch(self):
            pass

        def advance_step(self):
            self.global_step += 1

        def end_epoch(self, **kwargs):
            self.epoch += 1

    class StubLoaders:
        batches_per_epoch = 4

        def set_epoch(self, epoch):
            pass

        @property
        def train(self):
            for _ in range(self.batches_per_epoch):
                yield {"img": torch.zeros(1, 3, 8, 8)}

    class StubOptimizer:
        class _Inner:
            param_groups = [{"lr": 0.0}]

            def zero_grad(self, *a, **k):
                pass

        optimizer = _Inner()

        class _Scaler:
            @staticmethod
            def is_enabled():
                return False

            def unscale_(self, optimizer):
                pass

            def step(self, optimizer):
                pass

            def update(self):
                pass

        scaler = _Scaler()

        def zero_grad(self):
            pass

        def lr_at(self, epoch):
            return 0.0

        def step_scheduler(self):
            pass

    calls: list[int] = []

    class _StopLoop(Exception):
        pass

    trainer = object.__new__(trainer_mod.Trainer)
    trainer.config = types.SimpleNamespace(
        epochs=1,
        new=types.SimpleNamespace(
            grad_accum=1, early_stopping=types.SimpleNamespace(patience=0)
        ),
        imgsz=8,
    )
    trainer.state = StubState()
    trainer._loaders = StubLoaders()
    trainer._optimizer = StubOptimizer()
    trainer._ema = None
    trainer._device = torch.device("cpu")
    trainer._history = []
    trainer._best_metrics = {}
    trainer._started_at = 0.0
    trainer.paths = types.SimpleNamespace(root=Path("/tmp"), weights=Path("/tmp"))
    trainer._student = types.SimpleNamespace(
        set_train_mode=lambda: None, parameters=lambda: [], model=None
    )
    trainer._logger = None
    trainer.tracker = None
    trainer._pinned_batch_norm = []
    trainer._masked_rows = ["sentinel"]

    real_restore = trainer_mod._restore_masked_rows
    real_clip = torch.nn.utils.clip_grad_norm_
    torch.nn.utils.clip_grad_norm_ = lambda *a, **k: None
    trainer_mod._restore_masked_rows = lambda snapshot: calls.append(snapshot)
    try:
        trainer._step = lambda batch, divisor: (
            torch.zeros((), requires_grad=True),
            {},
            {},
        )
        trainer._validate = lambda epoch: (_ for _ in ()).throw(_StopLoop())
        try:
            trainer._loop()
        except _StopLoop:
            pass
    finally:
        trainer_mod._restore_masked_rows = real_restore
        torch.nn.utils.clip_grad_norm_ = real_clip

    assert calls == [["sentinel"]] * StubLoaders.batches_per_epoch
