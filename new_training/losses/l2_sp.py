"""L2-SP: an anchor to the pre-trained parameter vector.

Definition
----------
For a parameter set ``theta`` and a reference ``theta_0`` (the *starting* point of
this run, i.e. the pre-trained checkpoint), the penalty is

    ``L2SP(theta) = (weight / 2) * sum_i ||theta_i - theta_0_i||^2``

summed over the selected parameters, with ``weight`` the configured coefficient.
The ``1/2`` makes the gradient exactly ``weight * (theta - theta_0)``, so the
weight reads directly as the strength of a spring pulling every parameter back
toward its pre-trained value.

L2-SP is *not* weight decay
---------------------------
Weight decay is ``(lambda/2) * ||theta||^2``: it pulls toward the **origin**, and
it applies to the parameters a run happens to have. L2-SP pulls toward **the
checkpoint the run started from**, which is a different point in parameter space
and — crucially — a different regularisation *intent*. Weight decay is a prior
that smaller weights generalise better; L2-SP is a prior that the pre-trained
solution is already good and a small dataset should not be allowed to wander far
from it. A model trained from scratch has no meaningful ``theta_0``, so L2-SP is
meaningless there while weight decay is not. The two are applied simultaneously
(weight decay by the optimizer, L2-SP by the loss) and are not substitutes.

Parameter selection
-------------------
Correspondence is **by name**, never by iteration order: ``zip(model.parameters(),
reference.parameters())`` silently pairs unrelated tensors when a single module is
inserted, and the loss would still be finite. The reference is captured once, at
construction, from the live module.

Selection rules, each configurable:

* **Buffers are excluded.** ``state_dict()`` mixes parameters and buffers;
  ``named_parameters()`` does not. BatchNorm running statistics are buffers and
  *should* move — that is how BN adapts to a new domain — so penalising them
  would fight the adaptation the run is trying to perform.
* **Frozen parameters are excluded by default** (``include_frozen=False``). A
  frozen parameter cannot move, so its contribution is a constant that only
  dilutes the reported value and adds a useless graph node. Set
  ``include_frozen=True`` to include it anyway; the penalty is then still
  mathematically correct, just not a function of anything trainable.
* **``requires_grad=False`` parameters are excluded** for the same reason.
* An optional ``include``/``exclude`` regex pair narrows the selection further,
  e.g. to protect only the backbone while letting the head move freely.

Memory strategy
---------------
Two options were measured on ``yolov8n`` (184 tensors, 3.16M elements, 12.6 MB
in fp32), 20 iterations each, on CPU:

===========================  ==============  ==========================
strategy                     time per call   extra memory
===========================  ==============  ==========================
per-parameter, ref on CPU    2.40 ms         one tensor at a time
per-parameter, ref on device 2.30 ms         12.6 MB resident on device
precomputed flat tensor      2.64 ms         12.6 MB, plus a concat copy
===========================  ==============  ==========================

The per-parameter path with the reference kept on CPU is the default
(``reference_device="cpu"``): it costs 4% more time than keeping the reference on
the accelerator and uses no device memory beyond the transient difference of one
tensor. On a device where 12.6 MB matters (a shared GPU with a large batch) that
trade is the right one, and the flat-tensor variant is strictly worse — it pays a
``cat`` per call and needs the whole reference resident anyway. Passing
``reference_device="device"`` selects the faster variant when memory allows.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import torch


class L2SPSelectionError(ValueError):
    """The reference and the live module cannot be matched by name."""


class L2SP:
    """Quadratic anchor to a reference parameter vector, matched by name."""

    name = "l2_sp"

    def __init__(
        self,
        model: Any,
        *,
        weight: float = 1e-4,
        reference: dict[str, torch.Tensor] | None = None,
        include_frozen: bool = False,
        include: str | None = None,
        exclude: str | None = None,
        reference_device: str = "cpu",
    ) -> None:
        if weight < 0:
            raise ValueError(f"l2_sp weight must be >= 0, got {weight!r}")
        if reference_device not in {"cpu", "device"}:
            raise ValueError(
                f"reference_device must be 'cpu' or 'device', got {reference_device!r}"
            )
        self.weight = float(weight)
        self.include_frozen = bool(include_frozen)
        self.reference_device = reference_device
        self._include = re.compile(include) if include else None
        self._exclude = re.compile(exclude) if exclude else None

        names = self._select(
            model, reference_names=list(reference) if reference is not None else None
        )
        if not names:
            raise L2SPSelectionError(
                "no parameters selected for L2-SP; check include/exclude and "
                "requires_grad"
            )
        live = dict(model.named_parameters())
        captured: dict[str, torch.Tensor] = {}
        for name in names:
            source = reference[name] if reference is not None else live[name].detach()
            if source.shape != live[name].shape:
                raise L2SPSelectionError(
                    f"reference parameter {name!r} has shape {tuple(source.shape)} "
                    f"but the live parameter has {tuple(live[name].shape)}"
                )
            tensor = source.detach().clone()
            if reference_device == "cpu":
                tensor = tensor.cpu()
            captured[name] = tensor
        self._reference = captured
        self.parameter_names = tuple(names)

    def _select(
        self, model: Any, reference_names: Iterable[str] | None
    ) -> list[str]:
        live = dict(model.named_parameters())
        if reference_names is not None:
            missing = sorted(set(reference_names) - set(live))
            if missing:
                raise L2SPSelectionError(
                    f"reference has parameters the model does not: {missing[:5]}"
                )
        selected: list[str] = []
        for name, parameter in live.items():
            if self._include is not None and not self._include.search(name):
                continue
            if self._exclude is not None and self._exclude.search(name):
                continue
            if not self.include_frozen and not parameter.requires_grad:
                continue
            selected.append(name)
        return selected

    @property
    def reference_names(self) -> tuple[str, ...]:
        return tuple(self._reference)

    def reference_tensor(self, name: str) -> torch.Tensor:
        return self._reference[name]

    def value(self, model: Any) -> torch.Tensor:
        """Return the scalar penalty for ``model``'s current parameters.

        Differentiable with respect to every selected parameter; the reference is
        a constant by construction.
        """
        live = dict(model.named_parameters())
        total: torch.Tensor | None = None
        for name in self.parameter_names:
            parameter = live.get(name)
            if parameter is None:
                raise L2SPSelectionError(
                    f"parameter {name!r} disappeared from the model since the "
                    f"L2-SP reference was captured"
                )
            reference = self._reference[name]
            if self.reference_device == "cpu":
                reference = reference.to(parameter.device, non_blocking=True)
            difference = parameter - reference
            term = difference.pow(2).sum()
            total = term if total is None else total + term
        assert total is not None
        return 0.5 * self.weight * total

    def __call__(self, ctx: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        student = getattr(ctx, "student", None)
        model = getattr(student, "model", student)
        if model is None:
            raise L2SPSelectionError(
                "L2-SP needs a model; LossContext.student is None"
            )
        penalty = self.value(model)
        return penalty, {"l2_sp": penalty.detach()}

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weight": self.weight,
            "parameters": len(self.parameter_names),
            "elements": int(
                sum(tensor.numel() for tensor in self._reference.values())
            ),
            "reference_device": self.reference_device,
            "include_frozen": self.include_frozen,
        }


__all__ = ["L2SP", "L2SPSelectionError"]
