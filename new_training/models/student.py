"""Thin student wrapper exposing raw detection-head outputs.

The wrapper exists so the trainer and every loss term can talk about "raw head
outputs" without knowing how a particular Ultralytics build produces them. The
two build-dependent facts it hides were both probed on 8.4.220:

* In training mode ``DetectionModel.forward`` returns the raw dict
  ``{"boxes": (B, 4*reg_max, A), "scores": (B, nc, A), "feats": [...]}``.
* In eval mode it returns ``(predictions, raw_dict)``, and ``raw_dict`` is the
  *same* structure. Nothing here relies on that second form — the teacher has its
  own mechanism — but :meth:`Student.raw_forward` accepts it defensively.
"""

from __future__ import annotations

from typing import Any, Mapping

RAW_KEYS = ("boxes", "scores", "feats")


class Student:
    """A trainable detector plus the metadata the loss terms need."""

    def __init__(
        self, model: Any, *, nc: int, names: Mapping[int, str] | None = None
    ) -> None:
        self.model = model
        self.nc = int(nc)
        self.names = (
            {int(key): str(value) for key, value in names.items()}
            if names is not None
            else {index: str(index) for index in range(self.nc)}
        )

    @property
    def device(self) -> Any:
        return next(self.model.parameters()).device

    def parameters(self):
        return self.model.parameters()

    def named_parameters(self):
        return self.model.named_parameters()

    def set_train_mode(self) -> "Student":
        self.model.train()
        return self

    def set_eval_mode(self) -> "Student":
        self.model.eval()
        return self

    def raw_forward(self, images: Any) -> dict[str, Any]:
        """Return the raw head dict for ``images`` in whatever mode the model is in."""
        output = self.model(images)
        return extract_raw(output)

    def __call__(self, images: Any) -> dict[str, Any]:
        return self.raw_forward(images)

    def __repr__(self) -> str:
        return f"Student(nc={self.nc}, device={self.device})"


def extract_raw(output: Any) -> dict[str, Any]:
    """Normalise a detector output to the raw head dict.

    Handles the three shapes this pipeline can see: the training-mode dict, the
    eval-mode ``(predictions, raw_dict)`` tuple, and the end-to-end head's
    ``{"one2many": {...}, "one2one": {...}}`` nesting. The ``one2many`` branch is
    the one the native loss and every distillation term are defined on, so it is
    the branch that is returned.
    """
    if isinstance(output, tuple):
        if len(output) < 2:
            raise TypeError(
                f"expected (predictions, raw_dict) from an eval-mode forward, got a "
                f"{len(output)}-tuple"
            )
        output = output[1]
    if not isinstance(output, Mapping):
        raise TypeError(
            f"expected a raw detection dict, got {type(output).__name__}; the model "
            f"is probably in export or fused-inference mode"
        )
    if "one2many" in output:
        output = output["one2many"]
    missing = [key for key in RAW_KEYS if key not in output]
    if missing:
        raise KeyError(
            f"raw detection dict is missing {missing}; present keys: {sorted(output)}"
        )
    return dict(output)


__all__ = ["RAW_KEYS", "Student", "extract_raw"]
