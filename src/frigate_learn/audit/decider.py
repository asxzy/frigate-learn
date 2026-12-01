"""On-device decider-2b-vision reconciler for the audit pipeline.

Runs ``Mapika/decider-2b-vision`` locally (Apple Silicon MPS preferred, CPU
fallback) as the second auditor (the other is the SAM teacher). It answers
lettered options at fixed answer slots with no generation and returns
calibrated probabilities, implementing the same two-stage protocol as the
oMLX VLM reconciler:

* ``agree`` — stage 1: does the marked box contain an object of the reported
  class, and does it tightly cover it? (yes/no per question)
* ``presence`` — stage 2: is any object present in the box? (label-free,
  used only when the stage-1 auditors do not all agree)

The chosen answers are mapped onto the same strict verdict types the VLM
reconciler returns, so the decision engine, caches and stats pipeline apply
unchanged; only the reader changes.

Enabled through ``audit.models.decider.enabled`` (default off). While
disabled nothing in this module is imported by the runner, so no torch or
model download is triggered.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from .types import PresenceVerdict, VlmResult
from .vlm import VlmResultError, VlmTransportError

_CONTEXT = "You are auditing one object-detection crop from a security camera. Answer every question about the image."
_COVERS_QUESTION = "Does the marked rectangle in the image tightly cover the main object?"
_PRESENCE_QUESTION = "Is any object present inside the marked rectangle in the image?"
_YES_NO = ["yes", "no"]
_LOCK = threading.Lock()
_LOADED: dict[str, object] = {}


def _label_question(label: str) -> str:
    return "Does the marked rectangle in the image contain an object of class " + str(label) + "?"


def _pick(probs: list[float], options: list[str]) -> str:
    """Argmax over the slot probabilities; the option at that index wins."""
    idx = max(range(len(probs)), key=lambda i: probs[i])
    return options[idx]


@dataclass
class DeciderReconciler:
    """Local decider-2b-vision verifier implementing the reconciler protocol.

    ``max_side`` downscales the input image so its longest side is at most
    ``max_side`` pixels before the vision tower (the oMLX VLM reconciler
    applies the same convention at 1024).
    """

    model: str = "Mapika/decider-2b-vision"
    max_side: int = 1024
    device: str = "auto"
    vlm_key: str = ""

    def __post_init__(self) -> None:
        if not self.vlm_key:
            suffix = "" if self.device == "auto" else f":{self.device}"
            self.vlm_key = f"decider:{self.model}:{self.max_side}{suffix}"

    def _prepare(self, image_path: str | Path):
        """Load + downscale the input image; raises on unreadable input."""
        from PIL import Image

        try:
            with Image.open(image_path) as im:
                image = im.convert("RGB")
        except OSError as exc:
            raise VlmTransportError(f"decider cannot read {image_path}: {exc}") from exc
        if max(image.size) > self.max_side:
            image.thumbnail((self.max_side, self.max_side), Image.LANCZOS)
        return image

    def _run_questions(self, image_path: str | Path, questions) -> list[list[float]]:
        try:
            image = self._prepare(image_path)
        except VlmResultError:
            raise
        except Exception as exc:
            raise VlmTransportError(f"decider inference failed for {image_path}: {exc}") from exc
        try:
            if self.device == "auto":
                return _run(self.model, image, questions)
            return _run(self.model, image, questions, device=self.device)
        except VlmResultError:
            raise
        except Exception as exc:
            raise VlmTransportError(
                f"decider inference failed for {image_path}: {exc}"
            ) from exc

    def agree(self, image_path: str | Path, label: str) -> VlmResult:
        """Stage 1: does the box contain an object of ``label`` and cover it?

        Raises :class:`VlmTransportError` when the model or its input cannot
        run (retried as PENDING by the pipeline) and :class:`VlmResultError`
        on an unexpected output shape (treated as malformed/DROP).
        """
        probs = self._run_questions(
            image_path,
            [
                (_label_question(label), _YES_NO),
                (_COVERS_QUESTION, _YES_NO),
            ],
        )
        if len(probs) != 2:
            raise VlmResultError(f"decider returned {len(probs)} answer slots, expected 2")
        label_probs, covers_probs = probs
        if len(label_probs) != 2 or len(covers_probs) != 2:
            raise VlmResultError("decider answer widths do not match the question options")
        return VlmResult(
            label_agrees=_pick(label_probs, _YES_NO) == "yes",
            box_covers_object=_pick(covers_probs, _YES_NO) == "yes",
            raw={
                "model": self.model,
                "max_side": self.max_side,
                "label_agrees_prob": {o: round(p, 4) for o, p in zip(_YES_NO, label_probs)},
                "covers_prob": {o: round(p, 4) for o, p in zip(_YES_NO, covers_probs)},
            },
        )

    def labels_present(self, image_path: str | Path, labels) -> dict[str, float]:
        """Probability that each of ``labels`` is present, in one forward pass.

        The background miner needs this for every tile: judging emptiness one
        label at a time costs a full inference each (~1.3s on this box), while
        the decider can answer the whole label set in a single pass. Returns
        ``{label: p(yes)}``.
        """
        wanted = [str(label) for label in labels if label]
        if not wanted:
            return {}
        probs = self._run_questions(
            image_path, [(_label_question(label), _YES_NO) for label in wanted]
        )
        if len(probs) != len(wanted):
            raise VlmResultError(
                f"decider returned {len(probs)} answer slots, expected {len(wanted)}"
            )
        out: dict[str, float] = {}
        for label, row in zip(wanted, probs):
            if len(row) != 2:
                raise VlmResultError("decider answer widths do not match the question options")
            out[label] = float(row[_YES_NO.index("yes")])
        return out

    def unload(self) -> None:
        """Release this reconciler's model (see module ``unload``)."""
        unload(self.model, self.device)

    def presence(self, image_path: str | Path) -> PresenceVerdict:
        """Stage 2: is any object present in the box (label-free)?"""
        probs = self._run_questions(image_path, [(_PRESENCE_QUESTION, _YES_NO)])
        if len(probs) != 1:
            raise VlmResultError(f"decider returned {len(probs)} answer slots, expected 1")
        presence_probs = probs[0]
        if len(presence_probs) != 2:
            raise VlmResultError("decider answer widths do not match the question options")
        return PresenceVerdict(
            object_present=_pick(presence_probs, _YES_NO) == "yes",
            raw={
                "model": self.model,
                "max_side": self.max_side,
                "presence_prob": {o: round(p, 4) for o, p in zip(_YES_NO, presence_probs)},
            },
        )


def _run(model_repo: str, image, questions, device: str = "auto") -> list[list[float]]:
    """One forward pass for one image; returns slot probabilities."""
    import torch

    model = _get_model(model_repo, device)
    from decider.infer import Example, Q

    ex = Example(
        _CONTEXT,
        [Q(text, list(opts)) for text, opts in questions],
    )
    inp = model.prepare([(image, ex)])
    with torch.no_grad():
        logits = model.slot_logits(inp)
    probs = torch.softmax(logits.float(), -1)
    return [
        [round(float(x), 6) for x in row[: len(options)]]
        for row, (_text, options) in zip(probs, questions)
    ]


def _resolve_device(device: str):
    """Pick torch's device for the decider.

    ``auto`` means MPS when available, matching the historical behaviour. A
    caller forced here is not just an oddity: ``auto`` puts a 4GB torch model
    on the same unified memory as SAM 3 (MLX), and on a 16GB machine the two
    spend their time paging each other. Measured on one crop, SAM took 3.1s
    alone and 10-30s with the decider resident, while the decider itself went
    from 1.4s to 8-21s per question. ``cpu`` keeps the decider off the MLX
    memory without unloading either model.
    """
    import torch

    choice = (device or "auto").strip().lower()
    if choice in ("auto", ""):
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(choice)


def unload(model_repo: str, device: str = "auto") -> None:
    """Drop a loaded decider so SAM can have the memory back.

    The audit alternates phases: SAM prepares a batch, then the reader answers
    for it. Leaving the 4GB decider resident while SAM runs the next batch puts
    both models in 16GB of unified memory, which is the contention the phase
    split exists to avoid -- measured at ~11.5s/sample against 2.0s when only
    one is loaded. `_get_model` reloads on demand, so this costs a reload per
    batch and buys the model the whole machine while it runs.
    """
    key = f"{model_repo}|{device}"
    with _LOCK:
        _LOADED.pop(key, None)
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _get_model(model_repo: str, device: str = "auto"):
    """Load the vision decision model once per repo/device (thread-safe)."""
    key = f"{model_repo}|{device}"
    with _LOCK:
        cached = _LOADED.get(key)
        if cached is not None:
            return cached
        import torch
        from decider.vision import VisionDecisionModel

        try:
            model = VisionDecisionModel(model_repo, grad_ckpt=False)
            model.eval()
            model.to(_resolve_device(device))
            _LOADED[key] = model
            return model
        except Exception as exc:
            raise VlmTransportError(
                f"decider model load failed for {model_repo}: {exc}"
            ) from exc


__all__ = [
    "DeciderReconciler",
    "unload",
]