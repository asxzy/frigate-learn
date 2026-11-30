"""Candidate model registry for the independent pipeline.

This is a re-implementation of ``frigate_learn.training.candidates`` rather than
an import of it (decision D-016): the candidate registry is *configuration data*
(name -> weights file), not training logic, but the independence rule forbids
importing anything under ``frigate_learn.training``. Duplicating a nine-entry
mapping is cheap; the risk is drift, so
``tests/new_training_v2/compatibility/test_candidate_parity.py`` asserts that
both registries agree entry-for-entry, exactly as the device resolver is pinned
to its legacy counterpart.

Resolution rules preserved from the legacy registry:

* a known candidate name resolves to its ultralytics model id (``yolov8n.pt``),
  which ultralytics downloads on first use;
* any other name ending in ``.pt``/``.onnx`` is treated as an explicit path and
  passed through untouched;
* anything else raises ``KeyError`` listing the available names, so a typo fails
  at configuration time rather than as a confusing download attempt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CANDIDATE_WEIGHTS: dict[str, str] = {
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
    "yolov8l": "yolov8l.pt",
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
    "yolo11m": "yolo11m.pt",
    "yolo11l": "yolo11l.pt",
    "yolov9t": "yolov9t.pt",
    "yolov9s": "yolov9s.pt",
}

PATH_SUFFIXES = (".pt", ".onnx")


@dataclass(frozen=True)
class Candidate:
    name: str
    weights: str

    @property
    def is_path(self) -> bool:
        return self.name not in CANDIDATE_WEIGHTS


def resolve(name: str) -> Candidate:
    """Resolve a candidate name or explicit weights path.

    Raises ``KeyError`` for an unknown bare name: silently treating a typo as a
    file path would turn a configuration error into a download failure much
    later in the run.
    """
    text = str(name)
    if text in CANDIDATE_WEIGHTS:
        return Candidate(text, CANDIDATE_WEIGHTS[text])
    if text.endswith(PATH_SUFFIXES):
        return Candidate(text, text)
    raise KeyError(
        f"unknown candidate {text!r}; available: {', '.join(sorted(CANDIDATE_WEIGHTS))} "
        f"(or pass an explicit .pt/.onnx path)"
    )


def weights_for(name: str) -> str:
    return resolve(name).weights


def weights_exist(candidate: Candidate) -> bool:
    return Path(candidate.weights).is_file()


def list_candidates() -> list[Candidate]:
    return [Candidate(name, weights) for name, weights in sorted(CANDIDATE_WEIGHTS.items())]


__all__ = [
    "CANDIDATE_WEIGHTS",
    "PATH_SUFFIXES",
    "Candidate",
    "list_candidates",
    "resolve",
    "weights_exist",
    "weights_for",
]
