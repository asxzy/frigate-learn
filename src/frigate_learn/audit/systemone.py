"""oMLX SystemOne reconciler for the audit pipeline.

Answers the same two-stage protocol as the oMLX VLM reconciler, but through
the typed-decision endpoint ``POST /v1/systemone`` instead of a generative
chat completion:

* ``agree`` — stage 1: two ``noul`` (yes/no) questions, one for the reported
  class, one for box coverage. Their probabilities map onto the same
  ``VlmResult`` the VLM reader returns.
* ``presence`` — stage 2: one label-free ``noul`` question about any object.
* ``identify`` — optional ``choice`` question that names the main object,
  used to describe what a rejected crop actually shows.

A typed answer carries a probability for every option instead of generated
text, so no JSON parsing is involved and the decision engine, caches and
stats pipeline apply unchanged.
"""

from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .types import PresenceVerdict, VlmResult
from .vlm import VlmResultError, VlmTransportError

_DEFAULT_STATE = "One object-detection crop from a security camera."

_LABEL_QUESTION = "Does the marked rectangle contain an object of class {label}?"
_COVERS_QUESTION = (
    "Does the marked rectangle tightly cover the whole main object without "
    "mostly empty background?"
)
_PRESENCE_QUESTION = "Is any object present inside the marked rectangle?"


def _data_uri(image_path: str | Path) -> str:
    path = Path(image_path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise VlmTransportError(f"systemone cannot read {path}: {exc}") from exc
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return "data:" + mime + ";base64," + base64.b64encode(data).decode()


@dataclass
class SystemOneReconciler:
    """Typed-decision reconciler backed by ``POST /v1/systemone``."""

    base_url: str = "http://127.0.0.1:4001"
    model: str = "clef-oQ4e"
    api_key: str = ""
    timeout_seconds: float = 180.0
    max_retries: int = 2
    state: str = _DEFAULT_STATE
    vlm_key: str = ""
    options: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.vlm_key:
            self.vlm_key = f"systemone:{self.model}"

    def _post(self, questions: dict[str, Any], image_path: str | Path) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "state": self.state,
            "questions": questions,
            "images": [_data_uri(image_path)],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        root = self.base_url.rstrip("/")
        root = root.removesuffix("/v1")
        url = root + "/v1/systemone"
        last_err: Exception | None = None
        for _attempt in range(1 + max(self.max_retries, 0)):
            try:
                response = httpx.post(url, json=payload, headers=headers, timeout=self.timeout_seconds)
                response.raise_for_status()
                body = response.json()
                answers = body.get("answers")
                if not isinstance(answers, dict):
                    raise VlmResultError(f"systemone response missing answers: {body!r}"[:300])
                return answers
            except VlmResultError:
                raise
            except Exception as exc:
                last_err = exc
        raise VlmTransportError(
            f"systemone transport failed after {1 + max(self.max_retries, 0)} attempts: {last_err}"
        )

    @staticmethod
    def _noul(answers: dict[str, Any], key: str) -> float:
        answer = answers.get(key)
        if not isinstance(answer, dict) or not isinstance(answer.get("noul"), (int, float)):
            raise VlmResultError(f"systemone answer '{key}' carries no noul probability")
        return float(answer["noul"])

    def agree(self, image_path: str | Path, label: str) -> VlmResult:
        """Stage 1: does the box contain an object of ``label`` and cover it?"""
        answers = self._post(
            {
                "label_agrees": {
                    "type": "noul",
                    "instructions": _LABEL_QUESTION.format(label=label),
                },
                "box_covers_object": {"type": "noul", "instructions": _COVERS_QUESTION},
            },
            image_path,
        )
        label_noul = self._noul(answers, "label_agrees")
        covers_noul = self._noul(answers, "box_covers_object")
        return VlmResult(
            label_agrees=label_noul >= 0.5,
            box_covers_object=covers_noul >= 0.5,
            raw={
                "reader": "systemone",
                "model": self.model,
                "label_noul": round(label_noul, 4),
                "covers_noul": round(covers_noul, 4),
            },
        )

    def presence(self, image_path: str | Path) -> PresenceVerdict:
        """Stage 2 label-free check: is any object present in the box?"""
        answers = self._post(
            {"object_present": {"type": "noul", "instructions": _PRESENCE_QUESTION}},
            image_path,
        )
        present = self._noul(answers, "object_present")
        return PresenceVerdict(
            object_present=present >= 0.5,
            raw={"reader": "systemone", "model": self.model, "presence_noul": round(present, 4)},
        )

    def identify(self, image_path: str | Path, options: dict[str, str]) -> tuple[str, float, dict[str, float]]:
        """Name the main object among ``options`` (name -> description)."""
        if not options:
            raise VlmResultError("identify needs at least one option")
        answers = self._post(
            {
                "kind": {
                    "type": "choice",
                    "instructions": "What is the main object in this image?",
                    "criteria": options.copy(),
                }
            },
            image_path,
        )
        answer = answers.get("kind")
        if not isinstance(answer, dict) or not answer.get("choice"):
            raise VlmResultError("systemone identify answer carries no choice")
        probs = answer.get("probabilities") or {}
        return (
            str(answer["choice"]),
            float(answer.get("confidence") or 0.0),
            {str(k): float(v) for k, v in probs.items()},
        )

    def close(self) -> None:
        return None


@dataclass
class FallbackReconciler:
    """Ask a primary reader, and the oMLX VLM when its answer is undecided.

    ``mode='never'`` returns the primary verdict untouched; ``'band'`` consults
    the secondary reader only when a primary probability sits inside
    ``band_low``..``band_high`` (a typed answer that is not decisive);
    ``'always'`` consults it on every sample. Whenever the secondary reader
    answers, its verdict is the one returned and both readings are kept in
    ``raw`` so the audit row keeps the full evidence. A failing secondary
    reader degrades to the primary verdict instead of dropping the sample.
    """

    primary: Any
    secondary: Any
    mode: str = "band"
    band_low: float = 0.25
    band_high: float = 0.75

    @property
    def vlm_key(self) -> str:
        """Cache identity: which readers answered, and how they combine.

        Without this the audit files a wrapped verdict under the plain VLM's
        cache key and can replay one reader's answer for the other.
        """
        primary = getattr(self.primary, "vlm_key", "") or type(self.primary).__name__
        if self.mode == "never":
            return primary
        secondary = getattr(self.secondary, "vlm_key", "") or type(self.secondary).__name__
        return f"{primary}+{secondary}:{self.mode}"

    def _undecided(self, values: list[Any]) -> bool:
        for value in values:
            if isinstance(value, (int, float)) and self.band_low <= float(value) <= self.band_high:
                return True
        return False

    def _consult(self, values: list[Any]) -> bool:
        if self.mode == "always":
            return True
        if self.mode != "band":
            return False
        return self._undecided(values)

    def agree(self, image_path: str | Path, label: str) -> VlmResult:
        first = self.primary.agree(image_path, label)
        if not self._consult([first.raw.get("label_noul"), first.raw.get("covers_noul")]):
            return first
        try:
            second = self.secondary.agree(image_path, label)
        except Exception as exc:
            raw = dict(first.raw)
            raw["fallback_error"] = str(exc)[:200]
            return VlmResult(
                label_agrees=first.label_agrees,
                box_covers_object=first.box_covers_object,
                raw=raw,
            )
        return VlmResult(
            label_agrees=second.label_agrees,
            box_covers_object=second.box_covers_object,
            raw={"fallback": "vlm", "primary": first.raw, "secondary": second.raw},
        )

    def presence(self, image_path: str | Path) -> PresenceVerdict:
        first = self.primary.presence(image_path)
        if not self._consult([first.raw.get("presence_noul")]):
            return first
        try:
            second = self.secondary.presence(image_path)
        except Exception as exc:
            raw = dict(first.raw)
            raw["fallback_error"] = str(exc)[:200]
            return PresenceVerdict(object_present=first.object_present, raw=raw)
        return PresenceVerdict(
            object_present=second.object_present,
            raw={"fallback": "vlm", "primary": first.raw, "secondary": second.raw},
        )

    def identify(self, image_path: str | Path, options: dict[str, str]):
        if not hasattr(self.primary, "identify"):
            raise VlmResultError("primary reader cannot identify objects")
        return self.primary.identify(image_path, options)

    def close(self) -> None:
        for reader in (self.primary, self.secondary):
            close = getattr(reader, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


__all__ = ["FallbackReconciler", "SystemOneReconciler"]
