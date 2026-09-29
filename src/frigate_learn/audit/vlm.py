"""VLM visual inspection module.

Uses an oMLX-hosted VLM (OpenAI-compatible chat completions API) as one of
the two independent auditors of each Frigate crop (the other is the SAM
teacher). The reader answers *verification* questions, never free-form
label identification:

Stage 1 (agree): the crop is shown with the Frigate box drawn on it and the
  question names the Frigate label: does the box contain an object of that
  class and does it tightly cover it? The strict verdict is:

  VLM stage-1 schema (strict):
    {
      "label_agrees": bool,
      "box_covers_object": bool
    }

Stage 2 (presence): asked only when the stage-1 auditors do not all agree.
  No label is named; the reader only says whether any object is present:

  VLM stage-2 schema (strict):
    {
      "object_present": bool
    }

Any missing field, wrong type, or malformed JSON => DROP (rejected). The
decision engine combines the SAM and VLM readings — never the model.
Naming the label in stage 1 is deliberate: the guard against a lazy
reader is that a KEEP now requires *two* independent agreements (SAM
grounding + VLM) and an empty crop still fails the label-free stage 2.
"""

from __future__ import annotations

import base64
import io
import json
import queue as _queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
from PIL import Image

from .types import PresenceVerdict, VlmResult

VLM_REQUIRED_KEYS = frozenset({
    "label_agrees",
    "box_covers_object",
})

PRESENCE_REQUIRED_KEYS = frozenset({"object_present"})


class VlmResultError(Exception):
    """The VLM returned a response that cannot be parsed as a valid schema."""


class VlmTransportError(VlmResultError):
    """The VLM *service* failed (network/HTTP); the sample must be retried."""


_AGREE_SYSTEM_PROMPT = """You are a strict, unbiased visual inspection assistant.
You are auditing one object-detection crop from a camera.
The image shows the crop with a single GREEN rectangle marking the detector's box.

The detector claims the box contains one object of a reported class.

Answer TWO questions about this crop:
  label_agrees: Does the green rectangle contain an object of the reported class?
      true = the box contains an object of exactly that class.
      false = the box contains a different kind of object, or no object.
  box_covers_object: Does the green rectangle tightly cover the object?
      true = the whole object is inside the box and the box is not mostly
             empty background.
      false = the box is misplaced, mostly empty, or truncates the object.

Return ONLY a JSON object with exactly these two keys:
{"label_agrees": bool, "box_covers_object": bool}
No explanation, no markdown, no extra text.
"""

_PRESENCE_SYSTEM_PROMPT = """You are a strict, unbiased visual inspection assistant.
You are auditing one object-detection crop from a camera.
The image shows the crop with a single GREEN rectangle marking the detector's box.

Answer ONE question about this crop:
  object_present: Is ANY object present inside the green rectangle?
      true = at least one real object (person, animal, vehicle, item, ...)
             is inside the box.
      false = the box contains only background, shadow, or noise.

Return ONLY a JSON object with exactly one key:
{"object_present": bool}
No explanation, no markdown, no extra text.
"""


@dataclass
class OmlixReconcilerSettings:
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.0
    timeout_seconds: float = 180.0
    max_retries: int = 2
    json_mode: bool = True


class VisualReconciler(Protocol):
    """Minimal interface for the blind-reader inspection step."""

    vlm_key: str

    def agree(self, image_path: str | Path, label: str) -> VlmResult:
        """Stage 1: does the box contain an object of ``label`` (and cover it)?"""
        ...

    def presence(self, image_path: str | Path) -> PresenceVerdict:
        """Stage 2: is any object present in the box (label-free)?"""
        ...


def _image_to_data_url(image_path: str | Path, max_size: int = 1024) -> str:
    """Encode a crop as a base64 JPEG data URL for the VLM request."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def parse_vlm_result(raw: dict[str, Any]) -> VlmResult:
    """Strict stage-1 parser: both fields must be present with right types.

    ``label_agrees`` and ``box_covers_object`` must be bool. Raises
    :class:`VlmResultError` on any missing field, wrong type, or malformed
    structure. Nothing is inferred.
    """
    if not isinstance(raw, dict):
        raise VlmResultError(f"expected JSON object, got {type(raw).__name__}")
    missing = VLM_REQUIRED_KEYS - raw.keys()
    if missing:
        raise VlmResultError(f"missing required fields: {sorted(missing)}")
    agrees = raw["label_agrees"]
    if not isinstance(agrees, bool):
        raise VlmResultError(
            f"field 'label_agrees' must be bool, got {type(agrees).__name__}"
        )
    covers = raw["box_covers_object"]
    if not isinstance(covers, bool):
        raise VlmResultError(
            f"field 'box_covers_object' must be bool, got {type(covers).__name__}"
        )
    return VlmResult(
        label_agrees=agrees,
        box_covers_object=covers,
        raw=raw,
    )


def parse_presence_result(raw: dict[str, Any]) -> PresenceVerdict:
    """Strict stage-2 parser: ``object_present`` must be a bool."""
    if not isinstance(raw, dict):
        raise VlmResultError(f"expected JSON object, got {type(raw).__name__}")
    missing = PRESENCE_REQUIRED_KEYS - raw.keys()
    if missing:
        raise VlmResultError(f"missing required fields: {sorted(missing)}")
    present = raw["object_present"]
    if not isinstance(present, bool):
        raise VlmResultError(
            f"field 'object_present' must be bool, got {type(present).__name__}"
        )
    return PresenceVerdict(object_present=present, raw=raw)


def _extract_json_from_response(text: str) -> dict[str, Any]:
    """Best-effort extraction of a JSON object from wrapped model text.

    Finds the first ``{`` and the last ``}`` and parses that slice; anything
    the model wrapped around the JSON (prose, fences) is ignored.
    """
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise VlmResultError(f"no JSON object found in response: {text[:200]!r}")


@dataclass
class OmlixReconciler:
    """oMLX-backed VLM reconciler (OpenAI-compatible /v1/chat/completions).

    Talks to a local oMLX server. The image is sent as a base64 JPEG data URL
    in the user message. JSON mode is requested when supported; when the server
    does not honour response_format, the parser falls back to plain text.

    Every attempt runs on a daemon worker thread against a fresh client and
    the caller's thread waits on the result with a hard wall-clock deadline.
    A stalled server can therefore never hang the pipeline: the timeout path
    hands the client to a daemon close (never awaited) and retries/aborts.
    """

    settings: OmlixReconcilerSettings
    vlm_key: str = ""
    _client: httpx.Client | None = None

    def __post_init__(self) -> None:
        if not self.vlm_key:
            self.vlm_key = (
                f"omlx:{self.settings.base_url}:{self.settings.model}:"
                f"{self.settings.temperature}:{self.settings.json_mode}"
            )

    def _headers(self) -> dict[str, str]:
        h: dict[str, str] = {"Content-Type": "application/json"}
        if self.settings.api_key:
            h["Authorization"] = f"Bearer {self.settings.api_key}"
        return h

    def _new_client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.settings.base_url,
            headers=self._headers(),
            timeout=httpx.Timeout(self.settings.timeout_seconds, connect=10.0),
        )

    def _post_attempt(
        self, client: httpx.Client, payload: dict[str, Any], q: "_queue.Queue"
    ) -> None:
        try:
            q.put(("ok", client.post("/chat/completions", json=payload)))
        except Exception as exc:
            q.put(("err", exc))

    def _request(
        self,
        image_path: str | Path,
        text: str,
        system_prompt: str,
    ) -> dict[str, Any]:
        """One reader question against the endpoint; returns the parsed JSON.

        Raises :class:`VlmTransportError` when the service fails after
        retries, and :class:`VlmResultError` for a malformed payload.
        """
        data_url = _image_to_data_url(image_path)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]},
        ]
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
        }
        if self.settings.json_mode:
            payload["response_format"] = {"type": "json_object"}
        last_err: Exception | None = None
        for _attempt in range(1 + self.settings.max_retries):
            client = self._new_client()
            q: "_queue.Queue" = _queue.Queue(maxsize=1)
            threading.Thread(
                target=self._post_attempt,
                args=(client, payload, q),
                daemon=True,
            ).start()
            try:
                kind, item = q.get(timeout=self.settings.timeout_seconds)
            except _queue.Empty:
                last_err = VlmTransportError(
                    f"VLM timed out after {self.settings.timeout_seconds:.0f}s"
                )
                threading.Thread(target=client.close, daemon=True).start()
                continue
            if kind == "err":
                last_err = item
                client.close()
                continue
            resp = item
            try:
                resp.raise_for_status()
                body = resp.json()
                text = body["choices"][0]["message"]["content"]
                return _extract_json_from_response(text)
            except httpx.HTTPError as exc:
                last_err = exc
                continue
            except (KeyError, IndexError, json.JSONDecodeError, VlmResultError) as exc:
                raise VlmResultError(f"VLM response malformed: {exc}") from exc
            finally:
                client.close()
        raise VlmTransportError(
            f"VLM transport failed after {1 + self.settings.max_retries} attempts: {last_err}"
        )

    def agree(
        self,
        image_path: str | Path,
        label: str,
    ) -> VlmResult:
        """Stage-1 verification: does the box contain an object of ``label``?"""
        text = "Reported class of the object inside the green rectangle: " + str(label) + "."
        return parse_vlm_result(self._request(image_path, text, _AGREE_SYSTEM_PROMPT))

    def presence(self, image_path: str | Path) -> PresenceVerdict:
        """Stage-2 label-free check: is any object present in the box?"""
        return parse_presence_result(self._request(image_path, "", _PRESENCE_SYSTEM_PROMPT))

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None


def build_reconciler(
    base_url: str,
    model: str,
    *,
    api_key: str = "",
    temperature: float = 0.0,
    timeout_seconds: float = 180.0,
    max_retries: int = 2,
    json_mode: bool = True,
) -> OmlixReconciler:
    settings = OmlixReconcilerSettings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        json_mode=json_mode,
    )
    return OmlixReconciler(settings=settings)


__all__ = [
    "OmlixReconciler",
    "VisualReconciler",
    "VlmResultError",
    "VlmTransportError",
    "build_reconciler",
    "parse_presence_result",
    "parse_vlm_result",
]