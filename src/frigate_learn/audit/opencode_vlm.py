"""opencode subagent reconciler for the audit pipeline.

Replaces the retired oMLX VLM server as the blind reader. Each question is
sent to an opencode subagent (``opencode --standalone run``) which sees the
same reconciler input image as the oMLX reader and must reply with the same
strict JSON verdict. The two-stage protocol, parsers, caches, decision
engine and stats are unchanged; only the transport changes.

The subagent is read-only: it receives the image and a prompt, returns one
JSON object, and never touches the repository. Its answer is parsed with the
same strict schema as the oMLX VLM's, so a missing field, wrong type or
malformed JSON is still a DROP.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .types import PresenceVerdict, VlmResult
from .vlm import (
    _AGREE_SYSTEM_PROMPT,
    _PRESENCE_SYSTEM_PROMPT,
    VlmResultError,
    VlmTransportError,
    parse_presence_result,
    parse_vlm_result,
)

_DEFAULT_AGENT = "general"
_DEFAULT_MODEL = "asxzy/mimo-v2.6-flash-free"


@dataclass
class OpencodeVlmSettings:
    """Transport settings for the opencode subagent VLM reader."""

    model: str = _DEFAULT_MODEL
    agent: str = _DEFAULT_AGENT
    timeout_seconds: float = 180.0
    cwd: str = ""


def _find_opencode() -> str:
    found = shutil.which("opencode")
    if found:
        return found
    raise VlmTransportError("opencode CLI not found on PATH")


def _prepare_image(image_path: str | Path, out_path: Path, max_size: int = 1024) -> None:
    """Downscale the reconciler input to the oMLX reader's 1024px convention."""
    from PIL import Image

    try:
        with Image.open(image_path) as img:
            image = img.convert("RGB")
    except OSError as exc:
        raise VlmTransportError(f"opencode VLM cannot read {image_path}: {exc}") from exc
    if max(image.size) > max_size:
        image.thumbnail((max_size, max_size), Image.LANCZOS)
    try:
        image.save(out_path, format="PNG")
    except OSError as exc:
        raise VlmTransportError(f"opencode VLM cannot prepare image: {exc}") from exc


@dataclass
class OpencodeVlmReconciler:
    """Blind reader backed by an opencode subagent instead of a VLM server."""

    settings: OpencodeVlmSettings
    vlm_key: str = ""

    def __post_init__(self) -> None:
        if not self.vlm_key:
            self.vlm_key = (
                f"opencode:{self.settings.model}:{self.settings.agent}"
            )

    def _ask(self, image_path: str | Path, text: str, system_prompt: str) -> dict[str, Any]:
        exe = _find_opencode()
        cwd = str(Path(self.settings.cwd)) if self.settings.cwd else None
        env = dict(os.environ)
        # A TMPDIR inherited from the calling agent session makes the child
        # reuse that session's usage/quota state (HTTP 429). Give each reader
        # call a clean temp directory instead.
        env.pop("TMPDIR", None)
        # OPENCODE_SESSION_ID is exported into every tool's environment, so a
        # reader started from inside an agent session handed that id to the
        # child and the child joined the *caller's* session instead of running
        # one of its own: the audit stalled while the nested agent reasoned
        # about the same crop. Each reader call is its own session.
        env.pop("OPENCODE_SESSION_ID", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory(prefix="frigate-learn-opencode-vlm-") as tmp:
            events = Path(tmp) / "events.jsonl"
            prepared = Path(tmp) / "vlm.png"
            _prepare_image(image_path, prepared)
            prompt = (
                system_prompt
                + "\n\nThe image (a camera crop with a green box) is attached to this message.\n"
                + text
                + "\nReturn ONLY the strict JSON object specified above."
            )
            cmd = [
                exe,
                "--standalone",
                "run",
                "--auto",
                "--format",
                "json",
                "--agent",
                self.settings.agent,
                "--model",
                self.settings.model,
                "--title",
                "audit-vlm",
                "--archived",
                "--file",
                str(prepared),
            ]
            try:
                with events.open("wb") as out:
                    completed = subprocess.run(
                        cmd + [prompt],
                        cwd=cwd,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=out,
                        stderr=subprocess.PIPE,
                        timeout=self.settings.timeout_seconds,
                        check=False,
                    )
            except subprocess.TimeoutExpired as exc:
                raise VlmTransportError(
                    f"opencode subagent timed out after {self.settings.timeout_seconds:.0f}s"
                ) from exc
            except OSError as exc:
                raise VlmTransportError(f"opencode subagent failed to start: {exc}") from exc
            try:
                lines = events.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                raise VlmTransportError(f"opencode subagent output unreadable: {exc}") from exc
            if completed.returncode != 0:
                for line in lines:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "error":
                        err = event.get("error") or {}
                        message = str(err.get("message") or "")
                        if err.get("status") == 429 or "quota" in message.lower():
                            raise VlmTransportError(f"opencode quota exhausted: {message}")
                stderr = (completed.stderr or b"").decode("utf-8", "replace")[-500:]
                raise VlmTransportError(
                    f"opencode subagent exited {completed.returncode}: {stderr}"
                )
            pieces: list[str] = []
            for line in lines:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") != "text":
                    continue
                part = event.get("part") or {}
                if part.get("text"):
                    pieces.append(str(part["text"]))
            if not pieces:
                raise VlmResultError("opencode subagent returned no text answer")
            return _extract_json("".join(pieces))

    def agree(self, image_path: str | Path, label: str) -> VlmResult:
        text = "Reported class of the object inside the green rectangle: " + str(label) + "."
        raw = self._ask(image_path, text, _AGREE_SYSTEM_PROMPT)
        result = parse_vlm_result(raw)
        return VlmResult(
            label_agrees=result.label_agrees,
            box_covers_object=result.box_covers_object,
            raw={"reader": "opencode", "model": self.settings.model, **result.raw},
        )

    def presence(self, image_path: str | Path) -> PresenceVerdict:
        raw = self._ask(image_path, "", _PRESENCE_SYSTEM_PROMPT)
        result = parse_presence_result(raw)
        return PresenceVerdict(
            object_present=result.object_present,
            raw={"reader": "opencode", "model": self.settings.model, **result.raw},
        )

    def close(self) -> None:
        return None


def _extract_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise VlmResultError(f"no JSON object found in subagent response: {text[:200]!r}")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise VlmResultError(f"opencode subagent JSON malformed: {exc}") from exc
    if not isinstance(parsed, dict):
        raise VlmResultError(f"expected JSON object, got {type(parsed).__name__}")
    return parsed


def build_reconciler(
    model: str,
    *,
    agent: str = _DEFAULT_AGENT,
    timeout_seconds: float = 180.0,
    cwd: str = "",
) -> OpencodeVlmReconciler:
    return OpencodeVlmReconciler(
        settings=OpencodeVlmSettings(
            model=model,
            agent=agent,
            timeout_seconds=timeout_seconds,
            cwd=cwd,
        )
    )


__all__ = [
    "OpencodeVlmReconciler",
    "OpencodeVlmSettings",
    "build_reconciler",
]
