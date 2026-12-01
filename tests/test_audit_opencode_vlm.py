"""opencode subagent VLM reader tests.

The transport is mocked at the subprocess boundary so the tests never run a
real opencode session. The reader must parse the JSON event stream exactly as
the oMLX reader parses a chat completion, and preserve the strict verdict
schema, cache key and error kinds.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from frigate_learn.audit.opencode_vlm import (
    OpencodeVlmReconciler,
    OpencodeVlmSettings,
    build_reconciler,
)
from frigate_learn.audit.vlm import VlmResultError, VlmTransportError


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "vlm.png"
    Image.new("RGB", (64, 48), (30, 120, 200)).save(path)
    return path


def _events(text: str, event_type: str = "text") -> bytes:
    line = json.dumps({
        "type": event_type,
        "sessionID": "ses_test",
        "part": {"type": "text", "text": text},
    })
    return (line + "\n").encode()


def _fake_run(text: str | bytes, code: int = 0, stderr: bytes = b""):
    payload = text.encode() if isinstance(text, str) else text

    def run(cmd, **kwargs):
        out = kwargs["stdout"]
        out.write(payload)
        return subprocess.CompletedProcess(cmd, code, stdout=b"", stderr=stderr)

    return run


def test_agree_parses_strict_verdict(tmp_path, monkeypatch):
    recon = build_reconciler("asxzy/model", agent="general")
    monkeypatch.setattr(
        "frigate_learn.audit.opencode_vlm.subprocess.run",
        _fake_run(_events('{"label_agrees": true, "box_covers_object": true}')),
    )
    result = recon.agree(_image(tmp_path), "person")
    assert result.label_agrees is True
    assert result.box_covers_object is True
    assert result.raw["reader"] == "opencode"
    assert result.raw["model"] == "asxzy/model"


def test_presence_parses_strict_verdict(tmp_path, monkeypatch):
    recon = build_reconciler("asxzy/model")
    monkeypatch.setattr(
        "frigate_learn.audit.opencode_vlm.subprocess.run",
        _fake_run(_events('{"object_present": false}')),
    )
    result = recon.presence(_image(tmp_path))
    assert result.object_present is False
    assert result.raw["reader"] == "opencode"


def test_agree_prompt_is_blind_and_names_label(tmp_path, monkeypatch):
    seen = {}

    def run(cmd, **kwargs):
        seen["prompt"] = cmd[-1]
        seen["cmd"] = cmd
        seen["file_exists"] = Path(cmd[cmd.index("--file") + 1]).is_file()
        out = kwargs["stdout"]
        out.write(_events('{"label_agrees": true, "box_covers_object": true}'))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("frigate_learn.audit.opencode_vlm.subprocess.run", run)
    recon = build_reconciler("asxzy/model", agent="general")
    recon.agree(_image(tmp_path), "motorcycle")
    prompt = seen["prompt"]
    assert "motorcycle" in prompt
    assert "label_agrees" in prompt and "box_covers_object" in prompt
    assert "Allowed labels" not in prompt
    assert "attached" in prompt
    assert "--file" in seen["cmd"]
    assert "--agent" in seen["cmd"] and "general" in seen["cmd"]
    assert "--model" in seen["cmd"] and "asxzy/model" in seen["cmd"]
    assert "--standalone" in seen["cmd"] and "--format" in seen["cmd"]
    assert "--archived" in seen["cmd"]
    assert "--session" not in seen["cmd"] and "--continue" not in seen["cmd"]
    assert "-s" not in seen["cmd"]
    assert seen["file_exists"] is True


def test_each_question_uses_a_fresh_session(tmp_path, monkeypatch):
    commands = []

    def run(cmd, **kwargs):
        commands.append(list(cmd))
        kwargs["stdout"].write(_events('{"label_agrees": true, "box_covers_object": true}'))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("frigate_learn.audit.opencode_vlm.subprocess.run", run)
    recon = build_reconciler("asxzy/model")
    recon.agree(_image(tmp_path), "person")
    recon.agree(_image(tmp_path), "car")
    assert len(commands) == 2
    for cmd in commands:
        assert "--session" not in cmd and "-s" not in cmd
        assert "--archived" in cmd


def test_default_model_is_vision_capable():
    from frigate_learn.audit.opencode_vlm import _DEFAULT_MODEL

    settings = OpencodeVlmSettings()
    assert settings.model == _DEFAULT_MODEL
    assert settings.model.startswith("asxzy/")


def test_prepare_image_downscales(tmp_path):
    from frigate_learn.audit.opencode_vlm import _prepare_image

    src = tmp_path / "big.png"
    Image.new("RGB", (2000, 1000), (10, 20, 30)).save(src)
    out = tmp_path / "small.png"
    _prepare_image(src, out, max_size=1024)
    with Image.open(out) as im:
        assert max(im.size) <= 1024


def test_prepare_image_rejects_unreadable(tmp_path):
    from frigate_learn.audit.opencode_vlm import _prepare_image

    with pytest.raises(VlmTransportError, match="cannot read"):
        _prepare_image(tmp_path / "missing.png", tmp_path / "out.png")


def test_presence_prompt_is_label_free(tmp_path, monkeypatch):
    seen = {}

    def run(cmd, **kwargs):
        seen["prompt"] = cmd[-1]
        kwargs["stdout"].write(_events('{"object_present": true}'))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("frigate_learn.audit.opencode_vlm.subprocess.run", run)
    build_reconciler("asxzy/model").presence(_image(tmp_path))
    prompt = seen["prompt"]
    assert "object_present" in prompt
    assert "Reported class" not in prompt and "motorcycle" not in prompt


def test_fenced_json_extracted(tmp_path, monkeypatch):
    text = '```json\n{"label_agrees": false, "box_covers_object": true}\n```'
    monkeypatch.setattr(
        "frigate_learn.audit.opencode_vlm.subprocess.run",
        _fake_run(_events(text)),
    )
    result = build_reconciler("asxzy/model").agree(_image(tmp_path), "person")
    assert result.label_agrees is False


def test_malformed_verdict_is_result_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "frigate_learn.audit.opencode_vlm.subprocess.run",
        _fake_run(_events('{"label_agrees": true}')),
    )
    with pytest.raises(VlmResultError, match="missing required fields"):
        build_reconciler("asxzy/model").agree(_image(tmp_path), "person")


def test_no_text_answer_is_result_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "frigate_learn.audit.opencode_vlm.subprocess.run",
        _fake_run(_events("thinking", event_type="step_start")),
    )
    with pytest.raises(VlmResultError, match="no text answer"):
        build_reconciler("asxzy/model").agree(_image(tmp_path), "person")


def test_nonzero_exit_is_transport_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "frigate_learn.audit.opencode_vlm.subprocess.run",
        _fake_run(b"", code=1, stderr=b"boom"),
    )
    with pytest.raises(VlmTransportError, match="exited 1"):
        build_reconciler("asxzy/model").agree(_image(tmp_path), "person")


def test_child_env_drops_inherited_tmpdir(tmp_path, monkeypatch):
    seen = {}

    def run(cmd, **kwargs):
        seen["env"] = kwargs["env"]
        kwargs["stdout"].write(_events('{"label_agrees": true, "box_covers_object": true}'))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setenv("TMPDIR", "/agent/session/quota-state")
    monkeypatch.setattr("frigate_learn.audit.opencode_vlm.subprocess.run", run)
    build_reconciler("asxzy/model").agree(_image(tmp_path), "person")
    assert "TMPDIR" not in seen["env"]


def test_quota_exhausted_reports_quota(tmp_path, monkeypatch):
    quota = json.dumps({
        "type": "error",
        "error": {"type": "provider.quota", "status": 429,
                  "message": "Free usage limit reached"},
    })
    monkeypatch.setattr(
        "frigate_learn.audit.opencode_vlm.subprocess.run",
        _fake_run((quota + "\n").encode(), code=1),
    )
    with pytest.raises(VlmTransportError, match="quota exhausted"):
        build_reconciler("asxzy/model").agree(_image(tmp_path), "person")


def test_timeout_is_transport_error(tmp_path, monkeypatch):
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="opencode", timeout=1)

    monkeypatch.setattr("frigate_learn.audit.opencode_vlm.subprocess.run", run)
    with pytest.raises(VlmTransportError, match="timed out"):
        build_reconciler("asxzy/model").agree(_image(tmp_path), "person")


def test_vlm_key_includes_model_and_agent():
    recon = OpencodeVlmReconciler(
        settings=OpencodeVlmSettings(model="asxzy/x", agent="scout")
    )
    assert "asxzy/x" in recon.vlm_key
    assert "scout" in recon.vlm_key


def test_child_env_drops_the_calling_session_id(tmp_path, monkeypatch):
    """The reader must not attach to the session that spawned it.

    `OPENCODE_SESSION_ID` is exported into every tool's environment, so a reader
    invoked from inside an agent session handed that id to the child. The child
    then joined the *caller's* session instead of starting fresh, and the audit
    sat there while the nested agent reasoned about the same crop -- the events
    file it streamed showed the parent session's own tool calls. It never
    finished, and nothing in the audit log said why.
    """
    seen = {}

    def run(cmd, **kwargs):
        seen["env"] = kwargs["env"]
        kwargs["stdout"].write(_events('{"label_agrees": true, "box_covers_object": true}'))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setenv("OPENCODE_SESSION_ID", "ses_parent_agent_session")
    monkeypatch.setattr("frigate_learn.audit.opencode_vlm.subprocess.run", run)
    build_reconciler("asxzy/model").agree(_image(tmp_path), "person")
    assert "OPENCODE_SESSION_ID" not in seen["env"]
