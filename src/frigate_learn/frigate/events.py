"""Frigate 0.18 event parsing.

The events endpoints return objects with (at least) ``id, camera, label,
start_time, end_time, top_score, false_positive, zones, has_clip, has_snapshot,
plus_id, sub_label, box, data``. As of Frigate 0.18 the box (``data.box``) is a
normalized ``[x, y, w, h]`` list in [0,1] — parse_event normalizes it to
``[x1, y1, x2, y2]`` so consumers never see the wh format. ``data`` holds
``score`` (final confidence), ``region``, etc.

``data.region`` is the region the detector actually ran on. Frigate stores it
with the same ``to_relative_box`` helper as the box, so it arrives as normalized
``[x, y, w, h]`` and is converted to ``[x1, y1, x2, y2]`` here on exactly the
same terms. It is the authoritative source for rebuilding the detector input: the
region is sized from the tracker's velocity-extrapolated estimate box unioned
across its cluster, so it is NOT recoverable from ``data.box``. It is promoted to
:attr:`Event.region` because every detector-domain consumer needs it and
re-parsing the raw dict is how that gets missed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .reviews import parse_ts

Box = tuple[float, float, float, float] | None


@dataclass
class Event:
    id: str
    camera: str
    label: str
    start_time: float
    end_time: float | None
    top_score: float | None
    score: float | None
    false_positive: bool | None
    zones: list[str]
    has_clip: bool | None
    has_snapshot: bool | None
    sub_label: str | None = None
    plus_id: str | None = None
    box: Box = None
    region: Box = None
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def completed(self) -> bool:
        return self.end_time is not None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_box(value: Any) -> Box:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    box = tuple(_optional_float(v) for v in value)
    if any(v is None for v in box):
        return None
    x1, y1, w, h = box  # type: ignore[misc]
    return (x1, y1, x1 + w, y1 + h)


def _optional_region(value: Any) -> Box:
    """``data.region`` is a normalized ``[x, y, w, h]``, same as ``data.box``.

    Frigate stores it with ``to_relative_box`` (``frigate/util/builtin.py``),
    which returns ``(x/W, y/H, w/W, h/H)`` — the same xywh form as the box, so it
    needs the same conversion. Reading it as xyxy is silently wrong whenever the
    region's x origin is non-zero: it drops the origin off the x extent and crops
    that much off the right-hand side of the detector's actual input.

    ``calculate_region`` always returns a square in pixels, which is what makes
    this detectable: under the xywh reading every real region round-trips to a
    square, under an xyxy reading only the ones that happen to start at x=0 do.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    region = tuple(_optional_float(v) for v in value)
    if any(v is None for v in region):
        return None
    x1, y1, w, h = region  # type: ignore[misc]
    if w <= 0 or h <= 0:
        return None
    return (x1, y1, x1 + w, y1 + h)


def parse_event(raw: Mapping[str, Any]) -> Event:
    data = raw.get("data") or {}
    if not isinstance(data, dict):
        data = {}
    box = _optional_box(raw.get("box")) or _optional_box(data.get("box"))
    score = _optional_float(data.get("score"))
    return Event(
        id=str(raw.get("id", "")),
        camera=str(raw.get("camera", "")),
        label=str(raw.get("label", "")),
        start_time=parse_ts(raw.get("start_time")) or 0.0,
        end_time=parse_ts(raw.get("end_time")),
        top_score=_optional_float(raw.get("top_score")),
        score=score if score is not None else _optional_float(raw.get("score")),
        false_positive=_optional_bool(raw.get("false_positive")),
        zones=[str(z) for z in (raw.get("zones") or [])],
        has_clip=_optional_bool(raw.get("has_clip")),
        has_snapshot=_optional_bool(raw.get("has_snapshot")),
        sub_label=raw.get("sub_label"),
        plus_id=raw.get("plus_id"),
        box=box,
        region=_optional_region(data.get("region")),
        data=data,
    )


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


__all__ = ["Event", "parse_event", "Box"]