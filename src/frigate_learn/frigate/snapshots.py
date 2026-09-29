"""Frigate media / snapshot endpoints.

Frigate 0.18 does NOT expose ``/api/events/{id}/snapshot-clean.webp`` as assumed
in the design. The clean (unannotated) frame is served by the same endpoint as
the annotated one, with overlays disabled:

    GET /api/events/{id}/snapshot.jpg?bbox=0&timestamp=0

0.18 also has no ``/api/snapshot?camera=`` live-frame endpoint. The one frame
source that carries no event -- and therefore the only place a genuinely empty
camera background can be read -- is the recording snapshot:

    GET /api/{camera}/recordings/{frame_time}/snapshot.jpg?height=H

These URL builders are the ONLY place that knows this. Everything else calls
``FrigateClient.download_clean_snapshot(...)`` etc.
"""

from __future__ import annotations

from typing import Any


def clean_snapshot_params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {"bbox": 0, "timestamp": 0, "download": 1}
    params.update({k: v for k, v in overrides.items() if v is not None})
    return params


def annotated_snapshot_params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {"download": 1}
    params.update({k: v for k, v in overrides.items() if v is not None})
    return params


def region_crop_params(height: int) -> dict[str, Any]:
    """Server-side region crop: clean snapshot cropped to the event bounding box."""
    return clean_snapshot_params(crop=1, height=height)


def annotated_region_crop_params() -> dict[str, Any]:
    """Annotated (overlay) region crop used for debug snapshots."""
    return {"download": 1, "crop": 1}


def clean_snapshot_url(event_id: str) -> str:
    return f"/api/events/{event_id}/snapshot.jpg"


def annotated_snapshot_url(event_id: str) -> str:
    return f"/api/events/{event_id}/snapshot.jpg"


def review_preview_url(review_id: str, fmt: str = "mp4") -> str:
    if fmt not in {"mp4", "gif"}:
        raise ValueError(f"unsupported preview format: {fmt!r}")
    return f"/api/review/{review_id}/preview?format={fmt}"


def recording_snapshot_url(camera: str, frame_time: float) -> str:
    return f"/api/{camera}/recordings/{int(frame_time)}/snapshot.jpg"


def recording_snapshot_params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {}
    params.update({k: v for k, v in overrides.items() if v is not None})
    return params


def motion_activity_url() -> str:
    return "/api/review/activity/motion"


__all__ = [
    "clean_snapshot_params",
    "annotated_snapshot_params",
    "region_crop_params",
    "annotated_region_crop_params",
    "clean_snapshot_url",
    "annotated_snapshot_url",
    "review_preview_url",
    "motion_activity_url",
    "recording_snapshot_url",
    "recording_snapshot_params",
]