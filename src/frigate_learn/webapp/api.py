from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from ..audit.overrides import OverrideError
from . import queries
from .jobs import JobManager, JobRunningError
from .serving import resolve_audit_thumb, resolve_image, resolve_thumb


class JobRunRequest(BaseModel):
    steps: list[str]
    dry_run: bool = Field(default=False, strict=True)
    days: int | None = Field(default=None, ge=1)
    limit: int | None = Field(default=None, ge=1)
    keep_going: bool = Field(default=False, strict=True)


class AuditRunRequest(BaseModel):
    resume: bool = Field(default=True, strict=True)
    limit: int | None = Field(default=None, ge=1)
    sam_only: bool = Field(default=False, strict=True)


class AuditOverrideRequest(BaseModel):
    status: str
    note: str = ""


class AuditOverrideBulkRequest(BaseModel):
    sample_ids: list[str]
    status: str
    note: str = ""


class AuditOverrideBulkDeleteRequest(BaseModel):
    sample_ids: list[str]


def register_routes(app: FastAPI) -> None:
    config = app.state.config
    db = app.state.db
    jobs: JobManager = app.state.jobs

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/overview")
    def overview() -> dict:
        return queries.overview(config, db)

    @app.get("/api/benchmark")
    def benchmark() -> dict:
        return queries.benchmark(config)

    @app.get("/api/deployments")
    def deployments() -> dict:
        return queries.deployments(db)

    @app.get("/api/audit")
    def audit(
        status: str | None = None,
        label: str | None = None,
        reason: str | None = None,
        overridden: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        return queries.audit_index(
            config, status=status, label=label, reason=reason,
            overridden=overridden, limit=limit, offset=offset,
        )

    @app.get("/api/audit/overrides")
    def audit_overrides() -> dict:
        return {
            "root": str(config.resolve(config.audit.output)),
            "overrides": queries.audit_overrides(config),
        }

    @app.get("/api/audit/ids")
    def audit_ids(
        status: str | None = None,
        label: str | None = None,
        reason: str | None = None,
        overridden: str | None = None,
    ) -> dict:
        return queries.audit_ids(
            config, status=status, label=label, reason=reason,
            overridden=overridden,
        )

    @app.put("/api/audit/overrides")
    def audit_overrides_put(body: AuditOverrideBulkRequest) -> dict:
        try:
            result = queries.set_audit_overrides(
                config, body.sample_ids, body.status.strip().upper(), body.note,
            )
        except OverrideError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "updated": sorted(result["overrides"]),
            "overrides": result["overrides"],
        }

    @app.post("/api/audit/overrides/remove")
    def audit_overrides_remove(body: AuditOverrideBulkDeleteRequest) -> dict:
        return queries.remove_audit_overrides(config, body.sample_ids)

    @app.put("/api/audit/overrides/{sample_id}")
    def audit_override_put(sample_id: str, body: AuditOverrideRequest) -> dict:
        try:
            entry = queries.set_audit_override(
                config, sample_id, body.status.strip().upper(), body.note,
            )
        except OverrideError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"sample_id": sample_id, "override": entry}

    @app.delete("/api/audit/overrides/{sample_id}")
    def audit_override_delete(sample_id: str) -> dict:
        return {
            "sample_id": sample_id,
            "removed": queries.remove_audit_override(config, sample_id),
        }

    @app.get("/api/audit/{sample_id}", response_model=None)
    def audit_sample(sample_id: str):
        result = queries.audit_sample(config, sample_id)
        if result is None:
            return JSONResponse({"detail": "unknown audit sample"}, status_code=404)
        return result

    @app.get("/audit-images/{sample_id}/{kind}", response_model=None)
    def audit_image(sample_id: str, kind: str):
        path = queries.audit_image_path(config, sample_id, kind)
        if path is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        data = path.read_bytes()
        return Response(
            content=data,
            media_type="image/png",
            headers={"Content-Length": str(len(data))},
        )

    @app.get("/audit-images/{sample_id}/{kind}/thumb", response_model=None)
    def audit_image_thumb(sample_id: str, kind: str):
        path = resolve_audit_thumb(config, sample_id, kind)
        if path is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        data = path.read_bytes()
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Content-Length": str(len(data))},
        )

    @app.get("/api/datasets")
    def datasets() -> dict:
        return queries.datasets(config)

    @app.get("/api/training/list")
    def training_list() -> dict:
        return queries.training_index(config)

    @app.get("/api/training/{run}", response_model=None)
    def training_run(run: str):
        result = queries.training_run(config, run)
        if result is None:
            return JSONResponse({"detail": "unknown training run"}, status_code=404)
        return result

    @app.get("/api/samples")
    def samples(
        status: str | None = None,
        camera: str | None = None,
        label: str | None = None,
        verified: int | None = None,
        source: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        return queries.samples(
            db, status=status, camera=camera, label=label,
            verified=verified, source=source, limit=limit, offset=offset,
        )

    @app.get("/api/samples/sources")
    def sample_sources() -> dict:
        return queries.sample_sources(db)

    @app.get("/api/background")
    def background() -> dict:
        return queries.background(config)

    @app.get("/api/samples/{sample_id}", response_model=None)
    def sample_detail(sample_id: str):
        result = queries.sample_detail(db, sample_id)
        if result is None:
            return JSONResponse({"detail": "unknown sample"}, status_code=404)
        return result

    @app.get("/api/jobs")
    def jobs_recent(limit: int = 20) -> list[dict]:
        return jobs.recent(limit=limit)

    @app.get("/api/jobs/{job_id}", response_model=None)
    def jobs_get(job_id: str):
        result = jobs.get(job_id)
        if result is None:
            return JSONResponse({"detail": "unknown job"}, status_code=404)
        return result

    @app.post("/api/jobs/run")
    async def jobs_run(body: JobRunRequest):
        try:
            job_id = jobs.start(
                body.steps,
                dry_run=body.dry_run,
                days=body.days,
                limit=body.limit,
                keep_going=body.keep_going,
            )
        except JobRunningError:
            return JSONResponse(
                {"detail": "a pipeline job is already running"}, status_code=409,
            )
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        return JSONResponse({"job_id": job_id}, status_code=202)

    @app.post("/api/jobs/audit")
    async def jobs_audit(body: AuditRunRequest):
        try:
            job_id = jobs.start_audit(
                resume=body.resume,
                limit=body.limit,
                sam_only=body.sam_only,
            )
        except JobRunningError:
            return JSONResponse(
                {"detail": "a pipeline job is already running"}, status_code=409,
            )
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        return JSONResponse({"job_id": job_id}, status_code=202)

    @app.get("/images/{sample_id}", response_model=None)
    def serve_image(sample_id: str):
        path = resolve_image(config, db, sample_id)
        if path is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        data = path.read_bytes()
        return Response(content=data, media_type="image/jpeg",
                        headers={"Content-Length": str(len(data))})

    @app.get("/images/{sample_id}/thumb", response_model=None)
    def serve_thumb(sample_id: str):
        path = resolve_thumb(config, db, sample_id)
        if path is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        data = path.read_bytes()
        return Response(content=data, media_type="image/jpeg",
                        headers={"Content-Length": str(len(data))})
