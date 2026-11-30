"""The API endpoints (docs/architecture/API_CONTRACT.md, plus map images)."""
import os
from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse

from database.job_store import store
from models.errors import ApiError
from models.requests import AnalyzeRequest
from services import artifact_store, geospatial_service, job_service, s1_result_service

router = APIRouter(prefix="/api")


def _get_job_or_404(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise ApiError(404, "JOB_NOT_FOUND", f"No job with id '{job_id}'.")
    return job


@router.get("/health")
def health():
    """Liveness plus a NON-SECRET summary of how this server is configured."""
    return {
        "status": "ok",
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": "0.2.0",
        "config": {
            "job_mode": job_service.job_mode(),
            "geospatial_mode": geospatial_service.mode(),
            "geospatial_engine": ("available" if geospatial_service.engine_available() else "unavailable")
            if geospatial_service.mode() == "live" else "not_used",
            "weather_enabled": os.getenv("WEATHER_ENABLED", "true").lower() == "true",
            "s1_sigma0_results": "enabled" if s1_result_service.results_dir() else "disabled",
            "storage_backend": os.getenv("STORAGE_BACKEND", "memory").lower(),
            "production_mode": os.getenv("AGROPILOT_PRODUCTION_MODE", "false").lower() == "true",
        },
    }


@router.post("/analyze")
def analyze(request: AnalyzeRequest):
    job = job_service.run_analysis(request)
    if job["status"] in job_service.TERMINAL:   # JOB_MODE=sync: v1 response, HTTP 200
        return {"job_id": job["job_id"], "status": job["status"], "message": "Field analysis finished"}
    return JSONResponse(status_code=202, content={   # JOB_MODE=async
        "job_id": job["job_id"], "status": job["status"], "message": "Field analysis queued",
        "status_url": f"/api/analyze/{job['job_id']}", "results_url": f"/api/results/{job['job_id']}",
        "poll_after_seconds": 3})


@router.get("/analyze/{job_id}")
def analyze_status(job_id: str):
    job = _get_job_or_404(job_id)
    return {"job_id": job["job_id"], "status": job["status"], "stage": job.get("stage"),
            "stages": job.get("stages", []), "updated_at": job.get("updated_at") or job.get("completed_at"),
            "error": job.get("error")}


@router.get("/results/{job_id}")
def results(job_id: str):
    job = _get_job_or_404(job_id)
    if job["status"] in ("QUEUED", "PROCESSING"):
        raise ApiError(409, "JOB_NOT_READY", "The analysis is still running.")
    return {
        "job_id": job["job_id"],
        "job_status": job["status"],
        "field_id": job["field_id"],
        "crop": job["crop"],
        "language": job["language"],
        "created_at": job["created_at"],
        "completed_at": job["completed_at"],
        "evidence": job["evidence"],            # numbers for charts (NDVI, weather...)
        "agent_results": job["agent_results"],  # {"en": AgentResult, "ta": AgentResult} untouched
        "outputs": job["outputs"],
        "error": job["error"],
        # Additive (2026-11-30): convenience views for the frontend. Older keys above are unchanged.
        "status": job["status"],
        "report": ((job.get("agent_results") or {}).get(job["language"]) or {}).get("report"),
        "weather": (job.get("evidence") or {}).get("weather"),
        "analysis": job.get("analysis"),
        "maps": job.get("maps", []),
        "data_labels": job.get("data_labels"),
        "warnings": job.get("warnings", []),
        # Additive (v2, dynamic fields)
        "field": job.get("field"),
        "period": job.get("period"),
        "stages": job.get("stages", []),
    }


@router.get("/results/{job_id}/maps/{map_id}")
def result_map(job_id: str, map_id: str):
    job = _get_job_or_404(job_id)
    path = artifact_store.resolve_map((job.get("map_files") or {}).get(map_id))
    if path is None:
        raise ApiError(404, "MAP_NOT_FOUND", f"Job '{job_id}' has no map '{map_id}'.")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})
