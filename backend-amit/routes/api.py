"""The four endpoints from the API contract."""
from datetime import datetime, timezone

from fastapi import APIRouter

from database.job_store import store
from models.errors import ApiError
from models.requests import AnalyzeRequest
from services import job_service

router = APIRouter(prefix="/api")


def _get_job_or_404(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise ApiError(404, "JOB_NOT_FOUND", f"No job with id '{job_id}'.")
    return job


@router.get("/health")
def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


@router.post("/analyze")
def analyze(request: AnalyzeRequest):
    job = job_service.run_analysis(request)
    return {"job_id": job["job_id"], "status": job["status"], "message": "Field analysis finished"}


@router.get("/analyze/{job_id}")
def analyze_status(job_id: str):
    job = _get_job_or_404(job_id)
    return {"job_id": job["job_id"], "status": job["status"]}


@router.get("/results/{job_id}")
def results(job_id: str):
    job = _get_job_or_404(job_id)
    if job["status"] == "PROCESSING":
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
    }
