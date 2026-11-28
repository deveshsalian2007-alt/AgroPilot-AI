"""Creates a job, runs the whole analysis, and saves the result.

The analysis runs INSIDE the POST request (it takes about a second). We do this
on purpose: on AWS Lambda, work started 'in the background' can be frozen as
soon as the response is sent. The status endpoint still exists for the frontend.
"""
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from database.job_store import store
from models.errors import ApiError
from models.requests import AnalyzeRequest
from services import agent_service, evidence_service, geometry_service

log = logging.getLogger("agropilot.jobs")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_job_id() -> str:
    return f"job-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:8]}"


def run_analysis(request: AnalyzeRequest) -> Dict[str, Any]:
    coords = request.geometry.coordinates
    problems = geometry_service.validate_polygon(coords)
    if problems:   # farmer's mistake -> HTTP 422, no job created
        raise ApiError(422, "INVALID_POLYGON", "The field boundary is not valid.", problems)

    lat, lon = geometry_service.polygon_centroid(coords)
    job_id = _new_job_id()
    job: Dict[str, Any] = {
        "job_id": job_id,
        "status": "PROCESSING",
        "field_id": request.field_id,
        "crop": request.crop,
        "language": request.language,
        "geometry": request.geometry.model_dump(),
        "analysis_period": request.analysis_period.model_dump(mode="json") if request.analysis_period else None,
        "created_at": _now(),
        "completed_at": None,
        "evidence": None,
        "agent_results": None,
        "outputs": {},      # later: S3 keys of NDVI/flood map images
        "error": None,
    }
    store.save(job)
    log.info("job %s created field=%s", job_id, request.field_id)

    try:
        evidence = evidence_service.build_evidence(job_id, request.crop, lat, lon)
        production = os.getenv("AGROPILOT_PRODUCTION_MODE", "false").lower() == "true"
        agent_results = agent_service.run_for_languages(evidence, production_mode=production)
        job["evidence"] = evidence
        job["agent_results"] = agent_results

        chosen = agent_results[request.language]
        if chosen["status"] == "FAILED":
            job["status"] = "FAILED"
            job["error"] = {"code": "INVALID_EVIDENCE_PAYLOAD",
                            "message": "Evidence validation failed.",
                            "details": chosen["validation_errors"]}
        else:
            job["status"] = "COMPLETED"   # includes agent status PARTIAL (honest inconclusive report)
    except Exception:  # noqa: BLE001 - last safety net; never leak a stack trace to the client
        log.exception("job %s crashed", job_id)
        job["status"] = "FAILED"
        job["error"] = {"code": "INTERNAL_ERROR", "message": "Analysis failed unexpectedly.", "details": []}

    job["completed_at"] = _now()
    store.save(job)
    log.info("job %s finished status=%s", job_id, job["status"])
    return job
