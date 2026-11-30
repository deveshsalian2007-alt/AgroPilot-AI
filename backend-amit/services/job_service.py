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
from services import agent_service, evidence_service, geometry_service, result_builder, s1_result_service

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
        "stage": "GEOSPATIAL_ANALYSIS",
        "stages": [],
        "updated_at": _now(),
        "analysis": None,   # separate vegetation / gamma0 / sigma0 / ML sections (result_builder)
        "maps": [],
        "map_files": {},    # internal: map id -> file under S1_RESULTS_DIR; never returned
        "data_labels": None,
        "warnings": [],
    }
    store.save(job)
    log.info("job %s created field=%s", job_id, request.field_id)

    try:
        evidence = evidence_service.build_evidence(job_id, request.crop, lat, lon)
        production = os.getenv("AGROPILOT_PRODUCTION_MODE", "false").lower() == "true"
        agent_results = agent_service.run_for_languages(evidence, production_mode=production)
        job["evidence"] = evidence
        job["agent_results"] = agent_results

        # Optional sources: shown beside the report, never sent to the agent, never fail the job.
        lookup = _find_s1(request)
        try:
            built = result_builder.build(job_id, evidence, lookup)
        except Exception:  # noqa: BLE001 - a malformed S1 file: drop it, keep the analysis
            log.exception("job %s: could not use the S1 result", job_id)
            lookup = s1_result_service.S1Lookup(enabled=True, reason="The Sentinel-1 sigma0 result could not be read.")
            built = result_builder.build(job_id, evidence, lookup)
        job.update({k: built[k] for k in ("analysis", "maps", "map_files", "data_labels", "warnings")})
        job["stages"] = _stages(evidence, lookup, built, chosen_status=agent_results[request.language]["status"])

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

    job["completed_at"] = job["updated_at"] = _now()
    job["stage"] = "DONE" if job["status"] != "FAILED" else "FAILED"
    store.save(job)
    log.info("job %s finished status=%s", job_id, job["status"])
    return job


def _find_s1(request: AnalyzeRequest) -> s1_result_service.S1Lookup:
    period = request.analysis_period
    try:
        return s1_result_service.find_for_field(request.geometry.coordinates,
                                                (period.start, period.end) if period else None)
    except Exception:  # noqa: BLE001 - an optional source must never fail the job
        log.exception("S1 lookup failed")
        return s1_result_service.S1Lookup(enabled=True, reason="Sentinel-1 sigma0 results could not be read.")


def _stages(evidence, lookup, built, chosen_status: str):
    """What happened to each source, for the frontend progress list."""
    water = built["analysis"]["water"]
    weather = (evidence.get("weather") or {}).get("status")
    if os.getenv("WEATHER_ENABLED", "true").lower() != "true":
        weather_outcome = "SKIPPED"
    else:
        weather_outcome = "UNAVAILABLE" if weather in (None, "UNAVAILABLE") else "DONE"

    def s1_outcome(section):
        if not lookup.enabled:
            return "SKIPPED"
        return "DONE" if section["available"] else "UNAVAILABLE"

    return [
        {"stage": "GEOSPATIAL_ANALYSIS", "outcome": "DONE", "data_provenance": built["data_labels"]["vegetation"]},
        {"stage": "WEATHER", "outcome": weather_outcome},
        {"stage": "S1_SIGMA0_THRESHOLD", "outcome": s1_outcome(water["sigma0_threshold"]),
         "reason": water["sigma0_threshold"].get("reason")},
        {"stage": "ML_SURFACE_WATER", "outcome": s1_outcome(water["ml_surface_water"]),
         "reason": water["ml_surface_water"].get("reason"), "experimental": True},
        {"stage": "REPORT", "outcome": "FAILED" if chosen_status == "FAILED" else "DONE"},
    ]
