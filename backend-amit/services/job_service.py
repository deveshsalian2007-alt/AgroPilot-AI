"""Job lifecycle: create -> (dispatch) -> process stages -> finish.

  create_job(request)          validate (422, no job), store a QUEUED job
  process_job(job_id, owner)   claim the job (exits if another worker has it or it is done),
                               run the stages, store progress after every stage, finish
  run_analysis(request)        what POST /api/analyze calls:
                                 JOB_MODE=sync  (default) create + process inline; final job returned
                                 JOB_MODE=async create + dispatcher.enqueue; QUEUED job returned

Sync is the default on purpose: on AWS Lambda, work started 'in the background' can be frozen
as soon as the response is sent, so async needs a real queue + worker (dispatcher 'sqs', not
implemented yet; see docs/DYNAMIC_FIELD_API.md). The live engine takes 30 s to minutes, so live
mode in production needs async.

Stages (always in this order): GEOSPATIAL_ANALYSIS, WEATHER, S1_SIGMA0_THRESHOLD,
ML_SURFACE_WATER (experimental), REPORT. Outcomes: PENDING RUNNING DONE UNAVAILABLE SKIPPED FAILED.
Final status: FAILED (input rejected / engine missing or crashed / evidence rejected / internal
error), PARTIAL (report produced but no usable optical imagery), else COMPLETED. Weather,
sigma0 and ML are optional: unavailable -> stage UNAVAILABLE, job status unchanged.
"""
import logging
import os
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, Optional

from database.job_store import store
from models.errors import ApiError
from models.requests import AnalyzeRequest
from services import (agent_service, artifact_store, dispatcher, evidence_service, geometry_service,
                      geospatial_service, result_builder, s1_result_service)

log = logging.getLogger("agropilot.jobs")

STAGES = ("GEOSPATIAL_ANALYSIS", "WEATHER", "S1_SIGMA0_THRESHOLD", "ML_SURFACE_WATER", "REPORT")
TERMINAL = ("COMPLETED", "PARTIAL", "FAILED")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_job_id() -> str:
    return f"job-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:8]}"


def job_mode() -> str:
    return "async" if os.getenv("JOB_MODE", "sync").strip().lower() == "async" else "sync"


def _lease_seconds() -> int:
    return int(os.getenv("JOB_LEASE_SECONDS", "900"))


# --------------------------------------------------------------------------- create
def create_job(request: AnalyzeRequest) -> Dict[str, Any]:
    coords = request.geometry.coordinates
    problems = geometry_service.validate_polygon(coords)
    if problems:   # farmer's mistake -> HTTP 422, no job created
        raise ApiError(422, "INVALID_POLYGON", "The field boundary is not valid.", problems)

    lat, lon = geometry_service.polygon_centroid(coords)
    start, end, period_source = request.effective_period()
    now = _now()
    job: Dict[str, Any] = {
        "job_id": _new_job_id(),
        "status": "QUEUED",
        "field_id": request.field_id,
        "crop": request.crop,
        "language": request.language,
        "geometry": request.geometry.model_dump(),
        "analysis_period": request.analysis_period.model_dump(mode="json") if request.analysis_period else None,
        "period": {"start": start.isoformat(), "end": end.isoformat(), "source": period_source},
        "field": {"area_ha": round(geometry_service.area_ha(coords), 4),
                  "centroid": {"latitude": round(lat, 6), "longitude": round(lon, 6)},
                  "farm": request.farm.model_dump(mode="json", exclude_none=True) if request.farm else None},
        "created_at": now,
        "updated_at": now,
        "completed_at": None,
        "evidence": None,
        "agent_results": None,
        "outputs": {},
        "error": None,
        "stage": "QUEUED",
        "stages": [{"stage": s, "outcome": "PENDING", "reason": None, "started_at": None, "finished_at": None}
                   for s in STAGES],
        "analysis": None,   # separate vegetation / gamma0 / sigma0 / ML sections (result_builder)
        "maps": [],
        "map_files": {},    # internal: map id -> file reference; never returned
        "data_labels": None,
        "warnings": [],
        "attempt": 0,
        "lease_owner": None,
        "lease_expires_at": 0,
    }
    if not store.create(job):   # uuid collision: practically impossible, never overwrite
        raise ApiError(500, "INTERNAL_ERROR", "Could not create the job.")
    log.info("job %s created field=%s area_ha=%s period=%s..%s (%s)", job["job_id"], request.field_id,
             job["field"]["area_ha"], start, end, period_source)
    return job


def run_analysis(request: AnalyzeRequest) -> Dict[str, Any]:
    job = create_job(request)
    if job_mode() == "sync":
        return process_job(job["job_id"], owner=f"sync-{uuid.uuid4().hex[:6]}") or store.get(job["job_id"])
    try:
        dispatcher.get().enqueue(job["job_id"])
    except dispatcher.DispatchError as exc:
        log.error("job %s could not be queued: %s", job["job_id"], exc)
        _fail(job, "QUEUE_UNAVAILABLE", "The analysis could not be queued. Please try again later.")
        store.save(job)
        raise ApiError(503, "QUEUE_UNAVAILABLE", "The analysis could not be queued. Please try again later.")
    return job


# --------------------------------------------------------------------------- process
def _set_stage(job: Dict[str, Any], name: str, outcome: str, **extra: Any) -> None:
    entry = next(s for s in job["stages"] if s["stage"] == name)
    if outcome == "RUNNING":
        entry["started_at"] = _now()
        job["stage"] = name
    else:
        entry["finished_at"] = _now()
        entry["started_at"] = entry["started_at"] or entry["finished_at"]
    entry["outcome"] = outcome
    entry.update(extra)
    job["updated_at"] = _now()


def _progress(job: Dict[str, Any]) -> None:
    store.save(job)


def _fail(job: Dict[str, Any], code: str, message: str, details=None) -> None:
    job["status"] = "FAILED"
    job["error"] = {"code": code, "message": message, "details": details or []}
    for entry in job["stages"]:
        if entry["outcome"] in ("PENDING", "RUNNING"):
            entry["outcome"] = "FAILED" if entry["outcome"] == "RUNNING" else "SKIPPED"
            entry["finished_at"] = _now()


def process_job(job_id: str, owner: str) -> Optional[Dict[str, Any]]:
    """Run one job. Returns the finished job, or None when it was not claimable
    (duplicate delivery, already finished, or held by another live worker)."""
    job = store.claim(job_id, owner, _lease_seconds())
    if job is None:
        current = store.get(job_id)
        log.info("job %s not claimed by %s (status=%s)", job_id, owner, current and current.get("status"))
        return None
    log.info("job %s claimed by %s (attempt %s)", job_id, owner, job.get("attempt"))

    try:
        _run_stages(job)
    except Exception:  # noqa: BLE001 - last safety net; never leak a stack trace to the client
        log.exception("job %s crashed", job_id)
        _fail(job, "INTERNAL_ERROR", "Analysis failed unexpectedly.")

    job["completed_at"] = job["updated_at"] = _now()
    job["stage"] = "FAILED" if job["status"] == "FAILED" else "DONE"
    job["lease_owner"], job["lease_expires_at"] = None, 0
    store.save(job)
    log.info("job %s finished status=%s", job_id, job["status"])
    return job


def _run_stages(job: Dict[str, Any]) -> None:
    job_id, coords = job["job_id"], job["geometry"]["coordinates"]
    lat, lon = job["field"]["centroid"]["latitude"], job["field"]["centroid"]["longitude"]
    start, end = date.fromisoformat(job["period"]["start"]), date.fromisoformat(job["period"]["end"])

    # 1 GEOSPATIAL_ANALYSIS -----------------------------------------------------------
    _set_stage(job, "GEOSPATIAL_ANALYSIS", "RUNNING")
    _progress(job)
    try:
        geo = geospatial_service.run(job_id, job["geometry"], start, end, job["crop"], job["language"],
                                     output_dir=artifact_store.job_dir(job_id, f"attempt-{job.get('attempt', 1)}",
                                                                       "geo")
                                     if geospatial_service.mode() == "live" else None)
    except geospatial_service.GeospatialError as exc:
        _fail(job, exc.code, exc.message)
        return

    # 2 WEATHER (inside build_evidence: fetched ONCE per job) ----------------------------
    _set_stage(job, "WEATHER", "RUNNING")
    evidence = evidence_service.build_evidence(job_id, job["crop"], lat, lon, geo_evidence=geo.evidence)
    job["evidence"] = evidence
    imagery = (evidence.get("imagery_quality") or {}).get("status")
    geo_label = result_builder._provenance_of_evidence(evidence)
    _set_stage(job, "GEOSPATIAL_ANALYSIS", "UNAVAILABLE" if imagery == "UNAVAILABLE" else "DONE",
               data_provenance=geo_label,
               reason=("No usable Sentinel-2 imagery for this field and period." if imagery == "UNAVAILABLE" else None))
    _set_stage(job, "WEATHER", _weather_outcome(evidence))
    _progress(job)

    # 3+4 S1_SIGMA0_THRESHOLD and ML_SURFACE_WATER (optional; never fail the job) ----------
    _set_stage(job, "S1_SIGMA0_THRESHOLD", "RUNNING")
    lookup = _find_s1(coords, start, end, job["analysis_period"] is not None)
    try:
        built = result_builder.build(job_id, evidence, lookup, geo)
    except Exception:  # noqa: BLE001 - a malformed S1 file: drop it, keep the analysis
        log.exception("job %s: could not use the S1 result", job_id)
        lookup = s1_result_service.S1Lookup(enabled=True, reason="The Sentinel-1 sigma0 result could not be read.")
        built = result_builder.build(job_id, evidence, lookup, geo)
    job.update({k: built[k] for k in ("analysis", "maps", "map_files", "data_labels", "warnings")})
    water = built["analysis"]["water"]
    for name, section in (("S1_SIGMA0_THRESHOLD", water["sigma0_threshold"]), ("ML_SURFACE_WATER", water["ml_surface_water"])):
        outcome = "SKIPPED" if not lookup.enabled else ("DONE" if section["available"] else "UNAVAILABLE")
        _set_stage(job, name, outcome, reason=section.get("reason"), experimental=(name == "ML_SURFACE_WATER") or None)
    _progress(job)

    # 5 REPORT ------------------------------------------------------------------------
    _set_stage(job, "REPORT", "RUNNING")
    _progress(job)
    production = os.getenv("AGROPILOT_PRODUCTION_MODE", "false").lower() == "true"
    agent_results = agent_service.run_for_languages(evidence, production_mode=production)
    job["agent_results"] = agent_results
    chosen = agent_results[job["language"]]
    if chosen["status"] == "FAILED":
        _set_stage(job, "REPORT", "FAILED")
        _fail(job, "INVALID_EVIDENCE_PAYLOAD", "Evidence validation failed.", chosen["validation_errors"])
        return
    _set_stage(job, "REPORT", "DONE")
    # PARTIAL = an honest but inconclusive report (no usable optical imagery).
    job["status"] = "PARTIAL" if chosen["status"] == "PARTIAL" or imagery == "UNAVAILABLE" else "COMPLETED"


def _weather_outcome(evidence: Dict[str, Any]) -> str:
    if os.getenv("WEATHER_ENABLED", "true").lower() != "true":
        return "SKIPPED"
    return "UNAVAILABLE" if (evidence.get("weather") or {}).get("status") in (None, "UNAVAILABLE") else "DONE"


def _find_s1(coords, start: date, end: date, period_requested: bool) -> s1_result_service.S1Lookup:
    try:
        # v1 behaviour kept: with no requested period, any acquisition date of a matching run is used.
        return s1_result_service.find_for_field(coords, (start, end) if period_requested else None)
    except Exception:  # noqa: BLE001 - an optional source must never fail the job
        log.exception("S1 lookup failed")
        return s1_result_service.S1Lookup(enabled=True, reason="Sentinel-1 sigma0 results could not be read.")
