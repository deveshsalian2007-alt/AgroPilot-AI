"""Run every geospatial method for one arbitrary field request and write a manifest pointing at each output.

The manifest gives the backend one file to read per job. It does not merge methods:

* ``vegetation``: Sentinel-2 L2A NDVI (Earth Search STAC), from ``engine.analyse_field``.
* ``gamma0_flood_screening``: Planetary Computer RTC gamma0 (linear), from ``engine.analyse_field``. This is
  the only water result in the agent ``evidence.json``.
* ``sigma0_threshold``: Earth Engine ``COPERNICUS/S1_GRD`` sigma0 (dB), fetched by ``gee_s1`` and analysed by
  ``s1_field_pipeline``. Its own ``result.json``; not in ``evidence.json``.
* ``ml_surface_water``: never run here. The ML adapter belongs to agents-devesh. Its outputs can be passed to
  ``analyse_s1_field`` later.

Layout of ``out_dir``::

    optical_gamma0/        evidence.json, result.json, ndvi_latest/ndvi_change/surface_water .png/.tif
    sigma0_inputs/         latest_/previous_ VV, VH .tif + metadata .csv (Earth Engine download)
    sigma0/field_<id>/     result.json, maps/, water/, sentinel1/ (s1_field_pipeline)
    geospatial_manifest.json
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from .config import PROCESSING_VERSION
from .engine import analyse_field
from .errors import RequestError
from .gee_s1 import SigmaSource, fetch_s1_sigma0_pair
from .ml_field import ENV_ML_PATH, MLUnavailable, get_ml_adapter, run_field_ml
from .ml_integration import EXPERIMENTAL_LABEL
from .s1_field_pipeline import analyse_s1_field

log = logging.getLogger("agropilot_geo")
MANIFEST_TYPE = "agropilot.geospatial.field_manifest/v1"
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _rel(path: Union[str, Path, None], root: Path) -> Optional[str]:
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)

ML_NOTE = ("EXPERIMENTAL. Never changes gamma0 flood screening, evidence.json or the job status. Predicted surface "
           "water is not proof of flooding or crop damage; standing water is normal in paddy.")


def _ml_not_run(reason: str, status: str = "NOT_RUN") -> dict[str, Any]:
    return {"status": status, "reason": reason, "experimental": True, "used_in_evidence": False,
            "label": EXPERIMENTAL_LABEL, "note": ML_NOTE}


def _run_ml(include_ml: Optional[bool], adapter: Any, ml_path: Optional[str], latest: dict[str, str],
            previous: dict[str, str], geometry: dict[str, Any], field_id: str, out_root: Path) -> dict[str, Any]:
    """Run the adapter for each fetched acquisition. Never raises; failures come back as statuses."""
    if include_ml is False:
        return {"status": "NOT_RUN", "reason": "ML disabled for this request."}
    if include_ml is None and adapter is None and not (ml_path or os.environ.get(ENV_ML_PATH, "").strip()):
        return {"status": "NOT_RUN", "reason": f"ML not configured ({ENV_ML_PATH} not set)."}
    if adapter is None:
        try:
            adapter = get_ml_adapter(ml_path)
        except MLUnavailable as exc:
            configured = bool(ml_path or os.environ.get(ENV_ML_PATH, "").strip())
            return {"status": "FAILED" if configured else "NOT_RUN", "reason": str(exc)}
    root = out_root.resolve()
    runs: dict[str, Any] = {"status": "RAN"}
    for role, files in (("latest", latest), ("previous", previous)):
        if files.get("vv"):
            runs[role] = run_field_ml(adapter, vv=files["vv"], vh=files["vh"], metadata=files.get("metadata"),
                                      field_geometry=geometry, field_id=field_id, out_root=root, role=role)
    return runs


def _prefix(block: Optional[dict[str, Any]], prefix: str) -> Optional[dict[str, Any]]:
    if not block:
        return block
    return {k: (f"{prefix}/{v}" if k.endswith("_file") and isinstance(v, str) else v) for k, v in block.items()}


def _ml_section(runs: dict[str, Any], res: dict[str, Any], field_id: str, out: Path) -> dict[str, Any]:
    if runs.get("status") != "RAN":
        return _ml_not_run(runs.get("reason") or "ML not run.", runs.get("status", "NOT_RUN"))
    pre = f"sigma0/field_{re.sub(r'[^A-Za-z0-9_.-]', '_', field_id)}"
    wa = res.get("water_analysis") or {}
    sec = _ml_not_run("", "")
    sec["runs"] = {role: {"status": r["status"], "reason": r["reason"], "output_dir": _rel(r["output_dir"], out)}
                   for role, r in runs.items() if isinstance(r, dict)}

    def one(block: Optional[dict[str, Any]], run: Optional[dict[str, Any]]) -> dict[str, Any]:
        block = block or {}
        if block.get("ml_field_result"):
            fr = _prefix(block["ml_field_result"], pre)
            return {"status": fr["status"], "accepted": fr["status"] == "COMPLETED", "chip_status": block.get("status"),
                    "reason": None if fr["status"] == "COMPLETED" else f"ML field status {fr['status']}",
                    "ml_field_result": fr}
        if block.get("ml_field_result_rejected"):
            rj = _prefix(block["ml_field_result_rejected"], pre)
            return {"status": "REJECTED", "accepted": False, "chip_status": block.get("status"),
                    "reason": "; ".join(rj["reasons"]), "ml_field_result_rejected": rj}
        if run is None:
            return {"status": "NOT_RUN", "accepted": False, "reason": "No acquisition for this date."}
        if run["status"] in ("FAILED", "NOT_RUN"):
            return {"status": run["status"], "accepted": False, "reason": run["reason"]}
        return {"status": "REJECTED", "accepted": False,
                "reason": "Sigma0 pair failed validation, so the ML field result could not be checked."}

    latest = one(wa.get("ml_segmentation") if wa else None, runs.get("latest"))
    sec.update(status=latest["status"], reason=latest["reason"], latest=latest)
    if "previous" in runs:
        sec["previous"] = one(res.get("previous_ml_segmentation"), runs.get("previous"))
    cmp_ = (res.get("temporal_comparison") or {}).get("ml_segmentation")
    if cmp_:
        sec["temporal_comparison"] = cmp_
    sec["result_file"] = f"{pre}/result.json"
    return sec


def analyse_field_request(
    request: dict[str, Any],
    job_id: str,
    out_dir: Union[str, Path],
    *,
    include_sigma0: bool = True,
    ee_project: Optional[str] = None,
    sigma_source: Optional[SigmaSource] = None,
    include_ml: Optional[bool] = None,
    ml_adapter: Any = None,
    ml_path: Optional[str] = None,
    **engine_kwargs: Any,
) -> dict[str, Any]:
    """Validate a ``POST /api/analyze``-style request, run all methods, write and return the manifest.

    ML (experimental, optional) runs only after a successful sigma0 retrieval. ``include_ml=None`` means: run it
    when ``ml_adapter`` is given or ``AGROPILOT_ML_PATH`` is set. The adapter is loaded once per process.

    Raises ``RequestError`` / ``GeometryError`` (``ValueError``) for invalid input. Data outages and ML failures
    never raise; each section reports its own status.
    """
    if not isinstance(request, dict):
        raise RequestError("Request must be a JSON object.")
    if not isinstance(job_id, str) or not _ID_RE.match(job_id):
        raise RequestError("job_id must be 1-64 characters of letters, digits, '_', '-' or '.'.")
    geometry = request.get("geometry") or request.get("field")
    period = request.get("analysis_period") or request.get("date_range") or {}
    start, end = period.get("start"), period.get("end")
    if not geometry:
        raise RequestError("Request has no 'geometry' (GeoJSON Polygon in [longitude, latitude]).")
    if not start or not end:
        raise RequestError("Request needs analysis_period.start and analysis_period.end (YYYY-MM-DD).")
    field_id = str(request.get("field_id") or job_id)
    if not _ID_RE.match(field_id):
        raise RequestError("field_id must be 1-64 characters of letters, digits, '_', '-' or '.'.")
    crop = request.get("crop", "paddy")
    language = request.get("language", "en")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Sentinel-2 NDVI + gamma0 screening. Invalid geometry/dates raise here, before anything is fetched.
    geo = analyse_field(geometry=geometry, start=start, end=end, job_id=job_id, crop=crop, language=language,
                        output_dir=out / "optical_gamma0", **engine_kwargs)
    ev, det = geo.evidence, geo.details
    maps = {k: {**v, "png": f"optical_gamma0/{v['png']}", "geotiff": f"optical_gamma0/{v['geotiff']}"}
            for k, v in det["maps"].items()}

    manifest: dict[str, Any] = {
        "manifest_type": MANIFEST_TYPE,
        "job_id": job_id,
        "field_id": field_id,
        "processing_version": PROCESSING_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "request": {"crop": crop, "language": language, "start": start, "end": end},
        "field": det["field"],
        "period": det["period"],
        "evidence_file": "optical_gamma0/evidence.json",
        "vegetation": {
            "status": ev["imagery_quality"]["status"],
            "source": "Sentinel-2 L2A (Earth Search STAC, AWS open data)",
            "observation_dates": det["api_summary"]["observation_dates"],
            "scenes_found": det["sentinel2"]["scenes_found"],
            "scenes_usable": det["sentinel2"]["scenes_usable"],
            "ndvi": ev["ndvi"],
            "vegetation_status": det["api_summary"].get("vegetation_status"),
            "limitations": ev["imagery_quality"]["limitations"],
            "details_file": "optical_gamma0/result.json",
        },
        "gamma0_flood_screening": {
            "used_in_evidence": True,
            "source": "Planetary Computer sentinel-1-rtc (gamma0, linear)",
            "status": ev["flood_analysis"]["status"],
            "method": ev["flood_analysis"]["method"],
            "indicator": ev["flood_analysis"]["indicator"],
            "affected_area_percent": det["flood"].get("affected_area_percent"),
            "target_scene": (det["flood"].get("target_scene") or {}).get("scene_id"),
            "reference_scenes": [r.get("scene_id") for r in det["flood"].get("reference_scenes") or []],
            "limitations": ev["flood_analysis"]["limitations"],
            "details_file": "optical_gamma0/result.json",
        },
        "sigma0_threshold": {"status": "NOT_RUN", "reason": "Sigma0 retrieval was not requested.",
                             "used_in_evidence": False},
        "ml_surface_water": _ml_not_run("Sigma0 retrieval was not requested, so ML had no input."),
        "maps": maps,
        "warnings": [],
    }

    # 2. Sigma0 from Earth Engine, then the existing field pipeline (threshold only).
    if include_sigma0:
        fetch = fetch_s1_sigma0_pair(geometry, start, end, out / "sigma0_inputs", field_id=field_id,
                                     project=ee_project, source=sigma_source)
        sig: dict[str, Any] = {"used_in_evidence": False, "retrieval": fetch.to_dict(),
                               "source": "Google Earth Engine COPERNICUS/S1_GRD (sigma0, dB)"}
        if fetch.status != "OK":
            sig.update(status="NOT_AVAILABLE", reason="; ".join(fetch.reasons) or fetch.status)
            manifest["ml_surface_water"] = _ml_not_run("No sigma0 input: " + sig["reason"])
        else:
            lt, pv = fetch.latest or {}, fetch.previous or {}
            ml_runs = _run_ml(include_ml, ml_adapter, ml_path, lt, pv, geometry, field_id, out / "ml")
            ml_kw = {}
            if ml_runs.get("latest", {}).get("field_result"):
                ml_kw["ml_field_result"] = ml_runs["latest"]["field_result"]
            if ml_runs.get("previous", {}).get("field_result"):
                ml_kw["prev_ml_field_result"] = ml_runs["previous"]["field_result"]
            res = analyse_s1_field(
                vv=lt["vv"], vh=lt["vh"], metadata=lt["metadata"], field_geometry=geometry, field_id=field_id,
                out_dir=out / "sigma0", prev_vv=pv.get("vv"), prev_vh=pv.get("vh"), prev_metadata=pv.get("metadata"),
                **ml_kw)
            manifest["ml_surface_water"] = _ml_section(ml_runs, res, field_id, out)
            thr = (res.get("water_analysis") or {}).get("threshold_sigma0_vv") or {}
            sig.update(
                status=res.get("status"),
                reason=None if res.get("status") in ("COMPLETED", "PARTIAL") else "; ".join(
                    (res.get("validation") or {}).get("errors") or []) or None,
                field_statistics=thr.get("statistics"),
                temporal_comparison=(res.get("temporal_comparison") or {}).get("threshold_sigma0_vv"),
                result_file=f"sigma0/field_{field_id}/result.json",
                warnings=res.get("warnings", []),
            )
            for lid, layer in (res.get("map_layers") or {}).items():
                paths = {k: f"sigma0/field_{field_id}/{layer[k]}" for k in ("png", "geotiff") if layer.get(k)}
                if lid in ("threshold", "vv_quicklook") and layer.get("png"):
                    maps[f"sigma0_{lid}"] = {**layer, **paths}
                elif lid == "ml" and layer.get("png"):
                    # Present only when the latest ML field result was accepted and COMPLETED. Display is still
                    # governed by max_report_confidence (INSUFFICIENT = hide).
                    fr = (manifest["ml_surface_water"].get("latest") or {}).get("ml_field_result") or {}
                    maps["ml_surface_water"] = {
                        **layer, **paths, "section": "ml_surface_water", "experimental": True,
                        "used_in_evidence": False,
                        "max_report_confidence": (fr.get("reliability") or {}).get("max_report_confidence"),
                        "date": (fr.get("acquisition") or {}).get("datetime")}
        sig["retrieval"] = {**sig["retrieval"],
                            "latest": {k: _rel(v, out) for k, v in (fetch.latest or {}).items()} or None,
                            "previous": {k: _rel(v, out) for k, v in (fetch.previous or {}).items()} or None}
        manifest["sigma0_threshold"] = sig

    (out / "geospatial_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
