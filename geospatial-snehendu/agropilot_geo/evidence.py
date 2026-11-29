"""Build the evidence payload consumed by agents-devesh (docs/integration/GEOSPATIAL_INTEGRATION.md).

Missing values stay ``None`` (JSON null) and are never converted to zero.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Any, Optional

from .anomaly import ChangeResult
from .config import PROCESSING_VERSION
from .geometry import FieldGeometry
from .ndvi import SceneResult
from .sentinel1 import FloodResult

IMAGERY_STATUSES = {"USABLE", "CLOUDY", "STALE", "UNAVAILABLE"}
FLOOD_STATUSES = {"NOT_ANALYSED", "LOW", "MODERATE", "HIGH", "INCONCLUSIVE"}
VEGETATION_STATUSES = {"UNUSUAL_DECLINE", "STABLE", "INCREASE", "INSUFFICIENT_DATA"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def imagery_quality(
    results: list[SceneResult],
    scenes_found: int,
    start: date,
    end: date,
    stale_after_days: int,
    min_valid_percent: float,
    catalogue_error: Optional[str] = None,
) -> dict[str, Any]:
    usable = sorted((r for r in results if r.usable), key=lambda r: r.scene.date)
    cloudy = sorted((r for r in results if r.status == "CLOUDY"), key=lambda r: r.scene.date)
    failed = [r for r in results if r.status == "READ_ERROR"]
    lims: list[str] = []
    period = f"{start.isoformat()} to {end.isoformat()}"

    if catalogue_error:
        return {"status": "UNAVAILABLE", "valid_pixel_percent": None,
                "limitations": ["The Sentinel-2 catalogue could not be reached, so no optical observations "
                                "were retrieved. No values have been estimated."]}
    if scenes_found == 0:
        return {"status": "UNAVAILABLE", "valid_pixel_percent": None,
                "limitations": [f"No Sentinel-2 Level-2A scenes were found for this field from {period}."]}
    if failed:
        lims.append(
            f"{len(failed)} Sentinel-2 scene(s) could not be read and were skipped: "
            + ", ".join(r.scene.date for r in failed) + "."
        )
    if not usable:
        readable = [r for r in results if r.valid_pixel_percent is not None]
        if not readable:
            return {"status": "UNAVAILABLE", "valid_pixel_percent": None,
                    "limitations": lims or [f"No readable Sentinel-2 observations from {period}."]}
        best = max(readable, key=lambda r: r.valid_pixel_percent or 0.0)
        lims.insert(0, (
            f"All {len(readable)} Sentinel-2 scene(s) from {period} had less than {min_valid_percent:g}% "
            f"cloud-free pixels over the field; optical (NDVI) analysis is inconclusive."
        ))
        return {"status": "CLOUDY", "valid_pixel_percent": best.valid_pixel_percent, "limitations": lims}

    latest = usable[-1]
    if cloudy:
        lims.append(
            "Cloudy scenes excluded from NDVI (less than "
            f"{min_valid_percent:g}% clear field pixels): " + ", ".join(r.scene.date for r in cloudy) + "."
        )
    if len(usable) == 1:
        lims.append("Only one usable optical observation; NDVI change over time could not be computed.")
    if latest.valid_pixel_percent is not None and latest.valid_pixel_percent < 90.0:
        lims.append(
            f"Latest observation ({latest.scene.date}) was partly cloudy; statistics use only the "
            f"{latest.valid_pixel_percent:g}% of field pixels that were clear."
        )
    age = (end - date.fromisoformat(latest.scene.date)).days
    status = "USABLE"
    if age > stale_after_days:
        status = "STALE"
        lims.insert(0, f"Latest usable optical observation ({latest.scene.date}) is {age} days before the end "
                       "of the analysis period; current conditions may differ.")
    return {"status": status, "valid_pixel_percent": latest.valid_pixel_percent, "limitations": lims}


def ndvi_section(results: list[SceneResult], change: ChangeResult) -> dict[str, Any]:
    usable = sorted((r for r in results if r.usable), key=lambda r: r.scene.date)
    observations = [
        {"date": r.scene.date, "mean": r.mean, "median": r.median, "source_id": r.scene.scene_id} for r in usable
    ]
    change_obj = None
    if change.method is not None:
        change_obj = {"absolute": change.absolute, "percent": change.percent, "method": change.method}
    # Optional field (contract proposal 2026-11-29): compares the LAST TWO usable observations,
    # so a reporter can cite observations[-2].median and observations[-1].median as the basis.
    return {"observations": observations, "change": change_obj, "vegetation_status": change.vegetation_status}


def build_evidence(
    *,
    job_id: str,
    crop: Optional[str],
    language: str,
    field: FieldGeometry,
    start: date,
    end: date,
    quality: dict[str, Any],
    ndvi: dict[str, Any],
    flood: FloodResult,
    sources: list[str],
) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "crop": crop,
        "language": language,
        "imagery_quality": quality,
        "ndvi": ndvi,
        "flood_analysis": flood.to_evidence(),
        "weather": {"status": "UNAVAILABLE", "provider": None, "rainfall_mm": None, "retrieved_at": None,
                    "limitations": []},
        "provenance": {
            "generated_at": utc_now_iso(),
            "processing_version": PROCESSING_VERSION,
            "sources": sources,
        },
        # Lets agents-devesh enrich weather from Open-Meteo for the field centroid and period.
        "field_location": {"latitude": field.centroid_lat, "longitude": field.centroid_lon},
        "date_range": {"start": start.isoformat(), "end": end.isoformat()},
    }


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def check_evidence(ev: dict[str, Any]) -> list[str]:
    """Self-check mirroring agents-devesh validate_raw_evidence, so contract drift fails loudly here."""
    errors: list[str] = []
    for key in ("job_id", "imagery_quality", "ndvi", "flood_analysis", "weather", "provenance"):
        if key not in ev:
            errors.append(f"missing {key}")
    iq = ev.get("imagery_quality", {})
    if iq.get("status") not in IMAGERY_STATUSES:
        errors.append(f"bad imagery_quality.status {iq.get('status')}")
    vp = iq.get("valid_pixel_percent")
    if vp is not None and not (_num(vp) and 0.0 <= vp <= 100.0):
        errors.append("valid_pixel_percent out of range")
    for i, obs in enumerate(ev.get("ndvi", {}).get("observations", [])):
        try:
            date.fromisoformat(obs.get("date", ""))
        except (TypeError, ValueError):
            errors.append(f"ndvi.observations[{i}].date invalid")
        for k in ("mean", "median"):
            v = obs.get(k)
            if v is not None and not (_num(v) and -1.0 <= v <= 1.0):
                errors.append(f"ndvi.observations[{i}].{k} out of range")
    ch = ev.get("ndvi", {}).get("change")
    if ch is not None:
        for k in ("absolute", "percent"):
            if ch.get(k) is not None and not _num(ch[k]):
                errors.append(f"ndvi.change.{k} not numeric")
    ndvi = ev.get("ndvi", {})
    vs = ndvi.get("vegetation_status")
    if vs is not None:
        if vs not in VEGETATION_STATUSES:
            errors.append(f"bad ndvi.vegetation_status {vs}")
        elif (vs == "INSUFFICIENT_DATA") != (len(ndvi.get("observations", [])) < 2):
            errors.append("ndvi.vegetation_status must be INSUFFICIENT_DATA exactly when < 2 observations")
    fa = ev.get("flood_analysis", {})
    if fa.get("status") not in FLOOD_STATUSES:
        errors.append(f"bad flood_analysis.status {fa.get('status')}")
    if fa.get("indicator") is not None and not _num(fa["indicator"]):
        errors.append("flood_analysis.indicator not numeric")
    return errors
