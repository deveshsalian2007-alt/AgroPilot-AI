"""GEOSPATIAL_ANALYSIS stage: Sentinel-2 NDVI + Sentinel-1 gamma0 screening for ANY polygon.

GEOSPATIAL_MODE
  fixture (default)  agents-devesh synthetic fixture via evidence_service (labelled SYNTHETIC).
  live               Snehendu's engine, called unchanged:
                       agropilot_geo.engine.analyse_field(geometry, start, end, job_id, crop, language, output_dir)
                       -> GeoAnalysisResult(evidence, details, output_dir)
                     Needs numpy/rasterio/shapely (a worker container, not the API Lambda zip).
                     GEOSPATIAL_ENGINE_PATH may point at the folder that CONTAINS agropilot_geo
                     (e.g. .../geospatial-snehendu) when the package is not pip-installed.

Live mode never falls back to synthetic data: if the engine cannot be loaded the job FAILS
with GEOSPATIAL_ENGINE_UNAVAILABLE. Bad input raises the engine's RequestError/GeometryError
(-> GEOSPATIAL_INPUT_REJECTED); data-source outages come back as UNAVAILABLE/NOT_ANALYSED
evidence, never as invented numbers (contract confirmed by Snehendu, 2026-11-30).
"""
import importlib
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

log = logging.getLogger("agropilot.geo")


class GeospatialError(Exception):
    """A geospatial-stage failure that should end the job with `code`."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class GeoOutput:
    mode: str                                 # "fixture" | "live"
    evidence: Optional[Dict[str, Any]] = None  # live only; fixture evidence is built by evidence_service
    details: Dict[str, Any] = field(default_factory=dict)   # trimmed engine details (live)
    output_dir: Optional[str] = None


def mode() -> str:
    return os.getenv("GEOSPATIAL_MODE", "fixture").strip().lower()


_engine_cache: Dict[str, Tuple[Callable[..., Any], Tuple[type, ...]]] = {}


def load_engine() -> Tuple[Callable[..., Any], Tuple[type, ...]]:
    """(analyse_field, input-error classes). Raises GeospatialError if the engine is missing."""
    if "engine" in _engine_cache:
        return _engine_cache["engine"]
    extra = os.getenv("GEOSPATIAL_ENGINE_PATH", "").strip()
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    try:
        engine = importlib.import_module("agropilot_geo.engine")
        errors = importlib.import_module("agropilot_geo.errors")
    except Exception as exc:  # noqa: BLE001 - ImportError, or a missing native library (rasterio/GDAL)
        log.error("geospatial engine not importable: %s", exc)
        raise GeospatialError("GEOSPATIAL_ENGINE_UNAVAILABLE",
                              "The satellite processing engine is not available on this server.") from None
    _engine_cache["engine"] = (engine.analyse_field, (errors.RequestError,))
    return _engine_cache["engine"]


def engine_available() -> bool:
    try:
        load_engine()
        return True
    except GeospatialError:
        return False


def _trim_details(details: Dict[str, Any]) -> Dict[str, Any]:
    """Keep summaries only: DynamoDB items must stay < 400 KB (per-scene metadata dropped)."""
    s2 = details.get("sentinel2") or {}
    return {
        "processing_version": details.get("processing_version"),
        "runtime_seconds": details.get("runtime_seconds"),
        "field": details.get("field"),
        "period": details.get("period"),
        "catalogues": details.get("catalogues"),
        "sentinel2": {k: s2.get(k) for k in ("scenes_found", "scenes_usable", "catalogue_error", "timeline")},
        "vegetation": details.get("vegetation"),
        "flood": details.get("flood"),
        "api_summary": details.get("api_summary"),
        "maps": details.get("maps") or {},
    }


def run(job_id: str, geometry: Dict[str, Any], start: date, end: date, crop: str, language: str,
        output_dir: Path) -> GeoOutput:
    current = mode()
    if current == "fixture":
        return GeoOutput(mode="fixture")
    if current != "live":
        raise GeospatialError("GEOSPATIAL_ENGINE_UNAVAILABLE", f"GEOSPATIAL_MODE '{current}' is not supported.")

    analyse_field, input_errors = load_engine()
    try:
        res = analyse_field(geometry, start.isoformat(), end.isoformat(), job_id, crop=crop, language=language,
                            output_dir=str(output_dir))
    except input_errors as exc:
        raise GeospatialError("GEOSPATIAL_INPUT_REJECTED", str(exc)) from None
    except Exception:  # noqa: BLE001 - engine bug (e.g. contract self-check); details go to the log only
        log.exception("job %s: geospatial engine crashed", job_id)
        raise GeospatialError("GEOSPATIAL_FAILED", "Satellite processing failed unexpectedly.") from None
    return GeoOutput(mode="live", evidence=res.evidence, details=_trim_details(res.details or {}),
                     output_dir=getattr(res, "output_dir", None) or str(output_dir))
