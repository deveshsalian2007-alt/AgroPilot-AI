"""Public entry point: ``analyse_field`` runs the full geospatial workflow for one field."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from .anomaly import compare_observations
from .config import DEFAULT_CONFIG, PROCESSING_VERSION, SUPPORTED_CROPS, GeoConfig
from .errors import DataSourceError, RequestError
from .evidence import build_evidence, check_evidence, imagery_quality, ndvi_section
from .geometry import build_grid, parse_field_geometry
from .maps import write_map_layers
from .ndvi import SceneResult, analyse_scene
from .sentinel1 import FloodResult, S1Source, StacS1Source, run_flood_screening
from .sentinel2 import S2Source, StacS2Source

log = logging.getLogger("agropilot_geo")

DateLike = Union[str, date]


@dataclass
class GeoAnalysisResult:
    evidence: dict[str, Any]  # contract payload for agents-devesh
    details: dict[str, Any]  # richer metadata for backend/frontend (timeline, maps, scene IDs)
    output_dir: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {"evidence": self.evidence, "details": self.details}


def _parse_date(value: DateLike, name: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError as exc:
        raise RequestError(f"'{name}' must be an ISO date (YYYY-MM-DD), got '{value}'.") from exc


def _validate_period(start: DateLike, end: DateLike, config: GeoConfig) -> tuple[date, date, list[str]]:
    s, e = _parse_date(start, "start"), _parse_date(end, "end")
    notes: list[str] = []
    today = datetime.now(timezone.utc).date()
    if e > today:
        notes.append(f"Analysis end date was in the future and has been set to today ({today.isoformat()}).")
        e = today
    if s > e:
        raise RequestError("Analysis start date must be on or before the end date.")
    if (e - s).days > config.max_period_days:
        raise RequestError(f"Analysis period is limited to {config.max_period_days} days.")
    if s < date(2017, 3, 28):
        raise RequestError("Sentinel-2 Level-2A coverage starts in 2017; choose a later start date.")
    return s, e, notes


def analyse_field(
    geometry: dict[str, Any],
    start: DateLike,
    end: DateLike,
    job_id: str,
    crop: Optional[str] = "paddy",
    language: str = "en",
    output_dir: Optional[Union[str, Path]] = None,
    include_flood: bool = True,
    s2_source: Optional[S2Source] = None,
    s1_source: Optional[S1Source] = None,
    config: Optional[GeoConfig] = None,
) -> GeoAnalysisResult:
    """Retrieve Sentinel-2/1 observations for a field and return contract-compliant evidence.

    Raises ``RequestError`` / ``GeometryError`` for invalid input. Data-source
    outages never raise: they come back as ``UNAVAILABLE`` / ``NOT_ANALYSED``
    with an explanatory limitation, so nothing is ever invented.
    """
    t0 = time.monotonic()
    config = config or DEFAULT_CONFIG
    if not isinstance(job_id, str) or not job_id.strip():
        raise RequestError("job_id must be a non-empty string.")
    if language not in ("en", "ta"):
        raise RequestError("language must be 'en' or 'ta'.")
    crop = crop.strip().lower() if isinstance(crop, str) and crop.strip() else None
    start_d, end_d, period_notes = _validate_period(start, end, config)
    field = parse_field_geometry(geometry, config)
    grid = build_grid(field, config)
    s2 = s2_source or StacS2Source(config)
    log.info("job %s: field %.2f ha, grid %dx%d (%d px), %s..%s", job_id, field.area_ha, grid.width,
             grid.height, grid.field_pixels, start_d, end_d)

    # --- Sentinel-2: discover, mask, NDVI -------------------------------------
    catalogue_error: Optional[str] = None
    try:
        scenes = s2.find_scenes(field, start_d, end_d)
    except DataSourceError as exc:
        scenes, catalogue_error = [], str(exc)
        log.warning("job %s: Sentinel-2 catalogue error: %s", job_id, exc)
    with ThreadPoolExecutor(max_workers=max(1, config.max_workers)) as pool:
        results: list[SceneResult] = list(pool.map(lambda sc: analyse_scene(sc, grid, s2, config), scenes))
    usable = sorted((r for r in results if r.usable), key=lambda r: r.scene.date)
    log.info("job %s: %d Sentinel-2 scenes, %d usable", job_id, len(scenes), len(usable))

    change = compare_observations(results, config)
    quality = imagery_quality(results, len(scenes), start_d, end_d, config.stale_after_days,
                              config.min_valid_pixel_percent, catalogue_error)
    quality["limitations"] = period_notes + quality["limitations"]
    if crop and crop not in SUPPORTED_CROPS:
        quality["limitations"].append(
            f"Change thresholds were set for paddy; interpretation for '{crop}' is less certain."
        )

    # --- Sentinel-1: surface-water screening ----------------------------------
    if include_flood:
        flood = run_flood_screening(field, grid, start_d, end_d, s1_source or StacS1Source(config), config, crop)
    else:
        flood = FloodResult()

    sources = [r.scene.scene_id for r in usable]
    if flood.target is not None and flood.status != "NOT_ANALYSED":
        sources += [flood.target.scene_id] + [r.scene_id for r in flood.references]

    evidence = build_evidence(
        job_id=job_id, crop=crop, language=language, field=field, start=start_d, end=end_d,
        quality=quality, ndvi=ndvi_section(results, change), flood=flood, sources=sources,
    )
    problems = check_evidence(evidence)
    if problems:  # a bug in this module, not a data problem
        raise RuntimeError(f"Geospatial evidence failed contract self-check: {problems}")

    latest = usable[-1] if usable else None
    details: dict[str, Any] = {
        "job_id": job_id,
        "processing_version": PROCESSING_VERSION,
        "field": {
            "area_ha": field.area_ha,
            "centroid": {"latitude": field.centroid_lat, "longitude": field.centroid_lon},
            "utm_crs": field.utm_crs,
            "grid": {"width": grid.width, "height": grid.height, "resolution_m": grid.resolution,
                     "field_pixels": grid.field_pixels},
        },
        "period": {"start": start_d.isoformat(), "end": end_d.isoformat()},
        "catalogues": {"sentinel2": getattr(s2, "name", type(s2).__name__),
                       "sentinel1": getattr(s1_source, "name", None) if s1_source else
                       (f"{config.s1_stac_url} [{config.s1_collection}]" if include_flood else None)},
        "sentinel2": {
            "scenes_found": len(scenes),
            "scenes_usable": len(usable),
            "catalogue_error": catalogue_error,
            "timeline": [r.summary() for r in sorted(results, key=lambda r: r.scene.date)],
            "scenes": [r.scene.metadata() for r in sorted(results, key=lambda r: r.scene.date)],
            "masking": {"scl_valid_classes": list(config.scl_valid_classes),
                        "scl_cloud_classes": list(config.scl_cloud_classes),
                        "cloud_dilation_px": config.cloud_dilation_px,
                        "min_valid_pixel_percent": config.min_valid_pixel_percent},
        },
        "vegetation": {**change.summary(), "thresholds": {
            "decline_abs": config.decline_abs_threshold, "increase_abs": config.increase_abs_threshold,
            "pixel_decline": config.pixel_decline_threshold,
            "pixel_decline_fraction_flag": config.pixel_decline_fraction_flag}},
        "flood": flood.summary(config),
        "api_summary": {
            "field_id": None,
            "crop": crop,
            "ndvi": {
                "previous": next((r.median for r in usable if r.scene.date == change.previous_date), None),
                "previous_date": change.previous_date,
                "current": latest.median if latest else None,
                "current_date": latest.scene.date if latest else None,
                "change_percent": change.recent_percent,
            },
            "vegetation_status": change.vegetation_status,
            "flood_analysis": {"status": flood.status,
                               "affected_area_percent": round(flood.indicator * 100, 1)
                               if flood.indicator is not None else None},
            "imagery_quality": quality["status"],
            "observation_dates": [r.scene.date for r in usable],
        },
        "maps": {},
    }

    out_path: Optional[Path] = None
    if output_dir is not None:
        out_path = Path(output_dir)
        details["maps"] = write_map_layers(
            out_path, grid,
            ndvi=latest.ndvi if latest else None,
            ndvi_valid=latest.valid_mask if latest else None,
            ndvi_date=latest.scene.date if latest else None,
            change=change.change_map,
            change_dates=(change.previous_date, change.latest_date),
            water_mask=flood.water_mask,
            water_date=flood.target.date if flood.target else None,
        )
    details["runtime_seconds"] = round(time.monotonic() - t0, 2)

    if out_path is not None:
        (out_path / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        (out_path / "result.json").write_text(json.dumps({"evidence": evidence, "details": details}, indent=2),
                                              encoding="utf-8")
    return GeoAnalysisResult(evidence=evidence, details=details, output_dir=str(out_path) if out_path else None)
