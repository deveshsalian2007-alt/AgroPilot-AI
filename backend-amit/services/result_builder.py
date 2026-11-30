"""Builds the 'analysis', 'maps' and 'data_labels' parts of a job result.

The three water methods stay SEPARATE (docs/RESULT_AND_JOB_CONTRACT.md §2):

  gamma0_flood_screening  RTC gamma0 screening from the geospatial evidence. The ONLY
                          water input the agent report uses (evidence.flood_analysis).
  sigma0_threshold        Sentinel-1 sigma0 VV threshold (Snehendu's S1 pipeline).
  ml_surface_water        EXPERIMENTAL U-Net prediction on sigma0 VV/VH (Devesh's model).

Neither sigma0 section is sent to the agent, and neither changes the flood flag or the
job status. Only FIELD-level statistics are copied; the ML adapter's whole-chip numbers
(chip_statistics) are deliberately left out because they are not about the field.
Missing values stay None; nothing here computes or invents a measurement.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from services import artifact_store
from services.s1_result_service import S1Lookup, acquisition_date

NOT_AVAILABLE = "NOT_AVAILABLE"

_MAP_LAYERS = (   # (result.json map_layers key, our map id, title, experimental)
    ("threshold", "sigma0_threshold", "Surface water (Sentinel-1 sigma0 VV threshold)", False),
    ("ml", "ml_surface_water", "Predicted surface water (EXPERIMENTAL ML)", True),
    ("vv_quicklook", "s1_vv_quicklook", "Sentinel-1 VV backscatter", False),
)


# Live engine map layers (agropilot_geo.maps.write_map_layers): (engine id, our id, title)
_GEO_LAYERS = (
    ("ndvi_latest", "ndvi_latest", "NDVI, latest usable Sentinel-2 scene"),
    ("ndvi_change", "ndvi_change", "NDVI change between observations"),
    ("surface_water", "gamma0_surface_water", "Possible surface water (Sentinel-1 gamma0 screening)"),
)
_GAMMA0_DETAIL_KEYS = ("indicator_definition", "affected_area_percent", "affected_area_ha", "standing_water_fraction",
                       "valid_pixel_percent", "target_scene", "reference_scenes", "thresholds", "error")


def _geo_maps(job_id: str, geo: Any, label: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Map entries for the live engine's layers (files under the job's artifact folder)."""
    entries, files = [], {}
    if geo is None or geo.mode != "live" or not geo.output_dir:
        return entries, files
    layers = (geo.details or {}).get("maps") or {}
    for key, map_id, title in _GEO_LAYERS:
        layer = layers.get(key) or {}
        if not layer.get("png"):
            continue
        try:
            files[map_id] = artifact_store.relative_ref(Path(geo.output_dir) / layer["png"])
        except ValueError:   # output outside the artifact root: never serve it
            continue
        entries.append({"id": map_id, "title": title, "url": f"/api/results/{job_id}/maps/{map_id}",
                        "format": "png", "bounds": layer.get("bounds"), "legend": layer.get("legend"),
                        "date": layer.get("date") or layer.get("to_date"), "from_date": layer.get("from_date"),
                        "experimental": False, "data_provenance": label})
    return entries, files


def _provenance_of_evidence(evidence: Dict[str, Any]) -> str:
    prov = evidence.get("provenance") or {}
    markers = [str(prov.get("processing_version") or "")] + [str(s) for s in prov.get("sources") or []]
    return "SYNTHETIC" if any("synthetic" in m.lower() for m in markers) else "REAL"


def _unavailable(reason: str, **extra: Any) -> Dict[str, Any]:
    return {"status": NOT_AVAILABLE, "available": False, "reason": reason, "statistics": None,
            "change_since_previous": None, "map_id": None, "used_in_report": False, **extra}


def _acquisition(doc: Dict[str, Any]) -> Dict[str, Any]:
    acq = doc.get("acquisition") or {}
    d = acquisition_date(doc)
    return {"date": d.isoformat() if d else None, "product_id": acq.get("product_id"),
            "platform": acq.get("platform"), "orbit_pass": acq.get("orbit_pass"),
            "backscatter": acq.get("backscatter_coefficient"), "units": acq.get("units"),
            "source": acq.get("processing_source"),
            # GEOSPATIAL_CONTRACT.md §3 (2026-11-30): request_polygon | manual_export and
            # AUTOMATED_API | MANUAL_EXPORT. None for older runs (e.g. the demo) that predate them.
            "field_boundary_source": acq.get("field_boundary_source"),
            "retrieval_method": acq.get("retrieval_method")}


def _source(lookup: S1Lookup) -> Dict[str, Any]:
    return {"run": lookup.source_run, "result_sha256": lookup.result_sha256,
            "generated_at": (lookup.doc or {}).get("generated_at")}


def _sigma0_threshold(doc: Dict[str, Any], maps: Dict[str, Any]) -> Dict[str, Any]:
    th = (doc.get("water_analysis") or {}).get("threshold_sigma0_vv")
    if not th:
        return _unavailable("The Sentinel-1 result has no sigma0 threshold analysis.")
    stats = th.get("statistics")
    return {
        "status": (stats or {}).get("status") or doc.get("status") or NOT_AVAILABLE,
        "available": stats is not None,
        "used_in_report": False,
        "method": th.get("method"),
        "threshold_db": th.get("threshold_db"),
        "acquisition": _acquisition(doc),
        "data_provenance": (doc.get("acquisition") or {}).get("data_provenance"),
        "statistics": stats,
        "change_since_previous": (doc.get("temporal_comparison") or {}).get("threshold_sigma0_vv"),
        "map_id": "sigma0_threshold" if "sigma0_threshold" in maps else None,
        "boundary": _boundary(doc),
        "notes": [n for n in (th.get("note"), doc.get("interpretation_note")) if n],
    }


_DEFAULT_RELIABILITY = {"level": "EXPERIMENTAL", "max_report_confidence": "LOW", "flags": [],
                        "source": "backend_default"}


def _ml_view(ml: Dict[str, Any]) -> Dict[str, Any]:
    """One normalised view of the ML block. Agreed contract (Snehendu + AI/ML agent, 2026-11-30,
    pending user approval; every key optional):
      ml_segmentation.ml_field_result          Devesh's field-level result: preferred when present
      ml_segmentation.ml_field_result_rejected failed Snehendu's checks: never displayed
      ml_segmentation.cross_check              QA only: never copied to clients
      ml_segmentation.statistics               Snehendu's field stats from the chip run (today's path)
    reliability.max_report_confidence INSUFFICIENT = not for farmer-facing use: numbers and map hidden.
    A missing reliability block = EXPERIMENTAL, never above LOW."""
    field_result = ml.get("ml_field_result")
    if isinstance(field_result, dict):
        reliability = field_result.get("reliability") or dict(_DEFAULT_RELIABILITY)
        insufficient = reliability.get("max_report_confidence") == "INSUFFICIENT"
        completed = field_result.get("status") == "COMPLETED"
        usable = completed and not insufficient
        model = field_result.get("model") or {}
        chip = ml.get("provenance") or {}   # chip run: still carries within_validated_domain
        return {"usable": usable, "source": "ml_field_result",
                "warnings": [w for w in field_result.get("warnings") or [] if isinstance(w, str)],
                "status": "INSUFFICIENT_RELIABILITY" if insufficient else (field_result.get("status") or NOT_AVAILABLE),
                "statistics": field_result.get("field_statistics") if usable else None,
                "reliability": reliability, "label": field_result.get("experimental_label") or ml.get("label"),
                "model": {"name": model.get("name") or model.get("model_name") or chip.get("model_name"),
                          "checkpoint_id": model.get("checkpoint_id") or chip.get("checkpoint_id"),
                          "probability_threshold": field_result.get("threshold", chip.get("threshold")),
                          # field-level source first (Snehendu, 2026-11-30), then the chip run's provenance
                          "within_validated_domain": next(
                              (v for v in ((field_result.get("input_validation") or {}).get("within_validated_domain"),
                                           model.get("within_validated_domain"),
                                           chip.get("within_validated_domain")) if v is not None), None)},
                "reason": ("The ML model marked this result unfit for farmer-facing use (reliability INSUFFICIENT)."
                           if insufficient else None if completed else
                           f"The field-level ML prediction ended with status {field_result.get('status') or 'unknown'}.")}
    if ml.get("ml_field_result_rejected") is not None:
        return {"usable": False, "source": "ml_field_result_rejected", "status": "FIELD_RESULT_REJECTED",
                "statistics": None, "reliability": None, "label": ml.get("label"), "model": None,
                "reason": "The field-level ML prediction failed the geospatial consistency checks and is not shown."}
    reliability = ml.get("reliability") or dict(_DEFAULT_RELIABILITY)
    insufficient = reliability.get("max_report_confidence") == "INSUFFICIENT"
    usable = ml.get("accepted") is True and ml.get("status") == "COMPLETED" and not insufficient
    stats = ml.get("statistics") if usable else None   # field scope only, never chip_statistics
    prov = ml.get("provenance") or {}
    return {"usable": usable, "source": "ml_segmentation",
            "status": "INSUFFICIENT_RELIABILITY" if insufficient
            else (stats or {}).get("status") or ml.get("status") or NOT_AVAILABLE,
            "statistics": stats, "reliability": reliability, "label": ml.get("label"),
            "model": {"name": prov.get("model_name"), "checkpoint_id": prov.get("checkpoint_id"),
                      "probability_threshold": prov.get("threshold"),
                      "within_validated_domain": prov.get("within_validated_domain")},
            "reason": ("The ML model marked this result unfit for farmer-facing use (reliability INSUFFICIENT)."
                       if insufficient else None)}


def _ml_usable(ml: Dict[str, Any]) -> bool:
    return _ml_view(ml)["usable"]


def _boundary(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Demo-boundary rule (Snehendu, 2026-11-30): a manual-export boundary that is not verified
    gets a demo label on every field-level section. Older results without field_boundary_source
    count as manual_export. A request_polygon is the farmer's own boundary: no label."""
    acq = doc.get("acquisition") or {}
    source = acq.get("field_boundary_source") or "manual_export"
    verified = acq.get("field_boundary_verified") is True
    demo = source == "manual_export" and not verified
    return {"source": source, "source_recorded": acq.get("field_boundary_source") is not None,
            "verified": verified,
            "label": ("DEMO / UNVERIFIED FIELD BOUNDARY: this field outline comes from a manual export and has "
                      "not been verified; treat field-level numbers as a demonstration.") if demo else None}


def _ml_surface_water(doc: Dict[str, Any], maps: Dict[str, Any]) -> Dict[str, Any]:
    ml = (doc.get("water_analysis") or {}).get("ml_segmentation")
    if not ml:
        return _unavailable("No experimental ML prediction was run for this Sentinel-1 scene.",
                            experimental=True)
    view = _ml_view(ml)
    comparison = (doc.get("temporal_comparison") or {}).get("ml_segmentation")
    if comparison and comparison.get("comparison_max_report_confidence") == "INSUFFICIENT":
        comparison = None
    return {
        "status": view["status"],
        "reason": view["reason"],
        "reliability": view["reliability"],
        "result_source": view["source"],
        "available": view["statistics"] is not None,
        "experimental": True,
        "used_in_report": False,
        "label": view["label"],
        "boundary": _boundary(doc),
        "acquisition": _acquisition(doc),
        "data_provenance": (doc.get("acquisition") or {}).get("data_provenance"),
        "model": view["model"],
        "statistics": view["statistics"],
        "change_since_previous": comparison if view["usable"] else None,
        "map_id": "ml_surface_water" if "ml_surface_water" in maps else None,
        "validation_errors": (ml.get("validation") or {}).get("errors") or [],
        "warnings": view.get("warnings", []),
    }


def _map_entries(job_id: str, lookup: S1Lookup) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Public map entries + the private {map_id: path relative to S1_RESULTS_DIR} index."""
    entries, files = [], {}
    if lookup.doc is None:
        return entries, files
    layers = lookup.doc.get("map_layers") or {}
    provenance = (lookup.doc.get("acquisition") or {}).get("data_provenance")
    ml = (lookup.doc.get("water_analysis") or {}).get("ml_segmentation") or {}
    ml_ok = _ml_usable(ml)
    for key, map_id, title, experimental in _MAP_LAYERS:
        layer = layers.get(key) or {}
        png = layer.get("png")
        if not png or (map_id == "ml_surface_water" and not ml_ok):
            continue
        files[map_id] = f"{lookup.run_dir}/{png}".replace("\\", "/")
        entries.append({"id": map_id, "title": title, "url": f"/api/results/{job_id}/maps/{map_id}",
                        "format": "png", "bounds": layer.get("bounds"),   # [[south, west], [north, east]]
                        "legend": layer.get("legend"), "note": layer.get("note"),
                        "experimental": experimental, "data_provenance": provenance})
    return entries, files


def build(job_id: str, evidence: Dict[str, Any], lookup: S1Lookup, geo: Any = None) -> Dict[str, Any]:
    """Returns {'analysis', 'maps', 'map_files', 'data_labels', 'warnings'}.
    'map_files' is internal (stored on the job, never returned to clients).
    geo: services.geospatial_service.GeoOutput (live engine details + map layers), or None."""
    geo_label = _provenance_of_evidence(evidence)
    weather = evidence.get("weather") or {}
    details = (geo.details if geo is not None and geo.mode == "live" else None) or {}
    geo_maps, geo_files = _geo_maps(job_id, geo, geo_label)
    s1_maps, s1_files = _map_entries(job_id, lookup)
    maps, map_files = geo_maps + s1_maps, {**geo_files, **s1_files}

    flood = dict(evidence.get("flood_analysis") or {})
    gamma0 = {"status": flood.get("status") or NOT_AVAILABLE, "used_in_report": True,
              "data_provenance": geo_label, **{k: v for k, v in flood.items() if k != "status"},
              "map_id": "gamma0_surface_water" if "gamma0_surface_water" in geo_files else None}
    gamma0.update({k: (details.get("flood") or {}).get(k) for k in _GAMMA0_DETAIL_KEYS if details.get("flood")})

    if lookup.doc is None:
        sigma0 = _unavailable(lookup.reason or "Not available.")
        ml = _unavailable(lookup.reason or "Not available.", experimental=True)
    else:
        sigma0 = _sigma0_threshold(lookup.doc, map_files)
        ml = _ml_surface_water(lookup.doc, map_files)
        sigma0["source"] = ml["source"] = _source(lookup)

    warnings = list(lookup.warnings)
    if lookup.doc is not None and _boundary(lookup.doc)["label"]:
        warnings.append(_boundary(lookup.doc)["label"])
    if lookup.doc is not None:
        warnings += [w for w in lookup.doc.get("warnings") or [] if isinstance(w, str)]
    if geo_label == "SYNTHETIC":
        warnings.insert(0, "Vegetation (NDVI) and gamma0 flood screening are SYNTHETIC test data, not real "
                           "satellite observations of this field (GEOSPATIAL_MODE=fixture or synthetic sources).")

    return {
        "analysis": {
            "vegetation": {
                "data_provenance": geo_label, "imagery_quality": evidence.get("imagery_quality"),
                "ndvi": evidence.get("ndvi"),
                "vegetation_status": (details.get("api_summary") or {}).get("vegetation_status"),
                "scenes_found": (details.get("sentinel2") or {}).get("scenes_found"),
                "scenes_usable": (details.get("sentinel2") or {}).get("scenes_usable"),
                "observation_dates": (details.get("api_summary") or {}).get("observation_dates"),
                "catalogue_error": (details.get("sentinel2") or {}).get("catalogue_error"),
                "map_ids": [m for m in ("ndvi_latest", "ndvi_change") if m in geo_files],
            },
            "water": {"gamma0_flood_screening": gamma0, "sigma0_threshold": sigma0, "ml_surface_water": ml},
        },
        "maps": maps,
        "map_files": map_files,
        "data_labels": {
            "vegetation": geo_label,
            "gamma0_flood_screening": geo_label,
            "sigma0_threshold": sigma0.get("data_provenance") if sigma0["available"] else None,
            "ml_surface_water": ("EXPERIMENTAL" if ml["available"] else None),
            "weather": "REAL" if weather.get("status") not in (None, "UNAVAILABLE") else None,
        },
        "warnings": warnings,
    }
