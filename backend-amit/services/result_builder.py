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
from typing import Any, Dict, List, Optional, Tuple

from services.s1_result_service import S1Lookup, acquisition_date

NOT_AVAILABLE = "NOT_AVAILABLE"

_MAP_LAYERS = (   # (result.json map_layers key, our map id, title, experimental)
    ("threshold", "sigma0_threshold", "Surface water (Sentinel-1 sigma0 VV threshold)", False),
    ("ml", "ml_surface_water", "Predicted surface water (EXPERIMENTAL ML)", True),
    ("vv_quicklook", "s1_vv_quicklook", "Sentinel-1 VV backscatter", False),
)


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
            "source": acq.get("processing_source")}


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
        "notes": [n for n in (th.get("note"), doc.get("interpretation_note")) if n],
    }


def _ml_surface_water(doc: Dict[str, Any], maps: Dict[str, Any]) -> Dict[str, Any]:
    ml = (doc.get("water_analysis") or {}).get("ml_segmentation")
    if not ml:
        return _unavailable("No experimental ML prediction was run for this Sentinel-1 scene.",
                            experimental=True)
    accepted = ml.get("accepted") is True and ml.get("status") == "COMPLETED"
    stats = ml.get("statistics") if accepted else None   # field scope only, never chip_statistics
    prov = ml.get("provenance") or {}
    return {
        "status": (stats or {}).get("status") or ml.get("status") or NOT_AVAILABLE,
        "available": stats is not None,
        "experimental": True,
        "used_in_report": False,
        "label": ml.get("label"),
        "acquisition": _acquisition(doc),
        "data_provenance": (doc.get("acquisition") or {}).get("data_provenance"),
        "model": {"name": prov.get("model_name"), "checkpoint_id": prov.get("checkpoint_id"),
                  "probability_threshold": prov.get("threshold"),
                  "within_validated_domain": prov.get("within_validated_domain")},
        "statistics": stats,
        "change_since_previous": (doc.get("temporal_comparison") or {}).get("ml_segmentation") if accepted else None,
        "map_id": "ml_surface_water" if "ml_surface_water" in maps else None,
        "validation_errors": (ml.get("validation") or {}).get("errors") or [],
    }


def _map_entries(job_id: str, lookup: S1Lookup) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Public map entries + the private {map_id: path relative to S1_RESULTS_DIR} index."""
    entries, files = [], {}
    if lookup.doc is None:
        return entries, files
    layers = lookup.doc.get("map_layers") or {}
    provenance = (lookup.doc.get("acquisition") or {}).get("data_provenance")
    ml = (lookup.doc.get("water_analysis") or {}).get("ml_segmentation") or {}
    ml_ok = ml.get("accepted") is True and ml.get("status") == "COMPLETED"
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


def build(job_id: str, evidence: Dict[str, Any], lookup: S1Lookup) -> Dict[str, Any]:
    """Returns {'analysis', 'maps', 'map_files', 'data_labels', 'warnings'}.
    'map_files' is internal (stored on the job, never returned to clients)."""
    geo_label = _provenance_of_evidence(evidence)
    weather = evidence.get("weather") or {}
    maps, map_files = _map_entries(job_id, lookup)

    flood = dict(evidence.get("flood_analysis") or {})
    gamma0 = {"status": flood.get("status") or NOT_AVAILABLE, "used_in_report": True,
              "data_provenance": geo_label, **{k: v for k, v in flood.items() if k != "status"}}

    if lookup.doc is None:
        sigma0 = _unavailable(lookup.reason or "Not available.")
        ml = _unavailable(lookup.reason or "Not available.", experimental=True)
    else:
        sigma0 = _sigma0_threshold(lookup.doc, map_files)
        ml = _ml_surface_water(lookup.doc, map_files)
        sigma0["source"] = ml["source"] = _source(lookup)

    warnings = list(lookup.warnings)
    if lookup.doc is not None:
        warnings += [w for w in lookup.doc.get("warnings") or [] if isinstance(w, str)]
    if geo_label == "SYNTHETIC":
        warnings.insert(0, "Vegetation (NDVI) and gamma0 flood screening are SYNTHETIC test data: the live "
                           "Sentinel-2 / Sentinel-1 RTC engine is not connected to this server yet.")

    return {
        "analysis": {
            "vegetation": {"data_provenance": geo_label, "imagery_quality": evidence.get("imagery_quality"),
                           "ndvi": evidence.get("ndvi")},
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
