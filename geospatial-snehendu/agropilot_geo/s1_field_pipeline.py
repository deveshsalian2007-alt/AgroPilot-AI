"""Real-data field analysis: GEE Sentinel-1 VV+VH Sigma0 dB -> field-level surface-water evidence.

Output layout (``<out>/field_<field_id>/``)::

    sentinel1/VV.tif, VH.tif          standardised copies (float32 dB, NaN = no data), same grid
    sentinel1/metadata.json           acquisition metadata + grid + validation
    sentinel1/previous/...            same for the earlier acquisition, if supplied
    field/field_boundary.geojson      field polygon (WGS84) with area
    field/raster_footprint.geojson    extent of the Sentinel-1 chip
    water/geospatial_water_mask.tif   threshold mask (1 water, 0 dry, 255 no data)
    water/ml_water_mask.tif, probability.tif, ml_result.json   copied from the ML adapter, only if the run is
                                      accepted (ml_result.json is kept even when rejected)
    water/previous/...                same for the previous-date ML run
    maps/water_overlay_threshold.(tif|png), maps/water_overlay_ml.(tif|png), maps/vv_quicklook.png
    result.json                       structured result for backend/frontend
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
from shapely.geometry import box, mapping, shape
from rasterio.warp import transform_geom

from .config import DEFAULT_CONFIG, PROCESSING_VERSION, GeoConfig
from .evidence import utc_now_iso
from .geometry import AnalysisGrid, parse_field_geometry, to_wgs84
from .maps import WATER_COLOURS, _save_geotiff, _save_png, _to_wgs84
from .ml_field import (FIELD_RESULT_FILE, FieldMLCheck, as_comparable, check_ml_field_result,
                       comparison_confidence, embed)
from .ml_integration import (EXPERIMENTAL_LABEL, FIELD_SCOPE, MLRunCheck, check_ml_run, comparison_blockers,
                             load_ml_result)
from .s1_sigma0 import PRODUCT, S1Pair, load_pair, write_band
from .water_stats import (DEFAULT_THRESHOLD_DB, compare_observations, field_mask_on_grid, field_statistics,
                          read_mask_on_grid, threshold_water)

INTERPRETATION_NOTE = (
    "Detected surface water is an observation from radar backscatter, not confirmed flooding or crop damage. "
    "Standing water is normal in paddy during puddling and early growth."
)


def _provenance(metadata: dict[str, Any]) -> str:
    pid = str(metadata.get("product_id", ""))
    if "SYNTHETIC" in pid.upper():
        return "SYNTHETIC"
    if re.match(r"^S1[A-D]_", pid):
        return "REAL"
    return "UNVERIFIED"


def _orbit(value: Any) -> Any:
    """GEE writes relative orbits as '92.0'; store 92 so '92' and '92.0' compare equal."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    return int(f) if f.is_integer() else f


def _field_verified(metadata: dict[str, Any]) -> Optional[bool]:
    """``field_verified`` from the GEE export (True/False), or None if the export did not record it."""
    v = str(metadata.get("field_verified", "")).strip().lower()
    return True if v in ("true", "1", "yes") else False if v in ("false", "0", "no") else None


def _codes(water: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(water.shape, 255, dtype=np.uint8)
    out[valid] = 0
    out[valid & water] = 1
    return out


def _overlay(grid: AnalysisGrid, water: np.ndarray, valid: np.ndarray, out_dir: Path, name: str,
             water_label: str = "detected surface water", dry_label: str = "observed, no surface water",
             note: Optional[str] = None) -> dict[str, Any]:
    codes = np.zeros(water.shape, dtype=np.uint8)  # 0 outside field / no data
    inside = grid.field_mask & valid
    codes[inside] = 1
    codes[inside & water] = 3
    _save_geotiff(codes, grid, out_dir / f"{name}.tif", nodata=0)
    geo, bounds = _to_wgs84(codes, grid, 0)
    rgba = np.zeros(geo.shape + (4,), dtype=np.uint8)
    for code, colour in WATER_COLOURS.items():
        rgba[geo == code] = colour
    rgba[geo == 1] = (255, 255, 255, 40)  # faint tint marks observed, dry pixels
    _save_png(rgba, out_dir / f"{name}.png")
    layer = {"png": f"maps/{name}.png", "geotiff": f"maps/{name}.tif", "bounds": bounds,
             "legend": {"type": "categorical", "classes": [
                 {"value": 1, "colour": "#ffffff", "label": dry_label},
                 {"value": 3, "colour": "#2166ac", "label": water_label}]}}
    if note:
        layer["note"] = note
    return layer


def _ml_run(*, pair: S1Pair, fmask: np.ndarray, field_area_ha: float, mask: Optional[str | Path],
            probability: Optional[str | Path], result_path: Optional[str | Path], dest: Path,
            rel: str) -> tuple[dict[str, Any], Optional[dict[str, Any]], MLRunCheck, Optional[np.ndarray],
                               Optional[np.ndarray]]:
    """Check one ML adapter run against one acquisition; compute field statistics only if it is accepted.

    Returns (block, field_statistics, check, water, valid). ``rel`` is ``dest`` relative to the output root.
    """
    doc, load_error = load_ml_result(result_path)
    chk = check_ml_run(doc, mask=mask, probability=probability, s1_metadata=pair.metadata, crs=pair.crs,
                       transform=pair.transform, shape=pair.shape, load_error=load_error)
    dest.mkdir(parents=True, exist_ok=True)
    if result_path and doc is not None:
        shutil.copyfile(result_path, dest / "ml_result.json")  # kept for traceability, also when rejected
    block: dict[str, Any] = {
        "result_type": "ml_s1_surface_water_segmentation",
        "method": "ml_segmentation",
        "status": chk.status,
        "accepted": chk.accepted,
        "experimental": True,
        "label": EXPERIMENTAL_LABEL,
        "statistics": None,
        "chip_statistics": None,
        "provenance": chk.provenance,
        "validation": chk.to_dict(),
        "result_file": f"{rel}/ml_result.json" if result_path and doc is not None else None,
    }
    if not chk.accepted:
        return block, None, chk, None, None
    water, valid, _ = read_mask_on_grid(mask, pair.crs, pair.transform, pair.shape)  # same grid: checked above
    valid &= pair.valid
    prob = None
    if probability:
        prob, _, _ = read_mask_on_grid(probability, pair.crs, pair.transform, pair.shape, probability=True)
        shutil.copyfile(probability, dest / "probability.tif")
    shutil.copyfile(mask, dest / "ml_water_mask.tif")
    stats = {**field_statistics(water, valid, fmask, pair.pixel_area_m2, field_area_ha, probability=prob),
             "scope": "field", "scope_description": FIELD_SCOPE, "experimental": True}
    block.update(statistics=stats, chip_statistics=chk.chip_statistics,
                 mask_file=f"{rel}/ml_water_mask.tif",
                 probability_file=f"{rel}/probability.tif" if probability else None)
    return block, stats, chk, water, valid


def _load_field_doc(path: Optional[str | Path]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    if not path:
        return None, None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), None
    except (OSError, ValueError) as exc:
        return None, f"{FIELD_RESULT_FILE} could not be read: {type(exc).__name__}: {exc}"


def _chip_paths(doc: Optional[dict[str, Any]], mask, probability, result_path):
    """Chip outputs linked from the field result, unless the caller passed them explicitly."""
    cr = (doc or {}).get("chip_result") or {}
    return (mask or cr.get("water_mask"), probability or cr.get("probability"),
            result_path or cr.get("result_json"))


def _attach_field_result(block: dict[str, Any], stats: Optional[dict[str, Any]], chk: MLRunCheck,
                         doc: Optional[dict[str, Any]], load_error: Optional[str], path: Optional[str | Path], *,
                         field_geometry: dict[str, Any], field_id: str, field_area_ha: float,
                         polygon_is_wgs84: bool, dest: Path, rel: str) -> FieldMLCheck:
    """Check the adapter's field result and embed it (accepted) or record why not (rejected).

    ``ml_field_result.json`` is authoritative: this module's own centre-pixel ML statistics are removed from
    the block and survive only as counts in ``cross_check``.
    """
    counts = None if stats is None else {"field": stats["field_pixel_count"], "valid": stats["valid_pixel_count"],
                                         "water": stats["water_pixel_count"]}
    fchk = check_ml_field_result(doc, field_geometry=field_geometry, field_id=field_id, field_area_ha=field_area_ha,
                                 polygon_is_wgs84=polygon_is_wgs84, chip_check=chk, geo_counts=counts,
                                 load_error=load_error)
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    if doc is not None and path:
        shutil.copyfile(path, dest / FIELD_RESULT_FILE)  # kept for audit, also when rejected
        files["field_result_file"] = f"{rel}/{FIELD_RESULT_FILE}"
        for key, name in (("field_water_mask", "field_water_mask.tif"), ("field_coverage", "field_coverage.tif")):
            src = ((doc.get("outputs") or {}).get(key))
            if fchk.accepted and src and Path(src).is_file():
                shutil.copyfile(src, dest / name)
                files[f"{key}_file"] = f"{rel}/{name}"
    block["statistics"] = None
    block["statistics_source"] = (f"water_analysis.ml_segmentation.ml_field_result.field_statistics "
                                  f"(agents-devesh {FIELD_RESULT_FILE}; authoritative)")
    block["cross_check"] = fchk.cross_check
    if fchk.accepted:
        block["ml_field_result"] = {**embed(doc), **files, "identity_rule": fchk.identity_rule}
    else:
        block["ml_field_result_rejected"] = {"status": (doc or {}).get("status"), "reasons": fchk.reasons,
                                             "error": (doc or {}).get("error"), **files,
                                             "note": "Diagnostics only; never display."}
    return fchk


def _field_comparison_blockers(latest: Optional[FieldMLCheck], previous: Optional[FieldMLCheck],
                               pair: S1Pair, prev: S1Pair) -> list[str]:
    """Extra conditions when field results are used: both accepted, both COMPLETED, identical grid."""
    out = []
    for name, chk in (("latest", latest), ("previous", previous)):
        if chk is None:
            out.append(f"no {name} ML field result supplied; both dates need one")
        elif not chk.accepted:
            out.append(f"{name} ML field result rejected")
        elif chk.status != "COMPLETED":
            out.append(f"{name} ML field result status is {chk.status}")
    if pair.crs != prev.crs or tuple(pair.transform)[:6] != tuple(prev.transform)[:6] or pair.shape != prev.shape:
        out.append("latest and previous Sentinel-1 grids differ")
    return out


def _quicklook(grid: AnalysisGrid, vv: np.ndarray, out_dir: Path) -> dict[str, Any]:
    """Greyscale VV (-25..0 dB) of the whole chip with the field outline in yellow."""
    scaled = np.clip((np.nan_to_num(vv, nan=-25.0) + 25.0) / 25.0, 0, 1)
    edge = grid.field_mask & ~(np.roll(grid.field_mask, 1, 0) & np.roll(grid.field_mask, -1, 0)
                               & np.roll(grid.field_mask, 1, 1) & np.roll(grid.field_mask, -1, 1))
    codes = (1 + scaled * 249).astype(np.uint8)  # 1..250 = backscatter; 0 = no data; 255 = field edge
    codes[edge] = 255
    codes[~np.isfinite(vv)] = 0
    geo, bounds = _to_wgs84(codes, grid, 0)
    rgba = np.stack([geo, geo, geo, np.full(geo.shape, 255, np.uint8)], axis=-1)
    rgba[geo == 255] = (255, 221, 0, 255)
    rgba[geo == 0] = (0, 0, 0, 0)
    _save_png(rgba, out_dir / "vv_quicklook.png")
    return {"png": "maps/vv_quicklook.png", "bounds": bounds, "note": "VV sigma0, -25 dB black to 0 dB white; "
            "yellow = field boundary"}


def _acquisition(pair: S1Pair) -> dict[str, Any]:
    md = dict(pair.metadata)
    return {
        "product_id": md.get("product_id"),
        "acquisition_start": md.get("acquisition_start"),
        "platform": md.get("platform"),
        "instrument_mode": md.get("instrument_mode"),
        "polarisations": md.get("polarisations"),
        "orbit_pass": md.get("orbit_pass"),
        "relative_orbit": _orbit(md.get("relative_orbit")),
        "backscatter_coefficient": md.get("backscatter", PRODUCT["backscatter_coefficient"]),
        "units": md.get("units", PRODUCT["units"]),
        "processing_source": md.get("source", PRODUCT["source"]),
        "gee_preprocessing": md.get("gee_preprocessing"),
        "speckle_filter_applied_to_ml_inputs": False,
        "crs": pair.report.info.get("crs"),
        "resolution_m": pair.report.info.get("resolution_m"),
        "nodata": "NaN in standardised VV.tif/VH.tif (source sentinel -9999)",
        "metadata_supplied": bool(md),
        "field_boundary_verified": _field_verified(md),
        "field_boundary_source": md.get("field_boundary_source") or "manual_export",
        "retrieval_method": md.get("retrieval_method") or "MANUAL_EXPORT",
        "data_provenance": _provenance(md),
    }


def _write_s1(pair: S1Pair, dest: Path) -> dict[str, str]:
    write_band(pair.vv, pair, dest / "VV.tif", "VV")
    write_band(pair.vh, pair, dest / "VH.tif", "VH")
    (dest / "metadata.json").write_text(json.dumps({**_acquisition(pair), "source_metadata": pair.metadata,
                                                    "validation": pair.report.to_dict()}, indent=2),
                                        encoding="utf-8")
    return {"vv": str(dest / "VV.tif"), "vh": str(dest / "VH.tif"), "metadata": str(dest / "metadata.json")}


def _threshold_stats(pair: S1Pair, fmask: np.ndarray, area_ha: float, threshold_db: float,
                     speckle_window: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    water, valid = threshold_water(pair.vv, threshold_db, speckle_window)
    valid &= pair.valid
    return field_statistics(water, valid, fmask, pair.pixel_area_m2, area_ha), water, valid


def analyse_s1_field(
    *,
    vv: str | Path,
    vh: str | Path,
    field_geometry: dict[str, Any],
    field_id: str,
    out_dir: str | Path,
    metadata: Optional[str | Path] = None,
    field_crs: Optional[str] = None,
    ml_mask: Optional[str | Path] = None,
    ml_probability: Optional[str | Path] = None,
    ml_result: Optional[str | Path] = None,
    prev_vv: Optional[str | Path] = None,
    prev_vh: Optional[str | Path] = None,
    prev_metadata: Optional[str | Path] = None,
    prev_ml_mask: Optional[str | Path] = None,
    prev_ml_result: Optional[str | Path] = None,
    prev_ml_probability: Optional[str | Path] = None,
    ml_field_result: Optional[str | Path] = None,
    prev_ml_field_result: Optional[str | Path] = None,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    speckle_window: int = 3,
    config: Optional[GeoConfig] = None,
) -> dict[str, Any]:
    config = config or DEFAULT_CONFIG
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", field_id)
    root = Path(out_dir) / f"field_{safe_id}"
    (root / "maps").mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    field_wgs84 = to_wgs84(field_geometry, field_crs)
    fg = parse_field_geometry(field_wgs84, config)
    (root / "field").mkdir(parents=True, exist_ok=True)
    (root / "field" / "field_boundary.geojson").write_text(json.dumps({
        "type": "Feature", "geometry": fg.geojson,
        "properties": {"field_id": field_id, "area_ha": fg.area_ha, "area_crs": fg.utm_crs,
                       "input_crs": field_crs or "EPSG:4326"}}, indent=2), encoding="utf-8")

    pair = load_pair(vv, vh, metadata)
    result: dict[str, Any] = {
        "result_type": "geospatial_s1_field_water_analysis",
        "processing_version": PROCESSING_VERSION,
        "generated_at": utc_now_iso(),
        "field_id": field_id,
        "field": {"total_field_area_ha": fg.area_ha, "area_crs": fg.utm_crs,
                  "centroid": {"latitude": fg.centroid_lat, "longitude": fg.centroid_lon},
                  "boundary_file": "field/field_boundary.geojson"},
        "acquisition": _acquisition(pair),
        "validation": pair.report.to_dict(),
        "interpretation_note": INTERPRETATION_NOTE,
    }
    if not pair.report.ok:
        result.update(status="FAILED", warnings=pair.report.warnings)
        (root / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    s1_files = _write_s1(pair, root / "sentinel1")
    fmask = field_mask_on_grid(fg.geojson, pair.crs, pair.transform, pair.shape)
    grid = AnalysisGrid(crs=pair.crs, transform=pair.transform, width=pair.shape[1], height=pair.shape[0],
                        field_mask=fmask)

    # Raster footprint and how much of the field it covers
    w, s, e, n = grid.bounds
    footprint_utm = box(w, s, e, n)
    footprint = transform_geom(pair.crs, "EPSG:4326", mapping(footprint_utm))
    (root / "field" / "raster_footprint.geojson").write_text(json.dumps(
        {"type": "Feature", "geometry": footprint, "properties": {"crs": pair.crs}}, indent=2), encoding="utf-8")
    field_in_crs = shape(transform_geom("EPSG:4326", pair.crs, fg.geojson))
    coverage = field_in_crs.intersection(footprint_utm).area / field_in_crs.area if field_in_crs.area else 0.0
    if coverage < 0.999:
        warnings.append(f"The Sentinel-1 chip covers only {coverage:.1%} of the field polygon.")

    # A. Threshold screening on this acquisition
    thr, thr_water, thr_valid = _threshold_stats(pair, fmask, fg.area_ha, threshold_db, speckle_window)
    (root / "water").mkdir(parents=True, exist_ok=True)
    _save_geotiff(_codes(thr_water, thr_valid), grid, root / "water" / "geospatial_water_mask.tif", nodata=255)
    maps = {"threshold": _overlay(grid, thr_water, thr_valid, root / "maps", "water_overlay_threshold"),
            "vv_quicklook": _quicklook(grid, pair.vv, root / "maps")}
    threshold_block = {
        "method": "threshold_sigma0_vv",
        "input_product": "GEE COPERNICUS/S1_GRD VV sigma0 dB (no extra log transform)",
        "threshold_db": threshold_db,
        "speckle_filter": f"{speckle_window}x{speckle_window} median, applied for this mask only",
        "note": "Threshold originally tuned on RTC gamma0; on sigma0 the same -18 dB is a slightly stricter "
                "cut over flat terrain (gamma0 is about 1-2 dB above sigma0 at IW incidence angles).",
        "statistics": {**thr, "scope": "field", "scope_description": FIELD_SCOPE},
        "mask_file": "water/geospatial_water_mask.tif",
    }

    # B. ML segmentation (Devesh's adapter output): separate evidence, accepted only after checks (a)/(b)
    ml_block: dict[str, Any] = {"result_type": "ml_s1_surface_water_segmentation", "status": "NOT_PROVIDED",
                                "accepted": False, "experimental": True, "label": EXPERIMENTAL_LABEL}
    ml_stats: Optional[dict[str, Any]] = None
    ml_check: Optional[MLRunCheck] = None
    field_doc: Optional[dict[str, Any]] = None
    field_chk: Optional[FieldMLCheck] = None
    polygon_is_wgs84 = field_crs in (None, "EPSG:4326", "epsg:4326")
    if ml_field_result:
        field_doc, field_err = _load_field_doc(ml_field_result)
        ml_mask, ml_probability, ml_result = _chip_paths(field_doc, ml_mask, ml_probability, ml_result)
    if ml_mask or ml_result or ml_probability or ml_field_result:
        ml_block, ml_stats, ml_check, ml_water, ml_valid = _ml_run(
            pair=pair, fmask=fmask, field_area_ha=fg.area_ha, mask=ml_mask, probability=ml_probability,
            result_path=ml_result, dest=root / "water", rel="water")
        if ml_field_result:
            field_chk = _attach_field_result(
                ml_block, ml_stats, ml_check, field_doc, field_err, ml_field_result, field_geometry=field_geometry,
                field_id=field_id, field_area_ha=fg.area_ha, polygon_is_wgs84=polygon_is_wgs84,
                dest=root / "water", rel="water")
            if not field_chk.accepted:
                warnings.append("ML field result NOT used: " + "; ".join(field_chk.reasons))
        show_ml = ml_check.accepted and (field_chk is None or (field_chk.accepted and field_chk.status == "COMPLETED"))
        if show_ml:
            maps["ml"] = _overlay(grid, ml_water, ml_valid, root / "maps", "water_overlay_ml",
                                  water_label="predicted surface water (EXPERIMENTAL ML)",
                                  dry_label="observed, no predicted surface water (EXPERIMENTAL ML)",
                                  note=EXPERIMENTAL_LABEL)
            where = ("water_analysis.ml_segmentation.ml_field_result.field_statistics" if field_chk is not None
                     else "water_analysis.ml_segmentation.statistics")
            warnings.append("ML segmentation is an EXPERIMENTAL model prediction (Sen1Floods11-trained U-Net; no "
                            f"Cauvery delta ground truth). Field-level ML numbers are in {where}; chip_statistics "
                            "cover the whole raster, not the field.")
        elif not ml_check.accepted:
            warnings.append(f"ML segmentation NOT used (status {ml_check.status}): " + "; ".join(ml_check.errors))
        warnings += ml_check.warnings

    # Temporal comparison (same field, same product, same orbit geometry)
    temporal: dict[str, Any] = {"status": "INSUFFICIENT_DATA", "reasons": ["No previous observation supplied."]}
    if prev_vv and prev_vh:
        prev = load_pair(prev_vv, prev_vh, prev_metadata)
        result["previous_acquisition"] = _acquisition(prev)
        if not prev.report.ok:
            temporal = {"status": "INSUFFICIENT_DATA",
                        "reasons": ["Previous VV/VH failed validation: " + "; ".join(prev.report.errors)]}
        else:
            _write_s1(prev, root / "sentinel1" / "previous")
            pmask = field_mask_on_grid(fg.geojson, prev.crs, prev.transform, prev.shape)
            prev_thr, _, _ = _threshold_stats(prev, pmask, fg.area_ha, threshold_db, speckle_window)
            pm, lm = result["previous_acquisition"], result["acquisition"]
            pm_c = {"orbit_pass": pm["orbit_pass"], "relative_orbit": pm["relative_orbit"],
                    "backscatter": pm["backscatter_coefficient"], "units": pm["units"],
                    "source": pm["processing_source"], "acquisition_start": pm["acquisition_start"]}
            lm_c = {"orbit_pass": lm["orbit_pass"], "relative_orbit": lm["relative_orbit"],
                    "backscatter": lm["backscatter_coefficient"], "units": lm["units"],
                    "source": lm["processing_source"], "acquisition_start": lm["acquisition_start"]}
            temporal = {"threshold_sigma0_vv": compare_observations(prev_thr, thr, pm_c, lm_c,
                                                                    "threshold_sigma0_vv")}
            prev_doc: Optional[dict[str, Any]] = None
            prev_fchk: Optional[FieldMLCheck] = None
            if prev_ml_field_result:
                prev_doc, prev_err = _load_field_doc(prev_ml_field_result)
                prev_ml_mask, prev_ml_probability, prev_ml_result = _chip_paths(
                    prev_doc, prev_ml_mask, prev_ml_probability, prev_ml_result)
            if prev_ml_mask or prev_ml_result or prev_ml_field_result:
                prev_block, prev_ml, prev_check, _, _ = _ml_run(
                    pair=prev, fmask=pmask, field_area_ha=fg.area_ha, mask=prev_ml_mask,
                    probability=prev_ml_probability, result_path=prev_ml_result, dest=root / "water" / "previous",
                    rel="water/previous")
                if prev_ml_field_result:
                    prev_fchk = _attach_field_result(
                        prev_block, prev_ml, prev_check, prev_doc, prev_err, prev_ml_field_result,
                        field_geometry=field_geometry, field_id=field_id, field_area_ha=fg.area_ha,
                        polygon_is_wgs84=polygon_is_wgs84, dest=root / "water" / "previous", rel="water/previous")
                result["previous_ml_segmentation"] = prev_block
                blockers = comparison_blockers(ml_check, prev_check)  # (c) same checkpoint + threshold
                if field_chk is not None or prev_fchk is not None:
                    blockers += _field_comparison_blockers(field_chk, prev_fchk, pair, prev)
                if blockers:
                    ml_cmp: dict[str, Any] = {"method": "ml_s1_surface_water_segmentation",
                                              "status": "INSUFFICIENT_DATA", "reasons": blockers}
                    warnings.append("ML before/after comparison refused: " + "; ".join(blockers))
                elif field_chk is not None:  # authoritative numbers: the adapter's field statistics
                    ml_cmp = compare_observations(as_comparable(prev_doc), as_comparable(field_doc), pm_c, lm_c,
                                                  "ml_s1_surface_water_segmentation")
                    ml_cmp.update(checkpoint_id=ml_check.provenance["checkpoint_id"],
                                  threshold=ml_check.provenance["threshold"],
                                  statistics_source="ml_field_result.field_statistics (both dates)")
                else:
                    ml_cmp = compare_observations(prev_ml, ml_stats, pm_c, lm_c, "ml_s1_surface_water_segmentation")
                    ml_cmp.update(checkpoint_id=ml_check.provenance["checkpoint_id"],
                                  threshold=ml_check.provenance["threshold"])
                if field_chk is not None or prev_fchk is not None:
                    usable = not blockers
                    ml_cmp["comparison_max_report_confidence"] = (
                        comparison_confidence(field_doc, prev_doc) if usable else "INSUFFICIENT")
                    ml_cmp["reliability_flags"] = {
                        "latest": ((field_doc or {}).get("reliability") or {}).get("flags"),
                        "previous": ((prev_doc or {}).get("reliability") or {}).get("flags")}
                ml_cmp.update(scope="field", experimental=True, label=EXPERIMENTAL_LABEL)
                temporal["ml_segmentation"] = ml_cmp
            temporal["status"] = ("COMPARED" if any(v.get("status") == "COMPARED" for v in temporal.values()
                                                    if isinstance(v, dict)) else "INSUFFICIENT_DATA")

    if (prev_ml_mask or prev_ml_result or prev_ml_field_result) and not (prev_vv and prev_vh):
        warnings.append("Previous-date ML files were supplied without previous VV/VH; they were not used.")
    if result["acquisition"]["data_provenance"] != "REAL":
        warnings.append(f"Data provenance is {result['acquisition']['data_provenance']}: the product ID does not "
                        "identify a real Sentinel-1 scene.")
    if result["acquisition"]["field_boundary_source"] == "request_polygon":
        warnings.append("The field boundary is the polygon supplied in the request; it has not been checked "
                        "against imagery by this module.")
    elif pair.metadata and result["acquisition"]["field_boundary_verified"] is not True:
        warnings.append("The export metadata does not record a visually verified field boundary "
                        f"(field_verified={pair.metadata.get('field_verified', 'not recorded')!r}); treat the "
                        "field-level result as a demo until the boundary is confirmed.")
    warnings += pair.report.warnings
    status = "COMPLETED" if thr["sufficient_valid_data"] else "PARTIAL"
    result.update({
        "status": status,
        "field": {**result["field"], "raster_footprint_file": "field/raster_footprint.geojson",
                  "field_coverage_by_raster": round(coverage, 4)},
        "data_quality": {"valid_observed_area_ha": thr["valid_observed_area_ha"],
                         "nodata_percentage": thr["nodata_percentage"],
                         "sufficient_for_assessment": thr["sufficient_valid_data"]},
        "water_analysis": {"threshold_sigma0_vv": threshold_block, "ml_segmentation": ml_block},
        "temporal_comparison": temporal,
        "outputs": {"sentinel1": {k: str(Path(v).relative_to(root)) for k, v in s1_files.items()},
                    "field_boundary": "field/field_boundary.geojson"},
        "map_layers": maps,
        "warnings": warnings,
    })
    (root / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
