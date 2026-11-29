"""Real-data field analysis: GEE Sentinel-1 VV+VH Sigma0 dB -> field-level surface-water evidence.

Output layout (``<out>/field_<field_id>/``)::

    sentinel1/VV.tif, VH.tif          standardised copies (float32 dB, NaN = no data), same grid
    sentinel1/metadata.json           acquisition metadata + grid + validation
    sentinel1/previous/...            same for the earlier acquisition, if supplied
    field/field_boundary.geojson      field polygon (WGS84) with area
    field/raster_footprint.geojson    extent of the Sentinel-1 chip
    water/geospatial_water_mask.tif   threshold mask (1 water, 0 dry, 255 no data)
    water/ml_water_mask.tif, probability.tif, ml_result.json   copied from the ML adapter, if supplied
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
from .s1_sigma0 import PRODUCT, S1Pair, load_pair, write_band
from .water_stats import (DEFAULT_THRESHOLD_DB, compare_observations, field_mask_on_grid, field_statistics,
                          load_ml_result, read_mask_on_grid, threshold_water)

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


def _codes(water: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(water.shape, 255, dtype=np.uint8)
    out[valid] = 0
    out[valid & water] = 1
    return out


def _overlay(grid: AnalysisGrid, water: np.ndarray, valid: np.ndarray, out_dir: Path, name: str) -> dict[str, Any]:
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
    return {"png": f"maps/{name}.png", "geotiff": f"maps/{name}.tif", "bounds": bounds,
            "legend": {"type": "categorical", "classes": [
                {"value": 1, "colour": "#ffffff", "label": "observed, no surface water"},
                {"value": 3, "colour": "#2166ac", "label": "detected surface water"}]}}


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
        "relative_orbit": md.get("relative_orbit"),
        "backscatter_coefficient": md.get("backscatter", PRODUCT["backscatter_coefficient"]),
        "units": md.get("units", PRODUCT["units"]),
        "processing_source": md.get("source", PRODUCT["source"]),
        "gee_preprocessing": md.get("gee_preprocessing"),
        "speckle_filter_applied_to_ml_inputs": False,
        "crs": pair.report.info.get("crs"),
        "resolution_m": pair.report.info.get("resolution_m"),
        "nodata": "NaN in standardised VV.tif/VH.tif (source sentinel -9999)",
        "metadata_supplied": bool(md),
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
        "statistics": thr,
        "mask_file": "water/geospatial_water_mask.tif",
    }

    # B. ML segmentation (Devesh's adapter output), kept separate
    ml_block: dict[str, Any] = {"result_type": "ml_s1_surface_water_segmentation", "status": "NOT_PROVIDED"}
    ml_stats: Optional[dict[str, Any]] = None
    if ml_mask:
        ml_water, ml_valid, info = read_mask_on_grid(ml_mask, pair.crs, pair.transform, pair.shape)
        if info["resampled"]:
            warnings.append("ML water mask was not on the VV/VH grid and was resampled (nearest neighbour).")
        ml_valid &= pair.valid
        prob = None
        if ml_probability:
            prob, _, pinfo = read_mask_on_grid(ml_probability, pair.crs, pair.transform, pair.shape, probability=True)
            shutil.copyfile(ml_probability, root / "water" / "probability.tif")
        ml_stats = field_statistics(ml_water, ml_valid, fmask, pair.pixel_area_m2, fg.area_ha, probability=prob)
        shutil.copyfile(ml_mask, root / "water" / "ml_water_mask.tif")
        adapter = load_ml_result(ml_result)
        if ml_result:
            shutil.copyfile(ml_result, root / "water" / "ml_result.json")
        if adapter and adapter.get("result_type") not in (None, "ml_s1_surface_water_segmentation"):
            warnings.append(f"ml_result.json has unexpected result_type {adapter.get('result_type')!r}.")
        maps["ml"] = _overlay(grid, ml_water, ml_valid, root / "maps", "water_overlay_ml")
        ml_block = {"result_type": "ml_s1_surface_water_segmentation", "status": "COMPLETED",
                    "statistics": ml_stats, "mask_file": "water/ml_water_mask.tif",
                    "probability_file": "water/probability.tif" if ml_probability else None,
                    "adapter_result": adapter}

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
            if prev_ml_mask and ml_stats is not None:
                pw, pv, _ = read_mask_on_grid(prev_ml_mask, prev.crs, prev.transform, prev.shape)
                prev_ml = field_statistics(pw, pv & prev.valid, pmask, prev.pixel_area_m2, fg.area_ha)
                temporal["ml_segmentation"] = compare_observations(prev_ml, ml_stats, pm_c, lm_c,
                                                                   "ml_s1_surface_water_segmentation")
            temporal["status"] = ("COMPARED" if any(v.get("status") == "COMPARED" for v in temporal.values()
                                                    if isinstance(v, dict)) else "INSUFFICIENT_DATA")

    if result["acquisition"]["data_provenance"] != "REAL":
        warnings.append(f"Data provenance is {result['acquisition']['data_provenance']}: the product ID does not "
                        "identify a real Sentinel-1 scene.")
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
