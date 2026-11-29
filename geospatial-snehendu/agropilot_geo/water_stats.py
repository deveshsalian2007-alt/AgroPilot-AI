"""Field-level surface-water statistics for any water mask on a Sentinel-1 grid.

Two evidence sources are kept separate and never merged:

* ``threshold_sigma0_vv``: VV sigma0 below a dB threshold (default -18 dB),
  computed here from the GEE VV band. A 3x3 median filter is applied *only for
  this threshold mask*; the VV/VH files handed to the ML model are untouched.
* ``ml_segmentation``: the mask produced by Devesh's ML adapter
  (``water_mask.tif`` / ``probability.tif`` / ``ml_result.json``).

Percentages of observed area always use the valid-data mask as the
denominator. Detected surface water is an observation, not confirmed
flooding or crop damage: standing water is normal in paddy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom

from .sentinel1 import speckle_filter

DEFAULT_THRESHOLD_DB = -18.0
MIN_VALID_FRACTION = 0.5
MIN_WATER_PIXELS = 3


def field_mask_on_grid(field_wgs84: dict[str, Any], crs: str, transform: Affine, shape: tuple[int, int]) -> np.ndarray:
    """Pixels whose centres fall inside the field (polygon reprojected to the raster CRS)."""
    geom = transform_geom("EPSG:4326", crs, field_wgs84)
    mask = geometry_mask([geom], out_shape=shape, transform=transform, invert=True)
    if not mask.any():
        mask = geometry_mask([geom], out_shape=shape, transform=transform, invert=True, all_touched=True)
    return mask


def threshold_water(vv_db: np.ndarray, threshold_db: float = DEFAULT_THRESHOLD_DB,
                    speckle_window: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(water, valid) from VV sigma0 already in dB. No log transform is applied."""
    filtered = speckle_filter(vv_db.astype(np.float32), speckle_window)
    valid = np.isfinite(filtered)
    return (filtered < threshold_db) & valid, valid


def read_mask_on_grid(path: str | Path, crs: str, transform: Affine, shape: tuple[int, int],
                      probability: bool = False) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read an ML water mask (or probability) onto the reference grid.

    Mask: 1/True = water, 0 = not water; NaN, the file's nodata value, or any
    other value = no data. Probability: float 0..1, NaN/nodata = no data.
    """
    info: dict[str, Any] = {"path": str(path), "resampled": False}
    with rasterio.open(path) as src:
        same_grid = (src.crs and src.crs.to_string() == crs and src.shape == shape
                     and np.allclose(tuple(src.transform)[:6], tuple(transform)[:6], atol=1e-6))
        nodata = src.nodata
        if same_grid:
            arr = src.read(1).astype(np.float64)
        else:
            info["resampled"] = True
            fill = nodata if nodata is not None else (np.nan if probability else 255)
            with WarpedVRT(src, crs=crs, transform=transform, width=shape[1], height=shape[0],
                           resampling=Resampling.nearest, nodata=fill) as vrt:
                arr = vrt.read(1).astype(np.float64)
                nodata = fill
    invalid = ~np.isfinite(arr)
    if nodata is not None and np.isfinite(nodata):
        invalid |= arr == nodata
    if probability:
        invalid |= (arr < 0) | (arr > 1)
        values = np.where(invalid, np.nan, arr).astype(np.float32)
        return values, ~invalid, info
    invalid |= ~np.isin(arr, (0, 1))
    return (arr == 1) & ~invalid, ~invalid, info


def field_statistics(water: np.ndarray, valid: np.ndarray, field_mask: np.ndarray, pixel_area_m2: float,
                     total_field_area_ha: float, min_water_pixels: int = MIN_WATER_PIXELS,
                     probability: Optional[np.ndarray] = None) -> dict[str, Any]:
    """Statistics in the agreed format; percentages of observed area use valid pixels as denominator."""
    px_ha = pixel_area_m2 / 10_000.0
    field_px = int(field_mask.sum())
    valid_px = int((valid & field_mask).sum())
    water_px = int((water & valid & field_mask).sum())
    water_ha = water_px * px_ha
    out: dict[str, Any] = {
        "total_field_area_ha": round(total_field_area_ha, 4),
        "field_pixel_count": field_px,
        "valid_pixel_count": valid_px,
        "water_pixel_count": water_px,
        "valid_observed_area_ha": round(valid_px * px_ha, 4),
        "water_area_ha": round(water_ha, 4),
        "water_percentage_of_valid_area": round(100.0 * water_px / valid_px, 2) if valid_px else None,
        "water_percentage_of_total_field": (round(min(100.0, 100.0 * water_ha / total_field_area_ha), 2)
                                            if valid_px and total_field_area_ha > 0 else None),
        "nodata_percentage": round(100.0 * (field_px - valid_px) / field_px, 2) if field_px else None,
        "pixel_area_m2": round(pixel_area_m2, 2),
    }
    sufficient = field_px > 0 and valid_px / field_px >= MIN_VALID_FRACTION
    out["sufficient_valid_data"] = sufficient
    out["surface_water_detected"] = (water_px >= min_water_pixels) if sufficient else None
    out["status"] = ("INSUFFICIENT_DATA" if not sufficient
                     else "SURFACE_WATER_DETECTED" if out["surface_water_detected"] else "NO_SURFACE_WATER_DETECTED")
    if probability is not None:
        p = probability[valid & field_mask & np.isfinite(probability)]
        out["mean_water_probability"] = round(float(p.mean()), 4) if p.size else None
    return out


def compare_observations(previous: Optional[dict[str, Any]], latest: dict[str, Any],
                         prev_meta: dict[str, Any], latest_meta: dict[str, Any], method: str) -> dict[str, Any]:
    """Change in detected water between two compatible acquisitions, else INSUFFICIENT_DATA."""
    out: dict[str, Any] = {"method": method, "status": "INSUFFICIENT_DATA", "reasons": []}
    if previous is None:
        out["reasons"].append("No previous observation supplied.")
        return out
    for key in ("orbit_pass", "relative_orbit"):
        a, b = prev_meta.get(key), latest_meta.get(key)
        if a is None or b is None:
            out["reasons"].append(f"'{key}' unknown for one acquisition; geometry compatibility not verified.")
        elif str(a) != str(b):
            out["reasons"].append(f"Different {key}: {a} vs {b}; backscatter is not directly comparable.")
    for key in ("backscatter", "units", "source"):
        if prev_meta.get(key) and latest_meta.get(key) and str(prev_meta[key]) != str(latest_meta[key]):
            out["reasons"].append(f"Different {key}: {prev_meta[key]} vs {latest_meta[key]}.")
    if not (previous.get("sufficient_valid_data") and latest.get("sufficient_valid_data")):
        out["reasons"].append("One of the observations has too little valid data over the field.")
    if out["reasons"]:
        return out
    d_ha = round(latest["water_area_ha"] - previous["water_area_ha"], 4)
    d_pp = round(latest["water_percentage_of_valid_area"] - previous["water_percentage_of_valid_area"], 2)
    out.update({
        "status": "COMPARED",
        "previous_date": prev_meta.get("acquisition_start"),
        "latest_date": latest_meta.get("acquisition_start"),
        "previous_water_area_ha": previous["water_area_ha"],
        "latest_water_area_ha": latest["water_area_ha"],
        "water_area_change_ha": d_ha,
        "water_percentage_change_points": d_pp,
        "direction": "INCREASE" if d_pp >= 1.0 else "DECREASE" if d_pp <= -1.0 else "NO_CLEAR_CHANGE",
    })
    return out


def load_ml_result(path: Optional[str | Path]) -> Optional[dict[str, Any]]:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))
