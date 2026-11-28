"""Map outputs: Leaflet-ready PNG overlays (EPSG:4326) plus analysis GeoTIFFs (UTM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject

from .geometry import AnalysisGrid

NDVI_STOPS = [(-0.2, "#a50026"), (0.0, "#d73027"), (0.2, "#fdae61"), (0.4, "#fee08b"),
              (0.6, "#a6d96a"), (0.8, "#1a9850"), (1.0, "#006837")]
CHANGE_STOPS = [(-0.4, "#b2182b"), (-0.15, "#ef8a62"), (0.0, "#f7f7f7"), (0.15, "#7fbf7b"), (0.4, "#1b7837")]
WATER_COLOURS = {1: (0, 0, 0, 0), 2: (146, 197, 222, 170), 3: (33, 102, 172, 220)}
MASKED_GREY = (128, 128, 128, 110)
TARGET_PX = 512


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def colourise(values: np.ndarray, stops: list[tuple[float, str]]) -> np.ndarray:
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    rgb = np.array([_hex(s[1]) for s in stops], dtype=np.float32)
    v = np.clip(np.nan_to_num(values, nan=xs[0]), xs[0], xs[-1])
    out = np.zeros(values.shape + (4,), dtype=np.uint8)
    for ch in range(3):
        out[..., ch] = np.interp(v, xs, rgb[:, ch]).astype(np.uint8)
    out[..., 3] = np.where(np.isfinite(values), 230, 0).astype(np.uint8)
    return out


def _to_wgs84(arr: np.ndarray, grid: AnalysisGrid, fill: float) -> tuple[np.ndarray, list[list[float]]]:
    west, south, east, north = grid.bounds
    dst_transform, w, h = calculate_default_transform(grid.crs, "EPSG:4326", grid.width, grid.height,
                                                      west, south, east, north)
    dst = np.full((h, w), fill, dtype=arr.dtype)
    reproject(arr, dst, src_transform=grid.transform, src_crs=grid.crs, dst_transform=dst_transform,
              dst_crs="EPSG:4326", resampling=Resampling.nearest, src_nodata=fill, dst_nodata=fill)
    lon0, lat0 = dst_transform.c, dst_transform.f
    lon1, lat1 = dst_transform.c + dst_transform.a * w, dst_transform.f + dst_transform.e * h
    leaflet_bounds = [[round(min(lat0, lat1), 7), round(min(lon0, lon1), 7)],
                      [round(max(lat0, lat1), 7), round(max(lon0, lon1), 7)]]
    return dst, leaflet_bounds


def _save_png(rgba: np.ndarray, path: Path) -> None:
    h, w = rgba.shape[:2]
    factor = max(1, min(16, TARGET_PX // max(h, w, 1)))
    img = Image.fromarray(rgba, "RGBA")
    if factor > 1:
        img = img.resize((w * factor, h * factor), Image.NEAREST)
    img.save(path, optimize=True)


def _save_geotiff(arr: np.ndarray, grid: AnalysisGrid, path: Path, nodata: float) -> None:
    profile = {
        "driver": "GTiff", "height": grid.height, "width": grid.width, "count": 1, "dtype": arr.dtype.name,
        "crs": grid.crs, "transform": grid.transform, "nodata": nodata, "compress": "deflate", "tiled": False,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)


def write_map_layers(
    output_dir: Path,
    grid: AnalysisGrid,
    ndvi: Optional[np.ndarray],
    ndvi_valid: Optional[np.ndarray],
    ndvi_date: Optional[str],
    change: Optional[np.ndarray],
    change_dates: tuple[Optional[str], Optional[str]],
    water_mask: Optional[np.ndarray],
    water_date: Optional[str],
) -> dict[str, Any]:
    """Write overlays; return a manifest with relative paths and Leaflet bounds for each layer."""
    output_dir.mkdir(parents=True, exist_ok=True)
    layers: dict[str, Any] = {}
    field = grid.field_mask

    if ndvi is not None and ndvi_valid is not None:
        shown = np.where(ndvi_valid, ndvi, np.nan).astype(np.float32)
        _save_geotiff(shown, grid, output_dir / "ndvi_latest.tif", nodata=np.nan)
        geo, bounds = _to_wgs84(shown, grid, np.nan)
        masked, _ = _to_wgs84((field & ~ndvi_valid).astype(np.uint8), grid, 0)
        rgba = colourise(geo, NDVI_STOPS)
        rgba[masked == 1] = MASKED_GREY
        _save_png(rgba, output_dir / "ndvi_latest.png")
        layers["ndvi_latest"] = {
            "png": "ndvi_latest.png", "geotiff": "ndvi_latest.tif", "bounds": bounds, "date": ndvi_date,
            "legend": {"type": "continuous", "stops": NDVI_STOPS, "masked_colour": "#808080",
                       "masked_label": "cloud/shadow or invalid"},
        }

    if change is not None:
        shown = np.where(field, change, np.nan).astype(np.float32)
        _save_geotiff(shown, grid, output_dir / "ndvi_change.tif", nodata=np.nan)
        geo, bounds = _to_wgs84(shown, grid, np.nan)
        _save_png(colourise(geo, CHANGE_STOPS), output_dir / "ndvi_change.png")
        layers["ndvi_change"] = {
            "png": "ndvi_change.png", "geotiff": "ndvi_change.tif", "bounds": bounds,
            "from_date": change_dates[0], "to_date": change_dates[1],
            "legend": {"type": "continuous", "stops": CHANGE_STOPS, "units": "NDVI difference"},
        }

    if water_mask is not None:
        shown = np.where(field, water_mask, 0).astype(np.uint8)
        _save_geotiff(shown, grid, output_dir / "surface_water.tif", nodata=0)
        geo, bounds = _to_wgs84(shown, grid, 0)
        rgba = np.zeros(geo.shape + (4,), dtype=np.uint8)
        for code, colour in WATER_COLOURS.items():
            rgba[geo == code] = colour
        _save_png(rgba, output_dir / "surface_water.png")
        layers["surface_water"] = {
            "png": "surface_water.png", "geotiff": "surface_water.tif", "bounds": bounds, "date": water_date,
            "legend": {"type": "categorical", "classes": [
                {"value": 2, "colour": "#92c5de", "label": "standing water, not flagged as new"},
                {"value": 3, "colour": "#2166ac", "label": "possible new surface water"},
            ]},
        }
    return layers
