"""Cloud/quality masking and NDVI statistics for one Sentinel-2 scene.

NDVI = (NIR - Red) / (NIR + Red) using surface reflectance from bands B08 (NIR,
10 m) and B04 (Red, 10 m). Pixels are kept only when the Sen2Cor Scene
Classification Layer (SCL) marks them as vegetation, bare soil or water, and
they are at least ``cloud_dilation_px`` pixels away from cloud or shadow.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import GeoConfig
from .errors import DataSourceError
from .geometry import AnalysisGrid
from .sentinel2 import S2Scene, S2Source

log = logging.getLogger("agropilot_geo")

SCL_NODATA = 0


def dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Binary dilation with a 3x3 structuring element (pure NumPy)."""
    out = mask.astype(bool).copy()
    for _ in range(max(0, iterations)):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        grown = np.zeros_like(out)
        h, w = out.shape
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                grown |= padded[dy : dy + h, dx : dx + w]
        out = grown
    return out


def scl_masks(scl: np.ndarray, config: GeoConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (valid, cloud_or_shadow, nodata) masks from the SCL band."""
    nodata = scl == SCL_NODATA
    cloud = np.isin(scl, config.scl_cloud_classes)
    valid = np.isin(scl, config.scl_valid_classes) & ~dilate(cloud, config.cloud_dilation_px)
    return valid, cloud, nodata


def to_reflectance(dn: np.ndarray, scale: float, offset: float, nodata: float) -> np.ndarray:
    dn = np.asarray(dn)
    refl = dn.astype(np.float32) * np.float32(scale) + np.float32(offset)
    return np.where(dn == nodata, np.float32(np.nan), refl).astype(np.float32)


def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """NDVI with NaN where reflectance is missing or non-physical (<= 0)."""
    red = red.astype(np.float32)
    nir = nir.astype(np.float32)
    ok = np.isfinite(red) & np.isfinite(nir) & (red > 0) & (nir > 0)
    ndvi = np.full(red.shape, np.nan, dtype=np.float32)
    ndvi[ok] = (nir[ok] - red[ok]) / (nir[ok] + red[ok])
    return ndvi


def _r(value: Optional[float], ndigits: int) -> Optional[float]:
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), ndigits)


@dataclass
class SceneResult:
    scene: S2Scene
    status: str  # USABLE | CLOUDY | NO_DATA | READ_ERROR
    field_pixels: int
    valid_pixels: int = 0
    valid_pixel_percent: Optional[float] = None
    cloud_shadow_percent: Optional[float] = None
    mean: Optional[float] = None
    median: Optional[float] = None
    p10: Optional[float] = None
    p90: Optional[float] = None
    std: Optional[float] = None
    ndvi: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None
    error: Optional[str] = None

    @property
    def usable(self) -> bool:
        return self.status == "USABLE"

    def summary(self) -> dict:
        return {
            "date": self.scene.date,
            "scene_id": self.scene.scene_id,
            "status": self.status,
            "valid_pixel_percent": self.valid_pixel_percent,
            "cloud_shadow_percent": self.cloud_shadow_percent,
            "valid_pixels": self.valid_pixels,
            "field_pixels": self.field_pixels,
            "ndvi_mean": self.mean,
            "ndvi_median": self.median,
            "ndvi_p10": self.p10,
            "ndvi_p90": self.p90,
            "ndvi_std": self.std,
            "error": self.error,
        }


def field_statistics(ndvi: np.ndarray, valid: np.ndarray) -> dict[str, Optional[float]]:
    values = ndvi[valid & np.isfinite(ndvi)]
    if values.size == 0:
        return {"mean": None, "median": None, "p10": None, "p90": None, "std": None}
    return {
        "mean": _r(values.mean(), 4),
        "median": _r(np.median(values), 4),
        "p10": _r(np.percentile(values, 10), 4),
        "p90": _r(np.percentile(values, 90), 4),
        "std": _r(values.std(), 4),
    }


def analyse_scene(scene: S2Scene, grid: AnalysisGrid, source: S2Source, config: GeoConfig) -> SceneResult:
    """Mask clouds, compute NDVI and field statistics for one scene."""
    field = grid.field_mask
    n_field = grid.field_pixels
    try:
        scl = source.read_band(scene.scl, grid)
    except DataSourceError as exc:
        return SceneResult(scene, "READ_ERROR", n_field, error=str(exc))

    valid_scl, cloud, nodata = scl_masks(scl, config)
    if nodata[field].all():
        return SceneResult(scene, "NO_DATA", n_field, valid_pixel_percent=0.0,
                           error="Field lies outside the valid swath of this scene.")

    cloud_pct = _r(100.0 * cloud[field].sum() / n_field, 1)
    pre_valid = int((valid_scl & field).sum())
    pre_pct = 100.0 * pre_valid / n_field
    if pre_pct < config.min_valid_pixel_percent or pre_valid < config.min_valid_pixels:
        return SceneResult(scene, "CLOUDY", n_field, valid_pixels=pre_valid, valid_pixel_percent=_r(pre_pct, 1),
                           cloud_shadow_percent=cloud_pct)

    try:
        red = to_reflectance(source.read_band(scene.red, grid), scene.red.scale, scene.red.offset, scene.red.nodata)
        nir = to_reflectance(source.read_band(scene.nir, grid), scene.nir.scale, scene.nir.offset, scene.nir.nodata)
    except DataSourceError as exc:
        return SceneResult(scene, "READ_ERROR", n_field, error=str(exc))

    ndvi = compute_ndvi(red, nir)
    valid = valid_scl & field & np.isfinite(ndvi)
    n_valid = int(valid.sum())
    pct = 100.0 * n_valid / n_field
    status = "USABLE" if (pct >= config.min_valid_pixel_percent and n_valid >= config.min_valid_pixels) else "CLOUDY"
    stats = field_statistics(ndvi, valid) if status == "USABLE" else {}
    return SceneResult(
        scene,
        status,
        n_field,
        valid_pixels=n_valid,
        valid_pixel_percent=_r(pct, 1),
        cloud_shadow_percent=cloud_pct,
        ndvi=ndvi if status == "USABLE" else None,
        valid_mask=valid if status == "USABLE" else None,
        **stats,
    )
