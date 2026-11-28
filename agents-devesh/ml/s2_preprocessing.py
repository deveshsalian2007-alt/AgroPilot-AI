"""Deterministic Sentinel-2 preprocessing for Sen1Floods11 ``S2Hand`` chips.

Verified facts about the official v1.1 ``S2Hand`` GeoTIFFs (see
``docs/development/DATA_AUDIT_AND_ML_DATASETS.md`` section 5):

- 13 bands in Sentinel-2 **L1C** order ``B1..B8, B8A, B9..B12`` (B10 cirrus is
  present, which L2A products drop), ``int16``, shape ``(13, 512, 512)``.
- Values are top-of-atmosphere (TOA) reflectance x 10000. ``GDAL_NODATA = 0``.
- Same EPSG:4326 grid (tiepoint and ~10 m pixel scale) as ``S1Hand``/``LabelHand``.
- **No QA60 / SCL cloud band is provided.** Cloud masking here is therefore a
  conservative, documented brightness/cirrus *heuristic* ("cloud-suspect"),
  not a validated cloud product.

Rules followed:

- Nodata / invalid pixels become ``NaN`` and ``False`` in validity masks; they
  are never interpolated or replaced by a plausible value.
- NDVI = (B8 - B4) / (B8 + B4) is computed only where both bands are valid and
  the denominator is safely non-zero; everywhere else it is ``NaN``.
- NDVI from these chips is TOA (L1C) NDVI. It is not directly comparable with
  L2A surface-reflectance NDVI used for crop monitoring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

S2_BAND_NAMES = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A",
                 "B9", "B10", "B11", "B12")
S2_BAND_INDEX = {name: idx for idx, name in enumerate(S2_BAND_NAMES)}
S2_REFLECTANCE_SCALE = 10000.0  # L1C DN -> TOA reflectance
S2_NODATA_DN = 0
NDVI_DENOMINATOR_EPS = 1e-6

# Fixed normalisation for TOA reflectance (Red, NIR). Derived ONLY from
# valid, non-cloud-suspect pixels of the official *train* split
# (``validate_s2_pipeline.py --stats``, 2026-11-29: 54,950,200 train pixels,
# cloud heuristic B2>=0.20 / B10>=0.02). No valid/test data used.
S2_RED_NIR_MEAN = np.array([0.1011, 0.2517], dtype=np.float32)
S2_RED_NIR_STD = np.array([0.0465, 0.0846], dtype=np.float32)
S2_REFLECTANCE_CLIP = (0.0, 1.0)


@dataclass(frozen=True)
class CloudHeuristicConfig:
    """Thresholds (TOA reflectance) for the cloud-suspect heuristic.

    A pixel is cloud-suspect if it is very bright in the blue band (thick
    cloud) or shows elevated B10 cirrus reflectance. Thresholds are
    deliberately conservative; they flag, not diagnose.

    Calibration evidence (2026-11-29, official hand-labelled chips; label -1
    used only as a *proxy*, not cloud ground truth):
      - B2 >= 0.20 flags ~64% of label-nodata pixels vs ~6.6% of labelled pixels.
      - B10 >= 0.02 is ~0% on labelled pixels for every event except Paraguay,
        which has a real cirrus layer over labelled pixels (8 chips > 50%).
        0.012 also flagged ~10% of labelled pixels overall, so 0.02 was chosen.
    """

    enabled: bool = True
    blue_b2_min: float = 0.20
    cirrus_b10_min: float = 0.02


DEFAULT_CLOUD_CONFIG = CloudHeuristicConfig()

_DESCRIPTION_RE = re.compile(
    r'<Item name="DESCRIPTION" sample="(\d+)" role="description">([^<]+)</Item>'
)


def read_band_descriptions(path: str | Path) -> list[str] | None:
    """Return GDAL band descriptions stored in the GeoTIFF, if present."""
    with tifffile.TiffFile(str(path)) as tif:
        tag = tif.pages[0].tags.get("GDAL_METADATA")
        if tag is None:
            return None
        items = sorted((int(i), name.strip()) for i, name in _DESCRIPTION_RE.findall(str(tag.value)))
    return [name for _, name in items] or None


def load_s2_chw(path: str | Path, verify_band_order: bool = True) -> np.ndarray:
    """Load an ``S2Hand`` GeoTIFF as raw ``int16`` DN with shape ``(13, H, W)``."""
    img = tifffile.imread(str(path))
    if img.ndim == 3 and img.shape[0] != len(S2_BAND_NAMES) and img.shape[2] == len(S2_BAND_NAMES):
        img = np.transpose(img, (2, 0, 1))
    if img.ndim != 3 or img.shape[0] != len(S2_BAND_NAMES):
        raise ValueError(f"Expected 13 S2 bands in {path}, got shape {img.shape}")
    if verify_band_order:
        names = read_band_descriptions(path)
        if names is not None and tuple(names) != S2_BAND_NAMES:
            raise ValueError(f"Unexpected S2 band order in {path}: {names}")
    return img


def dn_to_reflectance(dn: np.ndarray) -> np.ndarray:
    """Convert L1C DN to TOA reflectance; nodata (``<= 0``) becomes ``NaN``."""
    dn = np.asarray(dn)
    refl = dn.astype(np.float32) / np.float32(S2_REFLECTANCE_SCALE)
    invalid = (dn <= S2_NODATA_DN) | ~np.isfinite(refl)
    refl[invalid] = np.nan
    return refl


def compute_s2_quality_masks(
    s2_dn: np.ndarray,
    cloud_config: CloudHeuristicConfig = DEFAULT_CLOUD_CONFIG,
) -> dict[str, np.ndarray]:
    """Return boolean ``(H, W)`` masks describing optical data quality.

    Keys:
        ``red_nir_nodata``: B4 or B8 is nodata/invalid.
        ``cloud_suspect``: brightness/cirrus heuristic fired (False if disabled).
        ``valid``: B4 and B8 valid and not cloud-suspect.
    """
    red = dn_to_reflectance(s2_dn[S2_BAND_INDEX["B4"]])
    nir = dn_to_reflectance(s2_dn[S2_BAND_INDEX["B8"]])
    nodata = ~np.isfinite(red) | ~np.isfinite(nir)

    if cloud_config.enabled:
        blue = dn_to_reflectance(s2_dn[S2_BAND_INDEX["B2"]])
        cirrus = dn_to_reflectance(s2_dn[S2_BAND_INDEX["B10"]])
        # NaN comparisons are False, so missing B2/B10 never *creates* a cloud flag.
        cloud = (blue >= cloud_config.blue_b2_min) | (cirrus >= cloud_config.cirrus_b10_min)
    else:
        cloud = np.zeros(nodata.shape, dtype=bool)

    return {"red_nir_nodata": nodata, "cloud_suspect": cloud & ~nodata, "valid": ~nodata & ~cloud}


def compute_ndvi(
    red: np.ndarray,
    nir: np.ndarray,
    valid_mask: np.ndarray | None = None,
    eps: float = NDVI_DENOMINATOR_EPS,
) -> np.ndarray:
    """NDVI = (NIR - Red) / (NIR + Red) on reflectance; ``NaN`` where undefined."""
    red = np.asarray(red, dtype=np.float32)
    nir = np.asarray(nir, dtype=np.float32)
    if red.shape != nir.shape:
        raise ValueError(f"Red/NIR shape mismatch: {red.shape} vs {nir.shape}")
    denominator = nir + red
    ok = np.isfinite(red) & np.isfinite(nir) & (np.abs(denominator) > eps)
    if valid_mask is not None:
        ok &= np.asarray(valid_mask, dtype=bool)
    ndvi = np.full(red.shape, np.nan, dtype=np.float32)
    ndvi[ok] = (nir[ok] - red[ok]) / denominator[ok]
    return ndvi


@dataclass
class S2RedNirResult:
    normalized: np.ndarray        # (2, H, W) float32, invalid pixels = 0.0 fill
    red_reflectance: np.ndarray   # (H, W) float32, NaN where nodata
    nir_reflectance: np.ndarray   # (H, W) float32, NaN where nodata
    ndvi: np.ndarray              # (H, W) float32, NaN where not valid
    valid_mask: np.ndarray        # (H, W) bool: usable optical measurement
    cloud_suspect: np.ndarray     # (H, W) bool
    nodata: np.ndarray            # (H, W) bool


def preprocess_s2_red_nir(
    s2_dn: np.ndarray,
    cloud_config: CloudHeuristicConfig = DEFAULT_CLOUD_CONFIG,
) -> S2RedNirResult:
    """Extract B4/B8 TOA reflectance, masks, NDVI and normalised model input.

    The normalised input uses a fill value of ``0.0`` (the train mean) at invalid
    pixels purely so tensors are finite. The fill is *not* a measurement:
    ``valid_mask`` must travel with it (as a mask channel and/or for analysis).
    """
    masks = compute_s2_quality_masks(s2_dn, cloud_config)
    red = dn_to_reflectance(s2_dn[S2_BAND_INDEX["B4"]])
    nir = dn_to_reflectance(s2_dn[S2_BAND_INDEX["B8"]])
    valid = masks["valid"]

    stacked = np.stack([red, nir], axis=0)
    stacked = np.clip(stacked, *S2_REFLECTANCE_CLIP)
    normalized = (stacked - S2_RED_NIR_MEAN[:, None, None]) / S2_RED_NIR_STD[:, None, None]
    normalized = np.where(valid[None, :, :], normalized, 0.0).astype(np.float32)

    return S2RedNirResult(
        normalized=normalized,
        red_reflectance=red,
        nir_reflectance=nir,
        ndvi=compute_ndvi(red, nir, valid_mask=valid),
        valid_mask=valid,
        cloud_suspect=masks["cloud_suspect"],
        nodata=masks["red_nir_nodata"],
    )


# --------------------------------------------------------------------------- #
# Georeferencing / alignment
# --------------------------------------------------------------------------- #

def read_geotiff_grid(path: str | Path) -> dict:
    """Read shape, pixel scale, tiepoint origin and EPSG code from GeoTIFF tags."""
    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        tags = page.tags
        if "ModelPixelScaleTag" not in tags or "ModelTiepointTag" not in tags:
            raise ValueError(f"{path} has no GeoTIFF georeferencing tags")
        scale = tuple(float(v) for v in tags["ModelPixelScaleTag"].value[:2])
        tie = tags["ModelTiepointTag"].value
        origin = (float(tie[3]), float(tie[4]))  # (lon/x, lat/y) of pixel (0, 0)
        epsg = None
        if "GeoKeyDirectoryTag" in tags:
            keys = tags["GeoKeyDirectoryTag"].value
            for i in range(4, len(keys) - 3, 4):
                if keys[i] in (2048, 3072) and keys[i + 1] == 0:
                    epsg = int(keys[i + 3])
        shape = (int(page.imagelength), int(page.imagewidth))
    return {"shape": shape, "pixel_scale": scale, "origin": origin, "epsg": epsg}


def grids_aligned(grid_a: dict, grid_b: dict, rel_tol: float = 1e-9,
                  origin_tol_pixels: float = 1e-3) -> bool:
    """True if two grids share shape, CRS, pixel size and origin (sub-pixel)."""
    if grid_a["shape"] != grid_b["shape"] or grid_a["epsg"] != grid_b["epsg"]:
        return False
    for sa, sb in zip(grid_a["pixel_scale"], grid_b["pixel_scale"]):
        if abs(sa - sb) > rel_tol * max(abs(sa), abs(sb)):
            return False
    tol = origin_tol_pixels * grid_a["pixel_scale"][0]
    return all(abs(a - b) <= tol for a, b in zip(grid_a["origin"], grid_b["origin"]))


def grid_bbox(grid: dict) -> tuple[float, float, float, float]:
    """Return (min_x, min_y, max_x, max_y) of a north-up grid."""
    x0, y0 = grid["origin"]
    sx, sy = grid["pixel_scale"]
    h, w = grid["shape"]
    return (x0, y0 - h * sy, x0 + w * sx, y0)
