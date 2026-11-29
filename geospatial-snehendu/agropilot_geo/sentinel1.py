"""Sentinel-1 radar screening for *possible* surface water / inundation.

Method (``s1_rtc_vv_threshold_change``):
1. Use radiometrically terrain-corrected (RTC) gamma-nought VV backscatter, so
   dates from the same orbit are directly comparable.
2. Convert to dB and apply a 3x3 median filter to suppress speckle.
3. A pixel is *standing water* if VV < -18 dB (smooth open water reflects the
   radar pulse away from the sensor).
4. It is flagged as *possible new inundation* only if it is also at least 3 dB
   darker than a reference (median of up to three earlier acquisitions from the
   same relative orbit and pass direction) and was not already water in that
   reference. This avoids treating a single raw image difference as flooding.

The output is a screening indicator with explicit caveats, never confirmed
flood damage.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Optional, Protocol

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from shapely.geometry import shape

from .config import GeoConfig
from .errors import DataSourceError
from .geometry import AnalysisGrid, FieldGeometry
from .raster_io import read_band_on_grid
from .stac import PlanetaryComputerSigner, StacClient, redact_url

log = logging.getLogger("agropilot_geo")

S1_NODATA = -32768.0
MASK_OUTSIDE, MASK_DRY, MASK_STANDING, MASK_FLAGGED = 0, 1, 2, 3


@dataclass(frozen=True)
class S1Scene:
    scene_id: str
    datetime: str
    date: str
    orbit_state: Optional[str]
    relative_orbit: Optional[int]
    platform: Optional[str]
    vv_href: str
    footprint: Optional[dict[str, Any]] = None

    @property
    def orbit_key(self) -> tuple:
        return (self.orbit_state, self.relative_orbit)

    def metadata(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "datetime": self.datetime,
            "platform": self.platform,
            "orbit_state": self.orbit_state,
            "relative_orbit": self.relative_orbit,
            "vv_href": redact_url(self.vv_href),
        }


class S1Source(Protocol):
    name: str

    def find_scenes(self, field: FieldGeometry, start: date, end: date) -> list[S1Scene]: ...

    def read_vv(self, scene: S1Scene, grid: AnalysisGrid) -> np.ndarray: ...


def scene_from_item(item: dict[str, Any]) -> Optional[S1Scene]:
    props = item.get("properties") or {}
    vv = (item.get("assets") or {}).get("vv")
    if not vv or not vv.get("href") or not props.get("datetime"):
        return None
    rel = props.get("sat:relative_orbit")
    return S1Scene(
        scene_id=str(item.get("id")),
        datetime=str(props["datetime"]),
        date=str(props["datetime"])[:10],
        orbit_state=props.get("sat:orbit_state"),
        relative_orbit=int(rel) if rel is not None else None,
        platform=props.get("platform"),
        vv_href=vv["href"],
        footprint=item.get("geometry"),
    )


def dedupe_scenes(scenes: list[S1Scene], field: FieldGeometry) -> list[S1Scene]:
    """Keep one frame per (date, orbit), preferring the frame that fully contains the field."""
    fshape = field.shapely
    groups: dict[tuple, list[S1Scene]] = {}
    for s in scenes:
        groups.setdefault((s.date, s.orbit_key), []).append(s)

    def rank(s: S1Scene) -> tuple:
        try:
            fp = shape(s.footprint) if s.footprint else None
            return (not (fp is not None and fp.contains(fshape)), -(fp.intersection(fshape).area if fp else 0.0))
        except Exception:  # noqa: BLE001
            return (True, 0.0)

    return sorted((sorted(g, key=rank)[0] for g in groups.values()), key=lambda s: s.datetime)


class StacS1Source:
    """Sentinel-1 RTC (VV, gamma0, linear power) from Microsoft Planetary Computer; anonymous signed reads."""

    def __init__(self, config: GeoConfig, client: Optional[StacClient] = None,
                 signer: Optional[PlanetaryComputerSigner] = None):
        self.config = config
        self.client = client or StacClient(config.s1_stac_url, timeout=config.http_timeout_s)
        self.signer = signer if signer is not None else PlanetaryComputerSigner(config.pc_token_url,
                                                                                 config.http_timeout_s)
        self.name = f"{self.client.url} [{config.s1_collection}]"

    def find_scenes(self, field: FieldGeometry, start: date, end: date) -> list[S1Scene]:
        items = self.client.search(self.config.s1_collection, field.geojson, start, end)
        return dedupe_scenes([s for s in (scene_from_item(i) for i in items) if s], field)

    def read_vv(self, scene: S1Scene, grid: AnalysisGrid) -> np.ndarray:
        href = self.signer.sign(scene.vv_href, self.config.s1_collection) if self.signer else scene.vv_href
        return linear_from_raw(read_band_on_grid(href, grid, nodata=S1_NODATA, resampling="nearest"))


def linear_from_raw(raw: np.ndarray) -> np.ndarray:
    arr = raw.astype(np.float32)
    arr[(arr == S1_NODATA) | ~np.isfinite(arr) | (arr <= 0)] = np.nan
    return arr


def to_db(linear: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (10.0 * np.log10(linear)).astype(np.float32)


def speckle_filter(img: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return img
    pad = window // 2
    padded = np.pad(img, pad, mode="constant", constant_values=np.nan)
    windows = sliding_window_view(padded, (window, window))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN windows -> NaN
        out = np.nanmedian(windows, axis=(-2, -1)).astype(np.float32)
    out[~np.isfinite(img)] = np.nan
    return out


@dataclass
class FloodResult:
    status: str = "NOT_ANALYSED"
    indicator: Optional[float] = None
    method: Optional[str] = None
    limitations: list[str] = field(default_factory=list)
    target: Optional[S1Scene] = None
    references: list[S1Scene] = field(default_factory=list)
    valid_pixel_percent: Optional[float] = None
    standing_water_fraction: Optional[float] = None
    affected_area_ha: Optional[float] = None
    mean_vv_db: Optional[float] = None
    water_mask: Optional[np.ndarray] = None  # MASK_* codes on the grid
    error: Optional[str] = None

    def to_evidence(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "indicator": self.indicator,
            "method": self.method,
            "limitations": list(self.limitations),
        }

    def summary(self, config: GeoConfig) -> dict[str, Any]:
        return {
            **self.to_evidence(),
            "indicator_definition": "Fraction (0-1) of valid field pixels flagged as possible new surface water.",
            "affected_area_percent": round(self.indicator * 100.0, 1) if self.indicator is not None else None,
            "affected_area_ha": self.affected_area_ha,
            "standing_water_fraction": self.standing_water_fraction,
            "valid_pixel_percent": self.valid_pixel_percent,
            "mean_vv_db": self.mean_vv_db,
            "target_scene": self.target.metadata() if self.target else None,
            "reference_scenes": [r.metadata() for r in self.references],
            "thresholds": {
                "water_vv_db": config.s1_water_db_threshold,
                "change_db": config.s1_change_db_threshold,
                "speckle_window_px": config.s1_speckle_window,
                "moderate_fraction": config.flood_moderate_fraction,
                "high_fraction": config.flood_high_fraction,
            },
            "error": self.error,
        }


def _standard_limitations(crop: Optional[str], field_pixels: int) -> list[str]:
    lims = [
        "Sentinel-1 radar screening flags possible surface water from low backscatter; it does not confirm "
        "flood damage.",
        "Flooded fields under a tall or dense crop canopy can appear brighter, not darker, on radar and may "
        "be missed.",
    ]
    if (crop or "").lower() == "paddy":
        lims.append(
            "Standing water is normal in paddy during puddling and early growth, so a positive screen may "
            "reflect managed irrigation rather than flooding."
        )
    if field_pixels < 100:
        lims.append("The field covers few 10 m radar pixels; speckle and boundary mixing reduce reliability.")
    return lims


def screen_surface_water(
    target_lin: np.ndarray,
    reference_lins: list[np.ndarray],
    field_mask: np.ndarray,
    resolution_m: float,
    config: GeoConfig,
) -> dict[str, Any]:
    """Pure-array part of the screening (unit-testable without any I/O)."""
    tgt = speckle_filter(to_db(target_lin), config.s1_speckle_window)
    water_now = tgt < config.s1_water_db_threshold
    valid = field_mask & np.isfinite(tgt)
    have_ref = len(reference_lins) > 0
    mask = np.full(field_mask.shape, MASK_OUTSIDE, dtype=np.uint8)

    if have_ref:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ref_lin = np.nanmedian(np.stack(reference_lins), axis=0).astype(np.float32)
        ref = speckle_filter(to_db(ref_lin), config.s1_speckle_window)
        valid &= np.isfinite(ref)
        ref_water = ref < config.s1_water_db_threshold
        darker = (tgt - ref) <= config.s1_change_db_threshold
        flagged = water_now & darker & ~ref_water & valid
    else:
        flagged = water_now & valid

    n_field = int(field_mask.sum())
    n_valid = int(valid.sum())
    mask[valid] = MASK_DRY
    mask[valid & water_now] = MASK_STANDING
    mask[flagged] = MASK_FLAGGED
    return {
        "valid_pixels": n_valid,
        "valid_pixel_percent": round(100.0 * n_valid / n_field, 1) if n_field else 0.0,
        "flagged_fraction": round(float(flagged.sum()) / n_valid, 3) if n_valid else None,
        "standing_fraction": round(float((water_now & valid).sum()) / n_valid, 3) if n_valid else None,
        "affected_area_ha": round(float(flagged.sum()) * resolution_m**2 / 10_000.0, 3),
        "mean_vv_db": round(float(np.nanmean(tgt[valid])), 2) if n_valid else None,
        "method": "s1_rtc_vv_threshold_change" if have_ref else "s1_rtc_vv_threshold",
        "mask": mask,
    }


def classify(fraction: Optional[float], config: GeoConfig) -> str:
    if fraction is None:
        return "INCONCLUSIVE"
    if fraction >= config.flood_high_fraction:
        return "HIGH"
    if fraction >= config.flood_moderate_fraction:
        return "MODERATE"
    return "LOW"


def run_flood_screening(
    field_geom: FieldGeometry,
    grid: AnalysisGrid,
    start: date,
    end: date,
    source: S1Source,
    config: GeoConfig,
    crop: Optional[str] = None,
) -> FloodResult:
    result = FloodResult()
    lims = _standard_limitations(crop, grid.field_pixels)
    search_start = start - timedelta(days=config.s1_reference_lookback_days)
    try:
        scenes = source.find_scenes(field_geom, search_start, end)
    except DataSourceError as exc:
        result.error = str(exc)
        result.limitations = ["Sentinel-1 catalogue could not be reached; radar screening was not performed."]
        return result

    in_period = [s for s in scenes if start.isoformat() <= s.date <= end.isoformat()]
    if not in_period:
        result.limitations = [
            f"No Sentinel-1 acquisition covered this field between {start.isoformat()} and {end.isoformat()}; "
            "radar screening was not performed."
        ]
        return result

    target = in_period[-1]
    result.target = target
    min_gap = date.fromisoformat(target.date) - timedelta(days=config.s1_reference_min_gap_days)
    oldest = date.fromisoformat(target.date) - timedelta(days=config.s1_reference_lookback_days)
    candidates = [
        s for s in scenes
        if s.orbit_key == target.orbit_key and oldest.isoformat() <= s.date <= min_gap.isoformat()
    ][-config.s1_reference_count:]

    try:
        target_lin = source.read_vv(target, grid)
    except DataSourceError as exc:
        result.status, result.error = "INCONCLUSIVE", str(exc)
        result.limitations = ["The Sentinel-1 image could not be read; radar screening is inconclusive.", *lims]
        return result

    refs: list[np.ndarray] = []
    for cand in candidates:
        try:
            refs.append(source.read_vv(cand, grid))
            result.references.append(cand)
        except DataSourceError as exc:
            log.warning("Skipping Sentinel-1 reference %s: %s", cand.scene_id, exc)

    screen = screen_surface_water(target_lin, refs, grid.field_mask, grid.resolution, config)
    result.method = screen["method"]
    result.valid_pixel_percent = screen["valid_pixel_percent"]
    result.mean_vv_db = screen["mean_vv_db"]
    result.water_mask = screen["mask"]

    if not refs:
        lims.append(
            "No earlier Sentinel-1 image from the same orbit was available, so permanent or managed water "
            "cannot be separated from new inundation."
        )
    stale_days = (end - date.fromisoformat(target.date)).days
    if stale_days > config.s1_stale_after_days:
        lims.append(f"Latest radar acquisition ({target.date}) is {stale_days} days before the end of the period.")

    if screen["valid_pixel_percent"] < config.s1_min_valid_percent or screen["flagged_fraction"] is None:
        result.status = "INCONCLUSIVE"
        lims.insert(0, "Too few valid radar pixels inside the field for a reliable screen.")
    else:
        result.indicator = screen["flagged_fraction"]
        result.standing_water_fraction = screen["standing_fraction"]
        result.affected_area_ha = screen["affected_area_ha"]
        result.status = classify(result.indicator, config)
    result.limitations = lims
    return result
