"""Automatic Sentinel-1 sigma0 VV/VH retrieval from Google Earth Engine for any field polygon.

This is a Python port of ``gee/export_s1_vv_vh.js``. It uses the same collection, filters, chip grid,
scene choice and NoData value, but downloads directly instead of exporting to Google Drive. Its
output (``<role>_VV_<day>.tif``, ``<role>_VH_<day>.tif``, ``<role>_metadata_<day>.csv``) is what
``validate_s1_pair.py`` and ``analyse_s1_field`` already consume. Nothing in this module is
specific to one location.

* **Product:** ``COPERNICUS/S1_GRD``, IW mode, VV+VH, 10 m. Sigma0 in dB, as Earth Engine provides it:
  orbit file, border-noise removal, thermal noise removal, calibration, SRTM terrain correction and
  10*log10. There is no speckle filter and no gamma0 flattening. This is **not** the Planetary
  Computer RTC gamma0 used by ``sentinel1.py``.
* **Grid:** a ``chip_px`` x ``chip_px`` 10 m square in the field's own UTM zone, snapped to 10 m and
  centred on the field. VV and VH, and the latest and previous scenes, share this grid exactly.
* **Scenes:**
  - *latest*: the newest scene in [start, end] that covers the whole chip.
  - *previous*: the newest earlier scene with the same pass and relative orbit, at least
    ``min_gap_days`` before *latest*.
  Same-date slices are not mosaicked.
* **Access:** Earth Engine requires a Google Cloud project registered for Earth Engine. The project
  ID comes from ``project=`` or the ``AGROPILOT_EE_PROJECT`` environment variable. Credentials are
  the machine's Google application-default credentials and are never read, stored or logged here.
* **Outages never raise.** If Earth Engine cannot be reached or initialised, the result is
  ``UNAVAILABLE`` with a reason. If no scene covers the chip, it is ``NO_IMAGERY``. Invalid
  polygons or dates raise ``GeometryError`` / ``RequestError``, as in ``engine.analyse_field``.
"""

from __future__ import annotations

import csv
import logging
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Protocol, Union

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.warp import transform as warp_transform

from .config import DEFAULT_CONFIG, GeoConfig
from .errors import RequestError
from .geometry import FieldGeometry, parse_field_geometry

log = logging.getLogger("agropilot_geo")

COLLECTION = "COPERNICUS/S1_GRD"
NODATA = -9999.0
PIXEL_M = 10
DEFAULT_CHIP_PX = 256
DEFAULT_MIN_GAP_DAYS = 11
S1_START = date(2014, 10, 3)
PREPROCESSING = ("orbit file; GRD border noise removal; thermal noise removal; radiometric calibration to sigma0; "
                 "terrain correction (SRTM 30 m DEM); 10*log10 dB; no radiometric terrain flattening")
METADATA_FIELDS = (
    "field_id", "field_verified", "field_boundary_source", "role", "product_id", "acquisition_start",
    "platform", "instrument_mode", "polarisations", "orbit_pass", "relative_orbit", "resolution_meters",
    "backscatter", "units", "source", "gee_preprocessing", "speckle_filter", "crs", "crs_transform", "nodata",
    "retrieval_method",
)

DateLike = Union[str, date]


@dataclass(frozen=True)
class ChipGrid:
    crs: str
    x0: float  # west edge (m)
    y0: float  # north edge (m)
    size_px: int

    @property
    def crs_transform(self) -> list[float]:
        return [PIXEL_M, 0, self.x0, 0, -PIXEL_M, self.y0]

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        span = self.size_px * PIXEL_M
        return self.x0, self.y0 - span, self.x0 + span, self.y0


@dataclass
class S1Scene:
    product_id: str
    time_start_ms: int
    orbit_pass: str
    relative_orbit: int
    platform_number: str
    instrument_mode: str
    polarisations: list[str]
    resolution_meters: float
    covers_chip: bool

    @property
    def acquired(self) -> datetime:
        return datetime.fromtimestamp(self.time_start_ms / 1000.0, tz=timezone.utc)


class SigmaSource(Protocol):
    """What the fetcher needs from Earth Engine (a fake is used in tests)."""

    def list_scenes(self, chip: ChipGrid, start: date, end_exclusive: date) -> list[S1Scene]: ...

    def download_band(self, product_id: str, band: str, chip: ChipGrid) -> bytes: ...


@dataclass
class Sigma0Fetch:
    status: str  # OK | NO_IMAGERY | UNAVAILABLE
    reasons: list[str] = field(default_factory=list)
    latest: Optional[dict[str, str]] = None  # {"vv", "vh", "metadata"} file paths
    previous: Optional[dict[str, str]] = None
    chip: Optional[dict[str, Any]] = None
    scenes_found: int = 0
    scenes_covering_chip: int = 0
    selected: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reasons": self.reasons, "latest": self.latest, "previous": self.previous,
                "chip": self.chip, "scenes_found": self.scenes_found,
                "scenes_covering_chip": self.scenes_covering_chip, "selected": self.selected}


# ---------------------------------------------------------------- pure logic (tested offline)

def chip_grid(fieldgeom: FieldGeometry, size_px: int = DEFAULT_CHIP_PX) -> ChipGrid:
    """Same arithmetic as the GEE script: centre on the field centroid in UTM, snap to 10 m."""
    xs, ys = warp_transform("EPSG:4326", fieldgeom.utm_crs, [fieldgeom.centroid_lon], [fieldgeom.centroid_lat])
    half = size_px * PIXEL_M / 2
    x0 = math.floor((xs[0] - half) / PIXEL_M) * PIXEL_M
    y0 = math.ceil((ys[0] + half) / PIXEL_M) * PIXEL_M
    return ChipGrid(crs=fieldgeom.utm_crs, x0=float(x0), y0=float(y0), size_px=size_px)


def field_inside_chip(fieldgeom: FieldGeometry, chip: ChipGrid) -> bool:
    from shapely.geometry import box, shape
    return box(*chip.bounds).contains(shape(fieldgeom.utm_geojson))


def select_pair(scenes: list[S1Scene], min_gap_days: int = DEFAULT_MIN_GAP_DAYS
                ) -> tuple[Optional[S1Scene], Optional[S1Scene], list[str]]:
    """Latest whole-chip scene, then the newest same pass + orbit scene at least ``min_gap_days`` older."""
    reasons: list[str] = []
    usable = [s for s in scenes if s.instrument_mode == "IW" and {"VV", "VH"} <= set(s.polarisations)
              and float(s.resolution_meters) == 10 and s.covers_chip]
    if not usable:
        return None, None, reasons
    usable.sort(key=lambda s: s.time_start_ms, reverse=True)
    latest = usable[0]
    cutoff = latest.time_start_ms - min_gap_days * 86_400_000
    prev = [s for s in usable[1:] if s.orbit_pass == latest.orbit_pass
            and int(s.relative_orbit) == int(latest.relative_orbit) and s.time_start_ms < cutoff]
    if not prev:
        reasons.append(f"No earlier scene with the same pass ({latest.orbit_pass}) and relative orbit "
                       f"({latest.relative_orbit}) at least {min_gap_days} days before the latest scene in the "
                       f"requested period; no before/after comparison is possible.")
    return latest, (prev[0] if prev else None), reasons


def _parse_day(value: DateLike, name: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError as exc:
        raise RequestError(f"'{name}' must be an ISO date (YYYY-MM-DD), got '{value}'.") from exc


def _write_band(raw: bytes, band: str, chip: ChipGrid, path: Path) -> None:
    """Re-save a downloaded GeoTIFF with NoData -9999, band description and lossless DEFLATE.

    The grid is checked against the requested chip; a mismatch is an error, never resampled.
    """
    with MemoryFile(raw) as mf, mf.open() as src:
        if src.count != 1:
            raise ValueError(f"{band}: expected 1 band, got {src.count}")
        if src.width != chip.size_px or src.height != chip.size_px:
            raise ValueError(f"{band}: size {src.width}x{src.height} != chip {chip.size_px}x{chip.size_px}")
        t = src.transform
        if not np.allclose([t.a, t.b, t.c, t.d, t.e, t.f], chip.crs_transform, atol=1e-6):
            raise ValueError(f"{band}: transform {tuple(t)[:6]} != requested {chip.crs_transform}")
        if src.crs is None or src.crs.to_string().upper() != chip.crs.upper():
            raise ValueError(f"{band}: CRS {src.crs} != requested {chip.crs}")
        data = src.read(1).astype(np.float32)
        data[~np.isfinite(data)] = NODATA
        if src.nodata is not None and not math.isnan(src.nodata):
            data[data == src.nodata] = NODATA
        profile = {"driver": "GTiff", "width": src.width, "height": src.height, "count": 1, "dtype": "float32",
                   "crs": src.crs, "transform": src.transform, "nodata": NODATA, "compress": "deflate"}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
        dst.set_band_description(1, band)


def _metadata_row(scene: S1Scene, role: str, chip: ChipGrid, field_id: str) -> dict[str, Any]:
    return {
        "field_id": field_id,
        "field_verified": "",  # a farmer-drawn boundary is the request's own polygon, not a checked candidate
        "field_boundary_source": "request_polygon",
        "role": role,
        "product_id": scene.product_id,
        "acquisition_start": scene.acquired.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": f"Sentinel-1{scene.platform_number}",
        "instrument_mode": scene.instrument_mode,
        "polarisations": ",".join(scene.polarisations),
        "orbit_pass": scene.orbit_pass,
        "relative_orbit": int(scene.relative_orbit),
        "resolution_meters": scene.resolution_meters,
        "backscatter": "sigma0",
        "units": "dB",
        "source": f"Google Earth Engine {COLLECTION}",
        "gee_preprocessing": PREPROCESSING,
        "speckle_filter": "none",
        "crs": chip.crs,
        "crs_transform": ",".join(str(int(v)) if float(v).is_integer() else str(v) for v in chip.crs_transform),
        "nodata": int(NODATA),
        "retrieval_method": "AUTOMATED_API",
    }


def _save_pair(source: SigmaSource, scene: S1Scene, role: str, chip: ChipGrid, out: Path,
               field_id: str) -> dict[str, str]:
    day = scene.acquired.strftime("%Y%m%d")
    paths = {"vv": out / f"{role}_VV_{day}.tif", "vh": out / f"{role}_VH_{day}.tif",
             "metadata": out / f"{role}_metadata_{day}.csv"}
    for band in ("VV", "VH"):
        _write_band(source.download_band(scene.product_id, band, chip), band, chip, paths[band.lower()])
    with paths["metadata"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=METADATA_FIELDS)
        w.writeheader()
        w.writerow(_metadata_row(scene, role, chip, field_id))
    return {k: str(v) for k, v in paths.items()}


def fetch_s1_sigma0_pair(
    geometry: dict[str, Any],
    start: DateLike,
    end: DateLike,
    out_dir: Union[str, Path],
    *,
    field_id: str = "field",
    project: Optional[str] = None,
    chip_px: int = DEFAULT_CHIP_PX,
    min_gap_days: int = DEFAULT_MIN_GAP_DAYS,
    source: Optional[SigmaSource] = None,
    config: Optional[GeoConfig] = None,
) -> Sigma0Fetch:
    """Find and download the latest (and, if available, previous) sigma0 VV/VH pair for a field.

    ``end`` is inclusive. Raises ``GeometryError`` / ``RequestError`` for invalid input only.
    """
    config = config or DEFAULT_CONFIG
    fieldgeom = parse_field_geometry(geometry, config)
    s, e = _parse_day(start, "start"), _parse_day(end, "end")
    today = datetime.now(timezone.utc).date()
    reasons: list[str] = []
    if e > today:
        reasons.append(f"End date was in the future and has been set to today ({today.isoformat()}).")
        e = today
    if s > e:
        raise RequestError("start must be on or before end.")
    if s < S1_START:
        raise RequestError(f"Sentinel-1 GRD coverage starts in {S1_START.isoformat()}; choose a later start date.")
    if (e - s).days > config.max_period_days:
        raise RequestError(f"Analysis period is limited to {config.max_period_days} days.")
    if not (32 <= chip_px <= 1024):
        raise RequestError("chip_px must be between 32 and 1024.")

    chip = chip_grid(fieldgeom, chip_px)
    result = Sigma0Fetch(status="UNAVAILABLE", reasons=reasons,
                         chip={"crs": chip.crs, "crs_transform": chip.crs_transform, "size_px": chip.size_px,
                               "bounds_utm": list(chip.bounds)})
    if not field_inside_chip(fieldgeom, chip):
        raise RequestError(f"The field does not fit inside a {chip_px * PIXEL_M / 1000:g} km chip; "
                           f"use a larger chip_px or a smaller field.")

    if source is None:
        try:
            source = EarthEngineSigmaSource(project)
        except Exception as exc:  # noqa: BLE001 - any EE/auth/network failure is an outage, not a crash
            result.reasons.append(f"Google Earth Engine is unavailable: {_safe_error(exc, project)}")
            return result

    try:
        scenes = source.list_scenes(chip, s, e + timedelta(days=1))
    except Exception as exc:  # noqa: BLE001
        result.reasons.append(f"Earth Engine scene search failed: {_safe_error(exc, project)}")
        return result
    result.scenes_found = len(scenes)
    result.scenes_covering_chip = sum(1 for x in scenes if x.covers_chip)

    latest, previous, sel_reasons = select_pair(scenes, min_gap_days)
    if latest is None:
        result.status = "NO_IMAGERY"
        result.reasons.append(
            f"No Sentinel-1 IW VV+VH 10 m scene covers the whole {chip_px * PIXEL_M / 1000:g} km chip around the "
            f"field between {s.isoformat()} and {e.isoformat()} ({len(scenes)} scene(s) intersect it; "
            f"same-date slices are not mosaicked). Widen the date range.")
        return result
    result.reasons.extend(sel_reasons)
    result.selected = {role: {"product_id": sc.product_id, "acquisition_start":
                              sc.acquired.strftime("%Y-%m-%dT%H:%M:%SZ"), "orbit_pass": sc.orbit_pass,
                              "relative_orbit": int(sc.relative_orbit)}
                       for role, sc in (("latest", latest), ("previous", previous)) if sc is not None}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        result.latest = _save_pair(source, latest, "latest", chip, out, field_id)
    except Exception as exc:  # noqa: BLE001
        result.reasons.append(f"Download of the latest scene failed: {_safe_error(exc, project)}")
        return result
    if previous is not None:
        try:
            result.previous = _save_pair(source, previous, "previous", chip, out, field_id)
        except Exception as exc:  # noqa: BLE001
            result.reasons.append(f"Download of the previous scene failed; latest only: {_safe_error(exc, project)}")
    result.status = "OK"
    return result


def _safe_error(exc: Exception, project: Optional[str]) -> str:
    """Short error text with the Cloud project ID removed (it identifies the user's account)."""
    msg = f"{type(exc).__name__}: {exc}"
    for p in {project, os.environ.get("AGROPILOT_EE_PROJECT")}:
        if p:
            msg = msg.replace(p, "<project>")
    return msg[:400]


# ---------------------------------------------------------------- Earth Engine adapter (live only)

class EarthEngineSigmaSource:
    """Thin wrapper around the ``earthengine-api`` package (optional dependency)."""

    name = f"Google Earth Engine [{COLLECTION}]"

    def __init__(self, project: Optional[str] = None):
        import ee  # optional extra: pip install earthengine-api

        project = project or os.environ.get("AGROPILOT_EE_PROJECT") or None
        if not project:
            raise RuntimeError("No Earth Engine project: pass project= or set AGROPILOT_EE_PROJECT.")
        ee.Initialize(project=project)
        self.ee = ee

    def _region(self, chip: ChipGrid):
        ee = self.ee
        return ee.Geometry.Rectangle(list(chip.bounds), ee.Projection(chip.crs), False)

    def list_scenes(self, chip: ChipGrid, start: date, end_exclusive: date) -> list[S1Scene]:
        ee = self.ee
        region = self._region(chip)
        coll = (ee.ImageCollection(COLLECTION).filterBounds(region)
                .filterDate(start.isoformat(), end_exclusive.isoformat())
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                .filter(ee.Filter.eq("resolution_meters", 10))
                .map(lambda img: img.set("covers_chip", img.geometry().contains(region, 1))))
        cols = ["system:index", "system:time_start", "orbitProperties_pass", "relativeOrbitNumber_start",
                "platform_number", "instrumentMode", "transmitterReceiverPolarisation", "resolution_meters",
                "covers_chip"]
        rows = coll.reduceColumns(ee.Reducer.toList(len(cols)), cols).get("list").getInfo() or []
        return [S1Scene(product_id=r[0], time_start_ms=int(r[1]), orbit_pass=r[2], relative_orbit=int(r[3]),
                        platform_number=str(r[4]), instrument_mode=r[5], polarisations=list(r[6]),
                        resolution_meters=float(r[7]), covers_chip=bool(r[8])) for r in rows]

    def download_band(self, product_id: str, band: str, chip: ChipGrid) -> bytes:
        ee = self.ee
        img = ee.Image(f"{COLLECTION}/{product_id}").select(band).toFloat().unmask(NODATA, False)
        a, b, c, d, e_, f = chip.crs_transform
        return ee.data.computePixels({
            "expression": img,
            "fileFormat": "GEO_TIFF",
            "grid": {"dimensions": {"width": chip.size_px, "height": chip.size_px},
                     "affineTransform": {"scaleX": a, "shearX": b, "translateX": c,
                                         "shearY": d, "scaleY": e_, "translateY": f},
                     "crsCode": chip.crs},
        })
