"""Sentinel-1 VV + VH Sigma0 (dB) pairs for the ML water-segmentation model.

Source: Google Earth Engine ``COPERNICUS/S1_GRD``. GEE applies thermal-noise
removal, radiometric calibration to sigma0, and terrain correction, then
stores values in dB (10*log10). The values are therefore used **as delivered**:

* no second 10*log10 (they are already dB),
* no speckle filtering, normalisation or rescaling (the ML adapter does its
  own preprocessing),
* the only change made when standardising a file is replacing the export's
  NoData sentinel (-9999) with NaN, which is what the Sen1Floods11-trained
  model treats as missing.

This is a separate product from the Planetary Computer RTC gamma0 (linear)
used by ``sentinel1.py``. The two must not be mixed.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from rasterio.transform import Affine

EXPORT_NODATA = -9999.0
PRODUCT = {
    "source": "Google Earth Engine COPERNICUS/S1_GRD",
    "backscatter_coefficient": "sigma0",
    "units": "dB",
    "speckle_filter": "none",
}


@dataclass
class BandInfo:
    path: str
    crs: Optional[str]
    transform: tuple[float, ...]
    width: int
    height: int
    dtype: str
    count: int
    nodata: Optional[float]
    resolution: tuple[float, float]
    description: Optional[str] = None  # GEE writes the band name ('VV' / 'VH') here


@dataclass
class S1Pair:
    vv: np.ndarray  # float32 dB, NaN where missing
    vh: np.ndarray
    crs: str
    transform: Affine
    metadata: dict[str, Any]
    report: "ValidationReport"

    @property
    def shape(self) -> tuple[int, int]:
        return self.vv.shape

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.vv) & np.isfinite(self.vh)

    @property
    def pixel_area_m2(self) -> float:
        return abs(self.transform.a * self.transform.e)


@dataclass
class ValidationReport:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    def error(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "info": self.info}


# ---------------------------------------------------------------------------
# Metadata exported alongside the rasters (CSV / JSON / GeoJSON from GEE)
# ---------------------------------------------------------------------------
def load_metadata(path: Optional[str | Path]) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    if p.suffix.lower() == ".csv":
        rows = list(csv.DictReader(text.splitlines()))
        row = rows[0] if rows else {}
        return {k: v for k, v in row.items() if k and k not in (".geo", "system:index") and v != ""}
    data = json.loads(text)
    if data.get("type") == "FeatureCollection":
        data = (data.get("features") or [{}])[0]
    if data.get("type") == "Feature":
        data = data.get("properties") or {}
    return dict(data)


# ---------------------------------------------------------------------------
# Reading + validation
# ---------------------------------------------------------------------------
def _band_info(path: str | Path) -> tuple[BandInfo, np.ndarray]:
    with rasterio.open(path) as src:
        info = BandInfo(
            path=str(path),
            crs=src.crs.to_string() if src.crs else None,
            transform=tuple(src.transform)[:6],
            width=src.width,
            height=src.height,
            dtype=src.dtypes[0],
            count=src.count,
            nodata=src.nodata,
            resolution=(abs(src.transform.a), abs(src.transform.e)),
            description=src.descriptions[0] if src.descriptions else None,
        )
        arr = src.read(1).astype(np.float64)
        if src.nodata is not None and np.isfinite(src.nodata):
            arr[arr == src.nodata] = np.nan
        arr[arr == EXPORT_NODATA] = np.nan
        arr[~np.isfinite(arr)] = np.nan
    return info, arr


def _stats(arr: np.ndarray) -> dict[str, Optional[float]]:
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return {"min": None, "p02": None, "median": None, "p98": None, "max": None}
    return {
        "min": round(float(v.min()), 3),
        "p02": round(float(np.percentile(v, 2)), 3),
        "median": round(float(np.median(v)), 3),
        "p98": round(float(np.percentile(v, 98)), 3),
        "max": round(float(v.max()), 3),
    }


def _check_db(name: str, arr: np.ndarray, rep: ValidationReport, expected_median: tuple[float, float]) -> None:
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        rep.error(f"{name}: no valid pixels.")
        return
    med = float(np.median(v))
    if v.min() >= 0 and np.percentile(v, 98) <= 5:
        rep.error(f"{name}: values are all >= 0 (median {med:.4f}); this looks like LINEAR power, not dB.")
        return
    if -2.0 < med < 1.0 and np.percentile(v, 2) > -5:
        rep.error(f"{name}: median {med:.3f} is near zero; values may be log10 without x10, or log applied twice.")
        return
    outside = float(np.mean((v < -50) | (v > 20)))
    if outside > 0.01:
        rep.error(f"{name}: {outside:.1%} of pixels outside the physical dB range [-50, 20].")
    lo, hi = expected_median
    if not lo <= med <= hi:
        rep.warnings.append(f"{name}: median {med:.2f} dB is outside the usual {lo}..{hi} dB for land/water scenes.")


def _name_tokens(path: str | Path) -> dict[str, Optional[str]]:
    """Role / polarisation / YYYYMMDD parsed from a GEE export name such as ``latest_VV_20261121.tif``."""
    toks = Path(path).stem.split("_")
    return {
        "role": next((t.lower() for t in toks if t.lower() in ("latest", "previous")), None),
        "polarisation": next((t for t in toks if t in ("VV", "VH")), None),
        "date": next((t for t in toks if re.fullmatch(r"(19|20)\d{6}", t)), None),
    }


def _iso_day(value: Any) -> Optional[str]:
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", str(value or ""))
    return "".join(m.groups()) if m else None


def _product_day(product_id: Any) -> Optional[str]:
    m = re.search(r"_(\d{8})T\d{6}_", str(product_id or ""))
    return m.group(1) if m else None


def check_acquisition_consistency(vv: BandInfo, vh: BandInfo, metadata: dict[str, Any],
                                  rep: ValidationReport) -> None:
    """VV and VH must come from the same acquisition, and match the metadata's date and role.

    Uses what an Earth Engine export actually carries: the role/band/date in the
    file name, the band description, and the metadata acquisition_start/product_id.
    """
    names = {"VV": _name_tokens(vv.path), "VH": _name_tokens(vh.path)}
    for expected, inf in (("VV", vv), ("VH", vh)):
        pol = names[expected]["polarisation"]
        if pol and pol != expected:
            rep.error(f"File passed as {expected} is named {Path(inf.path).name!r} ({pol}); VV/VH look swapped.")
        desc = (inf.description or "").split()
        if desc and desc[0].upper() in ("VV", "VH") and desc[0].upper() != expected:
            rep.error(f"File passed as {expected} has band description {inf.description!r}; VV/VH look swapped.")

    dv, dh = names["VV"]["date"], names["VH"]["date"]
    if dv and dh and dv != dh:
        rep.error(f"VV/VH file-name dates differ ({dv} vs {dh}): they are from different acquisitions.")
    elif not (dv and dh):
        rep.warnings.append("Acquisition date missing from the VV and/or VH file name; date pairing not verified.")
    rv, rh = names["VV"]["role"], names["VH"]["role"]
    if rv and rh and rv != rh:
        rep.error(f"VV/VH file-name roles differ ({rv} vs {rh}).")

    acq_day = _iso_day(metadata.get("acquisition_start"))
    pid_day = _product_day(metadata.get("product_id"))
    if acq_day and pid_day and acq_day != pid_day:
        rep.error(f"Metadata acquisition_start ({acq_day}) does not match the product ID date ({pid_day}).")
    for band, d in (("VV", dv), ("VH", dh)):
        if d and acq_day and d != acq_day:
            rep.error(f"{band} file-name date {d} does not match metadata acquisition_start {acq_day}.")
    md_role = str(metadata.get("role", "")).lower() or None
    for band, r in (("VV", rv), ("VH", rh)):
        if r and md_role and r != md_role:
            rep.error(f"{band} file-name role {r!r} does not match metadata role {md_role!r}.")
    rep.info["acquisition_consistency"] = {
        "file_dates": {"VV": dv, "VH": dh}, "file_roles": {"VV": rv, "VH": rh},
        "band_descriptions": {"VV": vv.description, "VH": vh.description},
        "metadata_acquisition_day": acq_day, "product_id_day": pid_day, "metadata_role": md_role,
    }


def check_metadata_grid(info: BandInfo, metadata: dict[str, Any], rep: ValidationReport) -> None:
    """Metadata CRS / crs_transform / nodata must describe the raster actually delivered."""
    out: dict[str, Any] = {}
    md_crs = metadata.get("crs")
    if md_crs and info.crs:
        try:
            same = rasterio.crs.CRS.from_user_input(md_crs) == rasterio.crs.CRS.from_string(info.crs)
            out["crs_match"] = same
            if not same:
                rep.error(f"Metadata CRS {md_crs} differs from raster CRS {info.crs}.")
        except rasterio.errors.CRSError:
            rep.warnings.append(f"Metadata CRS {md_crs!r} could not be parsed; not cross-checked.")
    elif not md_crs:
        rep.warnings.append("Metadata has no 'crs'; raster CRS not cross-checked.")
    md_tr = metadata.get("crs_transform")
    if md_tr:
        try:
            vals = [float(x) for x in str(md_tr).strip("[]() ").split(",")]
            if len(vals) != 6:
                raise ValueError
            same = bool(np.allclose(vals, info.transform, atol=1e-6))
            out["transform_match"] = same
            if not same:
                rep.error(f"Metadata crs_transform {vals} differs from raster transform {list(info.transform)}.")
        except ValueError:
            rep.warnings.append(f"Metadata crs_transform {md_tr!r} is not 6 numbers; not cross-checked.")
    else:
        rep.warnings.append("Metadata has no 'crs_transform'; raster grid not cross-checked.")
    md_nd = metadata.get("nodata")
    if md_nd not in (None, "") and info.nodata is not None:
        try:
            if float(md_nd) != float(info.nodata):
                rep.warnings.append(f"Metadata nodata {md_nd} differs from raster nodata {info.nodata}.")
        except ValueError:
            pass
    rep.info["metadata_grid_check"] = out


def validate_pair(vv_path: str | Path, vh_path: str | Path, metadata: Optional[dict[str, Any]] = None,
                  expected_resolution_m: float = 10.0) -> tuple[ValidationReport, Optional[np.ndarray],
                                                               Optional[np.ndarray], Optional[BandInfo]]:
    """Check that VV/VH are single-band Sigma0 dB rasters on an identical projected grid."""
    rep = ValidationReport()
    try:
        vv_info, vv = _band_info(vv_path)
        vh_info, vh = _band_info(vh_path)
    except (rasterio.errors.RasterioError, OSError) as exc:
        rep.error(f"Could not open rasters: {exc}")
        return rep, None, None, None

    for name, inf in (("VV", vv_info), ("VH", vh_info)):
        if inf.count != 1:
            rep.error(f"{name}: expected 1 band, found {inf.count}. Export VV and VH as separate files.")
        if not inf.dtype.startswith("float"):
            rep.error(f"{name}: dtype {inf.dtype}; Sigma0 dB must be floating point (integer suggests scaling).")
        if inf.crs is None:
            rep.error(f"{name}: no CRS.")
    if vv_info.crs != vh_info.crs:
        rep.error(f"CRS differs: VV {vv_info.crs} vs VH {vh_info.crs}.")
    if (vv_info.width, vv_info.height) != (vh_info.width, vh_info.height):
        rep.error(f"Dimensions differ: VV {vv_info.width}x{vv_info.height} vs VH {vh_info.width}x{vh_info.height}.")
    if not np.allclose(vv_info.transform, vh_info.transform, atol=1e-6):
        rep.error(f"Affine transforms differ: VV {vv_info.transform} vs VH {vh_info.transform}.")

    if vv_info.crs:
        crs = rasterio.crs.CRS.from_string(vv_info.crs)
        if not crs.is_projected:
            rep.error(f"CRS {vv_info.crs} is geographic; export in a projected CRS (e.g. UTM EPSG:32644) so "
                      "pixel areas are in metres.")
    rx, ry = vv_info.resolution
    if abs(rx - expected_resolution_m) > 0.5 or abs(ry - expected_resolution_m) > 0.5:
        rep.warnings.append(f"Pixel size {rx:g} x {ry:g} m (expected {expected_resolution_m:g} m).")

    if rep.ok:
        _check_db("VV", vv, rep, (-25.0, 2.0))
        _check_db("VH", vh, rep, (-32.0, -5.0))
        both = np.isfinite(vv) & np.isfinite(vh)
        if both.any() and np.median(vh[both]) > np.median(vv[both]):
            rep.warnings.append("VH median is higher than VV median; check the bands are not swapped.")
        if np.any(np.isfinite(vv) != np.isfinite(vh)):
            rep.warnings.append("VV and VH valid-pixel masks differ; only pixels valid in both are used.")

    md = metadata or {}
    check_acquisition_consistency(vv_info, vh_info, md, rep)
    if md:
        check_metadata_grid(vv_info, md, rep)
        if str(md.get("backscatter", md.get("backscatter_coefficient", "sigma0"))).lower() != "sigma0":
            rep.error(f"Metadata says backscatter {md.get('backscatter')!r}; the ML model needs sigma0.")
        if str(md.get("units", "dB")).lower() != "db":
            rep.error(f"Metadata says units {md.get('units')!r}; the ML model needs dB.")
        pols = str(md.get("polarisations", md.get("polarizations", "VV,VH"))).upper()
        if "VV" not in pols or "VH" not in pols:
            rep.error(f"Metadata polarisations {pols!r} do not include both VV and VH.")
        if str(md.get("speckle_filter", "none")).lower() not in ("none", "false", "no"):
            rep.warnings.append(f"Metadata reports speckle filtering {md.get('speckle_filter')!r}.")
    else:
        rep.warnings.append("No acquisition metadata supplied; product ID, date and orbit cannot be verified.")

    valid = np.isfinite(vv) & np.isfinite(vh)
    rep.info.update({
        "crs": vv_info.crs,
        "transform": list(vv_info.transform),
        "width": vv_info.width,
        "height": vv_info.height,
        "resolution_m": list(vv_info.resolution),
        "dtype": {"VV": vv_info.dtype, "VH": vh_info.dtype},
        "source_nodata": {"VV": vv_info.nodata, "VH": vh_info.nodata},
        "valid_pixel_percent": round(100.0 * float(valid.mean()), 2),
        "vv_db": _stats(vv),
        "vh_db": _stats(vh),
    })
    return rep, vv.astype(np.float32), vh.astype(np.float32), vv_info


def load_pair(vv_path: str | Path, vh_path: str | Path, metadata_path: Optional[str | Path] = None) -> S1Pair:
    metadata = load_metadata(metadata_path)
    rep, vv, vh, info = validate_pair(vv_path, vh_path, metadata)
    if vv is None or info is None:
        raise ValueError("; ".join(rep.errors))
    return S1Pair(vv=vv, vh=vh, crs=info.crs or "", transform=Affine(*info.transform), metadata=metadata,
                  report=rep)


def write_band(arr: np.ndarray, pair: S1Pair, path: Path, band: str) -> None:
    """Write one standardised single-band float32 GeoTIFF (NaN = no data) on the pair's grid."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff", "width": arr.shape[1], "height": arr.shape[0], "count": 1, "dtype": "float32",
        "crs": pair.crs, "transform": pair.transform, "nodata": float("nan"), "compress": "deflate",
        "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    if arr.shape[0] < 256 or arr.shape[1] < 256:
        profile.update(tiled=False)
        profile.pop("blockxsize")
        profile.pop("blockysize")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(np.float32), 1)
        dst.update_tags(1, polarisation=band, backscatter_coefficient="sigma0", units="dB",
                        speckle_filter="none", source=PRODUCT["source"])
        dst.set_band_description(1, f"{band} sigma0 dB")
