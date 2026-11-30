"""Backend integration adapter for the Sentinel-1 (VV + VH) water-segmentation U-Net.

Backend usage (load once per process, reuse for every job)::

    from ml_adapter import S1WaterSegmentationAdapter, S1InputMetadata
    adapter = S1WaterSegmentationAdapter()                      # loads Exp 2 seed-7 once
    result = adapter.run(vv_path, vh_path, output_dir,
                         metadata=S1InputMetadata(backscatter="sigma0", units="dB",
                                                  acquisition_date="2026-11-20",
                                                  acquisition_date_source="CDSE OData ContentDate"))
    result["status"]      # "COMPLETED" | "NO_VALID_DATA" | "FAILED"

Outputs in ``output_dir``: ``water_mask.tif`` (uint8 1/0/255), ``probability.tif`` (float32,
NaN nodata) and ``ml_result.json`` (always written, also on failure).

Separation from the geospatial module: this is the ML team's *learned* segmentation
(``result_type = "ml_s1_surface_water_segmentation"``). It is intentionally not shaped as
the shared evidence ``flood_analysis`` block and does not replace or merge with the
geospatial team's ``s1_rtc_vv_threshold_change`` screening. How (or whether) the two are
combined is a team decision that needs an agreed contract.

Nothing is invented: acquisition dates come only from the caller or from an explicit
acquisition-date item in the GeoTIFF metadata; CRS/transform come only from the input
files; units/backscatter convention are taken from the caller's declaration and checked
against the data where possible. Areas are reported only when the CRS permits.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
from tifffile import TIFF

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import VH_CLIP_MIN, VV_CLIP_MIN  # noqa: E402
from field_stats import lonlat_cell_area_m2  # noqa: E402
from geotiff_io import (TAG_GDAL_METADATA, TIFF_COMPRESSION_LZW, GeoReference,  # noqa: E402
                        read_band_descriptions, read_gdal_nodata, read_georeference,
                        read_lzw_single_band, write_raster)
from inference import (DEFAULT_THRESHOLD, LoadedS1Model, load_s1_model, predict_s1,  # noqa: E402
                       preprocessing_spec)

RESULT_SCHEMA = "agropilot.ml.s1_water_segmentation/v1"
RESULT_TYPE = "ml_s1_surface_water_segmentation"
DEFAULT_CHECKPOINT = ML_DIR / "checkpoints" / "exp2_seed7" / "unet_best.pt"
OUTPUT_FILES = {"water_mask": "water_mask.tif", "probability": "probability.tif", "result": "ml_result.json"}
TRAINING_PIXEL_M = 10.0
PIXEL_SIZE_WARN_RANGE_M = (8.0, 12.5)
# Training data: Sen1Floods11 S1Hand = GEE COPERNICUS/S1_GRD sigma0, dB, no speckle filter.
TRAINING_DOMAIN = {"product": "Sentinel-1 IW GRD", "backscatter": "sigma0", "units": "dB",
                   "speckle_filtered": False, "pixel_size_m": TRAINING_PIXEL_M,
                   "source": "Sen1Floods11 v1.1 S1Hand (Google Earth Engine COPERNICUS/S1_GRD)"}
SEPARATION_NOTE = ("ML learned segmentation from agents-devesh/ml. Independent of the geospatial module's "
                   "Sentinel-1 water screening (geospatial-snehendu flood_analysis); not merged into the "
                   "shared evidence contract.")
SCOPE_NOTICE = ("Predicted surface water from Sentinel-1 backscatter only. It is not confirmed flooding, "
                "crop damage or flood damage; standing water in paddy fields can be normal.")
DATE_METADATA_ITEMS = ("ACQUISITION_DATETIME", "ACQUISITION_DATE", "ACQUISITION_START_TIME")
UTM_WGS84 = set(range(32601, 32661)) | set(range(32701, 32761))


class AdapterInputError(Exception):
    """Invalid or missing input; reported as status FAILED, never as a prediction."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class S1InputMetadata:
    """What the caller (backend / data retrieval) knows about the input. ``None`` = unknown."""

    backscatter: Optional[str] = None            # "sigma0" | "gamma0" | "beta0"
    units: Optional[str] = None                  # "dB" | "linear"
    speckle_filtered: Optional[bool] = None
    acquisition_date: Optional[str] = None       # ISO date or datetime of the S1 acquisition
    acquisition_date_source: Optional[str] = None  # e.g. "CDSE OData ContentDate.Start"
    product_id: Optional[str] = None             # scene/product identifier, if known
    source: Optional[str] = None                 # e.g. "Copernicus Data Space Ecosystem"


# ------------------------------------------------------------------------- helpers
def _posix(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def _parse_iso(value: str) -> tuple[str, str]:
    """Return (normalized datetime-or-date string, YYYY-MM-DD). Raises ValueError."""
    text = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text, date.fromisoformat(text).isoformat()
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return text, dt.date().isoformat()


def _gdal_dataset_items(path: Path) -> dict[str, str]:
    """Dataset-level (non band-specific) GDAL_METADATA items."""
    with tifffile.TiffFile(str(path)) as tif:
        tags = tif.pages[0].tags
        if TAG_GDAL_METADATA not in tags:
            return {}
        xml = str(tags[TAG_GDAL_METADATA].value)
    items = {}
    for attrs, value in re.findall(r"<Item ([^>]*)>([^<]*)</Item>", xml):
        if "sample=" in attrs:
            continue
        m = re.search(r'name="([^"]+)"', attrs)
        if m:
            items[m.group(1)] = value.strip()
    return items


def _date_from_file(path: Path) -> Optional[tuple[str, str]]:
    """(value, item name) of an explicit acquisition-date metadata item, if present.

    The TIFF ``DateTime`` tag is deliberately ignored: it is the file creation time.
    """
    items = {k.upper(): (k, v) for k, v in _gdal_dataset_items(path).items()}
    for name in DATE_METADATA_ITEMS:
        if name in items and items[name][1]:
            return items[name][1], items[name][0]
    return None


def _coerce_metadata(metadata) -> S1InputMetadata:
    """Accept ``None``, an ``S1InputMetadata`` or a plain mapping with the same field names.

    Anything else (unknown keys, wrong types) is an INVALID_METADATA input error, so a
    backend passing a dict gets a structured FAILED result instead of an exception.
    """
    if metadata is None:
        return S1InputMetadata()
    if isinstance(metadata, S1InputMetadata):
        return metadata
    if not isinstance(metadata, Mapping):
        raise AdapterInputError("INVALID_METADATA", "metadata must be an S1InputMetadata, a dict or None; got "
                                f"{type(metadata).__name__}.")
    allowed = {f.name for f in fields(S1InputMetadata)}
    unknown = sorted(str(k) for k in metadata if k not in allowed)
    if unknown:
        raise AdapterInputError("INVALID_METADATA", f"unknown metadata keys {unknown}; allowed: {sorted(allowed)}.")
    for key, value in metadata.items():
        if value is None:
            continue
        if key == "speckle_filtered":
            if not isinstance(value, bool):
                raise AdapterInputError("INVALID_METADATA", "speckle_filtered must be true, false or null; got "
                                        f"{value!r}.")
        elif not isinstance(value, str):
            raise AdapterInputError("INVALID_METADATA", f"metadata '{key}' must be a string or null; got "
                                    f"{type(value).__name__}.")
    return S1InputMetadata(**metadata)


def _check_decodable(path: Path, expected: str) -> Optional[str]:
    """Return None if tifffile can decode the file, "builtin_lzw" if the built-in LZW decoder
    applies, and fail clearly otherwise.

    tifffile decodes NONE / DEFLATE / ZSTD / LZMA itself; LZW (the Google Earth Engine
    cloud-optimised GeoTIFF default) and predictors need the optional ``imagecodecs``
    package. Single-band LZW with predictor 1 (what GEE writes) is decoded by
    ``geotiff_io.read_lzw_single_band`` instead, which is lossless and verified bit-for-bit.
    """
    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        compression, predictor = page.compression, page.predictor
        single_sample = page.samplesperpixel == 1
    if int(compression) == TIFF_COMPRESSION_LZW and int(predictor) == 1 and single_sample:
        try:
            TIFF.DECOMPRESSORS[compression]
            return None
        except KeyError:
            return "builtin_lzw"
    problems = []
    try:
        if int(compression) != 1:
            TIFF.DECOMPRESSORS[compression]
    except KeyError:
        problems.append(f"{getattr(compression, 'name', compression)} compression")
    try:
        if int(predictor) != 1:
            TIFF.UNPREDICTORS[predictor]
    except KeyError:
        problems.append(f"{getattr(predictor, 'name', predictor)} predictor")
    if problems:
        raise AdapterInputError(
            "UNSUPPORTED_COMPRESSION",
            f"{expected} input ({_posix(path)}) uses {' and '.join(problems)}, which cannot be decoded in this "
            "environment (tifffile needs the optional 'imagecodecs' package). Either install imagecodecs in the ML "
            "environment, or supply a losslessly re-compressed copy (DEFLATE, ZSTD or uncompressed, e.g. "
            "'gdal_translate -co COMPRESS=DEFLATE in.tif out.tif'). Neither option changes the pixel values. "
            "(Plain single-band LZW, as written by Google Earth Engine, is decoded by the built-in decoder.)")
    return None


def _read_single_band(path: Path, expected: str) -> tuple[np.ndarray, Optional[GeoReference], list[str], dict]:
    """Read one single-band backscatter GeoTIFF. Returns (H, W) float32 with NaN nodata."""
    if not path.exists():
        raise AdapterInputError("INPUT_NOT_FOUND", f"{expected} input not found: {_posix(path)}")
    try:
        decoder = _check_decodable(path, expected)
        arr = read_lzw_single_band(path) if decoder == "builtin_lzw" else tifffile.imread(str(path))
        descriptions = read_band_descriptions(path)
        nodata = read_gdal_nodata(path)
    except AdapterInputError:
        raise
    except Exception as exc:  # noqa: BLE001 - any unreadable file is an input error
        raise AdapterInputError("INPUT_UNREADABLE", f"{expected} input is not a readable TIFF "
                                f"({_posix(path)}): {type(exc).__name__}: {exc}") from exc
    try:
        georef = read_georeference(path)
    except ValueError as exc:  # rotated / sheared / warped grids
        raise AdapterInputError("UNSUPPORTED_GRID", f"{expected}: {exc}") from exc
    if arr.ndim == 3 and 1 in (arr.shape[0], arr.shape[-1]):
        arr = arr.reshape(arr.shape[1:] if arr.shape[0] == 1 else arr.shape[:-1])
    if arr.ndim != 2:
        raise AdapterInputError("INVALID_BAND_COUNT", f"{expected} input must have exactly 1 band; "
                                f"got array shape {list(arr.shape)} ({_posix(path)}).")
    if not np.issubdtype(arr.dtype, np.floating):
        raise AdapterInputError("INVALID_DTYPE", f"{expected} input has dtype {arr.dtype}; expected floating-point "
                                "backscatter in dB. Scaled-integer products must be converted upstream.")
    warnings: list[str] = []
    other = "VH" if expected == "VV" else "VV"
    if descriptions:
        desc = descriptions[0].strip().upper()
        names = lambda pol: re.search(rf"(?<![A-Z]){pol}(?![A-Z])", desc) is not None  # noqa: E731
        if names(other) and not names(expected):
            raise AdapterInputError("BAND_MISMATCH", f"{expected} input declares band description "
                                    f"'{descriptions[0]}' ({_posix(path)}); VV/VH may be swapped.")
        if not names(expected):
            warnings.append(f"{expected} file band description '{descriptions[0]}' does not name the "
                            "polarisation; taken from the argument.")
    else:
        warnings.append(f"{expected} file has no band description; polarisation taken from the argument.")
    info = {"path": _posix(path), "shape": list(arr.shape), "dtype": str(arr.dtype),
            "band_description": descriptions[0] if descriptions else None,
            "declared_nodata": None if nodata is None else ("nan" if math.isnan(nodata) else nodata),
            "georeferenced": georef is not None,
            "decoder": "built-in lossless LZW decoder (geotiff_io.read_lzw_single_band)"
            if decoder == "builtin_lzw" else "tifffile"}
    arr = arr.astype(np.float32)
    if nodata is not None and not math.isnan(nodata):
        arr = np.where(arr == np.float32(nodata), np.nan, arr).astype(np.float32)
    if georef is not None and georef.shape != arr.shape:
        raise AdapterInputError("GRID_MISMATCH", f"{expected}: georeference shape {list(georef.shape)} "
                                f"!= data shape {list(arr.shape)}.")
    return arr, georef, warnings, info


def _pixel_size_m(georef: GeoReference) -> Optional[float]:
    """Approximate north-south pixel size in metres, or None if the CRS units are unknown."""
    if georef.epsg == 4326:
        return abs(georef.transform[4]) * 111_320.0
    if georef.epsg in UTM_WGS84:
        return abs(georef.transform[4])
    return None


def _area_per_pixel_m2(georef: Optional[GeoReference]) -> tuple[Optional[np.ndarray], Optional[str], list[str]]:
    """Per-row pixel area (m2) of the grid, the method name and warnings."""
    if georef is None:
        return None, None, ["No georeferencing: areas in hectares are not reported (not invented)."]
    a, _, c, _, e, f = georef.transform
    h, _ = georef.shape
    if georef.epsg == 4326:
        rows = np.array([lonlat_cell_area_m2(c, c + a, f + e * (r + 1), f + e * r) for r in range(h)])
        return rows, "exact WGS84 ellipsoidal cell area (EPSG:4326 grid)", []
    if georef.epsg in UTM_WGS84:
        return (np.full(h, abs(a * e)), f"planar pixel area in EPSG:{georef.epsg} (WGS84 UTM, metres)",
                ["Areas use planar UTM pixel size; UTM scale error is up to about 0.1% within a zone."])
    crs = f"EPSG:{georef.epsg}" if georef.epsg else "an unknown CRS"
    return None, None, [f"Raster is in {crs}; its units cannot be verified without PROJ, so areas in hectares "
                        "are not reported."]


# ------------------------------------------------------------------------- adapter
class S1WaterSegmentationAdapter:
    """Loads the S1 U-Net once and runs validated inference on VV/VH GeoTIFF pairs."""

    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str = "auto",
                 threshold: float = DEFAULT_THRESHOLD, tile_size: int = 512):
        if not 0.0 < float(threshold) < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        self.loaded: LoadedS1Model = load_s1_model(checkpoint, device=device)
        self.threshold = float(threshold)
        self.tile_size = int(tile_size)
        self.runs = 0

    # -- public ------------------------------------------------------------------
    def describe_model(self) -> dict:
        d = self.loaded.describe()
        path = Path(self.loaded.checkpoint_path)
        try:
            d["checkpoint"] = _posix(path.resolve().relative_to(ML_DIR.parents[1]))
        except ValueError:
            d["checkpoint"] = _posix(path)
        d["checkpoint_id"] = f"{d['name']}@sha256:{self.loaded.checkpoint_sha256[:12]}"
        d["preprocessing"] = preprocessing_spec()
        d["training_domain"] = TRAINING_DOMAIN
        return d

    def run(self, vv_path: str | Path, vh_path: str | Path, output_dir: str | Path,
            metadata: Optional[S1InputMetadata | Mapping] = None, threshold: Optional[float] = None,
            overwrite: bool = False) -> dict:
        """Validate inputs, predict, write outputs. Input problems give status FAILED (no raise).

        ``metadata`` may be an ``S1InputMetadata`` or a plain dict with the same field names.
        """
        return self._run_core(vv_path, vh_path, output_dir, metadata, threshold, overwrite)[0]

    def run_field(self, vv_path: str | Path, vh_path: str | Path, field_geometry: dict | str | Path,
                  output_dir: str | Path, metadata: Optional[S1InputMetadata | Mapping] = None,
                  field_id: Optional[str] = None, polygon_crs: str | int = "EPSG:4326",
                  threshold: Optional[float] = None, overwrite: bool = False) -> dict:
        """Predict on the whole VV/VH chip, then report predicted surface water inside one field.

        Writes the three chip outputs of :meth:`run` plus ``ml_field_result.json``,
        ``field_water_mask.tif`` and ``field_coverage.tif``. See ``field_inference.run_field``.
        """
        from field_inference import run_field
        return run_field(self, vv_path, vh_path, field_geometry, output_dir, metadata=metadata,
                         field_id=field_id, polygon_crs=polygon_crs, threshold=threshold, overwrite=overwrite)

    def _run_core(self, vv_path, vh_path, output_dir, metadata=None, threshold=None, overwrite=False):
        """``run`` that also returns the in-memory prediction and grid: (result, S1Prediction|None, georef)."""
        out_dir = Path(output_dir)
        pred, georef = None, None
        thr = self.threshold if threshold is None else float(threshold)
        metadata_error = None
        try:
            md = _coerce_metadata(metadata)
        except AdapterInputError as exc:
            md, metadata_error = S1InputMetadata(), exc
        result = self._skeleton(vv_path, vh_path, out_dir, md, thr)
        if metadata_error is not None:
            result["input"]["declared_metadata"] = {"invalid": repr(metadata)[:500]}
        try:
            if not 0.0 < thr < 1.0:
                raise AdapterInputError("INVALID_THRESHOLD", f"threshold must be in (0, 1); got {thr}")
            existing = [n for n in OUTPUT_FILES.values() if (out_dir / n).exists()]
            if existing and not overwrite:
                # Not written to ml_result.json either: the existing result must stay intact.
                raise AdapterInputError("OUTPUT_EXISTS", f"{_posix(out_dir)} already contains {existing}; "
                                        "use a new output directory or overwrite=True.")
            if metadata_error is not None:
                raise metadata_error
            s1, georef, validation = self._load_and_validate(Path(vv_path), Path(vh_path), md)
            result["input"].update(validation["input"])
            result["input_validation"] = validation["checks"]
            result["acquisition"] = validation["acquisition"]
            result["warnings"] += validation["warnings"]
            pred = self._predict_and_write(s1, georef, out_dir, thr, result)
        except AdapterInputError as exc:
            result["status"] = "FAILED"
            result["error"] = {"code": exc.code, "message": exc.message}
            if exc.code == "OUTPUT_EXISTS":
                return result, None, None
        self.runs += 1
        out_dir.mkdir(parents=True, exist_ok=True)
        result_path = out_dir / OUTPUT_FILES["result"]
        result["outputs"]["result_json"] = _posix(result_path)
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result, pred, georef

    # -- internals ---------------------------------------------------------------
    def _skeleton(self, vv_path, vh_path, out_dir: Path, metadata: S1InputMetadata, thr: float) -> dict:
        return {
            "schema": RESULT_SCHEMA,
            "result_type": RESULT_TYPE,
            "producer": "agents-devesh/ml",
            "separation_note": SEPARATION_NOTE,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "status": "FAILED",
            "error": None,
            "model": self.describe_model(),
            "input": {"vv_path": _posix(vv_path), "vh_path": _posix(vh_path),
                      "declared_metadata": asdict(metadata)},
            "input_validation": None,
            "acquisition": None,
            "threshold": thr,
            "prediction": None,
            "area": None,
            "outputs": {"water_mask": None, "probability": None, "result_json": None, "georeferenced": None,
                        "water_mask_encoding": {"1": "predicted water", "0": "predicted not water",
                                                "255": "nodata (invalid VV or VH)"},
                        "probability_encoding": "float32 water probability in [0, 1]; NaN = nodata"},
            "warnings": [],
            "scope": SCOPE_NOTICE,
        }

    def _load_and_validate(self, vv_path: Path, vh_path: Path, md: S1InputMetadata):
        warnings: list[str] = []
        checks: dict = {}

        # Declared metadata (units / convention) -------------------------------------
        units = (md.units or "").strip().lower() or None
        if units not in (None, "db", "linear"):
            raise AdapterInputError("INVALID_METADATA", f"units must be 'dB' or 'linear'; got '{md.units}'.")
        if units == "linear":
            raise AdapterInputError("UNSUPPORTED_UNITS", "Input declared as linear power. The model expects sigma0 "
                                    "in dB (10*log10); convert upstream (not done silently here).")
        bs = (md.backscatter or "").strip().lower() or None
        if bs not in (None, "sigma0", "gamma0", "beta0"):
            raise AdapterInputError("INVALID_METADATA", f"backscatter must be sigma0, gamma0 or beta0; got "
                                    f"'{md.backscatter}'.")
        # within_validated_domain: True = all declared and matching training; False = a known mismatch;
        # None = could not be confirmed because something was not declared.
        mismatch, undeclared = False, False
        if bs is None:
            warnings.append("Backscatter convention not declared; the model was trained on sigma0 and "
                            "compatibility cannot be confirmed.")
            undeclared = True
        elif bs != "sigma0":
            warnings.append(f"Input is {bs}; the model was trained on sigma0 (GEE S1_GRD). {bs} has not been "
                            "tested with this model, so predictions are outside the validated domain.")
            mismatch = True
        if md.speckle_filtered:
            warnings.append("Input is speckle-filtered; the training data was not. Predictions are outside the "
                            "validated domain.")
            mismatch = True
        elif md.speckle_filtered is None:
            warnings.append("Speckle filtering not declared; the model expects unfiltered backscatter.")
            undeclared = True

        # Rasters ---------------------------------------------------------------------
        vv, geo_vv, w_vv, info_vv = _read_single_band(vv_path, "VV")
        vh, geo_vh, w_vh, info_vh = _read_single_band(vh_path, "VH")
        warnings += w_vv + w_vh
        if vv.shape != vh.shape:
            raise AdapterInputError("GRID_MISMATCH", f"VV shape {list(vv.shape)} != VH shape {list(vh.shape)}.")
        if (geo_vv is None) != (geo_vh is None):
            raise AdapterInputError("GRID_MISMATCH", "Only one of VV/VH is georeferenced; cannot confirm the "
                                    "bands are co-registered.")
        if geo_vv is not None and not geo_vv.aligned_with(geo_vh):
            raise AdapterInputError("GRID_MISMATCH", "VV and VH grids differ (CRS, transform or size); "
                                    "co-registered bands are required.")
        georef = geo_vv
        checks["same_shape"] = True
        checks["co_registered"] = True if georef is not None else None
        if georef is None:
            warnings.append("Inputs have no georeferencing; outputs are plain TIFFs and no CRS/transform is "
                            "invented.")
        elif georef.epsg is None:
            warnings.append("Input CRS could not be identified (user-defined or missing EPSG code).")

        px = _pixel_size_m(georef) if georef is not None else None
        checks["pixel_size_m"] = None if px is None else round(px, 3)
        if georef is not None and px is None:
            warnings.append("Pixel size in metres could not be verified for this CRS (training data: ~10 m).")
        elif px is not None and not PIXEL_SIZE_WARN_RANGE_M[0] <= px <= PIXEL_SIZE_WARN_RANGE_M[1]:
            warnings.append(f"Pixel size is ~{px:.1f} m; the model was trained on ~10 m pixels. Resample "
                            "upstream (bilinear on backscatter) for comparable results.")
            mismatch = True
        elif px is None:
            undeclared = True

        # Unit sanity check on the data (dB backscatter is mostly negative) -------------
        s1 = np.stack([vv, vh]).astype(np.float32)
        finite = np.isfinite(vv) & np.isfinite(vh)
        checks["valid_pixels"] = int(finite.sum())
        if finite.any():
            mv, mh = float(np.median(vv[finite])), float(np.median(vh[finite]))
            checks["median_db"] = {"VV": round(mv, 3), "VH": round(mh, 3)}
            for name, vals, lo in (("VV", vv[finite], VV_CLIP_MIN), ("VH", vh[finite], VH_CLIP_MIN)):
                if float(vals.min()) >= 0.0:
                    raise AdapterInputError("UNSUPPORTED_UNITS", f"{name} values are all >= 0 (min "
                                            f"{float(vals.min()):.4g}); this looks like linear power, but the "
                                            "model expects sigma0 in dB.")
                if float(np.median(vals)) < lo - 10:
                    raise AdapterInputError("UNSUPPORTED_UNITS", f"{name} median {float(np.median(vals)):.1f} dB "
                                            "is far below any plausible backscatter; check units/scaling.")
            if mh > mv + 1.0:
                warnings.append(f"Median VH ({mh:.1f} dB) is brighter than median VV ({mv:.1f} dB), which is "
                                "unusual for natural surfaces; check that VV and VH were not swapped.")
            checks["units"] = "dB (declared)" if units == "db" else "dB (inferred from values; not declared)"
            if units is None:
                warnings.append("Units not declared; values are consistent with dB (negative backscatter).")
                undeclared = True
        else:
            checks["median_db"] = None
            checks["units"] = "unknown (no valid pixels)"
        checks["within_validated_domain"] = False if mismatch else (None if undeclared else True)

        # Acquisition date (never invented) ------------------------------------------
        acq = {"date": None, "datetime": None, "source": None}
        if md.acquisition_date:
            try:
                raw, day = _parse_iso(md.acquisition_date)
            except ValueError as exc:
                raise AdapterInputError("INVALID_METADATA", f"acquisition_date '{md.acquisition_date}' is not an "
                                        "ISO date/datetime.") from exc
            acq = {"date": day, "datetime": raw if raw != day else None,
                   "source": md.acquisition_date_source or "supplied by caller (source not stated)"}
        else:
            found = [(p, _date_from_file(p)) for p in (vv_path, vh_path)]
            values = {f[0] for _, f in found if f}
            if len(values) > 1:
                warnings.append(f"VV and VH files carry different acquisition dates {sorted(values)}; "
                                "no acquisition date is reported.")
            elif values:
                value = values.pop()
                path, (_, item) = next((p, f) for p, f in found if f)
                try:
                    raw, day = _parse_iso(value)
                    acq = {"date": day, "datetime": raw if raw != day else None,
                           "source": f"GeoTIFF GDAL_METADATA item '{item}' in {_posix(path)}"}
                except ValueError:
                    warnings.append(f"Acquisition date item '{item}'='{value}' is not an ISO date; ignored.")
        if acq["date"] is None:
            acq["note"] = ("Acquisition date not available from caller or file metadata; not inferred "
                           "(the TIFF DateTime tag is the file creation time and is ignored).")
            warnings.append("Acquisition date unknown.")

        return s1, georef, {"input": {"vv": info_vv, "vh": info_vh,
                                      "georeference": georef.to_dict() if georef else None},
                            "checks": checks, "acquisition": acq, "warnings": warnings}

    def _predict_and_write(self, s1: np.ndarray, georef: Optional[GeoReference], out_dir: Path,
                           thr: float, result: dict) -> None:
        pred = predict_s1(self.loaded, s1, threshold=thr, tile_size=self.tile_size)
        result["warnings"] += [w for w in pred.warnings if w not in result["warnings"]]
        valid, water = int(pred.valid_mask.sum()), int(pred.water_mask.sum())
        result["prediction"] = {
            "shape": list(pred.water_mask.shape), "total_pixels": int(pred.water_mask.size),
            "valid_pixels": valid, "nodata_pixels": int(pred.water_mask.size - valid),
            "water_pixels": water,
            "water_percent_of_valid": round(100.0 * water / valid, 4) if valid else None,
            "input_stats": pred.input_stats,
        }
        rows, method, area_warn = _area_per_pixel_m2(georef)
        result["warnings"] += area_warn
        if rows is not None:
            water_m2 = float((pred.water_mask.sum(axis=1) * rows).sum())
            valid_m2 = float((pred.valid_mask.sum(axis=1) * rows).sum())
            result["area"] = {"method": method,
                              "valid_area_ha": round(valid_m2 / 1e4, 4),
                              "predicted_water_area_ha": round(water_m2 / 1e4, 4),
                              "water_percent_of_valid_area": round(100.0 * water_m2 / valid_m2, 4)
                              if valid_m2 else None}
        else:
            result["area"] = {"method": None, "valid_area_ha": None, "predicted_water_area_ha": None,
                              "water_percent_of_valid_area": None}

        out_dir.mkdir(parents=True, exist_ok=True)
        mask_p, prob_p = out_dir / OUTPUT_FILES["water_mask"], out_dir / OUTPUT_FILES["probability"]
        geo_m = write_raster(mask_p, pred.mask_uint8(), georef, nodata=255,
                             description="water_mask_1water_0notwater_255nodata")
        geo_p = write_raster(prob_p, pred.probability, georef, nodata=float("nan"),
                             description="water_probability")
        result["outputs"].update({"water_mask": _posix(mask_p), "probability": _posix(prob_p),
                                  "georeferenced": bool(geo_m and geo_p)})
        if valid == 0:
            result["status"] = "NO_VALID_DATA"
            result["warnings"].append("No pixel had both VV and VH valid; no water could be predicted.")
        else:
            result["status"] = "COMPLETED"
        return pred


# ------------------------------------------------------------------------- CLI helpers
def split_s1_stack(stack_path: str | Path, out_dir: str | Path) -> tuple[Path, Path]:
    """Write a 2-band VV/VH GeoTIFF (Sen1Floods11 S1Hand layout) as two single-band GeoTIFFs.

    Georeferencing and nodata are copied from the source; band order is checked against its
    band descriptions when present. Used for demos/tests with validation chips.
    """
    from geotiff_io import read_s1_geotiff
    stack_path, out_dir = Path(stack_path), Path(out_dir)
    s1, georef, _ = read_s1_geotiff(stack_path)
    nodata = read_gdal_nodata(stack_path)
    vv_p, vh_p = out_dir / f"{stack_path.stem}_VV.tif", out_dir / f"{stack_path.stem}_VH.tif"
    for arr, p, name in ((s1[0], vv_p, "VV"), (s1[1], vh_p, "VH")):
        write_raster(p, arr, georef, nodata=float("nan") if nodata is None or math.isnan(nodata) else nodata,
                     description=name)
    return vv_p, vh_p


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="S1 VV/VH water-segmentation adapter (writes water_mask.tif, "
                                "probability.tif, ml_result.json)")
    p.add_argument("--vv", help="single-band VV backscatter GeoTIFF (sigma0 dB)")
    p.add_argument("--vh", help="single-band VH backscatter GeoTIFF (sigma0 dB)")
    p.add_argument("--s1-stack", help="instead of --vv/--vh: a 2-band VV,VH GeoTIFF (Sen1Floods11 S1Hand "
                   "layout); split into <output-dir>/inputs/ first")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--backscatter", choices=["sigma0", "gamma0", "beta0"])
    p.add_argument("--units", choices=["dB", "linear"])
    p.add_argument("--speckle-filtered", choices=["yes", "no"])
    p.add_argument("--acquisition-date", help="ISO date/datetime of the S1 acquisition (only if known)")
    p.add_argument("--acquisition-date-source", help="where the date comes from, e.g. 'CDSE OData'")
    p.add_argument("--product-id")
    p.add_argument("--source")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--field", help="GeoJSON file with the field polygon (Polygon/MultiPolygon/Feature or a "
                   "1-feature FeatureCollection); adds ml_field_result.json with field-level statistics")
    p.add_argument("--field-id", help="caller's field identifier, stored in ml_field_result.json")
    p.add_argument("--field-crs", default="EPSG:4326", help="CRS of the field polygon (EPSG:4326 default, or the "
                   "raster's own EPSG)")
    a = p.parse_args(argv)
    if bool(a.s1_stack) == bool(a.vv or a.vh) or (not a.s1_stack and not (a.vv and a.vh)):
        p.error("give either --vv and --vh, or --s1-stack")
    vv, vh = a.vv, a.vh
    if a.s1_stack:
        out = Path(a.output_dir)
        if not a.overwrite and any((out / n).exists() for n in OUTPUT_FILES.values()):
            print(f"FAILED [OUTPUT_EXISTS]: {_posix(out)} already has results; use --overwrite", file=sys.stderr)
            return 2
        if not Path(a.s1_stack).exists():
            print(f"FAILED [INPUT_NOT_FOUND]: {a.s1_stack}", file=sys.stderr)
            return 2
        vv, vh = split_s1_stack(a.s1_stack, out / "inputs")
    md = S1InputMetadata(backscatter=a.backscatter, units=a.units,
                         speckle_filtered=None if a.speckle_filtered is None else a.speckle_filtered == "yes",
                         acquisition_date=a.acquisition_date, acquisition_date_source=a.acquisition_date_source,
                         product_id=a.product_id, source=a.source)
    adapter = S1WaterSegmentationAdapter(a.checkpoint, device=a.device, threshold=a.threshold)
    if a.field:
        fr = adapter.run_field(vv, vh, a.field, a.output_dir, metadata=md, field_id=a.field_id,
                               polygon_crs=a.field_crs, overwrite=a.overwrite)
        if fr["status"] == "FAILED":
            print(f"FAILED [{fr['error']['code']}]: {fr['error']['message']}", file=sys.stderr)
            return 2
        fs = fr["field_statistics"] or {}
        print(f"{fr['status']} (EXPERIMENTAL): field_area_ha={fs.get('field_area_ha')} "
              f"water_ha={fs.get('predicted_water_area_ha')} "
              f"water%_of_observed={fs.get('water_percent_of_observed_area')} "
              f"max_report_confidence={fr['reliability']['max_report_confidence']} "
              f"flags={fr['reliability']['flags']}")
        for w in fr["warnings"]:
            print(f"  WARNING: {w}")
        print(f"Saved {fr['outputs']['field_result_json']}")
        return 0
    r = adapter.run(vv, vh, a.output_dir, metadata=md, overwrite=a.overwrite)
    if r["status"] == "FAILED":
        print(f"FAILED [{r['error']['code']}]: {r['error']['message']}", file=sys.stderr)
        return 2
    pr, ar = r["prediction"], r["area"]
    print(f"{r['status']}: valid={pr['valid_pixels']} water={pr['water_pixels']} "
          f"({pr['water_percent_of_valid']}% of valid) water_area_ha={ar['predicted_water_area_ha']} "
          f"date={r['acquisition']['date']}")
    for w in r["warnings"]:
        print(f"  WARNING: {w}")
    print(f"Saved {r['outputs']['result_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
