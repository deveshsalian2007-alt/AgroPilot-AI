"""Field-level surface-water prediction for any farmer-selected polygon (Sentinel-1 VV/VH).

``run_field(adapter, vv, vh, field_geometry, output_dir, ...)``:

1. validates the field polygon (GeoJSON, WGS84 by default) before any model work;
2. runs the unchanged chip-level adapter (``S1WaterSegmentationAdapter.run``) on the whole
   VV/VH raster. The U-Net needs spatial context: it was trained on 256 x 256 crops, so
   it is applied to the chip around the field, never to a raster cut to the field;
3. places the polygon on the raster grid (projecting WGS84 -> UTM when needed) and
   computes exact fractional pixel coverage;
4. reports predicted surface water *inside the field only*, plus reliability flags, and
   writes ``ml_field_result.json``, ``field_water_mask.tif`` and ``field_coverage.tif``.

Outputs are experimental surface-water predictions. They are not verified flood detection,
crop damage or flood damage, and the model has no local validation for Indian paddy.
The ``reliability.max_report_confidence`` field caps any farmer-facing confidence at LOW.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from field_stats import coverage_statistics, field_coverage, parse_field_polygon, _normalize_epsg
from geotiff_io import write_raster

FIELD_SCHEMA = "agropilot.ml.s1_field_water/v1"
FIELD_RESULT_TYPE = "ml_s1_field_surface_water"
FIELD_OUTPUT_FILES = {"field_result": "ml_field_result.json", "field_water_mask": "field_water_mask.tif",
                      "field_coverage": "field_coverage.tif"}
FIELD_STATUSES = ("COMPLETED", "NO_VALID_DATA", "FIELD_NOT_COVERED", "FAILED")
EXPERIMENTAL_LABEL = ("EXPERIMENTAL model prediction of surface water from Sentinel-1 radar (U-Net trained on "
                      "Sen1Floods11 global flood events). No local ground truth or validation for this region or "
                      "crop. Not verified flooding, crop damage or flood damage.")
FIELD_SCOPE = ("Predicted surface water inside the field polygon only, from a model run on the surrounding "
               "Sentinel-1 chip. Standing water can be normal in paddy (puddling, transplanting, early growth).")
# Heuristics, not validated thresholds: they only raise flags.
MIN_CONTEXT_PX = 64               # rasters smaller than this give the U-Net little spatial context
EDGE_MARGIN_PX = 16               # field closer than this to the raster edge -> flag
MIN_FIELD_PIXELS = 25
AMBIGUOUS_AREA_FRACTION = 0.30    # > 30 % of observed field area with probability in [0.3, 0.7) -> flag
UNOBSERVED_INCONCLUSIVE = 0.20
_SYNTHETIC_MARKERS = ("synthetic", "mock", "fixture")
# Full Sentinel-1 GRD product identifier, e.g. S1D_IW_GRDH_1SDV_20261121T003150_20261121T003215_005558_00AA46_F82E
_REAL_PRODUCT = re.compile(r"^S1[A-D]_(IW|EW|SM)_GRD[HM]_1S(DV|SV|DH|SH)_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_"
                           r"[0-9A-F]{6}_[0-9A-F]{4}$")


def _posix(p) -> str:
    return str(p).replace("\\", "/")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _load_geometry(field_geometry) -> dict:
    if isinstance(field_geometry, dict):
        return field_geometry
    path = Path(field_geometry)
    if not path.exists():
        raise ValueError(f"field geometry file not found: {_posix(path)}")
    return json.loads(path.read_text(encoding="utf-8"))


def _geometry_sha256(geom: dict) -> str:
    g = geom
    if g.get("type") == "FeatureCollection":
        g = (g.get("features") or [{}])[0]
    if g.get("type") == "Feature":
        g = g.get("geometry") or {}
    canon = json.dumps({"type": g.get("type"), "coordinates": g.get("coordinates")}, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def data_provenance(declared: dict) -> dict:
    """REAL / SYNTHETIC / UNVERIFIED from the caller's declared metadata (not independently verified)."""
    texts = [str(declared.get(k) or "") for k in ("product_id", "source", "acquisition_date_source")]
    if any(m in t.lower() for t in texts for m in _SYNTHETIC_MARKERS):
        return {"class": "SYNTHETIC", "basis": "synthetic/mock/fixture marker in declared metadata"}
    pid = str(declared.get("product_id") or "")
    if _REAL_PRODUCT.match(pid):
        return {"class": "REAL", "basis": f"declared Sentinel-1 product ID {pid} (format checked, not verified "
                                          "against the archive)"}
    return {"class": "UNVERIFIED", "basis": "no Sentinel-1 product ID declared" if not pid
            else f"product ID '{pid}' is not a Sentinel-1 GRD identifier"}


def _skeleton(field_id, geom, polygon_crs, out_dir: Path) -> dict:
    return {
        "schema": FIELD_SCHEMA,
        "result_type": FIELD_RESULT_TYPE,
        "producer": "agents-devesh/ml",
        "experimental": True,
        "experimental_label": EXPERIMENTAL_LABEL,
        "generated_at": _now(),
        "status": "FAILED",
        "error": None,
        "field": {"field_id": field_id, "polygon_crs": str(polygon_crs),
                  "geometry_sha256": _geometry_sha256(geom) if isinstance(geom, dict) else None,
                  "area_ha": None, "bbox_lonlat": None},
        "chip_result": None,
        "model": None,
        "threshold": None,
        "acquisition": None,
        "input_validation": None,
        "data_provenance": None,
        "field_statistics": None,
        "context": None,
        "reliability": {"level": "EXPERIMENTAL", "max_report_confidence": "INSUFFICIENT",
                        "flags": ["NO_LOCAL_VALIDATION"]},
        "outputs": {"field_result_json": None, "field_water_mask": None, "field_coverage": None,
                    "field_water_mask_encoding": {"1": "predicted water", "0": "predicted not water",
                                                  "255": "outside field or nodata"},
                    "field_coverage_encoding": "float32 fraction of each pixel inside the field polygon (0..1)"},
        "warnings": [],
        "scope": FIELD_SCOPE,
    }


def _write(out_dir: Path, result: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / FIELD_OUTPUT_FILES["field_result"]
    result["outputs"]["field_result_json"] = _posix(p)
    p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def _fail(result: dict, code: str, message: str) -> dict:
    result["status"], result["error"] = "FAILED", {"code": code, "message": message}
    return result


def run_field(adapter, vv_path, vh_path, field_geometry, output_dir, metadata=None, field_id: Optional[str] = None,
              polygon_crs: str | int = "EPSG:4326", threshold: Optional[float] = None,
              overwrite: bool = False) -> dict:
    out_dir = Path(output_dir)
    try:
        geom = _load_geometry(field_geometry)
    except (ValueError, OSError) as exc:
        return _write(out_dir, _fail(_skeleton(field_id, None, polygon_crs, out_dir), "INVALID_FIELD_GEOMETRY",
                                     str(exc)))
    result = _skeleton(field_id, geom, polygon_crs, out_dir)

    existing = [n for n in FIELD_OUTPUT_FILES.values() if (out_dir / n).exists()]
    if existing and not overwrite:
        return _fail(result, "OUTPUT_EXISTS", f"{_posix(out_dir)} already contains {existing}; use a new output "
                                              "directory or overwrite=True.")  # nothing written
    # Geometry is checked before the model runs.
    try:
        epsg = _normalize_epsg(polygon_crs)
        polys = parse_field_polygon(geom, geographic=epsg == 4326)
    except ValueError as exc:
        return _write(out_dir, _fail(result, "INVALID_FIELD_GEOMETRY", str(exc)))
    if epsg == 4326:
        pts = np.concatenate([r for rings in polys for r in rings])
        result["field"]["bbox_lonlat"] = [round(float(v), 7) for v in (*pts.min(axis=0), *pts.max(axis=0))]

    chip, pred, georef = adapter._run_core(vv_path, vh_path, out_dir, metadata, threshold, overwrite)
    if chip["status"] == "FAILED" and (chip.get("error") or {}).get("code") == "OUTPUT_EXISTS":
        return _fail(result, "OUTPUT_EXISTS", chip["error"]["message"])
    model = chip.get("model") or {}
    result["chip_result"] = {"schema": chip.get("schema"), "status": chip["status"],
                             "result_json": chip["outputs"].get("result_json"),
                             "water_mask": chip["outputs"].get("water_mask"),
                             "probability": chip["outputs"].get("probability"),
                             "note": "Chip-level numbers in ml_result.json cover the whole raster, not the field."}
    result["model"] = {k: model.get(k) for k in ("name", "checkpoint_id", "checkpoint_sha256")}
    result["threshold"] = chip.get("threshold")
    result["acquisition"] = chip.get("acquisition")
    result["input_validation"] = chip.get("input_validation")
    declared = (chip.get("input") or {}).get("declared_metadata") or {}
    result["data_provenance"] = data_provenance(declared)
    result["warnings"] += [f"chip: {w}" for w in chip.get("warnings", [])]
    if chip["status"] == "FAILED":
        err = chip.get("error") or {}
        return _write(out_dir, _fail(result, err.get("code", "CHIP_FAILED"), err.get("message", "")))

    try:
        cov = field_coverage(geom, georef, polygon_crs)
    except NotImplementedError as exc:
        return _write(out_dir, _fail(result, "UNSUPPORTED_FIELD_CRS", str(exc)))
    except ValueError as exc:
        return _write(out_dir, _fail(result, "INVALID_FIELD_GEOMETRY", str(exc)))
    stats = coverage_statistics(cov, pred.water_mask, pred.valid_mask, pred.probability)
    result["field"]["area_ha"] = round(stats["field_area_ha"], 6)
    result["warnings"] += [w for w in stats["warnings"]]

    def ha(m2):
        return round(m2 / 1e4, 6)
    cpx = stats["valid_pixels_centre_inside"]
    result["field_statistics"] = {
        "area_method": stats["method"],
        "field_area_ha": ha(stats["field_area_m2"]),
        "observed_area_ha": ha(stats["observed_area_m2"]),
        "unobserved_area_ha": ha(stats["unobserved_area_m2"]),
        "outside_raster_area_ha": ha(stats["outside_raster_area_m2"]),
        "nodata_area_ha": ha(stats["nodata_area_m2"]),
        "predicted_water_area_ha": ha(stats["predicted_water_area_m2"]),
        "water_percent_of_observed_area": None if stats["water_percent_of_observed"] is None
        else round(stats["water_percent_of_observed"], 4),
        "water_percent_of_field_area": round(stats["water_percent_of_field"], 4),
        "pixels": {
            "touching_field": stats["pixels_touched"],
            "water_touching_field": stats["water_pixels_touched"],
            "centre_inside_field": stats["pixels_centre_inside"],
            "valid_centre_inside_field": cpx,
            "water_centre_inside_field": stats["water_pixels_centre_inside"],
            "water_percent_of_valid_centre_pixels": round(100.0 * stats["water_pixels_centre_inside"] / cpx, 4)
            if cpx else None,
            "note": "Areas use exact fractional pixel coverage; *_centre_inside_* counts pixels whose centre "
                    "is inside the polygon (the geospatial module's convention).",
        },
        "probability": None if stats["probability"] is None
        else {k: round(v, 4) for k, v in stats["probability"].items()},
    }

    # Spatial context of the field within the chip -------------------------------------
    H, W = georef.shape
    if cov.coverage_m2.size:
        h, w = cov.shape
        margin = int(min(cov.row0, cov.col0, H - (cov.row0 + h), W - (cov.col0 + w)))
    else:
        margin = None
    partly_outside = stats["outside_raster_area_m2"] > 1e-6 * stats["field_area_m2"]
    result["context"] = {"raster_shape": [H, W], "raster_crs": stats["raster_crs"],
                         "pixel_size": list(georef.pixel_size),
                         "field_window": None if not cov.coverage_m2.size
                         else {"row0": cov.row0, "col0": cov.col0, "rows": cov.shape[0], "cols": cov.shape[1]},
                         "field_margin_to_raster_edge_px": 0 if partly_outside else margin,
                         "min_context_px": MIN_CONTEXT_PX, "edge_margin_px": EDGE_MARGIN_PX}

    # Outputs ----------------------------------------------------------------------------
    if cov.coverage_m2.size:
        rs, cs = cov.window_slices()
        frac = np.where(cov.cell_area_m2 > 0, cov.coverage_m2 / cov.cell_area_m2, 0.0).clip(0, 1).astype(np.float32)
        inside = cov.coverage_m2 > 0
        vm, wm = pred.valid_mask[rs, cs], pred.water_mask[rs, cs]
        fmask = np.full(cov.shape, 255, np.uint8)
        fmask[inside & vm] = wm[inside & vm].astype(np.uint8)
        wgeo = georef.window(cov.row0, cov.col0, *cov.shape)
        mp, cp = out_dir / FIELD_OUTPUT_FILES["field_water_mask"], out_dir / FIELD_OUTPUT_FILES["field_coverage"]
        write_raster(mp, fmask, wgeo, nodata=255, description="field_water_mask_1water_0notwater_255outside_or_nodata")
        write_raster(cp, frac, wgeo, nodata=None, description="field_coverage_fraction")
        result["outputs"].update({"field_water_mask": _posix(mp), "field_coverage": _posix(cp)})

    # Status -----------------------------------------------------------------------------
    in_raster = stats["field_area_m2"] - stats["outside_raster_area_m2"]
    if in_raster <= 1e-6 * stats["field_area_m2"]:
        result["status"] = "FIELD_NOT_COVERED"
        result["warnings"].append("The field polygon does not overlap the Sentinel-1 raster; no field statistics.")
    elif chip["status"] == "NO_VALID_DATA" or stats["observed_area_m2"] <= 0:
        result["status"] = "NO_VALID_DATA"
        result["warnings"].append("No valid Sentinel-1 pixel inside the field; no water could be predicted there.")
    else:
        result["status"] = "COMPLETED"

    # Reliability ------------------------------------------------------------------------
    flags = ["NO_LOCAL_VALIDATION"]
    dom = (result["input_validation"] or {}).get("within_validated_domain")
    flags.append("OUTSIDE_TRAINING_INPUT_DOMAIN" if dom is False else
                 "TRAINING_INPUT_DOMAIN_UNCONFIRMED" if dom is None else None)
    prov = result["data_provenance"]["class"]
    flags.append({"SYNTHETIC": "SYNTHETIC_INPUT", "UNVERIFIED": "UNVERIFIED_PROVENANCE"}.get(prov))
    if (result["acquisition"] or {}).get("date") is None:
        flags.append("ACQUISITION_DATE_UNKNOWN")
    if partly_outside:
        flags.append("FIELD_PARTLY_OUTSIDE_RASTER")
    if stats["nodata_area_m2"] > 1e-6 * stats["field_area_m2"]:
        flags.append("FIELD_HAS_NODATA")
    inconclusive = stats["unobserved_area_m2"] > UNOBSERVED_INCONCLUSIVE * stats["field_area_m2"]
    if inconclusive:
        flags.append("FIELD_MOSTLY_UNOBSERVED")
    if stats["pixels_touched"] < MIN_FIELD_PIXELS:
        flags.append("FEW_PIXELS")
    if min(H, W) < MIN_CONTEXT_PX:
        flags.append("SMALL_RASTER_CONTEXT")
        result["warnings"].append(f"Raster is {H}x{W} px; the model was trained on 256x256 crops and needs "
                                  "surrounding context. Supply a larger chip around the field.")
    if margin is not None and not partly_outside and margin < EDGE_MARGIN_PX:
        flags.append("NEAR_RASTER_EDGE")
        result["warnings"].append(f"Field is {margin} px from the raster edge; predictions near edges have less "
                                  "context. Centre the chip on the field.")
    p = (result["field_statistics"] or {}).get("probability")
    if p and p["area_fraction_probability_0_3_to_0_7"] > AMBIGUOUS_AREA_FRACTION:
        flags.append("HIGH_MODEL_AMBIGUITY")
    flags = [f for f in flags if f]
    insufficient = (result["status"] != "COMPLETED" or prov == "SYNTHETIC" or inconclusive)
    result["reliability"] = {
        "level": "EXPERIMENTAL",
        "max_report_confidence": "INSUFFICIENT" if insufficient else "LOW",
        "flags": flags,
        "note": ("Experimental ML evidence can never support a MEDIUM or HIGH confidence farmer report: the model "
                 "has no local validation. INSUFFICIENT = do not use for farmer-facing statements."),
    }
    return _write(out_dir, result)
