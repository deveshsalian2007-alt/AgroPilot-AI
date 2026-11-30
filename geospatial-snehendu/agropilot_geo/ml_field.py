"""Optional field-level ML: run the agents-devesh adapter and check its ``ml_field_result.json``.

Ownership: the model, checkpoint, preprocessing and field statistics belong to ``agents-devesh/ml``. This
module only:

1. **Loads** ``S1WaterSegmentationAdapter`` lazily, once per process and ML path. The path comes from
   ``AGROPILOT_ML_PATH`` (the ``agents-devesh/ml`` folder) or ``ml_path=``; nothing machine-specific is
   hardcoded. Loading needs ``torch`` and ``tifffile`` in the same Python environment.
2. **Runs** ``adapter.run_field`` for one acquisition, in a dedicated output folder. The metadata comes only from
   that acquisition's Sentinel-1 metadata CSV.
3. **Checks** the returned field result against this module's field, acquisition and grid
   (``check_ml_field_result``) before anything is embedded. Mismatches are rejected, never accepted silently.

``ml_field_result.json`` is authoritative for field-level ML numbers. This module computes no competing ML
statistics: the centre-pixel counts in ``cross_check`` are only a consistency check, and are never displayed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from shapely.geometry import shape

from .ml_integration import MLRunCheck
from .s1_sigma0 import _iso_day, load_metadata

log = logging.getLogger("agropilot_geo")

ENV_ML_PATH = "AGROPILOT_ML_PATH"
FIELD_SCHEMA_FAMILY = "agropilot.ml.s1_field_water/"
FIELD_RESULT_TYPE = "ml_s1_field_surface_water"
FIELD_RESULT_FILE = "ml_field_result.json"
FIELD_STATUSES = ("COMPLETED", "NO_VALID_DATA", "FIELD_NOT_COVERED", "FAILED")
AREA_TOL_FRACTION, AREA_TOL_HA = 0.005, 0.01  # agreed fallback identity: max(0.5 %, 0.01 ha)
BBOX_TOL_DEG = 1e-6
PIXEL_TOL_FRACTION = 0.005  # agreed centre-pixel tolerance: max(1 px, 0.5 %)
EMBED_KEYS = ("schema", "result_type", "status", "error", "experimental", "experimental_label", "field",
              "field_statistics", "reliability", "data_provenance", "model", "threshold", "acquisition",
              "input_validation", "context", "warnings", "scope")

_ADAPTERS: dict[str, Any] = {}
_LOCK = threading.Lock()


class MLUnavailable(RuntimeError):
    """ML is not configured or cannot be loaded. Callers report this as NOT_RUN or FAILED, never as a crash."""


# ------------------------------------------------------------------------------------------ adapter loading

def resolve_ml_path(ml_path: Optional[str | os.PathLike] = None) -> Path:
    raw = ml_path or os.environ.get(ENV_ML_PATH, "").strip()
    if not raw:
        raise MLUnavailable(f"ML is not configured: set {ENV_ML_PATH} to the agents-devesh/ml folder.")
    p = Path(raw).expanduser().resolve()
    if not (p / "ml_adapter.py").is_file():
        raise MLUnavailable(f"{ENV_ML_PATH} does not point at a folder containing ml_adapter.py.")
    return p


def get_ml_adapter(ml_path: Optional[str | os.PathLike] = None) -> Any:
    """Return the process-wide adapter for this ML path, loading the checkpoint only the first time."""
    p = resolve_ml_path(ml_path)
    key = str(p)
    with _LOCK:
        if key in _ADAPTERS:
            return _ADAPTERS[key]
        if key not in sys.path:
            sys.path.append(key)  # for the adapter's sibling modules; appended so it never shadows others
        try:
            # Load ml_adapter.py from THIS folder explicitly (not whichever 'ml_adapter' is first on sys.path).
            spec = importlib.util.spec_from_file_location("ml_adapter", p / "ml_adapter.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules["ml_adapter"] = module
            spec.loader.exec_module(module)
            adapter = module.S1WaterSegmentationAdapter()
        except Exception as exc:  # noqa: BLE001 - missing torch, missing checkpoint, ...
            sys.modules.pop("ml_adapter", None)
            raise MLUnavailable(f"ML adapter could not be loaded: {type(exc).__name__}: {exc}") from exc
        _ADAPTERS[key] = adapter
        log.info("ML adapter loaded once from %s", key)
        return adapter


def clear_adapter_cache() -> None:
    with _LOCK:
        _ADAPTERS.clear()


# ------------------------------------------------------------------------------------------ running

def ml_metadata_from_csv(metadata_path: Optional[str | Path]) -> tuple[Optional[dict[str, Any]], list[str]]:
    """Adapter metadata from the real Sentinel-1 metadata CSV. Missing or contradictory values return errors."""
    if not metadata_path or not Path(metadata_path).is_file():
        return None, ["Sentinel-1 metadata file is missing; ML needs the real product ID and acquisition time."]
    try:
        md = load_metadata(metadata_path)
    except Exception as exc:  # noqa: BLE001
        return None, [f"Sentinel-1 metadata could not be read: {type(exc).__name__}: {exc}"]
    errors = []
    pid = str(md.get("product_id") or "").strip()
    start = str(md.get("acquisition_start") or "").strip()
    if not pid:
        errors.append("metadata has no product_id")
    if not start or _iso_day(start) is None:
        errors.append(f"metadata acquisition_start is missing or not ISO ({start!r})")
    if str(md.get("backscatter", "")).strip().lower() != "sigma0":
        errors.append(f"metadata backscatter is {md.get('backscatter')!r}, not sigma0")
    if str(md.get("units", "")).strip() != "dB":
        errors.append(f"metadata units are {md.get('units')!r}, not dB")
    speckle = str(md.get("speckle_filter", "none")).strip().lower()
    if speckle not in ("none", "", "false", "no"):
        errors.append(f"metadata speckle_filter is {md.get('speckle_filter')!r}; the model expects unfiltered input")
    if errors:
        return None, errors
    return {"backscatter": "sigma0", "units": "dB", "speckle_filtered": False,
            "acquisition_date": start,
            "acquisition_date_source": "Sentinel-1 metadata CSV acquisition_start (GEE system:time_start)",
            "product_id": pid,
            "source": str(md.get("source") or "Google Earth Engine COPERNICUS/S1_GRD")}, []


def _fresh_dir(root: Path, name: str) -> Path:
    d, n = root / name, 2
    while d.exists():
        d, n = root / f"{name}_run{n}", n + 1
    return d


def run_field_ml(adapter: Any, *, vv: str | Path, vh: str | Path, metadata: Optional[str | Path],
                 field_geometry: dict[str, Any], field_id: str, out_root: str | Path, role: str) -> dict[str, Any]:
    """Run ``adapter.run_field`` for one acquisition. Never raises.

    Returns ``{"status", "reason", "field_result", "output_dir"}``. ``status`` is the adapter's field status,
    ``FAILED`` (adapter error or exception) or ``NOT_RUN`` (invalid metadata, so the model is never called).
    """
    md, errors = ml_metadata_from_csv(metadata)
    if errors:
        return {"status": "NOT_RUN", "reason": "Invalid acquisition metadata: " + "; ".join(errors),
                "field_result": None, "output_dir": None}
    day = (_iso_day(md["acquisition_date"]) or "unknown").replace("-", "")
    out = _fresh_dir(Path(out_root), f"{role}_{day}")
    try:
        doc = adapter.run_field(str(vv), str(vh), field_geometry, str(out), metadata=md, field_id=field_id)
    except Exception as exc:  # noqa: BLE001 - optional ML must never break the field analysis
        return {"status": "FAILED", "reason": f"ML inference raised {type(exc).__name__}: {exc}",
                "field_result": None, "output_dir": str(out)}
    path = out / FIELD_RESULT_FILE
    status = (doc or {}).get("status") if isinstance(doc, dict) else None
    if not path.is_file():
        return {"status": "FAILED", "reason": f"ML adapter wrote no {FIELD_RESULT_FILE} (status {status!r}).",
                "field_result": None, "output_dir": str(out)}
    reason = None
    if status == "FAILED":
        err = (doc or {}).get("error") or {}
        reason = f"ML adapter FAILED: {err.get('code')}: {err.get('message')}"
    elif status not in FIELD_STATUSES:
        status, reason = "FAILED", f"ML adapter returned unknown status {status!r}."
    return {"status": status, "reason": reason, "field_result": str(path), "output_dir": str(out)}


# ------------------------------------------------------------------------------------------ checking

def geometry_sha256(geom: dict[str, Any]) -> Optional[str]:
    """Same recipe as agents-devesh ``field_inference._geometry_sha256`` (agreed 2026-11-30)."""
    if not isinstance(geom, dict):
        return None
    g = geom
    if g.get("type") == "FeatureCollection":
        g = (g.get("features") or [{}])[0]
    if g.get("type") == "Feature":
        g = g.get("geometry") or {}
    canon = json.dumps({"type": g.get("type"), "coordinates": g.get("coordinates")}, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _parse_dt(value: Any):
    from datetime import datetime
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")) if value else None
    except ValueError:
        return None


def _bare_geometry(geom: dict[str, Any]) -> dict[str, Any]:
    g = geom
    if g.get("type") == "FeatureCollection":
        g = (g.get("features") or [{}])[0]
    if g.get("type") == "Feature":
        g = g.get("geometry") or {}
    return g


@dataclass
class FieldMLCheck:
    accepted: bool  # identity and integrity checks passed (the status may still be non-COMPLETED)
    status: Optional[str]
    reasons: list[str] = field(default_factory=list)
    identity_rule: Optional[str] = None  # "geometry_sha256" | "area_bbox_fallback"
    cross_check: dict[str, Any] = field(default_factory=dict)


def check_ml_field_result(doc: Optional[dict[str, Any]], *, field_geometry: dict[str, Any], field_id: str,
                          field_area_ha: float, polygon_is_wgs84: bool, chip_check: MLRunCheck,
                          geo_counts: Optional[dict[str, int]], load_error: Optional[str] = None) -> FieldMLCheck:
    """Accept a field result only if it describes this field, this acquisition and this grid.

    ``chip_check`` is ``check_ml_run`` on the chip ``ml_result.json`` the field result links to (product, date,
    datetime, CRS, transform, shape, mask/probability files). ``geo_counts`` are this module's centre-pixel
    counts from the same accepted chip mask: {field, valid, water}.
    """
    if doc is None:
        return FieldMLCheck(False, None, [load_error or f"{FIELD_RESULT_FILE} not supplied."])
    r: list[str] = []
    status = doc.get("status")
    if not str(doc.get("schema", "")).startswith(FIELD_SCHEMA_FAMILY):
        r.append(f"schema {doc.get('schema')!r} is not {FIELD_SCHEMA_FAMILY}*")
    if doc.get("result_type") != FIELD_RESULT_TYPE:
        r.append(f"result_type {doc.get('result_type')!r} is not {FIELD_RESULT_TYPE!r}")
    if status not in FIELD_STATUSES:
        r.append(f"unknown field status {status!r}")
    if status == "FAILED":
        err = doc.get("error") or {}
        r.append(f"ML adapter FAILED: {err.get('code')}: {err.get('message')}")

    # 1. Field identity: field_id AND (geometry hash OR area + bbox fallback)
    f = doc.get("field") or {}
    if str(f.get("field_id")) != str(field_id):
        r.append(f"field_id {f.get('field_id')!r} != {field_id!r}")
    rule = None
    if f.get("geometry_sha256") and f.get("geometry_sha256") == geometry_sha256(field_geometry):
        rule = "geometry_sha256"
    elif f.get("bbox_lonlat") is None or not polygon_is_wgs84:
        r.append("geometry_sha256 differs and no WGS84 bbox is available for the fallback identity check")
    else:
        area, bbox = f.get("area_ha"), f.get("bbox_lonlat")
        mine = shape(_bare_geometry(field_geometry)).bounds
        tol = max(AREA_TOL_FRACTION * field_area_ha, AREA_TOL_HA)
        if area is None or abs(float(area) - field_area_ha) > tol:
            r.append(f"field area {area} ha differs from {field_area_ha} ha by more than {tol:.4f} ha")
        elif len(bbox) != 4 or any(abs(float(a) - float(b)) > BBOX_TOL_DEG for a, b in zip(bbox, mine)):
            r.append(f"field bbox {bbox} differs from {[round(v, 7) for v in mine]} by more than {BBOX_TOL_DEG} deg")
        else:
            rule = "area_bbox_fallback"

    # 2. Same acquisition, product, grid and checkpoint (chip result the field result links to)
    if not chip_check.accepted:
        r.append(f"linked chip result not accepted (status {chip_check.status}): " + "; ".join(chip_check.errors))
    mdl, prov = doc.get("model") or {}, chip_check.provenance or {}
    if chip_check.accepted:
        if mdl.get("checkpoint_id") != prov.get("checkpoint_id"):
            r.append(f"field result checkpoint {mdl.get('checkpoint_id')!r} != chip {prov.get('checkpoint_id')!r}")
        if doc.get("threshold") != prov.get("threshold"):
            r.append(f"field result threshold {doc.get('threshold')!r} != chip {prov.get('threshold')!r}")
        acq = doc.get("acquisition") or {}
        f_day = _iso_day(acq.get("datetime") or acq.get("date"))
        c_day = _iso_day(prov.get("acquisition_datetime") or prov.get("acquisition_date"))
        if f_day is None or f_day != c_day:
            r.append(f"field result acquisition {acq.get('datetime') or acq.get('date')!r} != chip "
                     f"{prov.get('acquisition_datetime') or prov.get('acquisition_date')!r}")
        else:
            ft, ct = _parse_dt(acq.get("datetime")), _parse_dt(prov.get("acquisition_datetime"))
            if ft and ct and abs((ft - ct).total_seconds()) > 1.0:
                r.append(f"field result acquisition time {acq.get('datetime')} != chip {prov['acquisition_datetime']}")

    # 3. Centre-pixel counts (only meaningful when the adapter produced statistics)
    cross: dict[str, Any] = {"purpose": "consistency check only; never displayed",
                             "tolerance": f"max(1 px, {PIXEL_TOL_FRACTION:.1%})"}
    px = ((doc.get("field_statistics") or {}).get("pixels") or {})
    if geo_counts is not None and px:
        for mine_key, theirs_key in (("field", "centre_inside_field"), ("valid", "valid_centre_inside_field"),
                                     ("water", "water_centre_inside_field")):
            a, b = geo_counts.get(mine_key), px.get(theirs_key)
            entry = {"geospatial": a, "ml": b, "delta": None if a is None or b is None else int(b) - int(a)}
            cross[mine_key] = entry
            if entry["delta"] is None:
                r.append(f"centre-pixel count '{theirs_key}' missing")
            elif abs(entry["delta"]) > max(1, PIXEL_TOL_FRACTION * max(a, 1)):
                r.append(f"centre-pixel count '{theirs_key}' {b} vs geospatial {a} (delta {entry['delta']})")
    elif status == "COMPLETED":
        r.append("COMPLETED field result without pixel counts, or no accepted chip mask to cross-check")
    cross["identity_rule"] = rule
    return FieldMLCheck(accepted=not r, status=status, reasons=r, identity_rule=rule, cross_check=cross)


def embed(doc: dict[str, Any]) -> dict[str, Any]:
    """The agreed verbatim subset of ``ml_field_result.json``."""
    return {k: doc.get(k) for k in EMBED_KEYS}


def comparison_confidence(*docs: dict[str, Any]) -> str:
    """INSUFFICIENT if any run is INSUFFICIENT, else LOW. Never higher."""
    levels = [((d or {}).get("reliability") or {}).get("max_report_confidence") for d in docs]
    return "LOW" if levels and all(lv == "LOW" for lv in levels) else "INSUFFICIENT"


def as_comparable(doc: dict[str, Any]) -> dict[str, Any]:
    """Map the adapter's field statistics onto the keys ``compare_observations`` reads (no new numbers)."""
    fs = doc.get("field_statistics") or {}
    pct = fs.get("water_percent_of_observed_area")
    return {"water_area_ha": fs.get("predicted_water_area_ha"),
            "water_percentage_of_valid_area": pct,
            "sufficient_valid_data": doc.get("status") == "COMPLETED" and pct is not None
            and fs.get("predicted_water_area_ha") is not None}

