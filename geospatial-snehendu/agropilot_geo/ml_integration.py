"""Acceptance checks for the ML surface-water adapter output (``agents-devesh/ml/ml_adapter.py``).

The geospatial pipeline uses an ML water mask only when its ``ml_result.json``
proves that the run:

a. belongs to the same Sentinel-1 acquisition as the VV/VH pair being analysed
   (product ID, acquisition date/time, CRS, transform and raster size);
b. finished with adapter status ``COMPLETED`` (``FAILED`` / ``NO_VALID_DATA``
   are reported as such, never as success);
c. for a before/after comparison, used the same checkpoint and threshold on both dates.

d. Everything taken from the model is labelled experimental, and chip-level
   numbers (the whole input raster, as the adapter reports them) are kept apart
   from field-level numbers (computed by this module over the field polygon).

Nothing here alters the model, its preprocessing or its outputs. This is the
Sigma0 ML path only; it is unrelated to the RTC gamma0 screening in ``sentinel1.py``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rasterio
from rasterio.transform import Affine

from .s1_sigma0 import _iso_day

RESULT_TYPE = "ml_s1_surface_water_segmentation"
SCHEMA_FAMILY = "agropilot.ml.s1_water_segmentation/"
ACCEPTED_STATUS = "COMPLETED"
UNSUCCESSFUL_STATUSES = ("FAILED", "NO_VALID_DATA")
MAX_TIME_DIFF_S = 1.0

EXPERIMENTAL_LABEL = (
    "EXPERIMENTAL model prediction: surface water predicted by a U-Net trained on Sen1Floods11 (global flood "
    "events). Not validated for Cauvery delta paddy; no local ground truth. Not confirmed flooding or crop damage."
)
FIELD_SCOPE = "field: pixels whose centres fall inside the field polygon, computed by the geospatial module"
CHIP_SCOPE = ("chip: the entire input raster as reported by the ML adapter. NOT the field; never quote it as a "
              "field percentage")


@dataclass
class MLRunCheck:
    """Outcome of checking one ML adapter run against one Sentinel-1 acquisition."""

    accepted: bool
    status: str  # COMPLETED | FAILED | NO_VALID_DATA | REJECTED
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    chip_statistics: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {"accepted": self.accepted, "status": self.status, "errors": self.errors,
                "warnings": self.warnings}


def load_ml_result(path: Optional[str | Path]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """(document, error). Missing path -> (None, None); unreadable JSON -> (None, message)."""
    if not path:
        return None, None
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"ml_result.json could not be read: {exc}"
    if not isinstance(doc, dict):
        return None, "ml_result.json is not a JSON object."
    return doc, None


def _get(doc: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if not isinstance(doc, dict):
            return None
        doc = doc.get(k)
    return doc


def _parse_dt(value: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def _grid_errors(label: str, crs: Any, transform: Any, shape: Any, ref_crs: str, ref_transform: Affine,
                 ref_shape: tuple[int, int]) -> list[str]:
    errs = []
    try:
        same_crs = crs is not None and rasterio.crs.CRS.from_user_input(crs) == rasterio.crs.CRS.from_user_input(ref_crs)
    except rasterio.errors.CRSError:
        same_crs = False
    if not same_crs:
        errs.append(f"{label} CRS {crs} differs from the Sentinel-1 CRS {ref_crs}.")
    if transform is None or len(list(transform)) < 6 or not np.allclose(list(transform)[:6], list(ref_transform)[:6],
                                                                        atol=1e-6):
        errs.append(f"{label} transform {None if transform is None else list(transform)[:6]} differs from the "
                    f"Sentinel-1 transform {list(ref_transform)[:6]}.")
    if shape is None or tuple(int(v) for v in shape) != tuple(ref_shape):
        errs.append(f"{label} size {None if shape is None else list(shape)} differs from the Sentinel-1 size "
                    f"{list(ref_shape)}.")
    return errs


def _file_checks(path: str | Path, kind: str, crs: str, transform: Affine, shape: tuple[int, int]) -> list[str]:
    try:
        with rasterio.open(path) as src:
            errs = _grid_errors(f"ML {kind} file", src.crs.to_string() if src.crs else None, tuple(src.transform),
                                src.shape, crs, transform, shape)
            if src.count != 1:
                errs.append(f"ML {kind} file has {src.count} bands; expected 1.")
            if errs:
                return errs
            arr = src.read(1)
            nodata = src.nodata
    except (rasterio.errors.RasterioError, OSError) as exc:
        return [f"ML {kind} file could not be read: {exc}"]
    if kind == "mask":
        allowed = {0, 1, 255} | ({int(nodata)} if nodata is not None and np.isfinite(nodata) else set())
        bad = set(np.unique(arr[np.isfinite(arr)]).tolist()) - allowed
        if bad:
            return [f"ML mask contains values {sorted(bad)[:5]}; expected 1 water / 0 not water / 255 nodata."]
    else:
        v = arr[np.isfinite(arr)].astype(np.float64)
        if nodata is not None and np.isfinite(nodata):
            v = v[v != nodata]
        if v.size and (v.min() < 0 or v.max() > 1):
            return [f"ML probability values {v.min():.3f}..{v.max():.3f} are outside [0, 1]."]
    return []


def _chip_statistics(doc: dict[str, Any]) -> dict[str, Any]:
    pred, area = doc.get("prediction") or {}, doc.get("area") or {}
    return {
        "scope": "chip",
        "scope_description": CHIP_SCOPE,
        "chip_shape": pred.get("shape"),
        "chip_valid_pixels": pred.get("valid_pixels"),
        "chip_water_pixels": pred.get("water_pixels"),
        "chip_valid_area_ha": area.get("valid_area_ha"),
        "chip_predicted_water_area_ha": area.get("predicted_water_area_ha"),
        "chip_water_percent_of_valid_area": area.get("water_percent_of_valid_area",
                                                     pred.get("water_percent_of_valid")),
        "area_method": area.get("method"),
        "experimental": True,
    }


def check_ml_run(doc: Optional[dict[str, Any]], *, mask: Optional[str | Path], probability: Optional[str | Path],
                 s1_metadata: dict[str, Any], crs: str, transform: Affine, shape: tuple[int, int],
                 load_error: Optional[str] = None) -> MLRunCheck:
    """Decide whether one ML adapter run may be used for this Sentinel-1 acquisition."""
    if doc is None:
        return MLRunCheck(False, "REJECTED", [load_error or "ml_result.json not supplied: the ML mask cannot be "
                                              "tied to this Sentinel-1 acquisition, so it is not used."])
    status = str(doc.get("status") or "")
    prov = {
        "adapter_status": status or None,
        "schema": doc.get("schema"),
        "generated_at": doc.get("generated_at"),
        "model_name": _get(doc, "model", "name"),
        "checkpoint_id": _get(doc, "model", "checkpoint_id"),
        "checkpoint_sha256": _get(doc, "model", "checkpoint_sha256"),
        "threshold": doc.get("threshold"),
        "product_id": _get(doc, "input", "declared_metadata", "product_id"),
        "acquisition_date": _get(doc, "acquisition", "date"),
        "acquisition_datetime": _get(doc, "acquisition", "datetime"),
        "within_validated_domain": _get(doc, "input_validation", "within_validated_domain"),
        "adapter_error": doc.get("error"),
        "adapter_scope": doc.get("scope"),
    }
    chk = MLRunCheck(False, "REJECTED", provenance=prov)

    # (b) adapter status first: an unsuccessful run is reported as such, whatever else it contains
    if doc.get("result_type") != RESULT_TYPE:
        chk.errors.append(f"ml_result.json result_type {doc.get('result_type')!r} is not {RESULT_TYPE!r}.")
        return chk
    if status != ACCEPTED_STATUS:
        err = doc.get("error") or {}
        detail = f" ({err.get('code')}: {err.get('message')})" if isinstance(err, dict) and err else ""
        chk.status = status if status in UNSUCCESSFUL_STATUSES else "REJECTED"
        chk.errors.append(f"ML adapter status is {status or 'missing'}{detail}; ML inference was not successful "
                          "and no ML water statistics are reported.")
        return chk
    schema = doc.get("schema")
    if schema and not str(schema).startswith(SCHEMA_FAMILY):
        chk.errors.append(f"ml_result.json schema {schema!r} is not {SCHEMA_FAMILY}*.")
    elif not schema:
        chk.warnings.append("ml_result.json has no schema version.")

    # (a) same acquisition: product ID and acquisition date/time
    s1_pid, ml_pid = s1_metadata.get("product_id"), prov["product_id"]
    if not s1_pid or not ml_pid:
        chk.errors.append(f"Product ID missing (Sentinel-1 metadata: {s1_pid!r}, ML run: {ml_pid!r}); the ML run "
                          "cannot be tied to this acquisition.")
    elif str(s1_pid) != str(ml_pid):
        chk.errors.append(f"ML run product ID {ml_pid} differs from the Sentinel-1 product ID {s1_pid}.")
    s1_day, ml_day = _iso_day(s1_metadata.get("acquisition_start")), _iso_day(prov["acquisition_date"])
    if not s1_day or not ml_day:
        chk.errors.append(f"Acquisition date missing (Sentinel-1 metadata: {s1_day!r}, ML run: {ml_day!r}).")
    elif s1_day != ml_day:
        chk.errors.append(f"ML run acquisition date {prov['acquisition_date']} differs from the Sentinel-1 "
                          f"acquisition date {s1_metadata.get('acquisition_start')}.")
    else:
        a, b = _parse_dt(s1_metadata.get("acquisition_start")), _parse_dt(prov["acquisition_datetime"])
        if a and b and a.tzinfo and b.tzinfo and abs((a - b).total_seconds()) > MAX_TIME_DIFF_S:
            chk.errors.append(f"ML run acquisition time {prov['acquisition_datetime']} differs from the Sentinel-1 "
                              f"acquisition time {s1_metadata.get('acquisition_start')}.")

    # (a) same grid: what the adapter says it read, what it predicted, and the files themselves
    g = _get(doc, "input", "georeference") or {}
    if not g:
        chk.errors.append("ml_result.json has no input georeference; the ML grid cannot be verified.")
    else:
        chk.errors += _grid_errors("ML input", g.get("crs") or (f"EPSG:{g['epsg']}" if g.get("epsg") else None),
                                   g.get("transform"), g.get("shape"), crs, transform, shape)
    pshape = _get(doc, "prediction", "shape")
    if pshape is not None and tuple(pshape) != tuple(shape):
        chk.errors.append(f"ML prediction size {list(pshape)} differs from the Sentinel-1 size {list(shape)}.")
    if not mask:
        chk.errors.append("ML water mask file not supplied.")
    else:
        chk.errors += _file_checks(mask, "mask", crs, transform, shape)
    if probability:
        chk.errors += _file_checks(probability, "probability", crs, transform, shape)

    if prov["within_validated_domain"] is False:
        chk.warnings.append("ML adapter reports the input is OUTSIDE the model's validated domain.")
    elif prov["within_validated_domain"] is None:
        chk.warnings.append("ML adapter could not confirm the input is within the model's validated domain.")
    chk.warnings += [f"ML adapter: {w}" for w in (doc.get("warnings") or [])]

    if chk.errors:
        return chk
    chk.accepted, chk.status = True, ACCEPTED_STATUS
    chk.chip_statistics = _chip_statistics(doc)
    return chk


def comparison_blockers(latest: Optional[MLRunCheck], previous: Optional[MLRunCheck]) -> list[str]:
    """(c) Reasons a before/after ML comparison must be refused; empty list = comparable."""
    reasons = []
    if latest is None or not latest.accepted:
        reasons.append(f"Latest ML run not accepted ({'not supplied' if latest is None else latest.status}).")
    if previous is None or not previous.accepted:
        reasons.append(f"Previous ML run not accepted ({'not supplied' if previous is None else previous.status}"
                       + ("" if previous is None or not previous.errors else f": {previous.errors[0]}") + ").")
    if reasons:
        return reasons
    a, b = latest.provenance, previous.provenance
    if not a.get("checkpoint_id") or not b.get("checkpoint_id"):
        reasons.append("Checkpoint ID missing for one ML run; models cannot be shown to be identical.")
    elif a["checkpoint_id"] != b["checkpoint_id"]:
        reasons.append(f"Different ML checkpoints: {b['checkpoint_id']} (previous) vs {a['checkpoint_id']} (latest).")
    if a.get("threshold") is None or b.get("threshold") is None:
        reasons.append("Threshold missing for one ML run.")
    elif float(a["threshold"]) != float(b["threshold"]):
        reasons.append(f"Different ML thresholds: {b['threshold']} (previous) vs {a['threshold']} (latest).")
    return reasons
