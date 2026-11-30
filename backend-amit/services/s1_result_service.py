"""Finds a REAL precomputed Sentinel-1 sigma0 result for the requested field.

Snehendu's pipeline (geospatial-snehendu/run_s1_field_analysis.py) writes one folder
per field run:

    <run>/result.json                    result_type geospatial_s1_field_water_analysis
    <run>/field/field_boundary.geojson   the polygon the statistics were computed for
    <run>/maps/*.png                     map overlays

Automatic Sentinel-1 retrieval for an arbitrary polygon does not exist yet, so the
backend can only REUSE such a run, and only when:
  * S1_RESULTS_DIR is set (unset = this feature is off), and
  * the run's field boundary has the same vertices as the request polygon, and
  * the acquisition date lies inside the requested analysis period (if one is given).

This module never raises: anything missing or unreadable is reported as "not available"
with a reason, so the rest of the analysis still returns a result.
"""
import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("agropilot.s1")

RESULT_TYPE = "geospatial_s1_field_water_analysis"
_BACKEND_DIR = Path(__file__).resolve().parents[1]
_MAX_DEPTH = 4          # how deep below S1_RESULTS_DIR to look for result.json
_DECIMALS = 6           # ~0.1 m; vertices closer than this count as the same point


@dataclass
class S1Lookup:
    doc: Optional[Dict[str, Any]] = None     # the matched result.json
    run_dir: Optional[str] = None            # folder of the match, relative to results_dir()
    source_run: Optional[str] = None         # "<results folder name>/<run_dir>", shown to clients (no full path)
    result_sha256: Optional[str] = None      # checksum of the result.json that was used
    reason: Optional[str] = None             # why there is no match (when doc is None)
    enabled: bool = False
    warnings: List[str] = field(default_factory=list)


def results_dir() -> Optional[Path]:
    """S1_RESULTS_DIR, resolved. Relative paths are relative to the backend folder
    (so 's1_results' works both locally and inside the Lambda package)."""
    raw = os.getenv("S1_RESULTS_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    return (p if p.is_absolute() else _BACKEND_DIR / p).resolve()


def _ring_key(coords: Any) -> Optional[frozenset]:
    try:
        ring = coords[0]
        pts = {(round(float(x), _DECIMALS), round(float(y), _DECIMALS)) for x, y, *_ in ring}
        return frozenset(pts) or None
    except (TypeError, ValueError, IndexError):
        return None


def _boundary_coords(path: Path) -> Any:
    gj = json.loads(path.read_text(encoding="utf-8"))
    if gj.get("type") == "FeatureCollection":
        gj = gj["features"][0]
    if gj.get("type") == "Feature":
        gj = gj["geometry"]
    if gj.get("type") != "Polygon":
        raise ValueError(f"boundary is {gj.get('type')}, not Polygon")
    return gj["coordinates"]


def acquisition_date(doc: Dict[str, Any]) -> Optional[date]:
    raw = (doc.get("acquisition") or {}).get("acquisition_start")
    try:
        return date.fromisoformat(str(raw)[:10])
    except ValueError:
        return None


def _candidates(root: Path) -> List[Path]:
    found = []
    for depth in range(_MAX_DEPTH + 1):
        found += sorted(root.glob("/".join(["*"] * depth + ["result.json"])))
    return found


def find_for_field(coordinates: Any, period: Optional[Tuple[date, date]] = None) -> S1Lookup:
    root = results_dir()
    if root is None:
        return S1Lookup(enabled=False, reason="Sentinel-1 sigma0 results are not configured on this server "
                                              "(S1_RESULTS_DIR is not set).")
    if not root.is_dir():
        log.warning("S1_RESULTS_DIR does not exist: %s", root)
        return S1Lookup(enabled=True, reason="The Sentinel-1 sigma0 results folder is missing on the server.")

    wanted = _ring_key(coordinates)
    matches = []
    for result_path in _candidates(root):
        try:
            raw = result_path.read_bytes()
            doc = json.loads(raw.decode("utf-8"))
            if doc.get("result_type") != RESULT_TYPE:
                continue
            boundary = result_path.parent / ((doc.get("field") or {}).get("boundary_file")
                                             or "field/field_boundary.geojson")
            if _ring_key(_boundary_coords(boundary)) == wanted:
                matches.append((result_path, doc, hashlib.sha256(raw).hexdigest()))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            log.warning("skipping unreadable S1 result %s: %s", result_path, exc)

    if not matches:
        return S1Lookup(enabled=True, reason="No Sentinel-1 sigma0 analysis exists for this field boundary yet. "
                                             "Automatic Sentinel-1 retrieval for new fields is not implemented.")

    in_period = [m for m in matches
                 if period is None or (acquisition_date(m[1]) and period[0] <= acquisition_date(m[1]) <= period[1])]
    if not in_period:
        dates = sorted({str(acquisition_date(d)) for _, d, _ in matches})
        return S1Lookup(enabled=True, reason=f"The Sentinel-1 sigma0 analysis for this field is from "
                                             f"{', '.join(dates)}, outside the requested analysis period.")

    # Exactly one run should match: point S1_RESULTS_DIR at the one approved run folder
    # (e.g. outputs/demo_final). If several match anyway, the newest is used AND a warning
    # names every candidate, so the choice is never silent.
    path, doc, digest = max(in_period, key=lambda m: str(m[1].get("generated_at") or ""))
    run_dir = path.parent.relative_to(root).as_posix()
    lookup = S1Lookup(doc=doc, run_dir=run_dir, enabled=True, result_sha256=digest,
                      source_run=f"{root.name}/{run_dir}")
    if len(in_period) > 1:
        others = sorted(f"{root.name}/{m[0].parent.relative_to(root).as_posix()}" for m in in_period if m[0] != path)
        lookup.warnings.append(f"{len(in_period)} Sentinel-1 runs match this field; using the newest, "
                               f"{lookup.source_run}. Not used: {', '.join(others)}.")
        log.warning(lookup.warnings[-1])
    return lookup


def resolve_map_file(relative: str) -> Optional[Path]:
    """Absolute path of a map PNG stored as 'run_dir/maps/x.png', or None if it is
    outside S1_RESULTS_DIR, not a PNG, or missing."""
    root = results_dir()
    if root is None or not relative:
        return None
    path = (root / relative).resolve()
    if path.suffix.lower() != ".png" or not path.is_file():
        return None
    try:
        path.relative_to(root)
    except ValueError:
        return None
    return path
