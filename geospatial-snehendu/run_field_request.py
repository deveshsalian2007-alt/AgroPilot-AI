#!/usr/bin/env python3
"""Analyse ANY field polygon: Sentinel-2 NDVI, gamma0 screening and (if Earth Engine is set up) sigma0 threshold.

  python geospatial-snehendu/run_field_request.py --request my_request.json --job-id job-001 \
      --out geospatial-snehendu/outputs/job-001 [--ee-project <cloud project>] [--no-sigma0]

The request is the POST /api/analyze shape: {"field_id", "geometry" (GeoJSON Polygon, [lon, lat]), "crop",
"language", "analysis_period": {"start", "end"}}. Nothing is location-specific or cached.
ML (experimental) runs after sigma0 when --ml is given or AGROPILOT_ML_PATH is set; --no-ml disables it.
Sigma0 needs `pip install earthengine-api`, Google application-default credentials, and an Earth Engine
project (--ee-project or AGROPILOT_EE_PROJECT). Without them the sigma0 section is NOT_AVAILABLE and the
rest still runs. Writes <out>/geospatial_manifest.json. Exit 0 = ran (check section statuses), 2 = bad input.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agropilot_geo import analyse_field_request  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--request", required=True)
    p.add_argument("--job-id", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ee-project", default=None)
    p.add_argument("--no-sigma0", action="store_true")
    ml = p.add_mutually_exclusive_group()
    ml.add_argument("--ml", dest="include_ml", action="store_true", default=None,
                    help="run the EXPERIMENTAL ML adapter (needs AGROPILOT_ML_PATH or --ml-path, torch, tifffile)")
    ml.add_argument("--no-ml", dest="include_ml", action="store_false")
    p.add_argument("--ml-path", default=None, help="agents-devesh/ml folder (default: $AGROPILOT_ML_PATH)")
    p.add_argument("--no-flood", action="store_true", help="skip gamma0 screening")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        request = json.loads(Path(a.request).read_text(encoding="utf-8"))
        m = analyse_field_request(request, a.job_id, a.out, include_sigma0=not a.no_sigma0,
                                  ee_project=a.ee_project, include_flood=not a.no_flood,
                                  include_ml=a.include_ml, ml_path=a.ml_path)
    except (ValueError, OSError) as exc:
        print(json.dumps({"error": {"code": type(exc).__name__, "message": str(exc)}}, indent=2))
        return 2
    print(json.dumps({
        "field_id": m["field_id"], "area_ha": m["field"]["area_ha"], "utm_crs": m["field"]["utm_crs"],
        "vegetation": {k: m["vegetation"][k] for k in ("status", "observation_dates", "vegetation_status")},
        "gamma0_flood_screening": {k: m["gamma0_flood_screening"][k] for k in ("status", "indicator", "target_scene")},
        "sigma0_threshold": {k: m["sigma0_threshold"].get(k) for k in ("status", "reason")},
        "ml_surface_water_EXPERIMENTAL": {k: m["ml_surface_water"].get(k) for k in ("status", "reason")},
        "maps": sorted(m["maps"]),
        "manifest": str(Path(a.out) / "geospatial_manifest.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
