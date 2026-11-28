#!/usr/bin/env python3
"""Command-line runner for the AgroPilot geospatial engine.

Examples
--------
  python geospatial-snehendu/run_analysis.py \
      --request geospatial-snehendu/examples/sample_request.json \
      --job-id demo-001 --out geospatial-snehendu/outputs/demo-001

  python geospatial-snehendu/run_analysis.py \
      --geometry my_field.geojson --start 2026-08-01 --end 2026-11-27 \
      --job-id demo-002 --out geospatial-snehendu/outputs/demo-002

Then check the evidence against the AI pipeline:
  python agents-devesh/tests/smoke_test.py geospatial-snehendu/outputs/demo-001/evidence.json

No credentials or API keys are required.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agropilot_geo import GeoEngineError, analyse_field  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyse one field with Sentinel-2 NDVI and Sentinel-1 water screening.")
    p.add_argument("--request", help="JSON in the POST /api/analyze format (geometry, crop, language, analysis_period)")
    p.add_argument("--geometry", help="GeoJSON Polygon/Feature file (lon/lat)")
    p.add_argument("--start", help="YYYY-MM-DD")
    p.add_argument("--end", help="YYYY-MM-DD")
    p.add_argument("--job-id", required=True)
    p.add_argument("--crop", default=None)
    p.add_argument("--language", default=None, choices=["en", "ta"])
    p.add_argument("--out", default=None, help="output folder for evidence.json, result.json and map layers")
    p.add_argument("--no-flood", action="store_true", help="skip Sentinel-1 screening")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    req: dict = {}
    if a.request:
        req = json.loads(Path(a.request).read_text(encoding="utf-8"))
    geometry = json.loads(Path(a.geometry).read_text(encoding="utf-8")) if a.geometry else req.get("geometry")
    period = req.get("analysis_period") or {}
    start, end = a.start or period.get("start"), a.end or period.get("end")
    if not (geometry and start and end):
        p.error("provide --request, or --geometry with --start and --end")

    try:
        result = analyse_field(
            geometry, start, end, job_id=a.job_id,
            crop=a.crop or req.get("crop") or "paddy",
            language=a.language or req.get("language") or "en",
            output_dir=a.out, include_flood=not a.no_flood,
        )
    except GeoEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    s = result.details["api_summary"]
    print(json.dumps({
        "imagery_quality": result.evidence["imagery_quality"]["status"],
        "usable_observations": s["observation_dates"],
        "ndvi_change": result.evidence["ndvi"]["change"],
        "vegetation_status": s["vegetation_status"],
        "flood_analysis": result.evidence["flood_analysis"]["status"],
        "flood_indicator": result.evidence["flood_analysis"]["indicator"],
        "sources": result.evidence["provenance"]["sources"],
        "output_dir": result.output_dir,
        "runtime_seconds": result.details["runtime_seconds"],
    }, indent=2))
    if not a.out:
        print(json.dumps(result.evidence, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
