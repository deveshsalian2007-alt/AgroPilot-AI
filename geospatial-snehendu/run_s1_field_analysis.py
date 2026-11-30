#!/usr/bin/env python3
"""Field-level surface-water analysis from real Sentinel-1 VV+VH Sigma0 dB (Google Earth Engine export).

  python geospatial-snehendu/run_s1_field_analysis.py \
      --vv latest_VV_20261121.tif --vh latest_VH_20261121.tif --metadata latest_metadata_20261121.csv \
      --field geospatial-snehendu/examples/sample_request.json --field-id demo_field_cauvery_delta_01 \
      --out geospatial-snehendu/outputs

Optional:
  --ml-mask water_mask.tif --ml-prob probability.tif --ml-result ml_result.json   (Devesh's ML adapter output)
  --prev-vv ... --prev-vh ... --prev-metadata ...                                 (earlier, same-orbit image)
  --prev-ml-mask ... --prev-ml-result ... [--prev-ml-prob ...]                    (ML run on the earlier image)

ML output is used only if ml_result.json shows status COMPLETED, the same product ID, acquisition date/time and
grid as the VV/VH pair; the before/after ML comparison also needs the same checkpoint and threshold on both
dates. ML predictions are EXPERIMENTAL. Chip-level numbers (whole raster) are never field-level numbers.
  --field-crs EPSG:32644    if the polygon is not lon/lat and has no GeoJSON "crs" member

Writes <out>/field_<field_id>/ with sentinel1/, field/, water/, maps/ and result.json. No credentials needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agropilot_geo.errors import GeoEngineError  # noqa: E402
from agropilot_geo.s1_field_pipeline import analyse_s1_field  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vv", required=True)
    p.add_argument("--vh", required=True)
    p.add_argument("--metadata")
    p.add_argument("--field", required=True, help="GeoJSON polygon/feature, or an /api/analyze request JSON")
    p.add_argument("--field-crs")
    p.add_argument("--field-id")
    p.add_argument("--out", required=True)
    p.add_argument("--ml-mask")
    p.add_argument("--ml-prob")
    p.add_argument("--ml-result")
    p.add_argument("--prev-vv")
    p.add_argument("--prev-vh")
    p.add_argument("--prev-metadata")
    p.add_argument("--prev-ml-mask")
    p.add_argument("--prev-ml-result", help="ml_result.json of the previous-date ML run (required to compare)")
    p.add_argument("--prev-ml-prob")
    p.add_argument("--ml-field-result", help="ml_field_result.json from adapter.run_field (authoritative field ML; "
                   "its linked chip outputs are used unless --ml-* are given)")
    p.add_argument("--prev-ml-field-result", help="ml_field_result.json for the previous date")
    p.add_argument("--threshold-db", type=float, default=-18.0)
    a = p.parse_args(argv)

    doc = json.loads(Path(a.field).read_text(encoding="utf-8"))
    geometry = doc.get("geometry", doc) if doc.get("type") not in ("Polygon", "MultiPolygon", "Feature",
                                                                   "FeatureCollection") else doc
    field_id = a.field_id or doc.get("field_id") or Path(a.field).stem
    try:
        res = analyse_s1_field(
            vv=a.vv, vh=a.vh, metadata=a.metadata, field_geometry=geometry, field_crs=a.field_crs,
            field_id=field_id, out_dir=a.out, ml_mask=a.ml_mask, ml_probability=a.ml_prob,
            ml_result=a.ml_result, prev_vv=a.prev_vv, prev_vh=a.prev_vh, prev_metadata=a.prev_metadata,
            prev_ml_mask=a.prev_ml_mask, prev_ml_result=a.prev_ml_result, prev_ml_probability=a.prev_ml_prob,
            ml_field_result=a.ml_field_result, prev_ml_field_result=a.prev_ml_field_result,
            threshold_db=a.threshold_db,
        )
    except (GeoEngineError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    wa = res.get("water_analysis", {})
    ml = wa.get("ml_segmentation", {})
    print(json.dumps({
        "status": res["status"],
        "data_provenance": res["acquisition"]["data_provenance"],
        "product_id": res["acquisition"]["product_id"],
        "acquired": res["acquisition"]["acquisition_start"],
        "validation_errors": res["validation"]["errors"],
        "threshold_sigma0_vv": wa.get("threshold_sigma0_vv", {}).get("statistics"),
        "ml_segmentation_EXPERIMENTAL": {
            "status": ml.get("status"),
            "field_statistics": ml.get("statistics"),
            "chip_statistics_NOT_FIELD": ml.get("chip_statistics"),
            "rejection_reasons": (ml.get("validation") or {}).get("errors"),
        },
        "temporal_comparison": res.get("temporal_comparison"),
        "warnings": res.get("warnings"),
        "output": str(Path(a.out) / f"field_{field_id}"),
    }, indent=2))
    return 0 if res["status"] != "FAILED" else 1


if __name__ == "__main__":
    sys.exit(main())
