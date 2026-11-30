"""Run field-level S1 water prediction for a list of jobs, loading the model once.

Usage::

    python agents-devesh/ml/run_field_batch.py jobs.json [--device auto|cpu|cuda] [--summary out.json]

``jobs.json`` is a list of objects::

    {"vv": "...VV.tif", "vh": "...VH.tif", "field": "field.geojson" | {GeoJSON},
     "field_id": "...", "output_dir": "...", "polygon_crs": "EPSG:4326",
     "metadata": {"backscatter": "sigma0", "units": "dB", "speckle_filtered": false,
                  "acquisition_date": "...", "acquisition_date_source": "...",
                  "product_id": "...", "source": "..."}}

Each job writes its own output directory (existing outputs are never overwritten).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from ml_adapter import DEFAULT_CHECKPOINT, S1WaterSegmentationAdapter  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("jobs")
    p.add_argument("--device", default="auto")
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--summary", help="write a JSON summary of all jobs here")
    a = p.parse_args(argv)
    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    adapter = S1WaterSegmentationAdapter(a.checkpoint, device=a.device)
    load_s = time.perf_counter() - t0
    print(f"model loaded on {adapter.loaded.device} in {load_s:.1f}s")
    summary = {"device": str(adapter.loaded.device), "model_load_seconds": round(load_s, 2), "jobs": []}
    failed = 0
    for job in jobs:
        t = time.perf_counter()
        r = adapter.run_field(job["vv"], job["vh"], job["field"], job["output_dir"], metadata=job.get("metadata"),
                              field_id=job.get("field_id"), polygon_crs=job.get("polygon_crs", "EPSG:4326"))
        dt = time.perf_counter() - t
        fs = r.get("field_statistics") or {}
        row = {"field_id": job.get("field_id"), "output_dir": job["output_dir"], "status": r["status"],
               "error": r.get("error"), "seconds": round(dt, 2),
               "field_area_ha": fs.get("field_area_ha"), "observed_area_ha": fs.get("observed_area_ha"),
               "predicted_water_area_ha": fs.get("predicted_water_area_ha"),
               "water_percent_of_observed_area": fs.get("water_percent_of_observed_area"),
               "pixels": fs.get("pixels"), "probability": fs.get("probability"),
               "acquisition_date": (r.get("acquisition") or {}).get("date"),
               "reliability": r.get("reliability"), "warnings": r.get("warnings")}
        summary["jobs"].append(row)
        failed += r["status"] == "FAILED"
        print(f"[{r['status']}] {job.get('field_id')} {row['acquisition_date']}: field={row['field_area_ha']} ha "
              f"water={row['predicted_water_area_ha']} ha ({row['water_percent_of_observed_area']}% of observed) "
              f"flags={(r.get('reliability') or {}).get('flags')} ({dt:.2f}s)")
        if r.get("error"):
            print(f"    error: {r['error']}")
    if a.summary:
        Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
