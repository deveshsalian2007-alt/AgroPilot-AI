#!/usr/bin/env python3
"""Check a Sentinel-1 VV/VH pair before it goes to the ML adapter.

  python geospatial-snehendu/validate_s1_pair.py VV.tif VH.tif [--metadata latest_metadata.csv]

Verifies: single-band float rasters; identical CRS, transform and size; projected
CRS with ~10 m pixels; values are Sigma0 in dB (not linear, not double-logged);
NoData handling; VV/VH not swapped (values, file names, band descriptions); VV and
VH file-name dates/roles agree with each other and with the metadata acquisition date,
product ID and role; metadata CRS / crs_transform match the actual raster; metadata
says sigma0 / dB / VV+VH / no speckle filter. Exit code 0 = OK for the adapter, 1 = do not use.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agropilot_geo.s1_sigma0 import load_metadata, validate_pair  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vv")
    p.add_argument("vh")
    p.add_argument("--metadata", help="metadata CSV/JSON exported by the Earth Engine script")
    a = p.parse_args(argv)
    report, *_ = validate_pair(a.vv, a.vh, load_metadata(a.metadata))
    print(json.dumps(report.to_dict(), indent=2))
    print("\nRESULT:", "OK - safe to pass to the ML adapter" if report.ok else "FAILED - do not use", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
