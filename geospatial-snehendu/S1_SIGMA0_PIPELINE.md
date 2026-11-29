# Real Sentinel-1 VV + VH Sigma0 (dB) pipeline: field-level surface water

This is the real-data path Devesh asked for:

1. A real field polygon.
2. Real Sentinel-1 VV + VH Sigma0 in dB.
3. Devesh's ML adapter runs on the VV/VH files.
4. A georeferenced water mask.
5. Field-level water-area statistics.
6. Structured JSON for the backend.

It runs **alongside**, not instead of, the existing RTC gamma0 screening in `agropilot_geo/sentinel1.py`. The two products are never mixed.

## 1. Data source: Google Earth Engine `COPERNICUS/S1_GRD`

- **Why this source:**
  - The ML model was trained on Sen1Floods11, whose Sentinel-1 chips come from this same collection. Same product, same units, same preprocessing.
  - It needs no API keys in the repo: the script runs in the browser and exports to Google Drive.
- **Product:**
  - Earth Engine applies thermal-noise removal, radiometric calibration to **sigma0**, and terrain correction, then converts to **dB**.
  - Values are used as delivered: no second `10*log10`, no speckle filter, no normalisation. The ML adapter does its own preprocessing.
- **Script:** `gee/export_s1_vv_vh.js`. Paste it into code.earthengine.google.com and click **Run**. Then start the tasks in the **Tasks** tab.
- **Scene choice:**
  - The script first prints every scene with its date, pass, relative orbit, platform and whether it covers the whole chip, so the choice is never blind.
  - **Latest:** the newest IW / 10 m / VV+VH scene that fully covers the chip, so no mosaicking is needed.
  - **Previous:** the newest scene at least 11 days earlier from the **same pass and relative orbit**, so the geometry is comparable.
- **Grid:**
  - A 256 × 256 chip of 10 m pixels (2.56 km) in EPSG:32644, snapped to whole 10 m.
  - Both bands use the **same `crsTransform`**, so VV and VH share an identical grid. The chip matches the model's 256 px training crops.
- **Files written to Drive (folder `AgroPilot_S1`):**
  - `latest_VV_<date>.tif` and `latest_VH_<date>.tif`: single-band float32 dB, cloud-optimised, NoData −9999.
  - `latest_metadata_<date>.csv`: product ID, UTC acquisition time, platform, pass, orbit, polarisations, backscatter, units, source, preprocessing, speckle filter (none), CRS, transform, NoData.
  - The same three files for `previous_…` if a comparable scene exists.

## 2. Validate before the ML adapter

```bash
python geospatial-snehendu/validate_s1_pair.py latest_VV_<date>.tif latest_VH_<date>.tif --metadata latest_metadata_<date>.csv
```

It checks:
- One band per file, floating point.
- Identical CRS, transform and dimensions, in a projected CRS with ~10 m pixels.
- Values really are dB: it rejects linear power, `log10` without the ×10, and a log applied twice. It also flags out-of-range values.
- NoData pixel counts, and VV/VH not swapped (VH is normally lower than VV).
- The metadata says sigma0 / dB / VV+VH / no speckle filter.

Exit code 0 means the pair is safe to pass to the adapter.

## 3. Field analysis

```bash
python geospatial-snehendu/run_s1_field_analysis.py \
  --vv latest_VV_<date>.tif --vh latest_VH_<date>.tif --metadata latest_metadata_<date>.csv \
  --field geospatial-snehendu/examples/sample_request.json --out geospatial-snehendu/outputs \
  [--ml-mask water_mask.tif --ml-prob probability.tif --ml-result ml_result.json] \
  [--prev-vv previous_VV_<date>.tif --prev-vh previous_VH_<date>.tif --prev-metadata previous_metadata_<date>.csv]
```

- **Field polygon:**
  - GeoJSON, or an `/api/analyze` request. Lon/lat is assumed.
  - A legacy GeoJSON `crs` member or `--field-crs` is honoured and the polygon is reprojected. Projected coordinates without a declared CRS are rejected.
  - Area comes from the polygon in its UTM zone, never from degrees.
  - Pixels count as "in the field" when their centre lies inside the polygon.
- **Two separate evidence sources:**
  - `threshold_sigma0_vv`: VV < −18 dB after a 3×3 median filter, applied **only for this mask**.
  - `ml_segmentation`: Devesh's adapter output, read onto the VV/VH grid. It's resampled with a warning if it's on a different grid, and its `ml_result.json` is kept as-is.
- **Statistics per method:**
  - Total field area (ha), valid observed area (ha), water area (ha).
  - Water percentage of the **valid** area (the valid-data mask is the denominator), and of the total field.
  - NoData percentage, and water, valid and field pixel counts.
  - Status: `SURFACE_WATER_DETECTED` (at least 3 water pixels), `NO_SURFACE_WATER_DETECTED`, or `INSUFFICIENT_DATA` (under 50% of field pixels valid).
- **Temporal comparison:**
  - Only between acquisitions with the same orbit pass and relative orbit, the same product and units, and enough valid data on both dates.
  - Otherwise the result is `INSUFFICIENT_DATA` with the reasons. A change is never invented.

**Output folder `outputs/field_<field_id>/`:**
- `sentinel1/VV.tif`, `VH.tif` and `metadata.json` (plus `previous/` if supplied). These are standardised copies: identical values and grid, with NoData stored as NaN.
- `field/field_boundary.geojson` and `field/raster_footprint.geojson`.
- `water/geospatial_water_mask.tif`: 1 = water, 0 = dry, 255 = no data.
- `water/ml_water_mask.tif`, `probability.tif` and `ml_result.json`, if supplied.
- `maps/water_overlay_threshold.(tif|png)`, `maps/water_overlay_ml.(tif|png)` and `maps/vv_quicklook.png`. Every PNG has Leaflet `bounds` in `result.json`, and every overlay also exists as a georeferenced GeoTIFF.
- `result.json`, with `result_type: geospatial_s1_field_water_analysis`. It holds:
  - acquisition metadata and validation
  - data quality
  - `water_analysis.{threshold_sigma0_vv, ml_segmentation}`
  - `temporal_comparison`, output paths, map layers and warnings
  - `data_provenance`: `REAL` only when the product ID is a real Sentinel-1 scene ID; otherwise `SYNTHETIC` or `UNVERIFIED`.

## 4. Caveats

- **Detected water is not damage.** Detected surface water is an observation, not confirmed flooding or crop damage. Standing water is normal in paddy during puddling and early growth.
- **Threshold on sigma0 vs gamma0.** The −18 dB threshold was originally tuned on RTC gamma0. On sigma0 it's a slightly stricter cut over flat terrain, because gamma0 is about 1–2 dB above sigma0 at IW incidence angles.
- **Field size.** A 2.4 ha field is about 220 pixels at 10 m. Edge pixels mix bunds and canals, and radar speckle adds noise.
- **Field naming in `result.json`.** The response field names are proposed here and still need Amit's agreement before the backend relies on them.
