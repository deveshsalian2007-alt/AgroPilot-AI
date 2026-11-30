# Geospatial contract: any farm polygon (Member 2 → backend)

Status: **proposed for review** by Amit (backend) and Devesh. Code is on `feature/geospatial-integration`, uncommitted.

Every function here takes any valid polygon in India (or anywhere covered by Sentinel-1/2). There are no hardcoded locations, cached outputs or fixed dates. The Needamangalam demo (`run_s1_field_analysis.py`) is unchanged and still produces identical numbers.

## 1. Entry points

| Call | Use | Needs |
|---|---|---|
| `analyse_field(geometry, start, end, job_id, crop="paddy", language="en", output_dir=None, include_flood=True)` → `GeoAnalysisResult(evidence, details, output_dir)` | Sentinel-2 NDVI and gamma0 flood screening. **The only source of `evidence.json` for the agents.** | Nothing (public catalogues) |
| `analyse_field_request(request, job_id, out_dir, *, include_sigma0=True, ee_project=None)` → manifest dict | Everything for one field: calls `analyse_field`, then sigma0 fetch and threshold. Writes `geospatial_manifest.json`. | Earth Engine for the sigma0 section only |
| `fetch_s1_sigma0_pair(geometry, start, end, out_dir, *, field_id="field", project=None, chip_px=256, min_gap_days=11)` → `Sigma0Fetch` | Download the sigma0 VV/VH pair only | Earth Engine |
| `analyse_s1_field(vv=, vh=, metadata=, field_geometry=, field_id=, out_dir=, ml_*=, prev_*=)` → dict (also `<out>/field_<id>/result.json`) | Sigma0 threshold, plus the experimental ML outputs if supplied | Files from `fetch_s1_sigma0_pair` or a manual GEE export |

All four are importable with `from agropilot_geo import ...`. CLI equivalents:
- `run_analysis.py`
- `run_field_request.py`
- `run_s1_field_analysis.py`
- `validate_s1_pair.py`

## 2. Input

```json
{
  "field_id": "optional, 1-64 chars [A-Za-z0-9_.-]; defaults to job_id",
  "geometry": {"type": "Polygon", "coordinates": [[[lon, lat], ...]]},
  "crop": "paddy",
  "language": "en | ta",
  "analysis_period": {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}
}
```

- `geometry` may also be a GeoJSON Feature containing a Polygon. Coordinates are `[longitude, latitude]` in WGS84. The aliases `field` and `date_range` are accepted.
- `job_id` is 1–64 characters `[A-Za-z0-9_.-]`, because it becomes a folder name.

**Rejected with `GeometryError` or `RequestError`** (both `ValueError`; map to HTTP 400). Nothing is fetched first. The sigma0 chip and 2014 limits are tested offline; every other case below was live-tested on 2026-11-30:
- not a Polygon;
- self-intersecting;
- under 0.05 ha or over 500 ha;
- coordinates out of range (for example lat/lon swapped);
- a field larger than the 2.56 km sigma0 chip (sigma0 path only);
- dates that aren't ISO, start after end, or a period over 400 days;
- start before 2017-03-28 (Sentinel-2) or before 2014-10-03 (Sentinel-1 sigma0).

An end date in the future is clipped to today, with a limitation note.

## 3. Output: `geospatial_manifest.json` (`manifest_type: agropilot.geospatial.field_manifest/v1`)

Each method is its own section with its own status. The sections never share numbers.

| Section | Source | Status values | In `evidence.json` / report? |
|---|---|---|---|
| `vegetation` | Sentinel-2 L2A via Earth Search STAC: SCL mask (classes 4/5/6 valid; 3/8/9/10 cloud or shadow, buffered 20 m), NDVI field median/mean | `USABLE`, `STALE`, `CLOUDY`, `UNAVAILABLE` | Yes, `evidence.ndvi` |
| `gamma0_flood_screening` | Planetary Computer `sentinel-1-rtc` gamma0 (linear) VV < −18 dB plus a same-orbit change test | `LOW`, `MODERATE`, `HIGH`, `INCONCLUSIVE`, `NOT_ANALYSED` | **Yes, the only water input**: `evidence.flood_analysis` |
| `sigma0_threshold` | GEE `COPERNICUS/S1_GRD` sigma0 dB VV < −18 dB (3×3 median), field-level | `COMPLETED`, `PARTIAL`, `FAILED`, `NOT_AVAILABLE`, `NOT_RUN` | **No** (`used_in_evidence: false`) |
| `ml_surface_water` | Optional: Devesh's adapter `run_field` on the fetched sigma0 pair(s); see §3a | `NOT_RUN`, `FAILED`, `REJECTED`, `COMPLETED`, `NO_VALID_DATA`, `FIELD_NOT_COVERED` | **No**, `experimental: true` |

Other top-level keys:
- `job_id`, `field_id`, `processing_version`, `generated_at`;
- `request`;
- `field` (`area_ha`, `centroid`, `utm_crs`, `grid.field_pixels`);
- `period`, `evidence_file`, `maps`, `warnings`.

**Maps.** `maps.<id>` is `{png, geotiff, bounds [[S,W],[N,E]], legend, date | from_date/to_date | note}`:
- Paths are relative to `out_dir`.
- Pixels outside the polygon are transparent in the PNGs and NoData in the GeoTIFFs. This was verified on two live fields: 0 filled pixels outside the boundary.
- Layer IDs: `ndvi_latest`, `ndvi_change` and `surface_water` (gamma0); `sigma0_threshold` and `sigma0_vv_quicklook` when sigma0 ran.

**Folder layout:**
```
<out_dir>/geospatial_manifest.json
<out_dir>/optical_gamma0/{evidence.json, result.json, ndvi_latest.*, ndvi_change.*, surface_water.*}
<out_dir>/sigma0_inputs/{latest,previous}_{VV,VH}_<YYYYMMDD>.tif, ..._metadata_<YYYYMMDD>.csv
<out_dir>/sigma0/field_<id>/{result.json, maps/, water/, sentinel1/, field/}
```

**`sigma0_threshold` when it ran:**
- `status`, `field_statistics` (field-level only: `field_pixel_count`, `water_area_ha`, `water_percentage_of_valid_area`, ...)
- `temporal_comparison`, `result_file`, `warnings`
- `retrieval` (`Sigma0Fetch.to_dict()`, with file paths relative to `out_dir`)
- The full detail is in `sigma0/field_<id>/result.json`, with the same keys as the demo `result.json` (see `S1_SIGMA0_PIPELINE.md`).
- New in `result.json.acquisition`: `field_boundary_source` (`request_polygon` | `manual_export`) and `retrieval_method` (`AUTOMATED_API` | `MANUAL_EXPORT`).

## 3a. Optional ML (`ml_surface_water`), added 2026-11-30

**Enabling it:**
- ML is enabled by passing `ml_adapter=` (worker), `include_ml=True` plus `ml_path=`, or by setting the env `AGROPILOT_ML_PATH` to the `agents-devesh/ml` folder.
- `include_ml=False` (CLI `--no-ml`) disables it.
- The worker needs `torch` and `tifffile` in the same environment.
- The adapter loads **once per process**: `get_ml_adapter()` caches it by path.

**When it runs:** only after a successful sigma0 fetch, once for `latest` and once for `previous`, each in `ml/<role>_<YYYYMMDD>/`. Adapter metadata comes only from that acquisition's metadata CSV: product ID, `acquisition_start`, source, `sigma0`, `dB`, `speckle_filtered=false`. If any of these is missing or contradicts the CSV, the run is `NOT_RUN` and the model is never called.

**Acceptance.** These are the agreed checks with Devesh and Amit. Any failure gives `REJECTED` and is never displayed:
- schema `agropilot.ml.s1_field_water/*` and `result_type`;
- equal `field_id`;
- `geometry_sha256` (Devesh's recipe), or the fallback: area within max(0.5 %, 0.01 ha) and bbox within 1e-6°;
- the linked chip `ml_result.json` passes `check_ml_run` (product ID, date and time, CRS, transform, shape, mask and probability files);
- the same checkpoint, threshold and acquisition date and time in the field and chip results;
- centre-pixel counts within max(1 px, 0.5 %) of the geospatial count, with deltas recorded in `cross_check`.

**Authoritative numbers:** `ml_field_result.field_statistics`. The geospatial module's own ML statistics are set to `null` in this mode.

**Manifest `ml_surface_water`:**
- `status`, `reason`, `experimental: true`, `used_in_evidence: false`, `label`, `note`
- `runs.{latest,previous}.{status, reason, output_dir}`
- `latest` / `previous`: `{status, accepted, chip_status, reason, ml_field_result | ml_field_result_rejected}`
- `temporal_comparison`, including `comparison_max_report_confidence` (INSUFFICIENT if either date is, else LOW)
- `result_file`

**In `result.json`:** the keys under `water_analysis.ml_segmentation` are fixed as agreed with Amit: `ml_field_result`, `ml_field_result_rejected`, `cross_check`, `statistics: null`, `statistics_source`.

**Guarantees, tested:**
- ML never changes `evidence.json`, gamma0, sigma0 or the job status.
- An adapter exception or `FAILED` status becomes ML `FAILED`; every other section still completes.
- With ML disabled, every other output is byte-identical apart from timestamps.

**Manual path:** `run_s1_field_analysis.py --ml-field-result ... --prev-ml-field-result ...`.

Real-data check (2026-11-30): the real Needamangalam exports and Devesh's real model were run through `analyse_field_request`, using an injected source instead of live Earth Engine. Both dates were accepted via `geometry_sha256`, and the pixel-count deltas were 0/0/0.

| | 21 Nov | 9 Nov |
|---|---|---|
| Water, % of observed area | 1.27 % | 24.59 % |

The comparison was `DECREASE`, confidence `LOW`. Gamma0 (`LOW`) and the sigma0 threshold (0 px) were unchanged.

## 4. `Sigma0Fetch`

```json
{"status": "OK | NO_IMAGERY | UNAVAILABLE",
 "reasons": ["..."],
 "latest":   {"vv": "...tif", "vh": "...tif", "metadata": "...csv"},
 "previous": {"vv": "...", "vh": "...", "metadata": "..."} | null,
 "chip": {"crs": "EPSG:326xx", "crs_transform": [10,0,x0,0,-10,y0], "size_px": 256, "bounds_utm": [...]},
 "scenes_found": 0, "scenes_covering_chip": 0,
 "selected": {"latest": {"product_id", "acquisition_start", "orbit_pass", "relative_orbit"}, "previous": {...}}}
```

**Non-OK results are returned, never raised.**
- `UNAVAILABLE`: Earth Engine is not configured or reachable, the search failed, the download failed, or the downloaded grid didn't match (it is rejected, not resampled).
- `NO_IMAGERY`: no IW VV+VH scene covers the whole chip in the period.
- `OK` with `previous: null` means no same-pass, same-orbit scene at least 11 days earlier was found. `reasons` explains this.

**Grid.** The chip is 256×256 at 10 m in the field's own UTM zone (EPSG:32643 for Punjab, 32644 for Andhra Pradesh and Tamil Nadu, and so on), snapped to 10 m. Files are DEFLATE-compressed, have NoData −9999 and band descriptions `VV`/`VH`, and pass `validate_s1_pair.py`. DEFLATE means the ML adapter needs no `imagecodecs`.

**Privacy.** The Google Cloud project ID is removed from every error text.

## 5. Errors and runtime

- **Bad input:** only `GeometryError` and `RequestError`.
- **Data outages never raise:** S2 `UNAVAILABLE` (with `details.sentinel2.catalogue_error`), gamma0 `NOT_ANALYSED`, sigma0 `NOT_AVAILABLE`. Each carries a reason or limitation.
- **`RuntimeError`** only if the evidence fails its own contract self-check, which would be a bug.

Measured live on 2026-11-30, S2 plus gamma0:

| Field | Period | Runtime |
|---|---|---|
| 4.4 ha, Bhimavaram | 75 days | 26 s |
| 8.5 ha, Ludhiana | 120 days | 58 s |

- A 400-day request reads up to 24 S2 scenes; expect a few minutes (not measured).
- Sigma0 adds an unmeasured amount of time.
- Use an async job with a timeout of about 10 minutes.

## 6. Deployment

- **Install:** `pip install ./geospatial-snehendu` (numpy, rasterio, shapely, requests, Pillow; Python ≥ 3.10). For sigma0, use `pip install "./geospatial-snehendu[ee]"`.
- **Container worker, not the Lambda zip.**
- **Earth Engine credentials:** use Google application-default credentials (a service account on the worker) on a Cloud project **registered for Earth Engine**, passed as `ee_project=` or `AGROPILOT_EE_PROJECT`. Never commit keys.
- **Without Earth Engine,** everything except `sigma0_threshold` still works.

## 7. Known issues (not fixed, need a decision)

1. **Live Earth Engine verified 2026-11-30**, with the user's Earth Engine-registered project via `--ee-project`. Two fields were run end to end with automatic ML:

   | | Needamangalam TN | Bhimavaram AP |
   |---|---|---|
   | Orbit | 92 | 19 |
   | Latest scene | 21 Nov | 28 Nov |
   | Previous scene | 9 Nov | 16 Nov |
   | ML field result | 1.27 % (latest), 24.59 % (previous) | 0 % / 0 % |
   | Comparison | `DECREASE`, LOW | `NO_CLEAR_CHANGE`, LOW |

   - The downloads were written during the runs and passed `validate_s1_pair`.
   - The Needamangalam downloads are pixel-identical to the earlier manual GEE exports.
   - Both ML dates were accepted via `geometry_sha256`, with pixel deltas 0/0/0.
   - Gamma0, sigma0, vegetation and `evidence.json` were identical with and without ML.
   - ML needs `torch` and `tifffile` in the worker's environment. Without them it reports `FAILED` and the rest completes; this was verified live.
2. **Dark-water NDVI mislabelled as cloud.** When SCL says a pixel is clear water but reflectance after the BOA offset is ≤ 0, NDVI is undefined. The scene is then reported as `CLOUDY` ("less than 60% cloud-free pixels"), which is wrong. This was seen live on clear open-ocean scenes and could affect flooded fields. The fix touches `ndvi.py` and the scene status values the agents read.
3. **ML runs only where torch is installed.** The integration is optional (§3a). A worker without `torch`/`tifffile` reports ML `FAILED` (configured) or `NOT_RUN` (not configured).
4. **The sigma0 chip is fixed at 2.56 km.** Larger fields are rejected; `chip_px` can be raised, up to 1024.
