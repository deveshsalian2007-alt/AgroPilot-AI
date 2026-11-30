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
  - Earth Engine applies orbit file, GRD border-noise removal, thermal-noise removal, radiometric calibration to **sigma0**, and terrain correction (orthorectification with the SRTM 30 m DEM), then converts to **dB**. No radiometric terrain flattening (gamma0).
  - Values are used as delivered: no second `10*log10`, no speckle filter, no normalisation. The ML adapter does its own preprocessing.
- **Script:** `gee/export_s1_vv_vh.js`. Paste it into code.earthengine.google.com and click **Run**. Then start the tasks in the **Tasks** tab.
- **Field safeguard:** `FIELD_VERIFIED` is `false` by default, and no export tasks are created while it is false. Run once, check the yellow field outline on the satellite basemap, then set it to `true` and Run again. The value is written to the metadata as `field_verified`. The field pipeline warns when it is not `true`.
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
- NoData pixel counts, and VV/VH not swapped (VH is normally lower than VV; file-name band token and GeoTIFF band description must match).
- VV and VH come from the same acquisition: file-name dates and roles agree with each other, with the metadata `acquisition_start` and `role`, and with the date inside the product ID.
- The metadata `crs` and `crs_transform` match the actual raster.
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
  - `ml_segmentation`: Devesh's adapter output (EXPERIMENTAL). It is used only after the §5.3 checks pass: same acquisition, same grid (off-grid masks are rejected, not resampled), adapter status `COMPLETED`. Its `ml_result.json` is copied to `water/ml_result.json`.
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

## 5. ML integration (Devesh's `ml_adapter.py`)

> **All ML outputs are EXPERIMENTAL.** They are surface water predicted by a U-Net trained on Sen1Floods11 (global flood events). The model has **not** been validated for Cauvery delta paddy, and **no local ground truth exists** for Needamangalam. A prediction is not confirmed flooding, waterlogging or crop damage. Standing water in paddy can be normal.

### 5.1 Status (2026-11-30)

- **Both real Sentinel-1 ML runs completed.** The adapter status is `COMPLETED` for both, with `within_validated_domain: true`, checkpoint `s1_unet_exp2_seed7@sha256:cd378a974d5a` and threshold 0.5.
  - 2026-11-21: `S1D_IW_GRDH_1SDV_20261121T003150_…_00AA46_F82E` → `agents-devesh/ml/outputs/real_s1/needamangalam_20261121/`
  - 2026-11-09: `S1D_IW_GRDH_1SDV_20261109T003151_…_00A43F_CC3F` → `agents-devesh/ml/outputs/real_s1/needamangalam_20261109/`
- **The geospatial pipeline consumed both runs.** Every check in §5.3 passed. Output is in `outputs/real_s1_ml/field_demo_field_cauvery_delta_01/` (gitignored).
- **The field is the unverified candidate polygon (DEMO FIELD only).** Its farm boundary has not been confirmed.

**Demo-field results (2.359 ha, 224 pixels, 0% NoData):**

| | 2026-11-09 | 2026-11-21 | Before/after |
|---|---|---|---|
| `threshold_sigma0_vv`, field | 0 px, `NO_SURFACE_WATER_DETECTED` | 0 px, `NO_SURFACE_WATER_DETECTED` | `NO_CLEAR_CHANGE` |
| `ml_segmentation`, **field** (experimental) | 54 px, 24.11% of valid area, mean probability 0.42 | 3 px, 1.34%, mean probability 0.24 | `DECREASE`, −0.51 ha |
| ML **chip** (whole 655 ha raster, *not the field*) | 27.52% | 16.42% | not compared |

**Reading these numbers:**
- **The two methods disagree on 2026-11-09.** Inside the field, the ML-water pixels have median VV −10.6 dB, and none is below −14.7 dB. They differ from the rest of the field mainly by lower VH (−21.3 vs −17.8 dB). This is consistent with the model's documented false-positive mode on low-VH crop parcels (`INFERENCE.md` §7). Without ground truth it can be neither confirmed nor ruled out.
- **The 2026-11-21 "detected" flag is marginal.** 3 pixels is exactly the minimum for `SURFACE_WATER_DETECTED`.
- **Do not present the ML `DECREASE` as water receding.** It is a change between two experimental predictions.

### 5.2 Input format: DEFLATE workaround

- **The problem:** the raw Earth Engine exports are LZW-compressed cloud-optimised GeoTIFFs. The adapter reads TIFFs with `tifffile`, which needs the optional `imagecodecs` package for LZW. That package is not installed in the ML venv, so raw input stops with `UNSUPPORTED_COMPRESSION`.
- **The workaround:** the ML runs used lossless DEFLATE copies in `C:\AgroPilot-data\Needamangalam\deflate_copies\` (outside the repo).
- **Checked:**
  - All four copies are pixel-identical to the raw exports (rasterio `array_equal`).
  - They have the identical CRS, transform and size, NoData −9999, and band descriptions `VV` / `VH`.
- **Equivalent alternatives:**
  - This pipeline's standardised copies `outputs/<run>/field_<id>/sentinel1/{VV,VH}.tif` (DEFLATE, NaN NoData; also checked identical and decodable by the adapter's reader).
  - Installing `imagecodecs` in the ML venv.
- Recompression changes no pixel value. The model, checkpoint and preprocessing are untouched.

### 5.3 Safeguards: when ML output is accepted

`agropilot_geo/ml_integration.py` checks every ML run before any statistic is computed. A run that fails is **not used**:
- No ML statistics.
- No ML map.
- `water_analysis.ml_segmentation.accepted = false`, with the reasons in `validation.errors`.
- A warning beginning `ML segmentation NOT used`.

Its `ml_result.json` is still copied for traceability, and the threshold evidence is unaffected.

| # | Check | Rejects when |
|---|---|---|
| a | **Same acquisition** | `input.declared_metadata.product_id` ≠ the Sentinel-1 metadata `product_id`; `acquisition.date` ≠ the metadata `acquisition_start` date; date/time differ by more than 1 s; either side is missing (no S1 metadata or no `ml_result.json` → rejected) |
| a | **Same grid** | The adapter's `input.georeference` (CRS, transform, shape), `prediction.shape`, or the mask/probability **files** differ from the VV/VH grid. Off-grid masks are **rejected, not resampled**. Mask values outside {0, 1, 255} or probabilities outside [0, 1] are also rejected. |
| b | **Adapter status** | `status` is not `COMPLETED`. `FAILED` and `NO_VALID_DATA` are reported under those names, with the adapter's `error.code`/`message`. A missing or unknown status becomes `REJECTED`. Unsuccessful inference is never shown as successful. |
| c | **Previous date** (`--prev-ml-result`) | The previous run fails (a) or (b) against the previous VV/VH; the two runs have different `model.checkpoint_id` or `threshold`; or `--prev-ml-result` is missing. The before/after ML comparison is then `INSUFFICIENT_DATA` with reasons, and no change or direction is reported. |
| d | **Labelling** | Every ML block and comparison carries `experimental: true` and the experimental `label`. The ML map legend says "EXPERIMENTAL ML". A warning repeats it. |

`within_validated_domain` of `false` or `null` is accepted but warned about. The adapter's own warnings are passed through, prefixed `ML adapter:`.

### 5.4 Chip-level vs field-level statistics

| | Field-level | Chip-level |
|---|---|---|
| Where | `ml_segmentation.statistics` (and `threshold_sigma0_vv.statistics`) | `ml_segmentation.chip_statistics` |
| Area | Pixels whose centres lie inside the field polygon (224 px, about 2.4 ha here) | The whole adapter input raster (256 × 256 px, 655.36 ha) |
| Computed by | This module, from the accepted mask | The ML adapter (`prediction` / `area`), copied and relabelled |
| Labels | `scope: "field"` | `scope: "chip"`, all keys prefixed `chip_`, description "NOT the field" |

**Only field-level numbers describe the farm.**
- The chip percentage (16.42% on 21 Nov) includes rivers, canals, settlements and other fields. It must never be quoted as a field percentage.
- The raw adapter document is not embedded in `result.json` (it is in `water/ml_result.json`), so unlabelled chip numbers cannot be picked up by mistake.
- The command-line summary prints the two blocks as `field_statistics` and `chip_statistics_NOT_FIELD`.

### 5.5 Commands (Needamangalam demo; paths are examples, not production configuration)

```powershell
$M = "<agents worktree>\agents-devesh\ml\outputs\real_s1"
$D = "geospatial-snehendu/data/gee_s1/needamangalam"
python geospatial-snehendu/run_s1_field_analysis.py `
  --vv $D/latest_VV_20261121.tif --vh $D/latest_VH_20261121.tif --metadata $D/latest_metadata_20261121.csv `
  --prev-vv $D/previous_VV_20261109.tif --prev-vh $D/previous_VH_20261109.tif --prev-metadata $D/previous_metadata_20261109.csv `
  --field geospatial-snehendu/examples/sample_request.json --out geospatial-snehendu/outputs/real_s1_ml `
  --ml-mask "$M/needamangalam_20261121/water_mask.tif" --ml-prob "$M/needamangalam_20261121/probability.tif" `
  --ml-result "$M/needamangalam_20261121/ml_result.json" `
  --prev-ml-mask "$M/needamangalam_20261109/water_mask.tif" --prev-ml-prob "$M/needamangalam_20261109/probability.tif" `
  --prev-ml-result "$M/needamangalam_20261109/ml_result.json"
```

Nothing in the pipeline is specific to Needamangalam. The field, files and dates are all arguments.

### 5.6 Limitations

- **No ground truth.** There are no field observations, drone or optical-label validation for the Cauvery delta. Agreement between threshold and ML cannot be scored.
- **Training domain.** Sen1Floods11 is global flood events; its India event is Assam/Brahmaputra 2016. It doesn't cover paddy cropping stages, the north-east monsoon or Cauvery delta land cover. Validation IoU is 0.52 and precision 0.57, so the model over-predicts water.
- **Chip size and projection.** The model was trained on 512 px EPSG:4326 chips; this input is 256 px EPSG:32644 at the same 10 m. The pixel size matches, but the effect of the smaller context is not measured.
- **Field.** The polygon is an unverified candidate. About 224 pixels with mixed edge pixels means a few pixels change the field percentages noticeably.
- **Physical meaning.** Low VH alone does not mean open water (flooded vegetation, moist bare soil and smooth surfaces also qualify). VV backscatter of the ML-water pixels in this field is far above typical open-water values.

### 5.7 Keeping sigma0 ML apart from the gamma0 screening

| | GEE sigma0 field pipeline (this document) | Existing RTC gamma0 screening |
|---|---|---|
| Code | `s1_sigma0.py`, `water_stats.py`, `ml_integration.py`, `s1_field_pipeline.py`, `run_s1_field_analysis.py` | `sentinel1.py` via `engine.py` / `run_analysis.py` |
| Input | GEE `COPERNICUS/S1_GRD` VV+VH, sigma0, dB | Planetary Computer `sentinel-1-rtc` VV, gamma0, linear |
| Methods | `threshold_sigma0_vv` and `ml_segmentation`, reported side by side and never merged | `s1_rtc_vv_threshold(_change)` |
| Output | `outputs/<run>/field_<id>/result.json` (`result_type: geospatial_s1_field_water_analysis`) | `evidence.json` → `flood_analysis` |

- Neither path imports the other. The only shared code is the stateless 3×3 `speckle_filter`, which is applied only to the sigma0 threshold mask and never to ML inputs.
- The ML adapter flags gamma0 input as outside its validated domain. Do not feed it Planetary Computer RTC rasters.
- How (or whether) `ml_segmentation` reaches `evidence.flood_analysis` is **not decided**. It needs agreement between Members 1, 2 and 3. Until then the ML result stays only in `result.json`.
