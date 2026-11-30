# Field-level ML surface-water inference: contract

**Owner:** Devesh (`agents-devesh/ml`)
**Consumers:**
- Snehendu (`geospatial-snehendu`) supplies the inputs.
- Amit (`backend-amit`) calls the adapter and delivers results.

**Status (2026-11-30):** implemented and tested on the `feature/agents` branch. Not yet committed.

> **Experimental.** Every number this contract produces is a *predicted surface-water* estimate from a U-Net trained on global flood events (Sen1Floods11). It has no local ground truth or validation for Cauvery Delta paddy or any other Indian crop. It is not verified flooding, crop damage or flood damage. Standing water is normal in paddy. Farmer-facing confidence derived from it is capped at **LOW**.

## 1. Entry points

**Python (worker): load once per process, reuse for every job**
```python
import sys; sys.path.insert(0, "agents-devesh/ml")
from ml_adapter import S1WaterSegmentationAdapter
adapter = S1WaterSegmentationAdapter()                      # Exp 2 seed-7 checkpoint, device="auto"
result = adapter.run_field(vv_path, vh_path, field_geojson, output_dir,
                           metadata={"backscatter": "sigma0", "units": "dB", "speckle_filtered": False,
                                     "acquisition_date": "2026-11-21T00:31:50Z",
                                     "acquisition_date_source": "GEE metadata CSV acquisition_start",
                                     "product_id": "S1D_IW_GRDH_1SDV_...", "source": "GEE COPERNICUS/S1_GRD"},
                           field_id="farm-123")             # never raises for bad inputs
result["status"]   # COMPLETED | NO_VALID_DATA | FIELD_NOT_COVERED | FAILED
```

**Chip only (unchanged)**
`adapter.run(vv, vh, output_dir, metadata=...)` returns `ml_result.json`. The schema is still `agropilot.ml.s1_water_segmentation/v1`, and its statuses are still COMPLETED, NO_VALID_DATA and FAILED.

**CLI**
```
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/ml_adapter.py --vv VV.tif --vh VH.tif \
  --field field.geojson --field-id farm-123 --output-dir OUT --backscatter sigma0 --units dB \
  --speckle-filtered no --acquisition-date 2026-11-21T00:31:50Z --acquisition-date-source "..." \
  --product-id S1D_IW_GRDH_... --source "GEE COPERNICUS/S1_GRD"
```

**Batch (one model load, many fields)**
```
python agents-devesh/ml/run_field_batch.py jobs.json --summary out.json
```

## 2. Input contract (Snehendu → ML)

| Item | Requirement | If violated |
|---|---|---|
| VV, VH | Two separate single-band GeoTIFFs on the identical grid | `GRID_MISMATCH`, `INVALID_BAND_COUNT` |
| Values | float32 Sentinel-1 GRD **sigma0 in dB** (GEE `COPERNICUS/S1_GRD`), no speckle filter, no terrain flattening | linear → `UNSUPPORTED_UNITS`; gamma0 or filtered input → runs, but flagged `OUTSIDE_TRAINING_INPUT_DOMAIN` |
| Band descriptions | `VV` / `VH` (GEE writes these) | A swap is detected and returns `BAND_MISMATCH` |
| NoData | Declared GDAL NoData (GEE: −9999) or NaN | Never predicted as water; reported as nodata area |
| Grid | North-up, WGS84 UTM (EPSG:326zz/327zz) or EPSG:4326, about 10 m pixels | Other CRS: chip runs, but field returns `UNSUPPORTED_FIELD_CRS`. Pixel size outside 8–12.5 m is flagged |
| Chip size | At least 64×64 px; **256×256 centred on the field recommended** (what the GEE script exports). The model needs surrounding context, so never cut the raster down to the field | `SMALL_RASTER_CONTEXT`, `NEAR_RASTER_EDGE` (field less than 16 px from the edge) |
| Compression | NONE, DEFLATE, ZSTD, LZMA, or **plain LZW (the GEE default)**. LZW is decoded by a built-in lossless decoder, verified bit-for-bit on the real exports; no `imagecodecs` and no DEFLATE copy needed | Other codecs or predictors: `UNSUPPORTED_COMPRESSION` |
| Field polygon | GeoJSON `Polygon`, `MultiPolygon`, `Feature` or a one-feature `FeatureCollection`, in **WGS84 lon/lat** (RFC 7946 order). Holes are allowed. Alternatively the polygon may be in the raster's own EPSG with `polygon_crs="EPSG:326zz"` | Self-intersecting, open, zero-area or out-of-range geometry returns `INVALID_FIELD_GEOMETRY` (checked **before** the model runs) |
| Acquisition date | ISO date or datetime from the scene metadata (GEE CSV `acquisition_start`) | Never inferred; if missing, `ACQUISITION_DATE_UNKNOWN` |
| Product ID | Full S1 product ID (GEE `system:index`) | Missing or non-standard: `UNVERIFIED_PROVENANCE`; synthetic, mock or fixture markers: `SYNTHETIC_INPUT` |

**Polygon handling (no pyproj needed):**
- A WGS84 polygon is placed on a UTM grid by densifying its lon/lat edges to ≤ 1e-4° steps and projecting with a Krüger 6th-order series. It agrees with Snyder's USGS series to under 1 mm and reproduces the GEE export grid exactly.
- Pixel coverage is computed exactly as a fraction of each pixel, not by sampling pixel centres.

## 3. Output contract (ML → backend / geospatial)

`output_dir/` contains:

| File | Content |
|---|---|
| `water_mask.tif`, `probability.tif`, `ml_result.json` | Whole-chip outputs, unchanged v1 (Snehendu's `check_ml_run` keeps working). **Chip numbers are not field numbers.** |
| `ml_field_result.json` | Field result, schema `agropilot.ml.s1_field_water/v1`, `result_type: ml_s1_field_surface_water` |
| `field_water_mask.tif` | uint8, cropped to the field's bounding window and georeferenced: 1 = predicted water, 0 = not water, 255 = outside field or nodata |
| `field_coverage.tif` | float32, same window: fraction of each pixel inside the polygon (0–1) |

**`ml_field_result.json`:**
```jsonc
{
  "schema": "agropilot.ml.s1_field_water/v1", "result_type": "ml_s1_field_surface_water",
  "experimental": true, "experimental_label": "EXPERIMENTAL model prediction ... Not verified flooding ...",
  "status": "COMPLETED | NO_VALID_DATA | FIELD_NOT_COVERED | FAILED", "error": null | {"code", "message"},
  "field": {"field_id", "polygon_crs", "geometry_sha256", "area_ha", "bbox_lonlat"},
  "chip_result": {"schema", "status", "result_json", "water_mask", "probability", "note"},
  "model": {"name", "checkpoint_id", "checkpoint_sha256"}, "threshold": 0.5,
  "acquisition": {"date", "datetime", "source"}, "input_validation": {... "within_validated_domain": true|false|null},
  "data_provenance": {"class": "REAL | SYNTHETIC | UNVERIFIED", "basis"},
  "field_statistics": {
    "area_method", "field_area_ha", "observed_area_ha", "unobserved_area_ha", "outside_raster_area_ha",
    "nodata_area_ha", "predicted_water_area_ha",
    "water_percent_of_observed_area",      // primary figure (area-weighted, exact coverage)
    "water_percent_of_field_area",
    "pixels": {"touching_field", "water_touching_field", "centre_inside_field", "valid_centre_inside_field",
               "water_centre_inside_field", "water_percent_of_valid_centre_pixels"},  // centre = geospatial convention
    "probability": {"mean_probability", "area_fraction_probability_ge_0_9",
                    "area_fraction_probability_le_0_1", "area_fraction_probability_0_3_to_0_7"}
  },
  "context": {"raster_shape", "raster_crs", "pixel_size", "field_window", "field_margin_to_raster_edge_px"},
  "reliability": {"level": "EXPERIMENTAL", "max_report_confidence": "LOW | INSUFFICIENT", "flags": [...]},
  "outputs": {...}, "warnings": [...], "scope": "Predicted surface water inside the field polygon only ..."
}
```

**Statuses:**

| Status | Meaning |
|---|---|
| COMPLETED | Field statistics produced (still experimental) |
| NO_VALID_DATA | The field overlaps the raster, but no valid VV+VH pixel lies inside it |
| FIELD_NOT_COVERED | The polygon does not overlap the raster |
| FAILED | `error.code` is one of `INVALID_FIELD_GEOMETRY`, `UNSUPPORTED_FIELD_CRS`, `OUTPUT_EXISTS`, or any chip code (`INPUT_NOT_FOUND`, `UNSUPPORTED_COMPRESSION`, `GRID_MISMATCH`, `UNSUPPORTED_UNITS`, `BAND_MISMATCH`, `INVALID_METADATA`, …) |

`OUTPUT_EXISTS` writes nothing, because existing results are never overwritten.

**Reliability flags:**
- `NO_LOCAL_VALIDATION` is always present.
- The others are `OUTSIDE_TRAINING_INPUT_DOMAIN`, `TRAINING_INPUT_DOMAIN_UNCONFIRMED`, `SYNTHETIC_INPUT`, `UNVERIFIED_PROVENANCE`, `ACQUISITION_DATE_UNKNOWN`, `FIELD_PARTLY_OUTSIDE_RASTER`, `FIELD_HAS_NODATA`, `FIELD_MOSTLY_UNOBSERVED` (more than 20% unobserved), `FEW_PIXELS` (fewer than 25), `SMALL_RASTER_CONTEXT`, `NEAR_RASTER_EDGE` and `HIGH_MODEL_AMBIGUITY` (more than 30% of observed area has probability between 0.3 and 0.7).
- The numeric cut-offs are heuristics, not validated thresholds.

**`max_report_confidence`:**
- It is **never MEDIUM or HIGH**.
- It is **LOW** at best.
- It is **INSUFFICIENT** when the status is not COMPLETED, the input is synthetic, or more than 20% of the field is unobserved. INSUFFICIENT means: do not use for farmer-facing statements.

## 4. Agreements

1. ML output never feeds `evidence.flood_analysis`, never changes the gamma0 flood flag, and never changes the job status.
2. ML results are shown only as a separate, labelled EXPERIMENTAL section, using field numbers. Chip numbers are never shown as field results.
3. Comparing two dates is valid only with the same checkpoint ID and threshold and the same grid (Snehendu's `comparison_blockers`). Even then it is an experimental indication, not measured change.
4. The agent pipeline (`run_agent_pipeline`) now caps confidence itself:
   - Synthetic evidence is capped at LOW.
   - An experimental or ML `flood_analysis.method` is capped at LOW.
   - Evidence with no provenance sources is capped at MEDIUM.
   - An LLM report claiming more confidence than the evidence supports is rejected and replaced by the deterministic report.

   The backend's own synthetic cap therefore becomes a harmless duplicate.

### 4a. Embedding in the geospatial `result.json` (agreed between the ML and geospatial agents on 2026-11-30; **pending user approval, not implemented**)

The backend keeps reading only the geospatial `result.json`. Planned behaviour:

- **New inputs:** `analyse_s1_field(..., ml_field_result=, prev_ml_field_result=)`, plus CLI `--ml-field-result` / `--prev-ml-field-result`. Without them, behaviour is unchanged and there is no reliability block.
- **Chip check first:** `check_ml_run` runs on `chip_result.result_json` (same product, date, grid, checkpoint and threshold). Then the schema prefix `agropilot.ml.s1_field_water/` is required.
- **Field identity:**
  - `field_id` must be equal, **and** either `geometry_sha256` is equal or the fallback passes.
  - Hash recipe: unwrap FeatureCollection → `features[0]`, Feature → `.geometry`; take `{"type", "coordinates"}` as supplied, with no rounding or reordering; compute `sha256(json.dumps(g, separators=(",", ":")))`.
  - Fallback: area within max(0.5 %, 0.01 ha) and `bbox_lonlat` within 1e-6°. If `bbox_lonlat` is null, the hash is required.
  - The rule that matched (hash or fallback) is recorded.
- **Centre-pixel cross-check (hard):** reject if |Δ| > max(1 px, 0.5 %) for the field, valid or water centre-pixel counts against the geospatial module's own counts from the same mask. The deltas are always recorded in a `cross_check` block.
- **Embedding:** if every check passes, the result is embedded verbatim under `water_analysis.ml_segmentation.ml_field_result`: `status`, `error`, `field_statistics`, `reliability`, `experimental_label`, `data_provenance`, `model`, `threshold`, `acquisition` and `field`.
  - If any check fails, it goes under `ml_field_result_rejected` with the reasons, and is never displayed.
  - `ml_segmentation.status` keeps describing the chip run. The field status is passed through and never renamed.
- **Display:** the numbers shown are `field_statistics`. The geospatial centre-pixel statistics are a labelled cross-check only. `reliability` is never altered, and `max_report_confidence` governs display.
- **Two dates:** both field results must pass identity against the same boundary, plus `comparison_blockers`. `comparison_max_report_confidence` is INSUFFICIENT if either result is INSUFFICIENT, otherwise LOW, and the flags from both dates are listed.
- **Unverified boundaries** (manual exports): the geospatial warning sits outside the ML block. The backend shows the demo label when `field_boundary_source = manual_export` and `field_boundary_verified != true`.

## 5. Runtime (measured 2026-11-30, this laptop)

- **Requirements:** torch 2.11, numpy and tifffile. No GDAL, rasterio, pyproj or imagecodecs.
- **Checkpoint:** `checkpoints/exp2_seed7/unet_best.pt`, about 30 MB, SHA-256 `cd378a974d5a…`.
- **CPU timings** (6 threads):
  - Model load: 0.2 s.
  - Field job on a 256×256 chip: 0.44–0.74 s, including decoding two LZW files.
  - The CPU results were identical to the GPU results.
- **Cold `import torch`:** 45 s on this Windows laptop. Keep the adapter in a long-lived worker; don't run it in a request Lambda.

## 6. Validation and limits (honest summary)

**Geometry:** the demo field result is checked against the geospatial module's independent rasterio/shapely result on the same image (real Needamangalam GEE export, 2026-11-21):

| | ML module | Geospatial module |
|---|---|---|
| Field area | 2.358864 ha | 2.359 ha |
| Pixels with centre inside the field | 224 | 224 |
| Water pixels | 3 | 3 |

**Model, against labels:** the only check is Sen1Floods11 validation hand labels, on test polygons over chip India_1018317 (Assam, 2016 flood):

| Test polygon | Predicted water | Labelled water |
|---|---|---|
| Mixed shoreline field | 88.7% | 74.2% |
| Field partly outside the chip | 100% | 88.8% |
| Uniform water field | 100% | 100% |

The model over-predicts water at mixed land/water boundaries. This matches the deployed checkpoint's stored validation metrics: precision 0.570, recall 0.848, IoU 0.517, Dice 0.682.

**Domain:** the training data is 251 hand-labelled chips from 10 flood events:
- Ghana, India, Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri Lanka and the USA.
- The only Indian data is one Assam (Brahmaputra) flood in August 2016.
- There is no Tamil Nadu, Cauvery Delta, paddy-cycle or non-flood-season data.

**Crops and regions:**
- The model was never trained to distinguish puddled or flooded paddy, wet soil, smooth bare fields or aquaculture from open flood water.
- On real Needamangalam data, only 4–8% of predicted water is below −18 dB VV (typical open water). Most predicted water is moderately dark parcels.
- Results for other crops (sugarcane, banana, pulses) and other regions (hilly terrain, where radar shadow or layover occurs; arid areas) are unknown.
- **No claim of local accuracy can be made without ground truth.**

**Threshold sensitivity:**
- At the chip level on 2026-11-21, the water share moves from 33.9% to 10.2% between thresholds 0.3 and 0.6.
- `HIGH_MODEL_AMBIGUITY` flags fields where this matters most.

**Next steps that would change these limits:**
- Field observations or farmer reports on a set of fields.
- Sentinel-2 or high-resolution optical cross-checks on cloud-free dates.
- A locally labelled validation set, kept separate from any tuning.
