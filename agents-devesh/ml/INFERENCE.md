# S1 Water-Segmentation Inference (`agents-devesh/ml/`)

Status (2026-11-29): **implemented and verified on Sen1Floods11 validation chips only.**
Real operational Sentinel-1 imagery has **not** been run through this pipeline yet (see §6).
Output is *predicted surface water*; it is not a crop-damage or flood-damage assessment.

## 1. Model

| Item | Value |
|---|---|
| Provisional candidate | `checkpoints/exp2_seed7/unet_best.pt` (Exp 2, S1 VV+VH, seed 7, best epoch 11; val IoU 0.5174, Dice 0.6819) |
| Comparison | `checkpoints/exp2_augmented/unet_best.pt` (Exp 2 seed 42, best epoch 15; val IoU 0.5071, Dice 0.6730) |
| Architecture | `unet.UNet(in_channels=2, base_channels=32, num_levels=4)`; loaded strictly from the checkpoint |
| Preprocessing | `dataset.preprocess_s1` (reused, not copied): clip VV [-30, 5] dB, VH [-35, 0] dB; standardise mean [-10, -16], std [5, 5]; non-finite → clip minimum for the forward pass, then masked as nodata |
| Precision | fp32 by default (matches evaluation); `use_amp=True` optional, flagged in warnings |

## 2. Modules

| File | Purpose |
|---|---|
| `inference.py` | `load_s1_model(path, device)`, `predict_s1(model, s1_chw_db, threshold)` → `S1Prediction` (probability, water mask, valid mask, counts, warnings). Tiling for rasters larger than 512 px (overlap 64, centre stitching); input dims preserved (internal reflect-padding to a multiple of 16 only when needed). Rejects multimodal checkpoints and linear-power input. |
| `geotiff_io.py` | `read_s1_geotiff` (VV/VH band-order check, GDAL_NODATA → NaN, georeference), `read_georeference`, `GeoReference.aligned_with`, `write_raster` (copies the source's GeoTIFF geo tags verbatim; writes a plain TIFF if the source has none, no CRS/transform invented). |
| `field_stats.py` | `field_water_statistics(water_mask, valid_mask, field_geojson, georef)` → field area, predicted water area, % of field, % of observed area, unobserved/nodata/outside-raster area, warnings. |
| `inference_viz.py` | Prediction / error-map plots, field overlay, label comparison (`compare_with_label`). |
| `infer_s1.py` | CLI. |
| `inference_demo.py` | Validation-wide run: consistency check vs `compare_experiments.py`, error analysis, representative plots. |
| `test_inference.py` | 19 tests (see §5). |

Backend usage:

```python
from inference import load_s1_model, predict_s1
from geotiff_io import read_s1_geotiff, write_raster
from field_stats import field_water_statistics

model = load_s1_model("agents-devesh/ml/checkpoints/exp2_seed7/unet_best.pt", device="auto")  # load once
s1, georef, warnings = read_s1_geotiff(path)              # (2, H, W) float32 dB
pred = predict_s1(model, s1, threshold=0.5)
write_raster("water_mask.tif", pred.mask_uint8(), georef, nodata=255)   # 1 water, 0 not water, 255 nodata
stats = field_water_statistics(pred.water_mask, pred.valid_mask, field_geojson, georef)
```

## 3. CLI

```powershell
# validation chip (label comparison automatic), optional field polygons
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/infer_s1.py --chip-id India_1018317 `
    --field-geojson agents-devesh/ml/outputs/inference_demo/test_fields_India_1018317.geojson `
    --output-dir agents-devesh/ml/outputs/inference_demo/cli_example/India_1018317
# any VV/VH dB GeoTIFF in S1Hand format
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/infer_s1.py --s1-path <file.tif> [--label-path <label.tif>]
# options: --checkpoint, --threshold 0.5, --device auto|cpu|cuda, --tile-size 512, --field-crs EPSG:4326
```

Outputs: `probability.tif` (float32, NaN nodata), `water_mask.tif` (uint8 1/0/255), `prediction.png`,
`field_overlay.png` (if fields given), `summary.json` (model + checkpoint SHA-256, preprocessing, input
provenance and event-level acquisition date, georeference, threshold, counts, label comparison, field
statistics, warnings, scope notice). Test-split chips are refused unless `--allow-test-split`.

## 4. Field statistics method

EPSG:4326 rasters: coordinates mapped to the WGS84 authalic equal-area cylindrical projection
(x = R_q·λ, y = R_q·q(φ)/q_p). It is exactly equal-area, and lon/lat pixel cells are exact rectangles in it,
so cell areas are exact on the ellipsoid. Each cell is clipped exactly against the polygon
(Sutherland–Hodgman), giving fractional pixel coverage. Polygon edges are straight in that projection
rather than geodesic (negligible at field scale). Holes and MultiPolygons are supported. Self-intersecting,
open, out-of-range or empty rings are rejected. `water_percent_of_field` counts unobserved area (outside raster or
nodata) as not water and is therefore a lower bound when coverage is incomplete. `water_percent_of_observed`
is also reported, and a warning marks results with > 20 % unobserved as inconclusive.
A projected raster CRS (e.g. UTM) works only with a polygon in that same CRS (planar area, with a warning).
Reprojection between CRSs needs PROJ/pyproj (not installed) and raises `NotImplementedError` rather than guessing.

## 5. Verification (validation data only)

| Check | Result |
|---|---|
| 19 tests in `test_inference.py` + 12 existing ML tests | 31/31 pass |
| Pooled TP/FP/FN/TN over all 86 validation chips via `predict_s1` vs `compare_experiments.py` | identical for seed 7 and seed 42 |
| Inference preprocessing vs training `Sen1Floods11Dataset` tensor | bit-identical |
| CPU vs CUDA | max probability diff < 1e-3, mask agreement > 99.99 % |
| GeoTIFF output vs source S1 and label grids | same EPSG, transform, shape; aligned |
| Field area: pixel-aligned rectangle; half-pixel offset; rotated polygon vs 16×16 supersampling; hole + partly outside + nodata; WGS84 total ellipsoid area 510,065,621.7 km² | pass |
| Speed (512×512 chip) | 0.04 s CUDA (RTX 4050), 0.7 s CPU |

## 6. Real Sentinel-1 input: what is required

Training data: Sen1Floods11 `S1Hand` chips exported from Google Earth Engine `COPERNICUS/S1_GRD`.
That GEE collection applies, per its documentation, orbit file, GRD border noise removal, thermal noise
removal, radiometric calibration to σ⁰ and terrain correction (orthorectification with SRTM 30 m/ASTER DEM),
then 10·log10. No speckle filter. *Re-verify these processing details against the GEE catalogue page and the
Sen1Floods11 paper (Bonafilia et al., 2020) before relying on them.*

| Requirement | Exp 2 expects | Operational note |
|---|---|---|
| Product | Sentinel-1 IW GRD (high resolution) | SLC/EW not supported |
| Bands / order | 2 bands: VV, VH (band descriptions checked if present) | VV+VH dual-pol is the standard IW mode over India |
| Units | σ⁰ backscatter in **dB** (10·log10 of linear σ⁰) | Linear input is rejected. Sentinel Hub `backCoeff=SIGMA0_ELLIPSOID` matches GEE most closely. **γ⁰ terrain-flattened (`GAMMA0_TERRAIN`) differs radiometrically and has not been tested.** |
| Processing | thermal-noise removed, calibrated, orthorectified | Sentinel Hub: `orthorectify=true`, DEM COPERNICUS_30 (GEE used SRTM 30); minor geometric/radiometric differences expected |
| Speckle filter | none | Do not apply one (training data unfiltered) |
| Pixel size / grid | ~10 m. Chips are EPSG:4326 at 8.983e-5° | Any CRS works for inference; field stats exact for EPSG:4326, or a same-CRS polygon (planar) otherwise. Request EPSG:4326 at 8.983e-5° to mirror training. |
| Resampling | bilinear/nearest to 10 m during export | Use bilinear for σ⁰ (in linear power before dB if possible); never resample the mask |
| Nodata | NaN (GDAL_NODATA nan) | Numeric GDAL_NODATA is converted to NaN; partial-swath edges become nodata in the outputs |
| Dates | event-level S1 date per chip | The operational acquisition timestamp must be carried from the catalogue (STAC/OData) into the summary; the GeoTIFF alone does not carry it |
| Clip ranges | VV [-30, 5], VH [-35, 0] dB | Warnings if > 2 % above max or > 20 % below min (validation chips max 0.7 % / 9.4 %) |

Known domain differences that may degrade accuracy: DEM and processor version; orbit direction and incidence
angle (not model inputs); the Indian monsoon and paddy cropping stages (not represented in Sen1Floods11's
India event, which is Assam/Brahmaputra 2016); wind-roughened water; flooded vegetation (VV/VH double bounce).
A paddy field with standing water at transplanting may correctly appear as surface water. That is not damage.

**Blocked:** no operational Sentinel-1 scene has been retrieved. The geospatial module (`geospatial-snehendu/`) and
`shared/` are empty scaffolds, so there is no existing retrieval code or agreed interface to inspect. A CDSE / Sentinel Hub account and credentials
are required (account/credential decision pending; see `proposals/PRODUCT_INTEGRATION_PROPOSAL.md`).
Do not claim operational inference works until one real scene has passed end to end.

## 7. Error analysis (Exp 2 seed 7, 86 validation chips, threshold 0.5)

Outputs: `outputs/inference_demo/error_analysis_valid.json`, `per_chip_valid.csv`, `visualizations/*.png`.

- FP 1,425,759 vs FN 339,209: the model over-predicts water (precision 0.570, recall 0.848).
- FP: 18 % within 2 px of a label edge, 7 % radar-dark (VV < −18 dB) land, **74 % other**. Median VV of FP
  pixels is −13.1 dB (TN −9.4, TP −19.4). Concentrated in Somalia (23 % of all FP), Paraguay (17 %), Pakistan (14 %), Spain (13 %).
  Visual inspection of the representative plots shows mostly patches with dark VH but moderate VV:
  dry, sparsely vegetated land (Somalia_167787, Somalia_12849), agricultural parcels with low cross-pol return
  (Sri-Lanka_101973), and land beside channels that appears wet or marshy (Pakistan_94095; interpretation only).
- FN: **63 % within 2 px of a label edge** (boundary/resolution ambiguity), 33 % radar-bright (VV > −15 dB)
  water: flooded vegetation, wind-roughened or narrow water (Ghana 24 % of FN, India 23 %). Narrow rivers
  drawn as 1–2 px lines in the labels are missed.
- Some FP are radar-dark areas the hand label marks as land (e.g. India_1018317 upper left). These may be label
  ambiguity (labels were drawn from optical imagery, acquired up to ~2 days apart), not necessarily model error.
- Relevance for AgroPilot: low-VH crop parcels being labelled as water is the most important failure mode for
  paddy areas. Field percentages should be read as "radar-dark surface consistent with water", with uncertainty.

> **2026-11-30:** field-level inference for arbitrary farm polygons (WGS84 polygon on UTM or EPSG:4326 grids, built-in LZW decoding, reliability flags) is documented in [FIELD_INFERENCE_CONTRACT.md](FIELD_INFERENCE_CONTRACT.md). Earlier statements here that the polygon must be in the raster CRS, or that LZW needs a DEFLATE copy, no longer apply.

## 8. Backend integration adapter (`ml_adapter.py`, added 2026-11-30)

```python
from ml_adapter import S1WaterSegmentationAdapter, S1InputMetadata
adapter = S1WaterSegmentationAdapter()          # loads checkpoints/exp2_seed7/unet_best.pt once
result = adapter.run(vv_tif, vh_tif, job_output_dir,
                     metadata=S1InputMetadata(backscatter="sigma0", units="dB", speckle_filtered=False,
                                              acquisition_date="...", acquisition_date_source="..."))
result["status"]   # COMPLETED | NO_VALID_DATA | FAILED (input problems never raise; error.code explains)
```

`metadata` may also be a plain dict with the same field names (e.g. `{"backscatter": "sigma0", "units": "dB",
"speckle_filtered": False}`). Unknown keys or wrong types give `FAILED` / `INVALID_METADATA`, not an exception.

```powershell
# separate single-band VV and VH GeoTIFFs (the operational case)
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/ml_adapter.py --vv <VV.tif> --vh <VH.tif> --output-dir <dir> `
    --backscatter sigma0 --units dB --speckle-filtered no --acquisition-date <ISO date> --acquisition-date-source "<catalogue>"
# demo: a 2-band Sen1Floods11 validation chip is first split into <dir>/inputs/{VV,VH}.tif
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/ml_adapter.py --s1-stack agents-devesh/ml/data/S1Hand/India_1018317_S1Hand.tif `
    --output-dir agents-devesh/ml/outputs/ml_adapter_demo/India_1018317 --backscatter sigma0 --units dB --speckle-filtered no `
    --acquisition-date 2016-08-12 --acquisition-date-source "Sen1Floods11_Metadata.geojson event-level s1_date (India event)"
```

**Outputs** (in the output directory):

| File | Content |
|---|---|
| `water_mask.tif` | uint8: 1 = water, 0 = not water, 255 = nodata |
| `probability.tif` | float32 water probability, NaN = nodata |
| `ml_result.json` | Always written, including on failure. Not written for `OUTPUT_EXISTS`, so the existing result is left intact. |

`ml_result.json` (schema `agropilot.ml.s1_water_segmentation/v1`, `result_type = ml_s1_surface_water_segmentation`) contains:
- **Model:** name, checkpoint path, SHA-256 and `checkpoint_id`, preprocessing, training domain.
- **Input:** VV/VH file details, georeference, `input_validation`, `acquisition` (date plus its source).
- **Results:**
  - `threshold`;
  - `prediction` (valid, water and nodata pixel counts, `water_percent_of_valid`);
  - `area` (valid and predicted-water area in ha, only when the CRS allows: exact ellipsoidal for EPSG:4326, planar for WGS84 UTM, otherwise `null`).
- **Outputs and caveats:** output paths, `warnings`, `scope`.

**Validation** (`error.code` on failure):

| Code | Meaning |
|---|---|
| `INPUT_NOT_FOUND` / `INPUT_UNREADABLE` | A file is missing, or is not a TIFF |
| `UNSUPPORTED_COMPRESSION` | The TIFF compression/predictor can't be decoded here. LZW (the Google Earth Engine cloud-optimised export default) and floating-point predictor need the optional `imagecodecs` package; a lossless DEFLATE/uncompressed copy also works |
| `INVALID_BAND_COUNT` | A file is not single-band |
| `BAND_MISMATCH` | The band description names the other polarisation (VV/VH swapped) |
| `INVALID_DTYPE` | Not floating point |
| `UNSUPPORTED_UNITS` | Declared linear, or the values look linear or implausible |
| `GRID_MISMATCH` | VV/VH sizes, CRS or transform differ, or only one is georeferenced |
| `UNSUPPORTED_GRID` | Rotated or warped grid |
| `INVALID_METADATA` | Bad units, backscatter or date value |
| `INVALID_THRESHOLD` | Threshold outside (0, 1) |
| `OUTPUT_EXISTS` | Results already in the output directory (no overwrite unless `overwrite=True`) |

`input_validation.within_validated_domain` is:
- `true` when everything matches training (σ⁰, dB, unfiltered, ~10 m pixels) and was declared;
- `false` for a known mismatch (e.g. γ⁰ RTC, speckle-filtered, pixel size outside 8–12.5 m). The prediction is still produced, with warnings.
- `null` when something was not declared.

**Not invented:**
- **Acquisition date:** comes only from the caller, or from an explicit `ACQUISITION_DATE[TIME]` or `ACQUISITION_START_TIME` item in the GeoTIFF's GDAL metadata. The TIFF `DateTime` tag (the file creation time) is ignored. If VV and VH carry conflicting dates, no date is reported.
- **CRS and transform:** copied from the inputs only.

**Separation:** this is the ML team's learned segmentation. It is deliberately not shaped like the shared evidence
`flood_analysis` block and does not replace or merge with the geospatial module's `s1_rtc_vv_threshold_change`
screening. Combining them needs an agreed contract.

**Known gap for integration:** the geospatial module currently reads Planetary Computer `sentinel-1-rtc`, which is
VV only, γ⁰, in linear units. This adapter needs VV *and* VH in dB, and it will flag γ⁰ as outside the validated domain.

Verified (2026-11-30, validation chips only):
- The adapter's counts and rasters are identical to `predict_s1` on India_1018317 (196,584 water / 262,144 valid).
- Area matches an independent equal-area sum.
- 18 adapter tests pass (`test_ml_adapter.py`), including an EPSG:32644 / 10 m / −9999 grid laid out like the GEE
  export (validation-chip pixel values, not real data), dict metadata and LZW detection; the full ML suite is 49/49.

**First real data (2026-11-30, Needamangalam chip, GEE `COPERNICUS/S1_GRD`, 2026-11-21 and 2026-11-09):** both
pairs pass all of `validate_s1_pair.py`'s rules (re-implemented read-only, because rasterio is blocked by Windows
Smart App Control on the dev machine) plus CSV/header/product-ID cross-checks. The files are **LZW-compressed**, so the
adapter stops with `UNSUPPORTED_COMPRESSION` until `imagecodecs` is installed in `.venv` or lossless DEFLATE copies
are supplied.

**Real-data inference (2026-11-30, option B: lossless DEFLATE copies).**
- Copies are in `C:\AgroPilot-data\Needamangalam\deflate_copies\`. They were made with tifffile + imagecodecs in a
  separate scratch venv; `.venv` is unchanged. Originals are untouched (SHA-256 identical before and after).
- Every copy is bit-identical in pixels to its original: the decoded-array SHA-256 matches across both environments.
  All georeferencing and GDAL tags (CRS, transform, band description, NoData −9999), dtype and 256×256 tiling are
  byte-identical too.
- Runs: Exp 2 seed 7 checkpoint, threshold 0.5, declared σ⁰ / dB / unfiltered. Outputs are in
  `outputs/real_s1/needamangalam_<YYYYMMDD>/`, plus `needamangalam_quicklook.png` and `needamangalam_diagnostics.json`.

| Acquisition (UTC) | Status | Valid px | Predicted water px | Water % of valid | Water ha / valid ha |
|---|---|---:|---:|---:|---:|
| 2026-11-09T00:31:51Z | COMPLETED | 65,536 | 18,036 | 27.52 % | 180.36 / 655.36 |
| 2026-11-21T00:31:50Z | COMPLETED | 65,536 | 10,762 | 16.42 % | 107.62 / 655.36 |

- **Warnings:** only the UTM planar-area note.
- **NoData:** the inputs have 0 NoData pixels. The mask has 255 and the probability raster has NaN exactly where the
  inputs are invalid, i.e. nowhere.
- **`within_validated_domain` is `true`:** this means only that the input format matches the training data (σ⁰ dB,
  unfiltered, 10 m). The model is **not** validated for Cauvery Delta paddy.
- **Interpretation limits (unvalidated, no ground truth):**
  - Predicted water has a median VV of about −12.5 dB. Only 4–8 % of it is below −18 dB, which is typical of open
    water. So most of it is moderately dark field parcels (possibly wet or puddled paddy, or smooth soil) rather than
    open water.
  - The model does flag 96–98 % of the VV < −18 dB pixels as water.
  - Results are threshold-sensitive: on 2026-11-21, water is 10.2 % at p≥0.6 and 33.9 % at p≥0.3. This is not used
    for tuning.
  - Agreement between the two dates is low (Jaccard 0.31).
- **Comparing the dates:** same platform (S1D), pass (DESCENDING), relative orbit (92), time of day, grid, model and
  threshold, so the acquisition geometry is comparable. The 27.5 % → 16.4 % drop is an experimental indication only,
  not a validated change in flooding or crop condition.
