# Real Data Audit, Production Safeguards & ML Dataset Feasibility

Last updated: 2026-11-27  
Scope: `agents-devesh/` and ML preparation for AgroPilot AI

---

## 1. Phase 1 — Data Usage Audit (`agents-devesh/`)

| Category | Exact Location | Purpose | Can Reach Production Reports? |
|---|---|---|---|
| **1. Synthetic Test Fixtures** | `agents-devesh/tests/synthetic_fixtures.py` (`SYNTHETIC_INTEGRATION_EVIDENCE`), `tests/test_agent_pipeline.py`, `tests/test_weather_tool.py`, `tests/smoke_test.py` (CLI default only) | Offline unit tests, fallback verification, and schema smoke checks | **No** in production code (`schemas/`, `tools/`, `reporter/`, `orchestrator/` never import `tests/`). Protected by `production_mode=True` safeguard. |
| **2. Real External Weather Data** | `agents-devesh/tools/weather_tool.py` (`fetch_open_meteo_weather`), `tests/test_live_weather_pipeline.py` (manual live test) | Queries Open-Meteo Archive & Forecast APIs for historical observations and upcoming forecasts | **Yes** (verified live for Vellore `12.9165, 79.1325`). Returns `UNAVAILABLE` / `PARTIAL` on API errors without fabricating numbers. |
| **3. Real Satellite / Geospatial Data** | None yet in `agents-devesh/` or `geospatial-snehendu/` (`geospatial-snehendu/` is empty scaffold) | `agents-devesh/` only validates and consumes satellite evidence supplied in `run_agent_pipeline(payload)` | N/A until Member 2 implements `geospatial-snehendu/`. |
| **4. ML / LLM Model Predictions** | `agents-devesh/reporter/llm_provider.py` (`BedrockLLMProvider` placeholder only) | Optional LLM narrative layer; currently raises `LLMUnavailableError` so deterministic templates run | **No** model predictions are active; all reports are deterministic and evidence-grounded. |

---

## 2. Phase 2 — Production Data Safeguards Implemented

1. **Strict `production_mode=True` Gate** (`tools/input_validator.py`, `orchestrator/pipeline.py`):
   - `detect_synthetic_markers()` checks `job_id`, `provenance.processing_version`, `provenance.sources`, `weather.provider`, and `ndvi.observations[*].source_id` for `synthetic`, `mock`, or `fixture`.
   - When `production_mode=True`:
     - Any synthetic marker fails validation (`status="FAILED"`).
     - Any measured numeric value with empty `provenance.sources` fails validation.
2. **Explicit Synthetic Labelling in Demo/Test Mode** (`production_mode=False`):
   - Adds `"Synthetic/test data detected — not real field observations."` to both `validation_warnings` and `report.limitations` so test fixtures can never be mistaken for real field observations.
3. **Missing Data & Provenance Integrity**:
   - Missing values stay `None` (`null`), never `0`.
   - Incomplete/cloudy/stale/unavailable imagery produces `LOW` or `INSUFFICIENT` confidence and `PARTIAL` status where appropriate.

---

## 3. Phase 3 — ML Dataset Feasibility Assessment

### A. Crop Stress Detection

| Candidate Dataset / Platform | Modalities & Labels | Suitability for Small Indian Farms | Feasibility & Caveats |
|---|---|---|---|
| **Microsoft Planetary Computer / Google Earth Engine (Sentinel-2 L2A)** | 10–20 m multispectral bands (B4, B8, Red-Edge), QA60/SCL cloud masks; custom NDVI/NDWI/NDRE time-series | **High** — covers India globally at 10 m resolution (smallholder plots) | **Best for custom regional data**, but requires field-level ground-truth stress labels (from local agronomy/extension or crop-cutting surveys). |
| **AI4Copernicus / Zenodo Spatiotemporal Sentinel-2 NDVI Datasets** | Sentinel-2 NDVI time-series and phenology extractions | **Medium** — good for NDVI anomaly / forecasting baselines (e.g., LSTM/temporal baseline) | Often trained on European/North American parcels; domain shift to Indian Kharif/Rabi cropping calendars must be validated. |
| **Mendeley Sentinel-1 SAR + Sentinel-2 NDVI Chips (512x512)** | Co-registered S1 SAR + S2 NDVI GeoTIFF chips | **Medium** — useful for cloud-gap filling (SAR when S2 is cloudy during monsoon) | Requires verification of crop-stress label granularity and regional representativeness. |
| **Kaggle Crop Health & Environmental Stress Datasets** | Tabular multispectral + weather/soil/NDVI features with stress labels | **Low–Medium** — quick prototyping for tabular classifiers | Often lacks spatial coordinates, provenance, or Indian smallholder validation; do not treat as production ground truth without provenance audit. |

**Recommendation for AgroPilot AI**: Start with **deterministic NDVI anomaly baselines** (using Sentinel-2 L2A via Planetary Computer/GEE + Open-Meteo weather context) before training a custom stress classifier, and collect verified local ground-truth labels for Tamil Nadu / Indian target districts before claiming ML stress classification.

### B. Flood / Water Inundation Detection

| Candidate Dataset | Modalities & Labels | Suitability for Small Indian Farms | Feasibility & Caveats |
|---|---|---|---|
| **Sen1Floods11** (Cloud to Street; GCS `gs://sen1floods11` / GitHub) | **Sentinel-1** (VV, VH backscatter in dB) + **Sentinel-2** (13 bands), 4,831 chips (512x512 @ 10 m) across 11 global flood events; hand-labeled water masks (`1` water, `0` non-water, `-1` invalid) + weak labels | **High** — Sentinel-1 penetrates monsoon cloud cover when optical Sentinel-2 is unusable | **Top public benchmark** (~14 GB). **Key agricultural caveat**: Paddy rice fields are intentionally flooded during early growth stages, so surface water detection ≠ crop damage. Model output must be framed as *surface-water screening* combined with crop calendar/weather, not automatic flood-damage confirmation. |

**Recommendation for AgroPilot AI**: Use **Sen1Floods11** to train/benchmark a lightweight Sentinel-1 VV/VH water-screening model (or calibrate VV backscatter thresholds) in `geospatial-snehendu/`, and keep `agents-devesh/` framing flood output strictly as surface-water screening with explicit paddy-field caveats.

---

## 4. Sen1Floods11 Access Checkpoint (2026-11-28)

- The authoritative source is Cloud to Street's public `gs://sen1floods11/v1.1` bucket, not a third-party mirror.
- Official `flood_handlabeled` manifests were retrieved and validated without downloading imagery: 252 train, 89 validation, and 90 test pairs (431 total). They are saved under `agents-devesh/ml/data/splits/`.
- The official documentation describes 446 hand-labelled chips in the source folders; the benchmark manifests intentionally select 431 of those pairs. Training must use the manifests rather than an independently assembled filename list.
- `agents-devesh/ml/download_dataset.py` defaults to manifest-only access and requires an explicit `--download` for GeoTIFF files. No Sentinel imagery has been downloaded in this checkpoint.
- Local free storage was measured at 170,856,984,576 bytes (~159 GiB), which is adequate for the documented ~14 GB complete bucket. Full download remains intentionally deferred.
- Runtime verification is blocked: the active interpreter is Python 3.14.7, the Python launcher reports no Python 3.13 installation, and `torch`, `torchvision`, `numpy`, `tifffile`, and `matplotlib` are absent from that interpreter. `nvidia-smi` detects a 6 GB NVIDIA GeForce RTX 4050 Laptop GPU (driver 592.82; CUDA 13.1), but PyTorch CUDA has not yet been tested.

---

## 5. Sentinel-2 Availability & S1/S2 Pairing Audit (2026-11-29)

Method: official GCS listing + downloads, then `agents-devesh/ml/validate_s2_pipeline.py --stats` over every manifest chip. Outputs: `agents-devesh/ml/outputs/s2_audit/{paired_manifest.csv,audit_summary.json}`.

- **Availability**: `gs://sen1floods11/v1.1/data/flood_events/HandLabeled/S2Hand/` has 446 files; all **431/431** official split chips have one. Downloaded only those 431 (~939 MB, 0 failures) plus `Sen1Floods11_Metadata.geojson`. The split CSVs were re-fetched and are byte-identical to the previous copies.
- **Format**: Sentinel-2 **L1C** TOA reflectance × 10000, `int16`, `(13, 512, 512)`, band order `B1–B8, B8A, B9–B12` (verified in all files via GDAL band descriptions). `GDAL_NODATA = 0`. **No QA60/SCL cloud band.**
- **Alignment**: S1, S2 and LabelHand share an identical grid (EPSG:4326, 8.983e-5° ≈ 10 m, same origin, 512×512) for **431/431** chips; no resampling is needed.
- **Dates/provenance**: event-level S1/S2 dates from the official metadata; S2 − S1 offsets: Bolivia/India/Pakistan/Paraguay/USA 0 d, Ghana/Spain +1 d, Cambodia(Mekong)/Nigeria −1 d, Somalia/Sri-Lanka −2 d. `Mekong` chips map to the `Cambodia` event — verified because all chip footprints lie inside their event polygon bbox. Per-chip STAC items (`v1.1/catalog/...`) carry only one datetime and the S1 asset, so event metadata is used for S2 dates.
- **Nodata**: 23 chips contain S2 swath-edge nodata; `test/Paraguay_34417` is 100% S2 nodata.
- **Clouds**: heuristic cloud-suspect mask `B2 ≥ 0.20 OR B10 ≥ 0.02` (TOA). Label `-1` was used only as a calibration proxy: B2 ≥ 0.20 flags ~64% of label-nodata vs ~6.6% of labelled pixels. B10 does not separate label classes overall; at ≥ 0.02 it is ~0% on labelled pixels for every event except Paraguay, which has a real cirrus layer (B10 median 0.036–0.118 on flagged chips). **12 Paraguay chips are 100% cloud-suspect** (7 train, 3 valid, 2 test) yet fully hand-labelled — their S2 is treated as invalid, S1 is still used.
- **Usable pairs** (chips with labelled pixels that also have *any* valid S2 on labelled pixels): train 244/251, valid 83/86, test 86/89; ≥ 50% valid: 236/81/81. Mean S2-valid fraction of labelled pixels by event ranges from 0.705 (Pakistan) to 0.984 (USA).
- **NDVI** (TOA): finite range −0.597 … 0.886 across all chips, all within [−1, 1].
- **Split leakage**: the multimodal dataset reuses the official CSVs and the exact S1 chip lists; S2 normalisation constants were fitted on the train split only.
- **Limitations**: TOA (not L2A) NDVI; heuristic cloud mask without shadow detection; ≤ 2-day S1/S2 offset; hand labels were made with optical imagery, so optical inputs may look more helpful on this benchmark than under real monsoon cloud.

### 5.1 Exp 3 data note (2026-11-29)

- S2-invalid labelled pixels: train 4,740,029 / 57,303,412 (8.3%), valid 1,544,478 / 20,294,734 (7.6%). In validation, 51% of S2-invalid pixels come from 3 cirrus-covered Paraguay chips and most of the rest from Pakistan chips, so S2-invalid metrics describe essentially two events.
- Exp 3 is worse than S1-only on those pixels (IoU 0.3764 vs 0.4702). Any production use of optical inputs must handle cloudy observations explicitly (routing or S1 fallback), and Indian monsoon conditions are not represented by this benchmark.
