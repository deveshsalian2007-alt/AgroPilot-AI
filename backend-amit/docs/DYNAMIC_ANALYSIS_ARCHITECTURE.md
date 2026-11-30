# Dynamic Field Analysis: Backend Architecture (PROPOSAL)

Owner: Member 1 (Amit), `backend-amit/`
Date: 2026-11-30
Status: **Proposal for team agreement.** Nothing in this document beyond section 1 is implemented.

The goal: a farmer draws any field polygon and picks a date range, and the system produces a satellite-based
crop-risk report automatically. It must not depend on one fixed, manually exported location.

---

## 1. Current state (verified on branch `backend_amit`, 2026-11-30)

| Area | State |
|---|---|
| API: health, analyze, status, results | Implemented and tested. Synchronous: the analysis runs inside `POST /api/analyze`. |
| Geospatial evidence | **Synthetic fixture only.** `GEOSPATIAL_MODE` other than `fixture` raises `NotImplementedError` and the job ends `FAILED/INTERNAL_ERROR` (now covered by a test). |
| Weather | Real Open-Meteo, last 7 days + 5-day forecast. Ignores `analysis_period`. |
| Agent | `run_agent_pipeline` called in-process, once for `en` and once for `ta`. |
| Storage | In-memory (default) or DynamoDB, one JSON blob per job. DynamoDB tested with a fake table only. |
| Packaging | `build_lambda.py` builds a 5.7 MB zip (backend + agents-devesh). Never deployed. |
| Real Sentinel-1 data | Manually exported GEE files for one field (Needamangalam, product `S1D_IW_GRDH_1SDV_20261121T003150_…` and `…20261109…`). They live in the geospatial worktree (`geospatial-snehendu/data/gee_s1/needamangalam/`, git-ignored). **They are not an automatic feed.** |
| S1 sigma0 pipeline | `feature/s1-sigma0` (not on main): `analyse_s1_field()` writes `result.json`. Needs VV/VH files supplied by hand. |
| ML water segmentation | `agents-devesh/ml/ml_adapter.py`. **Uncommitted** (only in Devesh's local clone). Needs PyTorch, tifffile and a 30 MB checkpoint. |

Phase-1 fixes done on this branch (uncommitted): `tests/` renamed `backend_tests/` (removes the import clash
with `agents-devesh/tests`); geometry pre-check now enforces the geospatial minimum area (0.05 ha),
rejects self-intersecting/self-touching/spiked rings and caps vertices at 1000; `field`/`date_range` accepted
as aliases of `geometry`/`analysis_period`; 41 new tests (51 total).

Follow-up fixes (2026-11-30, uncommitted):
- **Weather once per job:** the agent pipeline re-fetched Open-Meteo once per language when weather was
  `UNAVAILABLE` and the evidence had `field_location` (which the real engine adds). Measured: 3 fetches per job.
  The backend now leaves `field_location` out of the agent's copy (`services/agent_service.py`). Measured: 1 fetch.
  The stored evidence keeps it. Test: `backend_tests/test_weather_once.py`.
- **Lambda packaging:** `build_lambda.py` used to copy all of `agents-devesh/`. In a clone like Devesh's that is
  8.4 GB (`ml/.venv`, `ml/data`, checkpoints, wheelhouse) plus `.env` files (reproduced on a mock tree).
  It now copies an allowlist only, denies venvs/data/checkpoints/rasters/secrets everywhere, re-checks the
  build folder, and enforces the 50 MB / 250 MB Lambda limits. Real build: 3.5 MB zip.
  Test: `backend_tests/test_build_lambda.py`.
- **P1, analysis-period validation:** `models/requests.py` mirrors the engine's `_validate_period`:
  - `YYYY-MM-DD` strings only (lax parsing used to accept `0` as 1970-01-01);
  - real calendar dates;
  - start ≤ end, start ≥ 2017-03-28, end ≤ today (UTC, as the engine sees it);
  - `(end - start).days` ≤ 400.

  Failures return 422 `INVALID_REQUEST` with readable details, and no job is created. Stricter than the engine in one way:
  the engine moves a future end date back to today, while the API rejects it. Test: `backend_tests/test_analysis_period.py`.

Result-section and async-job design: see `RESULT_AND_JOB_CONTRACT.md`.

---

## 2. Target workflow

```
Frontend                API Lambda (zip)              SQS            Worker (container image)
   |  POST /api/analyze      |                          |                     |
   |------------------------>| 1 validate body+polygon  |                     |
   |                         | 2 create job QUEUED (DDB)|                     |
   |                         | 3 send {job_id} -------->|                     |
   |<-- 202 {job_id,QUEUED} -|                          |---- job_id -------->|
   |                         |                          |      4 discover imagery (S2 STAC, S1 provider)
   |  GET /api/analyze/{id}  |                          |      5 S2 NDVI + RTC gamma0 screening (analyse_field)
   |  (every 2.5 s)          |<-------- stage updates (DDB) ---| 6 S1 sigma0 retrieval -> ML adapter -> analyse_s1_field
   |<-- {status, stage} -----|                          |      7 weather (once, for the analysis period)
   |                         |                          |      8 agent report en + ta
   |  GET /api/results/{id}  |                          |      9 upload JSON/maps to S3, final status
   |<-- result + map URLs ---| presign S3 URLs          |                     |
```

### Stages (each one recorded in the job with start/end time and outcome)

| # | Stage | Fails the job? | When it cannot run |
|---|---|---|---|
| 1 | `VALIDATING` | Yes (422 before job exists) | n/a |
| 2 | `QUEUED` | n/a | n/a |
| 3 | `DISCOVERING_IMAGERY` | No | catalogue error recorded as a limitation |
| 4 | `OPTICAL_ANALYSIS` (S2 NDVI, `analyse_field`) | No | `imagery_quality.status = UNAVAILABLE`, NDVI `[]` |
| 5 | `RADAR_SCREENING` (existing RTC gamma0, inside `analyse_field`) | No | `flood_analysis.status = NOT_ANALYSED` |
| 6 | `S1_SIGMA0_RETRIEVAL` | No | `water_analysis.s1_sigma0.status = NOT_AVAILABLE` + reason |
| 7 | `ML_INFERENCE` | No | `ml_segmentation.status = NOT_RUN` + reason (incompatible input, model error) |
| 8 | `S1_FIELD_STATISTICS` (`analyse_s1_field`) | No | as 6 |
| 9 | `WEATHER` | No | `weather.status = UNAVAILABLE` |
| 10 | `REPORT_GENERATION` (agent en + ta) | Yes, if the agent returns `FAILED` (invalid evidence) | n/a |
| 11 | `STORING` | Yes | job `FAILED/STORAGE_ERROR` |

Final status: `COMPLETED` (all evidence usable), `PARTIAL` (report produced but at least one evidence source
unavailable or the agent returned `PARTIAL`), `FAILED` (invalid evidence, crash, or storage failure).
A missing satellite scene never fails the job. Missing values stay `null`.

### Worker mechanics
- **Trigger:** SQS standard queue, batch size 1, visibility timeout > worker timeout, DLQ after 2 receives.
  The DLQ handler marks the job `FAILED/WORKER_TIMEOUT`.
- **Idempotency:** the worker claims the job with a DynamoDB conditional update (`status = QUEUED`, then
  `PROCESSING`). A duplicate SQS delivery finds the job already claimed and exits.
- **Runtime:** container-image Lambda (Python 3.13, up to 15 min, 10 GB image limit). It includes rasterio,
  shapely, numpy, Pillow, torch-cpu, tifffile and the checkpoint baked in with its SHA-256 checked at start-up.
  The model loads once per container. **The real `analyse_field` runtime has never been measured on live data.**
  If it exceeds about 10 min for long periods, move the worker to ECS Fargate (same image) or cap the period.
- **Scratch space:** `/tmp/jobs/{job_id}/` (configure ephemeral storage, e.g. 2 GB). Uploaded to S3 and then deleted.
- **API Lambda** stays the small zip (FastAPI + Mangum + agents-devesh not needed there once async).
- **Compatibility switch:** `JOB_MODE=sync` (today's behaviour, default until the frontend is confirmed) or
  `async`. In `sync` mode `POST` keeps returning `200` with the final status.

---

## 3. Satellite data retrieval: options

Requirement for the ML model (from `agents-devesh/ml/INFERENCE.md`): Sentinel-1 IW GRD, **VV + VH, sigma0, dB,
no speckle filter, ~10 m**, trained on Sen1Floods11 chips from GEE `COPERNICUS/S1_GRD`.

| | Google Earth Engine (service account) | Microsoft Planetary Computer STAC | Copernicus Data Space Ecosystem (Sentinel Hub Process API) |
|---|---|---|---|
| S1 product available | `COPERNICUS/S1_GRD`: sigma0 dB, thermal noise removed, terrain corrected | `sentinel-1-rtc`: **gamma0 terrain-flattened, linear**; `sentinel-1-grd`: uncalibrated L1 GRD | Sentinel-1 GRD processed on request: `backCoeff=SIGMA0_ELLIPSOID`, orthorectified, dB in the evalscript |
| Matches ML training domain | **Exact** (same collection as Sen1Floods11) | **No.** RTC gamma0 differs radiometrically (untested); GRD needs SNAP-style calibration/terrain correction ourselves | **Close but not identical** (different DEM/processor); needs a side-by-side check on Needamangalam |
| Matches existing code | Snehendu's `export_s1_vv_vh.js` + `analyse_s1_field` metadata fields | Existing gamma0 screening (`sentinel1.py`) | None yet |
| Automation | Python `earthengine-api`; `computePixels` / `getDownloadURL` return a small chip synchronously (no Drive export) | Anonymous STAC + SAS token; download COGs | OAuth client-credentials, one HTTP call returns a clipped GeoTIFF |
| Credentials | GCP service account. Prefer **Workload Identity Federation from AWS** (no key file). Otherwise key JSON in AWS Secrets Manager | None | OAuth client id/secret in AWS Secrets Manager |
| Cost / quota | Noncommercial quota tiers since 2026 (Community default; quota per Cloud project, compute slows when exhausted). **Commercial use needs a paid plan.** | Free, no SLA | Free tier listed as 10,000 processing units/month and 300 PU/min (re-check before relying on it); small chips cost few PU |
| Reliability risk | Google project registration/verification; quota slowdowns | Open GitHub issues in 2026 about missing S1 items and stalled ingest | ESA-operated; monthly quota |
| S2 for NDVI | Available, but the module already uses Element84 Earth Search (free, works) | n/a | Available |

### Recommendation (needs team decision, see section 7)
1. **S2 NDVI:** keep the implemented Earth Search STAC path (`analyse_field`). No change.
2. **Existing RTC gamma0 screening:** keep as it is in `evidence.flood_analysis`. **Do not mix** it with sigma0.
3. **S1 sigma0 for ML:** **Earth Engine via service account** as primary, because it is the only source that
   matches the model's training data. Use Workload Identity Federation so no key file exists.
   Conditions: (a) the team confirms the project qualifies as noncommercial (or budgets a commercial plan);
   (b) Snehendu ports the JS export to a Python function (section 5.2).
4. **CDSE Sentinel Hub** as the second provider, enabled only after a documented side-by-side comparison
   (same Needamangalam dates, GEE vs CDSE, per-pixel dB differences and ML mask agreement).
5. **Planetary Computer GRD/RTC** is not suitable as ML input without our own SAR processing chain.

### Data labelling (applies to every source)
Each S1 result carries:
- `data_provenance`: `REAL` (product ID matches `^S1[A-D]_` and was returned by a provider API), `SYNTHETIC`, or `UNVERIFIED`;
- `retrieval_method`: `AUTOMATED_API` or `MANUAL_EXPORT`;
- `provider` and `product_id`.

The manually exported Needamangalam files are `REAL` data with `retrieval_method = MANUAL_EXPORT`.
They may be used for a demo of that one field only, never presented as automatic retrieval.

---

## 4. API (proposed, additive to v1)

### 4.1 `POST /api/analyze`
```json
{
  "field_id": "farmer_field_42",
  "crop": "paddy",
  "language": "ta",
  "geometry": {"type": "Polygon", "coordinates": [[[79.42, 10.78], [79.4215, 10.78], [79.4215, 10.7813], [79.42, 10.7813], [79.42, 10.78]]]},
  "analysis_period": {"start": "2026-09-01", "end": "2026-11-30"}
}
```
- `field` is accepted for `geometry`, and `date_range` for `analysis_period` (implemented). Sending both names is a 422.
- Polygon rules (implemented): a single outer ring, closed, `[lon, lat]`, not self-intersecting, ≤ 1000 points, 0.05–500 ha.
  The geospatial engine (shapely + UTM area) stays authoritative. The pre-check's area is within 0.44 % of the exact
  ellipsoidal area (2,000 random polygons, 8–35° N).
- **To agree:** the default period when it is omitted (proposal: the last 90 days); the maximum period (engine: 400 days);
  start ≥ 2017-03-28 (Sentinel-2 L2A); whether to restrict to an India bounding box.
- Response: `sync` mode `200 {job_id, status, message}` (today); `async` mode `202 {job_id, status: "QUEUED"}`.

### 4.2 `GET /api/analyze/{job_id}`
```json
{"job_id": "job-20261130-1a2b3c4d", "status": "PROCESSING", "stage": "S1_SIGMA0_RETRIEVAL",
 "updated_at": "2026-11-30T06:01:12Z",
 "stages": [{"name": "OPTICAL_ANALYSIS", "outcome": "DONE", "finished_at": "2026-11-30T06:00:58Z"},
            {"name": "S1_SIGMA0_RETRIEVAL", "outcome": "RUNNING", "started_at": "2026-11-30T06:00:59Z"}]}
```
`job_id` and `status` are unchanged. `stage`, `updated_at` and `stages` are new.

### 4.3 `GET /api/results/{job_id}`
All current keys stay (`job_id, job_status, field_id, crop, language, created_at, completed_at, evidence,
agent_results, outputs, error`). Proposed additions:
```json
{
  "status": "PARTIAL",
  "report": "<agent_results[language].report>",
  "sources": ["S2B_MSIL2A_…", "S1D_IW_GRDH_…", "open-meteo"],
  "weather": "<evidence.weather>",
  "details": "<geospatial analyse_field details: field, period, sentinel2 timeline, vegetation, flood, api_summary>",
  "water_analysis": {
    "s1_sigma0": {
      "status": "COMPLETED | PARTIAL | NOT_AVAILABLE | FAILED",
      "reason": null,
      "provider": "google-earth-engine",
      "retrieval_method": "AUTOMATED_API",
      "data_provenance": "REAL",
      "acquisition": {"product_id": "…", "acquisition_start": "…", "orbit_pass": "DESCENDING", "relative_orbit": 92},
      "data_quality": {"valid_observed_area_ha": null, "nodata_percentage": null, "sufficient_for_assessment": null},
      "threshold_sigma0_vv": {"status": "…", "water_area_ha": null, "water_percentage_of_valid_area": null},
      "ml_segmentation": {"status": "COMPLETED | NOT_RUN | NO_VALID_DATA | FAILED", "water_area_ha": null,
                          "water_percentage_of_valid_area": null, "checkpoint_id": "…",
                          "within_validated_domain": true, "warnings": []},
      "temporal_comparison": {"status": "COMPARED | INSUFFICIENT_DATA", "direction": null, "reasons": []},
      "interpretation_note": "Detected surface water is an observation … not confirmed flooding or crop damage …",
      "warnings": []
    }
  },
  "maps": [
    {"id": "ndvi_latest", "kind": "ndvi", "date": "2026-11-18", "url": "https://<presigned>", "expires_at": "…",
     "bounds": [[10.7797, 79.4197], [10.7816, 79.4218]], "legend": {}},
    {"id": "water_ml", "kind": "s1_water_ml", "date": "2026-11-21", "url": "…", "bounds": [], "legend": {}}
  ],
  "data_labels": {"overall": "REAL | SYNTHETIC | UNVERIFIED | MIXED"}
}
```
`water_analysis` is kept **outside** the agent evidence until the S1-to-evidence conversion is agreed (section 5.4).
The numbers are copied from `result.json` and `ml_result.json` as-is; the backend computes none of them.

---

## 5. Module integration contract (worker calls, in-process Python)

### 5.1 Optical + gamma0 screening (exists on main, Snehendu)
`agropilot_geo.analyse_field(geometry, start, end, job_id, crop, language, output_dir)` returns `GeoAnalysisResult(evidence, details)`.
`RequestError`/`GeometryError` mean the job fails with `INVALID_REQUEST`/`INVALID_POLYGON`. Data outages never raise.

### 5.2 S1 sigma0 retrieval (missing, proposed owner: Snehendu)
```python
fetch_s1_sigma0_pair(geometry: dict, start: date, end: date, out_dir: Path, provider: str = "gee") -> S1Retrieval
# S1Retrieval.status: FOUND | NOT_FOUND | PROVIDER_ERROR
# .latest / .previous: {"vv": path, "vh": path, "metadata": path}   (previous may be None)
# metadata.json fields = the GEE CSV columns used today: product_id, acquisition_start, platform,
#   instrument_mode, polarisations, orbit_pass, relative_orbit, backscatter, units, speckle_filter,
#   crs, crs_transform, nodata, source, gee_preprocessing  + provider, retrieval_method
```
Same selection rules as `export_s1_vv_vh.js`: newest full-cover IW scene; previous = same pass and relative orbit, ≥ 11 days earlier.
The grid is a UTM chip around the field (not the fixed 256 px Needamangalam chip) and must cover the whole polygon.

### 5.3 ML inference (exists locally, uncommitted, Devesh)
`S1WaterSegmentationAdapter().run(vv, vh, out_dir, metadata=S1InputMetadata(backscatter="sigma0", units="dB", speckle_filtered=False, acquisition_date=…, acquisition_date_source=…))`
is called only when retrieval is `FOUND` and `validate_s1_pair` passes. Statuses: `COMPLETED | NO_VALID_DATA | FAILED`.
It never raises for input problems.

### 5.4 S1 field statistics (on `feature/s1-sigma0`, Snehendu)
`analyse_s1_field(vv=…, vh=…, field_geometry=…, field_id=…, out_dir=…, metadata=…, ml_mask=…, ml_probability=…, ml_result=…, prev_vv=…, prev_vh=…, prev_metadata=…)` writes `result.json`.

**S1 to agent evidence: three options, none implemented.**
- **A (recommended now):** keep sigma0/ML out of the agent evidence; the frontend shows `water_analysis` with its own caveats. Zero risk of mixing.
- **B:** map sigma0 into `flood_analysis`, replacing gamma0 when available. Needs agreed thresholds from `water_percentage_of_valid_area` to `LOW/MODERATE/HIGH`, and the agent must state which method was used.
- **C (target):** add a new evidence block `surface_water` (Devesh's proposal §7.3), validated and reported by the agent separately from `flood_analysis`.

### 5.5 Weather
Exactly one fetch per job. **Implemented for the current synchronous flow:** the backend fetches once and the agent's
fallback can no longer trigger (see section 1). **Still open:** the backend fetch uses the last 7 days + 5-day forecast,
not `analysis_period`. Changing the window changes what "rainfall" means in the report, so it needs Devesh's agreement.
Proposal: the worker calls `fetch_open_meteo_weather(lat, lon, start_date, end_date)` once for the
analysis period and puts the result in the evidence, so the agent's built-in fetch (which triggers only when weather is
`UNAVAILABLE` and `field_location` is present) does not run twice (once per language).

---

## 6. Storage

| What | Where | Notes |
|---|---|---|
| Job record (status, stage, stages, field_id, timestamps, error, S3 keys, `ttl`) | DynamoDB `agropilot-jobs`, PK `job_id` | Keep under ~10 KB (400 KB item limit). `status` is a reserved word in expressions; use `#s`. TTL e.g. 90 days. Later GSI `field_id + created_at` for history. |
| request, evidence, details, agent en/ta, S1 `result.json`, `ml_result.json` | S3 `jobs/{job_id}/json/…` | Results endpoint reads and merges; or one `result.json` bundle |
| Map PNGs (+ bounds in JSON) | S3 `jobs/{job_id}/maps/…` | Presigned GET (15–60 min) generated on each results call |
| GeoTIFFs: VV/VH copies, water masks, probability | S3 `jobs/{job_id}/rasters/…` | COG; lifecycle delete after 30 days |
| Provider downloads cache | S3 `cache/s1/{product_id}/{grid_hash}/` | Avoids re-fetching the same scene for the same chip |

Bucket: block public access, SSE (S3 or KMS), CORS only for the frontend origin, no secrets in objects.
Credentials (GEE, CDSE) go in AWS Secrets Manager, read by the worker's IAM role. Never in the repo or frontend.

---

## 7. Decisions required

**Mehul (frontend)**
1. Commit `frontend-mehul/src` and `docs/integration/FRONTEND_INTEGRATION.md`; they are not in the repo, so the
   backend cannot verify field names against `src/api/adapter.ts`.
2. Request style: `contract` (`field`/`date_range`) or `blueprint` (`geometry`/`analysis_period`). Both now work; pick one for the contract.
3. Results: confirm the additive keys in 4.3 (`status`, `report`, `details`, `weather`, `water_analysis`, `maps[]` with presigned `url` + `bounds`).
4. Statuses: confirm the frontend treats `PARTIAL` as done (README says yes) before the backend stops mapping agent `PARTIAL` to `COMPLETED`.
5. Async: confirm `202` + polling with `stage` values from section 2.
6. How sigma0 water and ML water are displayed separately from the gamma0 flood flag.

**Snehendu (geospatial)**
1. Merge `feature/s1-sigma0` and `feature/vegetation-status` to main through PRs.
2. Own `fetch_s1_sigma0_pair` (5.2): a Python port of `export_s1_vv_vh.js` for any polygon, plus provider choice.
3. Confirm the `result.json` field names in 4.3 are stable (your doc says they need Amit's agreement: agreed in principle, pending this review).
4. Measured `analyse_field` runtime for 30, 90 and 400-day periods on live catalogues (decides Lambda vs Fargate).
5. S1-to-evidence option A, B or C (with Devesh).

**Devesh (agents/ML)**
1. Commit the ML adapter (`ml_adapter.py`, `inference.py`, `geotiff_io.py`, `field_stats.py`, `unet.py`, `dataset.py`) and add a pinned requirements file (torch CPU build, tifffile, numpy).
2. Checkpoint distribution: S3 artefact with SHA-256 (proposed) rather than git.
3. Weather: confirm the backend fetches once (5.5) and the agent's fetch stays a fallback.
4. S1-to-evidence option A, B or C; if C, add `surface_water` to the evidence schema and validator.
5. Whether `production_mode=True` will be on in deployment (it rejects synthetic data, so fixture mode then always fails; tested).

**Team / Amit**
1. Earth Engine: noncommercial eligibility vs commercial plan; Cloud project owner; Workload Identity Federation from AWS.
2. CDSE account as the second provider, and who runs the GEE-vs-CDSE comparison.
3. AWS: region (ap-south-1 assumed), budget alarms, and approval before any deployment.

---

## 8. Backend implementation order (after decisions; nothing deployed without approval)
1. Merge `origin/main` into `backend_amit` (conflict-free per `git merge-tree`), run all suites and the secret scan.
2. Job record with `stage`/`stages`/`updated_at` + status endpoint fields (additive). Store abstraction gains `update_stage`.
3. `GEOSPATIAL_MODE=live`: call `analyse_field`; map engine errors; store `details`. Tests with the engine's synthetic sources.
4. `JOB_MODE=async`: SQS enqueue + worker entry point (`worker.py`), conditional claim, DLQ handler. Tested locally with a fake queue.
5. S3 result/map storage + presigned URLs; DynamoDB record slimmed to pointers.
6. S1 sigma0 + ML stages behind `S1_SIGMA0_ENABLED`, once 5.2 and 5.3 exist on main.
7. Container image build for the worker; IaC in `infrastructure-amit/` (proposal only until approved).
