# Result Sections and Async Job Contract (PROPOSAL)

Owner: Member 1 (Amit), `backend-amit/`
Date: 2026-11-30
Status: **Design for review. Not implemented.** Needs agreement from Mehul (frontend), Snehendu (geospatial) and Devesh (agents/ML).
Companion to `DYNAMIC_ANALYSIS_ARCHITECTURE.md`.

Every field name below is taken from code that exists today:
- `analyse_field()` on main: `geospatial-snehendu/agropilot_geo/engine.py`, `sentinel1.py::FloodResult.summary`.
- `analyse_s1_field()` on `feature/s1-sigma0`: `s1_field_pipeline.py`, `water_stats.py::field_statistics`.
- `ml_adapter.py` (Devesh, uncommitted): `ml_result.json`, schema `agropilot.ml.s1_water_segmentation/v1`.

No values are invented. Missing data stays `null` or `NOT_AVAILABLE`, never 0.

---

## 1. Dynamic field processing: what changes where

| Step | Today | Change | Owner | Interface |
|---|---|---|---|---|
| 1 Submit polygon | `POST /api/analyze` | none | n/a | `field`/`geometry`, `date_range`/`analysis_period` (both accepted) |
| 2 Validate | geometry + **period (P1, done)** in `models/requests.py`, `services/geometry_service.py` | default period when omitted (decision) | Amit | 422 `INVALID_REQUEST` / `INVALID_POLYGON` |
| 3 Create request | `job_service.run_analysis` (sync) | split into `create_job()` (API) + `process_job(job_id)` (worker) | Amit | section 3 |
| 4 Retrieve imagery | fixture | `services/geospatial_service.py` (new) imports `agropilot_geo` the same way `agent_service` imports agents-devesh | Amit (calls), Snehendu (engine) | `analyse_field(geometry, start, end, job_id, crop, language, output_dir)` returns `GeoAnalysisResult(evidence, details)` |
| 5 Sentinel-2 vegetation | fixture | from `evidence.ndvi` + `details.sentinel2/vegetation/maps` | Snehendu | exists on main |
| 6 S1 sigma0 VV/VH | **manual GEE export only** | `fetch_s1_sigma0_pair(...)`: **missing** | Snehendu | proposal in architecture doc §5.2 |
| 7 ML water | not called | `services/ml_service.py` (new, worker image only): load adapter once per container | Amit (calls), Devesh (adapter) | `S1WaterSegmentationAdapter().run(vv, vh, out_dir, metadata=S1InputMetadata(...))`; **uncommitted** |
| 7b Field statistics | not called | `services/s1_water_service.py` (new) calls `analyse_s1_field(..., ml_mask, ml_probability, ml_result, prev_*)` | Snehendu | on `feature/s1-sigma0` |
| 8 Combine + weather | `evidence_service` (weather once, fixed) | `services/result_builder.py` (new, pure function) builds the sections in §2 | Amit | §2 |
| 9 Report to frontend | `routes/api.py` results | additive keys (§2) + status fields (§3.3) | Amit + Mehul | §2, §3 |

Other backend changes:
- **`database/job_store.py`:** add `create`, `claim`, `update_stage` and `finish` with conditional writes (§3.4).
- **`database/blob_store.py` (new):** S3 or local-folder storage for JSON, maps and GeoTIFFs.
- **`handler.py`:** add `worker_handler(event, context)` for SQS.
- **`build_lambda.py`:** stays the API zip.
- **Worker container `Dockerfile` (new):** geospatial libraries, torch-cpu, and the checkpoint fetched from S3 with its SHA-256 checked. No datasets or venvs.

Import hygiene: `agropilot_geo` is a proper package (safe). The ML code is imported as top-level modules (`inference`, `dataset`,
`unet`, `geotiff_io`) from `agents-devesh/ml`. Those names can clash with other packages, so **ask Devesh to package
it** (e.g. `agropilot_ml/`) before it is added to the worker.

---

## 2. Result sections: three separate water results

Rules:
1. Each method has its **own section, own status values and own provenance**. No section reads another's numbers.
2. Only the **gamma0 screening** feeds the agent evidence (`evidence.flood_analysis`) and therefore the report.
   Sigma0 threshold and ML are `used_in_report: false` until an S1-to-evidence contract is agreed.
3. ML predictions are labelled `experimental: true` and never change `flood_analysis.status`.
4. A section that could not run is `{"status": "NOT_AVAILABLE", "reason": "..."}`: there are no placeholder numbers.
5. Every satellite section carries `provenance` = `{data_provenance: REAL|SYNTHETIC|UNVERIFIED, retrieval_method:
   AUTOMATED_API|MANUAL_EXPORT|FIXTURE, provider, product_id, acquisition_start}`.

```json
{
  "analysis": {
    "vegetation": {
      "source": "sentinel-2-l2a",
      "imagery_quality": "<evidence.imagery_quality>",
      "observations": "<evidence.ndvi.observations>",
      "change": "<evidence.ndvi.change>",
      "vegetation_status": "<evidence.ndvi.vegetation_status (feature/vegetation-status) | details.vegetation.vegetation_status>",
      "recent_change": "<details.vegetation (recent_* fields)>",
      "timeline": "<details.sentinel2.timeline>",
      "provenance": {"data_provenance": "REAL", "retrieval_method": "AUTOMATED_API", "provider": "earth-search", "product_id": null, "acquisition_start": null}
    },
    "water": {
      "gamma0_flood_screening": {
        "used_in_report": true,
        "method": "<evidence.flood_analysis.method: s1_rtc_vv_threshold_change | s1_rtc_vv_threshold>",
        "product": "Planetary Computer sentinel-1-rtc (gamma0, linear)",
        "status": "<evidence.flood_analysis.status: NOT_ANALYSED|LOW|MODERATE|HIGH|INCONCLUSIVE>",
        "indicator": "<evidence.flood_analysis.indicator (fraction 0-1)>",
        "affected_area_percent": "<details.flood.affected_area_percent>",
        "affected_area_ha": "<details.flood.affected_area_ha>",
        "valid_pixel_percent": "<details.flood.valid_pixel_percent>",
        "target_scene": "<details.flood.target_scene>",
        "reference_scenes": "<details.flood.reference_scenes>",
        "limitations": "<evidence.flood_analysis.limitations>"
      },
      "sigma0_threshold": {
        "used_in_report": false,
        "method": "threshold_sigma0_vv",
        "product": "GEE COPERNICUS/S1_GRD sigma0 dB",
        "status": "<result.json water_analysis.threshold_sigma0_vv.statistics.status: SURFACE_WATER_DETECTED|NO_SURFACE_WATER_DETECTED|INSUFFICIENT_DATA> | NOT_AVAILABLE",
        "threshold_db": "<…threshold_sigma0_vv.threshold_db>",
        "statistics": "<…threshold_sigma0_vv.statistics: total_field_area_ha, valid_observed_area_ha, water_area_ha, water_percentage_of_valid_area, water_percentage_of_total_field, nodata_percentage, sufficient_valid_data, *_pixel_count>",
        "temporal_comparison": "<result.json temporal_comparison.threshold_sigma0_vv>",
        "data_quality": "<result.json data_quality>",
        "field_coverage_by_raster": "<result.json field.field_coverage_by_raster>",
        "provenance": "<from result.json acquisition: product_id, acquisition_start, data_provenance; + retrieval_method, provider>",
        "warnings": "<result.json warnings>",
        "interpretation_note": "<result.json interpretation_note>"
      },
      "ml_surface_water": {
        "used_in_report": false,
        "experimental": true,
        "method": "ml_s1_surface_water_segmentation",
        "status": "<ml_segmentation.status: COMPLETED|NOT_PROVIDED> combined with ml_result.json status: COMPLETED|NO_VALID_DATA|FAILED> | NOT_RUN",
        "reason": null,
        "field_statistics": "<result.json water_analysis.ml_segmentation.statistics (same keys as sigma0 + mean_water_probability)>",
        "temporal_comparison": "<result.json temporal_comparison.ml_segmentation, if present>",
        "model": {"name": "<ml_result.model.name>", "checkpoint_id": "<ml_result.model.checkpoint_id>", "checkpoint_sha256": "<ml_result.model.checkpoint_sha256>"},
        "within_validated_domain": "<ml_result.input.checks.within_validated_domain: true|false|null>",
        "threshold": "<ml_result threshold>",
        "warnings": "<ml_result.warnings>",
        "scope": "<ml_result.scope>",
        "error": "<ml_result.error: {code, message} | null>",
        "provenance": "<same input scene as sigma0_threshold>"
      }
    },
    "weather": "<evidence.weather: fetched once per job>"
  },
  "maps": [
    {"id": "ndvi_latest", "section": "vegetation", "url": "<presigned>", "expires_at": "…", "bounds": "<details.maps…bounds>", "legend": "<…>", "date": "…"},
    {"id": "water_gamma0", "section": "water.gamma0_flood_screening", "url": "…", "bounds": "…", "legend": "…"},
    {"id": "water_sigma0_threshold", "section": "water.sigma0_threshold", "url": "<maps/water_overlay_threshold.png>", "bounds": "<map_layers.threshold.bounds>", "legend": "<map_layers.threshold.legend>"},
    {"id": "water_ml", "section": "water.ml_surface_water", "url": "<maps/water_overlay_ml.png>", "bounds": "<map_layers.ml.bounds>", "legend": "<map_layers.ml.legend>"}
  ],
  "data_labels": {"overall": "REAL | SYNTHETIC | UNVERIFIED | MIXED"}
}
```

**Do not expose as field results:** `ml_result.prediction` and `ml_result.area` describe the **whole image chip**
(e.g. 2,335 ha in the demo output), not the field. They may appear only under `ml_surface_water.chip_level`, labelled as such,
or be omitted.

**`data_labels.overall`:** `SYNTHETIC` if any section is synthetic; `REAL` only if every section that ran is `REAL`;
`MIXED` or `UNVERIFIED` otherwise. A `MANUAL_EXPORT` scene is `REAL` but must not be shown as automatic retrieval.

---

## 3. Asynchronous jobs

### 3.1 Lifecycle
```
           create_job()            claim (conditional)         finish (conditional)
 (none) ───────────────► QUEUED ─────────────────────► PROCESSING ─────────────────► COMPLETED | PARTIAL | FAILED
                           │  enqueue failed                │ lease expired → re-claimable (retry)
                           └──────────────► FAILED          └─ retries exhausted (DLQ) ───────────► FAILED
```
Terminal states never change again; every write is conditional on the current state.

| Final status | Rule |
|---|---|
| `COMPLETED` | Report produced; agent `COMPLETED`; every enabled, non-experimental stage `DONE` |
| `PARTIAL` | Report produced, but the agent returned `PARTIAL`, or a non-experimental stage (optical, gamma0, sigma0 when enabled, weather) is `UNAVAILABLE`/`FAILED` |
| `FAILED` | Agent `FAILED` (invalid evidence), retries exhausted, or a storage failure |

The experimental ML stage never changes the job status. Its outcome is shown only in `ml_surface_water.status`. *(Decision: Devesh/Mehul.)*

### 3.2 API contract
- **`POST /api/analyze`** with `JOB_MODE=async`:
  `202 {"job_id", "status": "QUEUED", "status_url": "/api/analyze/{id}", "results_url": "/api/results/{id}", "poll_after_seconds": 3}`.
  `JOB_MODE=sync` (the default until Mehul confirms) keeps today's `200 {job_id, status, message}`.
  If the queue is unavailable: job `FAILED/QUEUE_UNAVAILABLE`, `503` in the standard error shape.
- **`GET /api/analyze/{id}`**: §3.3. Small; no results.
- **`GET /api/results/{id}`**: unchanged rules. `409 JOB_NOT_READY` while `QUEUED`/`PROCESSING`, `200` when terminal (including `FAILED` with `error`).

### 3.3 Polling response
```json
{
  "job_id": "job-20261130-1a2b3c4d",
  "status": "PROCESSING",
  "stage": "S1_SIGMA0_RETRIEVAL",
  "stages": [
    {"name": "OPTICAL_ANALYSIS", "outcome": "DONE", "started_at": "…", "finished_at": "…", "message": null},
    {"name": "RADAR_SCREENING", "outcome": "UNAVAILABLE", "started_at": "…", "finished_at": "…", "message": "Sentinel-1 catalogue timed out."},
    {"name": "S1_SIGMA0_RETRIEVAL", "outcome": "RUNNING", "started_at": "…", "finished_at": null, "message": null},
    {"name": "ML_INFERENCE", "outcome": "PENDING"}
  ],
  "created_at": "…", "updated_at": "…", "completed_at": null,
  "attempt": 1,
  "poll_after_seconds": 3,
  "error": null
}
```
- `outcome`: `PENDING | RUNNING | DONE | SKIPPED | UNAVAILABLE | FAILED`.
- `stage`: the current or last stage.
- `job_id` and `status` keep their v1 meaning; everything else is additive.
- `Retry-After: 3` is set on `QUEUED`/`PROCESSING`.

Stage names: `OPTICAL_ANALYSIS`, `RADAR_SCREENING`, `S1_SIGMA0_RETRIEVAL`, `ML_INFERENCE`, `S1_FIELD_STATISTICS`, `WEATHER`,
`REPORT_GENERATION`, `STORING`. Stages disabled by flags are `SKIPPED` with a reason.

### 3.4 Job record (DynamoDB, small) and store interface
```
job_id (PK) | status | stage | stages[] | attempt | version | lease_owner | lease_expires_at
created_at | updated_at | completed_at | ttl | request (field_id, crop, language, geometry, analysis_period)
result_key (S3) | error {code, message, details}
```
```python
class JobStore(Protocol):
    def create(self, job: dict) -> None: ...                         # condition: job_id not present
    def claim(self, job_id: str, owner: str, lease_s: int) -> dict | None:
        """QUEUED -> PROCESSING, or re-claim PROCESSING whose lease expired. None = not claimable."""
    def update_stage(self, job_id: str, owner: str, stage: dict, lease_s: int) -> None:   # extends lease
    def finish(self, job_id: str, owner: str, status: str, result_key: str | None, error: dict | None) -> None:
        """condition: status = PROCESSING AND lease_owner = owner"""
    def get(self, job_id: str) -> dict | None: ...
```
DynamoDB uses `ConditionExpression` with `#s` for `status` (reserved word). The in-memory store implements the same
conditions with a lock, so all of this is unit-testable without AWS.

### 3.5 Worker interface
```python
def worker_handler(event, context) -> dict:            # SQS-triggered Lambda, batch size 1
    """Returns {"batchItemFailures": [...]} (SQS partial batch response)."""

def process_job(job_id: str, *, store: JobStore, blobs: BlobStore, owner: str,
                geospatial=..., s1_water=..., ml=..., weather=..., agent=..., clock=...) -> str:
    """Runs the stages; returns the final status. Every dependency is injectable for tests."""
```
Message body: `{"job_id": "...", "schema_version": 1}`. Nothing else: the worker reads the request from the job record.

### 3.6 Duplicate delivery and retries
- SQS standard is at-least-once. The worker always starts with `claim()`.
  - `None` (job terminal, or another worker holds a live lease): **acknowledge and exit**; no work is repeated.
- **Lease** = function timeout + 60 s, extended by every `update_stage`. A crashed worker's job becomes claimable after
  the lease, and the next SQS delivery retries it (`attempt + 1`).
- Queue settings: visibility timeout ≥ 6 × function timeout (AWS guidance for Lambda event sources), `maxReceiveCount = 3`,
  then the DLQ. A DLQ consumer marks non-terminal jobs `FAILED/WORKER_RETRIES_EXHAUSTED`.
- **Idempotent outputs:** files are written to `jobs/{job_id}/attempt-{n}/…`; `finish()` stores the winning attempt's `result_key`.
  A late duplicate cannot overwrite it (the condition on `lease_owner` fails).
- **Stuck `QUEUED`** (enqueue lost): a scheduled sweeper re-enqueues jobs `QUEUED` for more than 5 min, at most once, then marks them `FAILED`.

### 3.7 Error handling
| Situation | Stage outcome | Job | Error code |
|---|---|---|---|
| Bad body / polygon / period | n/a (no job) | n/a | 422 `INVALID_REQUEST` / `INVALID_POLYGON` |
| Engine `GeometryError` / `RequestError` (edge case near limits) | `FAILED` | `FAILED` | `INVALID_POLYGON` / `INVALID_REQUEST` |
| Catalogue or provider outage, no scene | `UNAVAILABLE` | `PARTIAL` | none (limitation in the section) |
| S1 pair fails `validate_s1_pair` | `FAILED` (sigma0 + ML `NOT_RUN`) | `PARTIAL` | none |
| ML adapter `FAILED` / `NO_VALID_DATA` | `FAILED` / `DONE` | unchanged (experimental) | in `ml_surface_water.error` |
| Weather down | `UNAVAILABLE` | `PARTIAL` | none |
| Agent `FAILED` | `FAILED` | `FAILED` | `INVALID_EVIDENCE_PAYLOAD` |
| Worker crash / timeout | n/a | retried, then `FAILED` | `WORKER_RETRIES_EXHAUSTED` |
| S3/DynamoDB write fails | `FAILED` | retried, then `FAILED` | `STORAGE_ERROR` |

Internal exception text is logged, never returned (existing behaviour, tested).

---

## 4. Frontend dependencies (Mehul)
1. **Commit `frontend-mehul/src` + `FRONTEND_INTEGRATION.md`.** The adapter's field names cannot be checked until then.
2. **Request style:** both are accepted now; choose one for the documented contract.
3. **Async:** handle `202`, use `status_url`/`poll_after_seconds` (or keep the fixed 2.5 s), and treat `QUEUED` like `PROCESSING`.
4. **`PARTIAL`:** the README says it is treated as done; confirm before the backend stops reporting agent `PARTIAL` as `COMPLETED`.
5. **Stage names** (§3.3) for the progress list, and display of `UNAVAILABLE`/`SKIPPED` stages.
6. **Result sections** (§2): three separate water panels/layers; ML shown as experimental; `used_in_report` respected.
7. **Maps:** presigned `url` + `expires_at` + `bounds`; re-fetch results when a URL expires (vs `VITE_MAPS_BASE_URL`).
8. **Period errors:** the 422 detail sentences are displayable as-is; the date picker max should be **today in UTC**
   (between 00:00 and 05:30 IST the local date is a day ahead and would be rejected).
9. **Default period** when the farmer does not choose one (backend currently leaves it empty).

## 5. Geospatial / ML dependencies
- **Snehendu:**
  - Merge `feature/s1-sigma0` and `feature/vegetation-status`.
  - `fetch_s1_sigma0_pair` for any polygon. The GEE script still hardcodes the Needamangalam polygon and a 256 px chip.
  - Confirm the `result.json` keys used in §2 are stable.
  - Measure the live runtime.
- **Devesh:**
  - Commit and package the ML adapter, with pinned requirements and the checkpoint location.
  - Confirm `ml_result.input.checks.within_validated_domain` is the stable path.
  - Agree that ML never changes the job status.
  - Agree the weather window.
