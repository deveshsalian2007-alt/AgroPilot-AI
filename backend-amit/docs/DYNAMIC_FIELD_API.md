# Dynamic field analysis: API schema and integration architecture (v2)

Status: **implemented in `backend_amit`, not deployed.** Builds on `RESULT_AND_JOB_CONTRACT.md`.
Every change is additive. The Needamangalam demo request (`examples/real_field_request.json`) and all v1 keys keep working.

## 1. Request: `POST /api/analyze`

```jsonc
{
  "field_id": "farm_42",                       // [A-Za-z0-9_-]{1,64}
  "crop": "paddy",                             // MVP: paddy only
  "language": "en",                            // en | ta
  "geometry": { "type": "Polygon", "coordinates": [[[lon, lat], ...]] },   // alias: "field"
  "analysis_period": { "start": "2026-09-01", "end": "2026-11-30" },       // alias: "date_range"; optional
  "farm": {                                    // NEW, optional; stored and echoed, never changes satellite numbers
    "name": "North plot",                      // <= 80 chars
    "district": "Thiruvarur",                  // <= 80 chars
    "sowing_date": "2026-08-20",               // YYYY-MM-DD, not in the future
    "irrigation": "canal",                     // canal | borewell | tank | rainfed | other | unknown
    "declared_area_ha": 2.4                    // farmer's own figure; the measured area comes from the polygon
  }
}
```

**Validation (422, no job created):**

- **Polygon:**
  - one closed ring of 4 to 1000 points, in `[lon, lat]` order
  - area 0.05 to 500 ha
  - must not cross or touch itself
- **Period:**
  - dates must be `YYYY-MM-DD`
  - start on or after 2017-03-28
  - end on or before today (UTC)
  - at most 400 days long
- **Default period:** when the period is omitted, the last 90 days ending today (UTC) are used. The result reports `period.source: "DEFAULT"`. *(Decision for Mehul.)*

## 2. Responses

### POST

| `JOB_MODE` | HTTP | Body |
|---|---|---|
| `sync` (default; current behaviour) | 200 | `{job_id, status: COMPLETED\|PARTIAL\|FAILED, message}` |
| `async` | 202 | `{job_id, status: "QUEUED", status_url, results_url, poll_after_seconds: 3, message}` |

### `GET /api/analyze/{job_id}`: status polling

```jsonc
{
  "job_id": "...",
  "status": "PROCESSING",            // QUEUED | PROCESSING | COMPLETED | PARTIAL | FAILED
  "stage": "GEOSPATIAL_ANALYSIS",    // current stage; "DONE" or "FAILED" at the end
  "stages": [ { "stage": "GEOSPATIAL_ANALYSIS", "outcome": "RUNNING", "reason": null,
                "data_provenance": null, "started_at": "...", "finished_at": null } ],
  "updated_at": "...",
  "error": null
}
```

- **Stage order:**
  1. `GEOSPATIAL_ANALYSIS` (Sentinel-2 NDVI and Sentinel-1 gamma0 screening, both from one engine call)
  2. `WEATHER`
  3. `S1_SIGMA0_THRESHOLD`
  4. `ML_SURFACE_WATER` (experimental)
  5. `REPORT`
- Before a worker picks the job up, `stage` is `"QUEUED"` and every stage is `PENDING`.
- **Stage outcomes:** `PENDING | RUNNING | DONE | UNAVAILABLE | SKIPPED | FAILED`.

### `GET /api/results/{job_id}`

Returns 409 `JOB_NOT_READY` while the job is QUEUED or PROCESSING.

The v1 keys are unchanged:

| Key | Meaning |
|---|---|
| `job_status` | the job's final status |
| `evidence` | the evidence sent to the agent |
| `agent_results` | the agent's output, unchanged, keyed by language |
| `outputs` | as before |
| `error` | as before |

Added in v1.1 / v2:

```jsonc
{
  "status": "COMPLETED",
  "report": { /* agent report in the requested language */ },
  "field":  { "area_ha": 2.36, "centroid": {"latitude": .., "longitude": ..}, "farm": { /* echo */ } },
  "period": { "start": "..", "end": "..", "source": "REQUEST" | "DEFAULT" },
  "analysis": {
    "vegetation": { "data_provenance": "REAL|SYNTHETIC", "imagery_quality": {..}, "ndvi": {..},
                    "vegetation_status": "STABLE|..|null", "scenes_found": n, "scenes_usable": n,
                    "observation_dates": [..], "map_ids": ["ndvi_latest", "ndvi_change"] },
    "water": {
      "gamma0_flood_screening": { "status": .., "used_in_report": true,  "data_provenance": .., "map_id": "gamma0_surface_water", .. },
      "sigma0_threshold":       { "status": .., "used_in_report": false, "source": {run, result_sha256}, .. },
      "ml_surface_water":       { "status": .., "used_in_report": false, "experimental": true, .. }
    }
  },
  "maps": [ { "id": "ndvi_latest", "title": "..", "url": "/api/results/{job_id}/maps/ndvi_latest",
              "format": "png", "bounds": [[s, w], [n, e]], "legend": {..}, "date": "..",
              "experimental": false, "data_provenance": "REAL" } ],
  "data_labels": { "vegetation": .., "gamma0_flood_screening": .., "sigma0_threshold": .., "ml_surface_water": .., "weather": .. },
  "stages": [..],
  "warnings": [..]
}
```

**Status rules:**

| Status | When |
|---|---|
| `FAILED` | Any of: the engine rejected the input; the engine was configured but could not be loaded or crashed; the agent rejected the evidence; or an internal error. |
| `PARTIAL` | A report exists but no usable optical imagery: `imagery_quality: UNAVAILABLE`, or the agent returned `PARTIAL` because the evidence was insufficient. |
| `COMPLETED` | Neither of the above. |

Weather, sigma0 and ML are optional sources. When one of them is unavailable, the job status does not change; that stage shows `UNAVAILABLE` and has a `reason`.

**Error codes (in job `error`):**

| Code | Meaning |
|---|---|
| `GEOSPATIAL_INPUT_REJECTED` | The engine rejected the request. |
| `GEOSPATIAL_ENGINE_UNAVAILABLE` | Live mode is configured but the engine could not be imported. |
| `GEOSPATIAL_FAILED` | The engine crashed. |
| `INVALID_EVIDENCE_PAYLOAD` | The agent rejected the evidence. |
| `INTERNAL_ERROR` | Anything else. |

Messages never include stack traces or server paths.

`GET /api/results/{job_id}/maps/{map_id}` returns the PNG, or 404 `MAP_NOT_FOUND`. Map URLs are relative to the API base and stay stable when storage moves to S3.

## 3. Integration architecture

```
POST /api/analyze ──validate──► job_service.create_job ──► JobStore.create (QUEUED)
        │ JOB_MODE=sync: process_job inline        │ JOB_MODE=async: dispatcher.enqueue(job_id)
        ▼                                          ▼
                      job_service.process_job(job_id, worker_id)
   claim (QUEUED, or PROCESSING with an expired lease) ─ else exit (duplicate delivery)
   1 GEOSPATIAL_ANALYSIS  geospatial_service.run()
        fixture: agents-devesh synthetic fixture (labelled SYNTHETIC)
        live:    agropilot_geo.engine.analyse_field(geometry, start, end, job_id, crop, language,
                                                    output_dir=<artifacts>/<job_id>/geo)   [Snehendu]
   2 WEATHER              Open-Meteo, once per job
   3 S1_SIGMA0_THRESHOLD  s1_result_service: precomputed run matching the polygon and period
        (automatic sigma0 fetch for new polygons: waiting on Snehendu's fetch function)
   4 ML_SURFACE_WATER     read from the same S1 result (water_analysis.ml_segmentation)   [Devesh via Snehendu]
   5 REPORT               agents-devesh run_agent_pipeline (en + ta); confidence guard for synthetic data
   result_builder ─► separate sections + maps + data_labels ─► JobStore.finish
```

| Piece | Today | AWS target |
|---|---|---|
| API | FastAPI on Lambda (zip, no geospatial libraries) | same |
| Dispatcher | `sync` inline; `local` thread (development only) | `sqs` (not implemented; needs approval) |
| Worker | `process_job` in the same process | container Lambda/ECS with `agropilot_geo` (rasterio) and later torch; entry `handler.worker_handler` (SQS event) |
| Job store | memory or DynamoDB (`create`, `claim`, `save`, conditional writes) | DynamoDB on-demand, TTL 30 days |
| Artifacts and maps | local `ARTIFACTS_DIR` / `S1_RESULTS_DIR` | S3 `jobs/{job_id}/…`; map endpoint redirects to presigned URLs |

**Duplicate delivery:**

- `claim` is conditional: it succeeds only if the job is QUEUED, or is PROCESSING with an expired lease.
- A second delivery finds the job claimed or finished and exits without redoing work.
- Each attempt writes its artifacts under `.../attempt-{n}/`.

**DynamoDB size:**

- Job items must stay under 400 KB.
- Live `details` are trimmed before storing: only summaries are kept; per-scene metadata is dropped.
- Large blobs will move to S3 (planned).

## 4. Rules that do not change

1. Experimental ML results never feed `evidence.flood_analysis`, the agent report or the job status, and chip-level numbers are never shown.
2. Synthetic data is always labelled:
   - `data_labels`
   - per-section `data_provenance`
   - a warning
   - the agent's limitation notice
   - report confidence capped at LOW
3. Missing values stay `null`; nothing is invented or computed by an LLM.
4. Live mode never silently falls back to fixture data. A missing engine makes the job FAILED.

## 5. Contract answers (2026-11-30, from the teammates' local agents; their code is not committed yet)

**Snehendu (geospatial):**

Written contract: `geospatial-snehendu/GEOSPATIAL_CONTRACT.md` in the geospatial worktree (uncommitted). The backend matches it:

- The backend calls `analyse_field` directly; the optional `analyse_field_request` manifest is not used yet.
- Sigma0/ML acquisitions now pass through `field_boundary_source` and `retrieval_method`.
- Its known issues are tracked in §6 below.

- **Engine call is stable.** `analyse_field(geometry, start, end, job_id, crop, language, output_dir, include_flood=True)` is stable.
  - Every `details` key used above exists.
  - It was tested live on a non-demo polygon (0.06 ha, about 75 days): 26 s, with real Sentinel-2 and real gamma0.
- **Map layers.** `details.maps` is `{}` without an `output_dir`. Otherwise it contains `ndvi_latest` and `surface_water` as `{png, geotiff, bounds, date, legend}`, and `ndvi_change` as `{png, geotiff, bounds, from_date, to_date, legend}`.
  - `png` is a path relative to `output_dir`.
  - `bounds` are `[[S, W], [N, E]]`.
  - A layer appears only if its data exists.
- **Errors:**
  - Bad input raises `RequestError` / `GeometryError` (both `ValueError`).
  - Outages come back as `UNAVAILABLE` / `NOT_ANALYSED` with a limitation.
  - `RuntimeError` only means an internal self-check bug.
- **Runtime:** expect roughly 30–60 s for about 2 ha over 90 days, and a few minutes for 400 days (estimates). Use a timeout of about 10 minutes, and use the **async** path for live mode.
- **Automatic sigma0 fetch is planned but blocked** on Earth Engine project access.
  - Proposed signature: `fetch_s1_sigma0_pair(geometry, start, end, out_dir, *, project=None) -> {status: OK | NO_IMAGERY | UNAVAILABLE, latest, previous, reasons}`.
  - Its outputs feed `analyse_s1_field`.
- **Packaging:** `pip install ./geospatial-snehendu` installs `agropilot_geo` (numpy, rasterio, shapely, requests, Pillow), which belongs in a container worker.

**Devesh's AI/ML agent:**

- **ML adapter entry point:** `S1WaterSegmentationAdapter(...).run(vv, vh, output_dir, metadata)`.
  - Statuses: `COMPLETED | NO_VALID_DATA | FAILED`.
  - It never raises on bad input.
  - The constructor can raise because it loads the checkpoint.
  - Use one output folder per job.
- **ML stays separate.** Confirmed: ML never feeds `flood_analysis`, the report or the job status.
- **ML code is not committed yet.** It must run in its own process until it becomes a package.
- **Runtime:** CPU about 0.7 s for a 512 px image on a laptop. Checkpoint load time is not measured yet. For the integrity check, use the full digest `adapter.loaded.checkpoint_sha256`, or hash the downloaded file before building the adapter. `describe_model()["checkpoint_id"]` holds only the first 12 hex characters.
- **Confidence guard:** they will propose the synthetic-data rule for `compute_confidence`. Keep the backend guard until it lands with tests.
- **Agent input:** extra keys are tolerated, but the agent scans the whole payload for synthetic markers, so the backend sends only the agent's contract keys (`AGENT_KEYS`).

**Still open (Mehul):**

- Will the frontend handle `JOB_MODE=async` (202 + polling)?
- Is the default 90-day period acceptable?
- Should the frontend show the `farm` fields?
- The new map ids: `ndvi_latest`, `ndvi_change`, `gamma0_surface_water`.

## 6. Integration notes from GEOSPATIAL_CONTRACT.md

- **Sigma0 for new polygons:** `fetch_s1_sigma0_pair` exists but is tested offline only, because Earth Engine is not enabled on the development Cloud project. When it works, a worker runs these steps under the job's artifact folder:
  1. `fetch_s1_sigma0_pair`
  2. Devesh's ML adapter, in a separate process
  3. `analyse_s1_field`

  The backend then reads the result exactly as it reads a precomputed run. Fields larger than the 2.56 km sigma0 chip are rejected by that path only.
- **Dark-water NDVI bug (contract §7.2, unfixed):** flooded or clear-water scenes can be reported as `CLOUDY`. The backend passes the imagery status through unchanged: CLOUDY gives a LOW-confidence report, not PARTIAL. A fix belongs in the engine, and the agents must agree to it.
- **Earliest date:** the backend's earliest start date (2017-03-28) is stricter than the sigma0 path's (2014-10-03), so it covers both.

## 7. ML field contract (agents-devesh/ml/FIELD_INFERENCE_CONTRACT.md, uncommitted, 2026-11-30)

- **New entry point:** `adapter.run_field(vv, vh, field_geojson_wgs84, output_dir, metadata, field_id)` writes `ml_field_result.json` (`agropilot.ml.s1_field_water/v1`).
  - Statuses: `COMPLETED | NO_VALID_DATA | FIELD_NOT_COVERED | FAILED`.
  - It reports field-level statistics and `reliability.max_report_confidence` (`LOW | INSUFFICIENT`, never higher).
- **Backend rule (implemented):** when `max_report_confidence` is `INSUFFICIENT`:
  - the ML section shows status `INSUFFICIENT_RELIABILITY` with a reason
  - its statistics are null and its map is hidden
  - the `reliability` block is passed through
  - nothing else changes
- **Worker runtime:** torch, numpy and tifffile only. Model load takes 0.2 s and a field job 0.4–0.7 s on CPU, but a cold `import torch` took about 45 s on Windows. So the ML worker should be a long-lived, isolated process or container whose only ML path entry is `agents-devesh/ml`, never the API Lambda.
- **Agent confidence:** the AI/ML agent reports the synthetic cap is now inside `compute_confidence` (uncommitted, 24 agent tests). The backend guard stays as defence in depth.
- **No rating yet:** a missing `reliability` block is filled with `{level: EXPERIMENTAL, max_report_confidence: LOW, source: backend_default}`.
- **Pending (on hold until Snehendu and the user confirm):** option (a) embeds the ML field result in `result.json` under `water_analysis.ml_segmentation.ml_field_result`. The backend would keep reading only `result.json`.

## 8. ML inside result.json and demo-boundary rule (Snehendu + AI/ML agent, 2026-11-30; their side pending user approval, not built)

The backend reads only `result.json`. Every key below is optional; the backend implements the reader.

| Key under `water_analysis.ml_segmentation` | Backend behaviour |
|---|---|
| `ml_field_result` | Preferred. Shows `field_statistics` (primary figure: `water_percent_of_observed_area`), `reliability`, `experimental_label` and `model`. Status values: `COMPLETED \| NO_VALID_DATA \| FIELD_NOT_COVERED \| FAILED`; a non-COMPLETED status has a reason. |
| `ml_field_result_rejected` | Never displayed. Status becomes `FIELD_RESULT_REJECTED`; no numbers and no map. |
| `cross_check` | QA only; never copied to clients. |
| `reliability.max_report_confidence = INSUFFICIENT` | Status `INSUFFICIENT_RELIABILITY`; numbers and map hidden. |
| `temporal_comparison.ml_segmentation.comparison_max_report_confidence = INSUFFICIENT` | `change_since_previous` hidden. |
| none of the above (today) | Snehendu's `ml_segmentation.statistics`, with reliability defaulted to EXPERIMENTAL/LOW. |

**Demo-boundary label:** `boundary.label` is set on the sigma0 and ML sections, and added as a warning, in this case:

- `acquisition.field_boundary_source` is `manual_export` (or missing, as in older results such as the Needamangalam demo), **and**
- `field_boundary_verified` is not true.

A `request_polygon` boundary is the farmer's own, so it gets no label.

**Frontend note (agreed with Snehendu):**

- With `ml_field_result`, the ML section `status` is the run status (`COMPLETED | NO_VALID_DATA | FIELD_NOT_COVERED | FAILED`). It has no detected/not-detected flag.
- Any "water present" wording must come from `statistics.predicted_water_area_ha` / `water_percent_of_observed_area`, shown under the experimental label, not from `status`.
- `model.within_validated_domain` is read from `ml_field_result.input_validation` first, then from the chip run's `ml_segmentation.provenance`.

**Manifest map ids vs backend map ids.** The backend reads `result.json` today and does not read the manifest yet. When the worker consumes `geospatial_manifest.json`, use this mapping:

| Manifest (`analyse_field_request`) | Backend `maps[].id` |
|---|---|
| `ndvi_latest` | `ndvi_latest` |
| `ndvi_change` | `ndvi_change` |
| `surface_water` (gamma0) | `gamma0_surface_water` |
| `sigma0_threshold` | `sigma0_threshold` |
| `sigma0_vv_quicklook` | `s1_vv_quicklook` (rename to align before Mehul builds the map list) |
| `ml_surface_water` (only when the latest field result is accepted and COMPLETED; hidden if INSUFFICIENT) | `ml_surface_water` (the same rule already applies to `result.json`'s `map_layers.ml`) |
