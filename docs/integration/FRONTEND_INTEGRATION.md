# Frontend Integration Proposal — Member 4 (`frontend-mehul/`)

Last updated: 2026-11-28  
Status: **PROPOSAL FOR TEAM AGREEMENT**. The frontend implements both request styles and reads the result shape below, so nothing here blocks Members 1–3.

> [!NOTE]
> **Implemented in `frontend-mehul/` (branch `feature/frontend`):** draw/validate field → `POST /api/analyze` → poll `GET /api/analyze/{job_id}` → `GET /api/results/{job_id}` → map layers, charts, report (EN/TA), evidence.
> **Tested:** type-check, production build, headless browser runs of all six demo scenarios (desktop and mobile), and a real-mode run against a local stub API (request body, polling, map URLs, error display).
> **Not yet tested:** against Amit's deployed API, which does not exist yet.

---

## 1. Request: `POST /api/analyze`

The frontend sends one of two styles, chosen by `VITE_REQUEST_STYLE`. **Member 1: please pick one.**

```json
// "contract" (default) — docs/architecture/API_CONTRACT.md
{ "field_id": "field_6eaj9v", "crop": "paddy", "language": "ta",
  "field": { "type": "Polygon", "coordinates": [[[79.42, 10.78], [79.4215, 10.78], [79.4215, 10.7813], [79.42, 10.7813], [79.42, 10.78]]] },
  "date_range": { "start": "2026-08-02", "end": "2026-11-28" } }

// "blueprint" — geospatial-snehendu/examples/sample_request.json
{ "field_id": "...", "crop": "paddy", "language": "ta",
  "geometry": { "type": "Polygon", "coordinates": [...] },
  "analysis_period": { "start": "2026-08-02", "end": "2026-11-28" } }
```

- **Coordinates:** GeoJSON `[lon, lat]`, closed ring.
- **`field_id`:** a stable hash of the polygon, so the same field keeps the same ID.
- **Checked in the browser before sending**, with the same limits as `agropilot_geo/config.py`: area 0.05–500 ha, period at most 400 days, start no earlier than 2017-03-28, end not in the future, no self-intersection. The backend must still validate.
- **Response:** `{ "job_id": "...", "status": "QUEUED" }` (any 2xx).

## 2. Job status: `GET /api/analyze/{job_id}`

```json
{ "job_id": "...", "status": "PROCESSING", "stage": "GEOSPATIAL_ANALYSIS", "updated_at": "..." }
```

- **Statuses:** `QUEUED`, `PROCESSING`, `COMPLETED`, `PARTIAL`, `FAILED`. Both `COMPLETED` and `PARTIAL` make the frontend fetch the result.
- **Stages the progress list knows:** `QUEUED`, `GEOSPATIAL_ANALYSIS`, `WEATHER`, `AI_REPORT`. Any other stage is still shown, as readable text.
- **On `FAILED`:** please include `"error": { "code", "message", "details" }`. The frontend shows all three.
- **Polling:** every 2.5 s, giving up after 8 minutes.

## 3. Result: `GET /api/results/{job_id}`

**Proposal:** pass the module outputs through **unchanged**, so the backend does not have to reshape anything:

```json
{
  "job_id": "...",
  "status": "COMPLETED",
  "evidence": { /* analyse_field(...).evidence, after weather enrichment */ },
  "details":  { /* analyse_field(...).details: sentinel2.timeline, vegetation, flood, maps, field, period */ },
  "weather":  { /* WeatherEvidence.to_dict() actually used for the report */ },
  "report":   { /* AgentResult.report for the requested language (API_CONTRACT.md field) */ },
  "reports":  { "en": { ... }, "ta": { ... } },          // optional, see 3.2
  "sources":  [ /* AgentResult.sources */ ],
  "validation_warnings": [ /* AgentResult.validation_warnings */ ],
  "maps_base_url": "https://<cloudfront-or-s3>/results/<job_id>/"   // optional, see 3.1
}
```

Fields the frontend reads, and where they come from:

| UI element | Field |
|---|---|
| Headline verdict | `details.vegetation.vegetation_status`, `evidence.flood_analysis.status`, `evidence.imagery_quality.status`, `status` |
| Greenness tile | last of `evidence.ndvi.observations` (`median`, `date`) |
| "Change since last clear pass" | `details.vegetation.recent_absolute`, `recent_percent`, `previous_date` |
| "Change across the period" | `evidence.ndvi.change` |
| Water tile | `details.flood.affected_area_percent`, `affected_area_ha`, `target_scene.datetime` (falls back to `evidence.flood_analysis.indicator × 100`) |
| Satellite visits strip and NDVI chart | `details.sentinel2.timeline[]` (clear **and** cloudy passes), `details.flood.reference_scenes`, `target_scene` |
| Map layers and legends | `details.maps.{ndvi_latest, ndvi_change, surface_water}` (`png`/`url`, `bounds`, `date`, `from_date`, `to_date`, `legend`) |
| Weather card | top-level `weather` (rain, temperature, humidity, forecast, period, provider) |
| Report tab | `report` / `reports.<lang>` (`summary`, `findings[]`, `confidence`, `limitations`, `disclaimers`, `generation_mode`) |
| Evidence tab | `evidence.imagery_quality`, `evidence.flood_analysis.limitations`, methods, `sources`, `validation_warnings` |

Every field is optional in the frontend. If one is missing, that part shows "Not available" and the rest still renders. The app also accepts the raw `AgentResult` under `"agent"` instead of `report`/`sources`/`validation_warnings`.

### 3.1 Map images (Members 1 and 2)
The engine writes bare file names (`"png": "ndvi_latest.png"`). The frontend loads a map image from:

1. `maps.<layer>.url`, if present (preferred: pre-signed S3 URL valid for at least 1 hour), or
2. `maps_base_url` + `png`, or
3. `VITE_MAPS_BASE_URL` + `png`.

The S3 bucket or CloudFront distribution needs CORS that allows `GET` from the frontend origin. `bounds` must stay `[[S, W], [N, E]]` in EPSG:4326, as the engine produces now.

### 3.2 Report language (Members 1 and 3)
Today `run_agent_pipeline` writes one language per call, and the request carries `language`. The frontend shows an **English / தமிழ்** switch on the report. A tab without a report says so honestly.

**Suggestion:** call the pipeline twice (`en` and `ta`; it is fast and deterministic) and return both under `reports`. The satellite work is not repeated.

## 4. Errors

Use the shape from `API_CONTRACT.md` with any 4xx/5xx status:
`{ "error": { "code": "INVALID_FIELD_GEOMETRY", "message": "...", "details": ["..."] } }`.
Map `RequestError`/`GeometryError` from `agropilot_geo` to 400 with their message. Network failures and timeouts get their own messages in the app.

## 5. CORS and hosting (Member 1)

- **API Gateway CORS:** allow the frontend origin (and `http://localhost:5173` during development), methods `GET, POST, OPTIONS`, header `Content-Type`.
- **Hosting:** `npm run build` → static `dist/`. It works on S3 + CloudFront or Amplify Hosting (it uses relative asset paths).
- **Secrets:** the frontend needs **no AWS credentials**. Only `VITE_API_BASE_URL` (public).

## 6. Cross-module issue found while integrating (Members 2 and 3)

With Member 2's engine, `evidence.ndvi.change` is **earliest → latest** (`median_diff` over the whole period). The recent drop that triggers `UNUSUAL_DECLINE` exists only in `details.vegetation.recent_*`, and `agents-devesh` never receives it.

In the "Greenness drop" demo, produced by the real engine and pipeline on synthetic data:
- `details.vegetation.vegetation_status`: `UNUSUAL_DECLINE` (recent −0.29, −38.9%)
- Report finding: "Greenness **increased** over the period …" (period +0.30 from the early-season paddy)

A real decline after a growing season would therefore be reported to the farmer as growth. Options to agree on:
- **(a)** make `ndvi.change` the recent change, or
- **(b)** add `ndvi.recent_change` + `vegetation_status` to the evidence and have the reporter use them.

The frontend already shows both changes, labelled separately, but the report text needs fixing at the source.

Also for Member 3: the Tamil report leaves the crop name (`paddy`) and status words (`HIGH`, `USABLE`, `LOW`) in English.
