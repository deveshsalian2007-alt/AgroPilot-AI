# AgroPilot AI — Product Integration Architecture (PROPOSAL)

> **Status: proposal for team review — nothing in this document is implemented outside `agents-devesh/`.**
> Author: Member 3 (Devesh) module, 2026-11-29. Written inside `agents-devesh/ml/proposals/` because
> `docs/architecture/` and `shared/` require team agreement; move it there once approved.
> Every endpoint, field and owner below is a draft. Items marked **[APPROVAL]** change or extend an
> existing draft contract (`docs/architecture/API_CONTRACT.md`, `DATABASE_SCHEMA.md`) and need sign-off
> from the affected members.

## 0. What exists today (verified 2026-11-29)

| Module | Actual state |
|---|---|
| `frontend-mehul/` | Empty `README.md`, empty `public/`, `src/` scaffold. No UI code. |
| `backend-amit/` | Empty `README.md`, folder scaffold (`api/`, `database/`, `models/`, `routes/`, `services/`). No code. |
| `infrastructure-amit/` | Empty `README.md`. |
| `geospatial-snehendu/` | Empty `README.md`, folder scaffold (`sentinel1/`, `sentinel2/`, `ndvi/`, `anomaly/`, `processing/`). No code. |
| `shared/` | Empty `README.md`, empty `api_schemas/`. **No agreed contract exists yet.** |
| `agents-devesh/` | Implemented and tested offline: `schemas/evidence.py` (`GeospatialEvidence`, `WeatherEvidence`, `FarmerReport`, `AgentResult`), `tools/input_validator.py` (incl. `production_mode`), `tools/evidence_normaliser.py`, `tools/weather_tool.py` (Open-Meteo archive + forecast, live-verified for Vellore), `reporter/` (deterministic EN/TA reporter, output validator, Bedrock placeholder), `orchestrator/pipeline.py::run_agent_pipeline`. |
| `agents-devesh/ml/` | Sen1Floods11 S1 U-Net (Exp 1/2), S2 preprocessing, paired S1+S2 dataset, multimodal U-Net (Exp 3). **Benchmark-only — no inference service over live Copernicus data yet.** |

Existing drafts (`docs/architecture/*.md`) already propose: job-based analysis, `POST /api/analyze`,
`GET /api/analyze/{job_id}`, `GET /api/results/{job_id}`, a geospatial→agent evidence shape, and a
logical `Field / AnalysisJob / AnalysisResult` model. This proposal **extends** those drafts with
farmer accounts, saved farms, boundary versions and history; it does not replace them.

**Conflict to resolve:** `TECH_STACK.md` / `DATABASE_SCHEMA.md` list DynamoDB as a candidate; the
product brief proposes PostGIS. Spatial queries, geodesic area and history-by-farm strongly favour
PostgreSQL + PostGIS (e.g. Amazon RDS/Aurora PostgreSQL). **Decision owner: Amit.**

---

## 1. Product workflow (target, not implemented)

1. Farmer creates an account (phone/OTP is the realistic target for Indian smallholders; method = Amit).
2. Searches location (village / district / PIN code).
3. Interactive map opens on a satellite **basemap** (visual only).
4. Farmer draws an editable polygon → frontend shows a *preview* area; backend recomputes the
   authoritative **geodesic** area (ha + acres).
5. Farmer saves the farm (boundary version 1).
6. Farmer sets crop, sowing date, preferred language.
7. An analysis job retrieves Sentinel-1 GRD and Sentinel-2 L2A acquisitions for the polygon and date range.
8. Weather history + forecast retrieved for the farm centroid.
9. Geospatial module clips/aggregates field-level indicators (NDVI, quality, pixel counts).
10. ML module runs water segmentation on an S1 (+ optional S2) window around the farm.
11. Agent pipeline validates all evidence and builds the report (EN/TA, deterministic fallback).
12. Report stored against `farm_id` + `boundary_version`.
13. Farmer reopens the farm, sees the report history and indicator time series.

MVP boundary input = polygon drawing only. GPS walking, GeoJSON/KML upload and government parcel
(e.g. state Bhu-Naksha) selection are **post-MVP** and must not block it; parcel data only if legal
access and accuracy are confirmed.

---

## 2. Four-member feature ownership matrix

P = primary owner, S = supporting. "Input"/"Output" are the module boundary artefacts.

| # | Feature | P | S | Required input | Expected output | Depends on |
|---|---|---|---|---|---|---|
| F1 | Farmer dashboard & saved-farm list | Mehul | Amit | `GET /farms` | Farm cards (name, crop, area, last report date/status) | Amit API, auth |
| F2 | Interactive map + basemap | Mehul | Snehendu | Basemap tile URL + attribution (licensed) | Map UI | Basemap licence decision |
| F3 | Location search (village/district/PIN) | Mehul | Amit | Query text | Map centred on result | Geocoding proxy endpoint (Amit) |
| F4 | Polygon draw/edit (Leaflet-Geoman or MapLibre equivalent) | Mehul | Snehendu | User drawing | GeoJSON `Polygon`, EPSG:4326, `[lon, lat]` | Geometry rules (Snehendu) |
| F5 | Area display (ha / acres) | Mehul (display) | Snehendu (authoritative calc) | Polygon | Preview area client-side; stored geodesic area from backend | F6 |
| F6 | Polygon validation, geodesic area, CRS handling | Snehendu | Amit | GeoJSON polygon | `valid`, errors, `area_ha`, `area_acres`, centroid, bbox | — |
| F7 | Accounts & authentication | Amit | Mehul | Phone/email credentials | Session/JWT, `farmer_id` | Infra |
| F8 | Farm + boundary persistence (PostGIS), boundary versioning | Amit | Snehendu | Validated polygon, crop, sowing date, language | `farm_id`, `boundary_version` | F6, DB decision |
| F9 | Crop / sowing date / language selection | Mehul | Devesh (language list) | User choice | Farm profile fields | F8 |
| F10 | Satellite search & retrieval orchestration (CDSE) | Amit (orchestration, credentials, quotas) | Snehendu (product choice, queries) | `farm_id`, bbox, date range | Acquisition list + downloaded/streamed rasters | CDSE account, F15 |
| F11 | S2 L2A clipping, SCL cloud masking, NDVI field statistics | Snehendu | Devesh (evidence schema) | S2 L2A rasters, polygon | Per-date NDVI stats + valid-pixel %, cloud %, pixel count | F10 |
| F12 | S1 GRD preprocessing for model input (calibration, terrain correction, dB, 10 m) | Snehendu | Devesh (must match training preprocessing) | S1 GRD | Model-ready VV/VH window + acquisition metadata | F10 |
| F13 | Water segmentation inference + field aggregation | Devesh | Snehendu | F12 window (+ optional S2 B4/B8 + validity) | Water fraction within field, valid fraction, model provenance | F12, model selection |
| F14 | Permanent vs possible flood water context | Devesh | Snehendu | F13 mask + JRC Global Surface Water (or farm dry-season baseline) | `permanent_water_fraction`, `new_water_fraction` | Reference layer access |
| F15 | Weather history + forecast (Open-Meteo) | Devesh | Amit (scheduling, commercial licence) | Centroid lat/lon, date range | `WeatherEvidence` (exists) | Open-Meteo plan |
| F16 | Weather risk indicators (rule-based, documented thresholds) | Devesh | — | `WeatherEvidence`, crop, sowing date | Deterministic flags (e.g. heavy-rain days) | F15 |
| F17 | Evidence validation, report generation EN/TA, safeguards | Devesh | Mehul (display) | Full evidence package | `AgentResult` / `FarmerReport` (exists) | F11, F13, F15 |
| F18 | Background jobs, retries, report storage | Amit | Devesh, Snehendu | Job request | Job status + stored result | Queue/worker decision |
| F19 | Historical reports & indicator charts | Mehul | Amit | `GET /farms/{id}/reports`, time series | Charts, report list, comparison | F18 |
| F20 | NDVI / water map overlays | Mehul | Snehendu (tiles/PNG), Devesh (water mask) | Rendered layers with dates | Overlay with date + quality legend | F11, F13 |
| F21 | Mobile-responsive UI, low-bandwidth mode | Mehul | — | — | — | — |
| F22 | Deployment, secrets, monitoring, budgets | Amit | All | — | Running environment | — |
| F23 | Model training/evaluation & dataset validation | Devesh | — | Sen1Floods11 (+ future Indian labels) | Checkpoints, metrics, model card | — |

Ownership here is a planning aid only; it **does not** grant permission to edit another member's folder.

---

## 3. System architecture

```mermaid
flowchart LR
  subgraph FE[Frontend - Mehul]
    UI[Dashboard / map / draw / reports]
  end
  subgraph BE[Backend - Amit]
    API[REST API + auth]
    Q[(Job queue)]
    W[Worker orchestrator]
    DB[(PostgreSQL + PostGIS)]
    OBJ[(Object storage: rasters, overlays)]
  end
  subgraph GEO[Geospatial - Snehendu]
    GV[Geometry validation + area]
    SAT[CDSE search/download]
    S2P[S2 L2A clip + SCL mask + NDVI stats]
    S1P[S1 GRD preprocessing]
  end
  subgraph AI[AI/ML + weather - Devesh]
    INF[Water segmentation inference]
    WX[Open-Meteo weather tool]
    AG[run_agent_pipeline: validate -> report EN/TA]
  end
  CDSE[(Copernicus Data Space)]
  OM[(Open-Meteo)]
  BASE[(Licensed basemap tiles)]

  UI -- HTTPS JSON --> API
  UI -. tiles .-> BASE
  API --> GV
  API --> DB
  API --> Q --> W
  W --> SAT --> CDSE
  W --> S2P
  W --> S1P --> INF
  W --> WX --> OM
  S2P --> AG
  INF --> AG
  WX --> AG
  AG --> W
  W --> DB
  W --> OBJ
```

### Service responsibilities

| Service | Responsibility | Must NOT |
|---|---|---|
| Frontend | Collect boundary & profile, show preview area, poll job status, render report, dates, quality, limitations, history | Hold CDSE/Open-Meteo secrets; compute authoritative area; invent values for missing indicators |
| Backend API | Auth, farm/boundary CRUD, boundary versioning, job creation, status, report retrieval, geocoding proxy, rate limiting | Run heavy raster processing inside the request |
| Worker orchestrator | Run the job stages, retries/timeouts, quota accounting, persist each stage's evidence | Silently drop failed stages (must mark `PARTIAL`) |
| Geospatial | Geometry rules, area, acquisition search, clipping, SCL masking, NDVI stats, S1 preprocessing, pixel counts | Use an LLM for numbers; fill cloud gaps |
| ML inference | Load a versioned checkpoint, run on a window around the farm, aggregate within polygon, attach provenance and benchmark caveats | Claim crop damage; run on preprocessing that differs from training |
| Weather tool | Fetch, summarise, mark `UNAVAILABLE`/`PARTIAL` on failure | Fabricate values |
| Agent/reporter | Validate evidence, compute confidence, produce EN/TA report, output-validate numbers | Diagnose disease, prescribe chemicals, use numbers not in evidence |

---

## 4. Data flow: polygon → report

```mermaid
sequenceDiagram
  participant F as Farmer (Frontend)
  participant A as Backend API
  participant G as Geospatial
  participant W as Worker
  participant C as CDSE
  participant M as ML inference
  participant O as Open-Meteo
  participant R as Agent/reporter
  F->>A: POST /v1/farms {boundary GeoJSON, crop, sowing_date, language}
  A->>G: validate_geometry(boundary)
  G-->>A: {valid, area_ha, area_acres, centroid, bbox} | errors
  A-->>F: 201 {farm_id, boundary_version:1, area_ha, area_acres}
  F->>A: POST /v1/farms/{farm_id}/analyses {date_range}
  A-->>F: 202 {job_id, status: QUEUED}
  W->>C: search S1 GRD + S2 L2A for bbox & dates (STAC/OData or Sentinel Hub)
  W->>G: S2 L2A → clip, SCL mask, NDVI stats per date
  W->>G: S1 GRD → preprocess window (dB, 10 m)
  G->>M: model-ready window (+ optional S2 B4/B8 + validity)
  M-->>W: water evidence + provenance
  W->>O: weather history + forecast (centroid)
  W->>R: run_agent_pipeline(evidence, production_mode=True)
  R-->>W: AgentResult {status, report, warnings}
  W->>A: store result (farm_id, boundary_version, job_id)
  F->>A: GET /v1/analyses/{job_id} → COMPLETED|PARTIAL|FAILED
  F->>A: GET /v1/farms/{farm_id}/reports
```

Small-farm reality check: a 1-acre farm (~4,047 m²) contains only ~40 Sentinel 10 m pixels; many are
mixed boundary pixels. The contract therefore carries `pixel_count` and `valid_pixel_count`, and the
reporter must return `INSUFFICIENT` confidence below an agreed minimum (proposal: < 10 valid interior
pixels). Models run on a **context window** (e.g. 256×256 px ≈ 2.56 km) around the farm and are then
aggregated inside the polygon — the U-Net cannot be run on a 40-pixel crop.

---

## 5. External services (checked 2026-11-29 — re-verify before implementation)

### Copernicus Data Space Ecosystem (CDSE) — analysis imagery
- Access options: STAC catalogue, OData catalogue, S3 / direct COG access, **Sentinel Hub** APIs
  (Process, Statistical), **openEO**. Free registration; OAuth access tokens (10-min lifetime,
  refreshable within 60 min).
- Free-tier quotas (general users, documented on the CDSE Quotas page): download 12 TB/30 days,
  4 concurrent connections, 20 MB/s per connection; Sentinel Hub **10,000 requests and 10,000 processing
  units per month** (300/min); direct COG HTTP 50,000 requests/month; openEO 10,000 credits/month
  (temporary boost), 2 concurrent jobs. Beyond quota → commercial terms (Sentinel Hub on CREODIAS).
- Licensing: Sentinel data are free, full and open under the Copernicus Sentinel data legal notice;
  attribute as "Contains modified Copernicus Sentinel data [year]". Other portal content is
  non-commercial. **Confirm commercial-product terms from the legal notice before launch.**
- Recommendation for MVP: **Sentinel Hub Statistical API** on S2 L2A with SCL-based masking for field
  NDVI time series (returns per-date statistics for a polygon without downloading scenes), and
  Process API (or STAC + COG reads) for S1 GRD windows for the water model. Estimate processing units
  per farm per month before scaling: 10,000 PU/month will not cover thousands of farms.
- **Training/inference mismatch risk:** our models were trained on Sen1Floods11 (S1 GRD in dB processed
  via Google Earth Engine; S2 **L1C**). Live inference must reproduce that preprocessing (VV/VH dB on the
  same 10 m grid) or the model must be revalidated; an L2A-trained optical variant would be needed for
  production S2 inputs.

### Open-Meteo — weather
- Free API is **non-commercial only**: < 10,000 calls/day, 5,000/hour, 600/minute (≈300,000/month),
  CC BY 4.0 attribution required. Subscriptions, ads or commercial products require a paid plan
  (Standard 1M calls/month and up).
- **Decision needed:** if AgroPilot is ever commercial or ad-supported, budget for a paid plan.
  Cache per farm per day; weather for nearby farms can share a grid cell.

### Basemap (visual only — never used for analysis)
- Esri World Imagery, Mapbox Satellite, MapTiler, Google: licensed, attribution and usage limits; mostly
  require keys and paid tiers at scale.
- EOX Sentinel-2 cloudless: **CC BY-NC-SA 4.0 for non-commercial use only; commercial use needs an EOX
  commercial licence.**
- Bhuvan (ISRO) tiles: India-focused; check terms of use.
- The UI must label the basemap as "map background (date unknown)" and show analysis acquisition dates
  separately, so farmers do not mistake basemap imagery for the analysed observation.

### Geocoding
- Public Nominatim has a strict usage policy (≈1 request/second, no bulk/heavy use) — acceptable for a
  demo via a backend proxy with caching, not for production scale. PIN-code search needs a dataset
  (India Post PIN directory, open government data) or a commercial geocoder.

---

## 6. Proposed API (external, Frontend ↔ Backend) **[APPROVAL: Amit, Mehul]**

Conventions: `/api/v1`, JSON, UTC ISO-8601 timestamps, dates `YYYY-MM-DD`, GeoJSON EPSG:4326 `[lon, lat]`,
`null` = unavailable (never 0). Errors use the existing draft error shape.

| Method & path | Purpose | Request | Response |
|---|---|---|---|
| `POST /auth/otp/request`, `POST /auth/otp/verify` | Login (method TBD by Amit) | phone | token, `farmer_id` |
| `GET /geocode?q=` | Village/district/PIN search (proxy, cached) | `q` | `[{label, lat, lon, bbox, source}]` |
| `POST /farms` | Save farm | `{name, boundary, crop, sowing_date, language}` | `{farm_id, boundary_version, area_ha, area_acres, centroid}` |
| `GET /farms` | Saved farm list | — | `[{farm_id, name, crop, area_ha, last_report}]` |
| `GET /farms/{farm_id}` | Farm detail | — | farm + current boundary |
| `PATCH /farms/{farm_id}` | Edit crop/sowing date/language/name | partial | farm |
| `PUT /farms/{farm_id}/boundary` | Edit boundary → **new version** (old reports keep old version) | `{boundary}` | `{boundary_version, area_ha, area_acres}` |
| `POST /farms/{farm_id}/analyses` | Start monitoring job (replaces `POST /api/analyze` draft for saved farms) | `{date_range, language?}` | `202 {job_id, status}` |
| `GET /analyses/{job_id}` | Job status (keeps existing draft statuses) | — | `{job_id, farm_id, status, stage, updated_at}` |
| `GET /farms/{farm_id}/reports` | History | `?limit&before` | `[{report_id, job_id, created_at, status, confidence, boundary_version}]` |
| `GET /reports/{report_id}` | Full report + evidence summary | — | see §7.4 |
| `GET /farms/{farm_id}/timeseries?indicator=ndvi` | Chart data | — | `[{date, mean, valid_pixel_percent, source_id}]` |

Validation rules to agree (Snehendu/Amit): single `Polygon` (no `MultiPolygon` in MVP), no
self-intersection, ≤ 500 vertices, area 0.05–50 ha (to agree), inside India bbox, closed ring.

---

## 7. Internal data contracts **[APPROVAL: Snehendu, Devesh, Amit]**

All illustrative; values shown as `null` or obvious placeholders — **not measurements**.

### 7.1 Backend → Geospatial: `AnalysisRequest`
```json
{
  "job_id": "uuid",
  "farmer_id": "uuid",
  "farm_id": "uuid",
  "boundary_version": 1,
  "boundary": {"type": "Polygon", "coordinates": [[["lon", "lat"]]]},
  "crop": "paddy",
  "sowing_date": "YYYY-MM-DD",
  "language": "ta",
  "date_range": {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"},
  "requested_indicators": ["ndvi", "surface_water", "weather"]
}
```

### 7.2 Geospatial → evidence: per-acquisition optical record (extends `NdviObservation`)
```json
{
  "date": "YYYY-MM-DD",
  "acquired_at": "ISO-8601",
  "source_id": "S2 product id",
  "product_level": "L2A",
  "cloud_mask_method": "SCL",
  "pixel_count": null,
  "valid_pixel_count": null,
  "valid_pixel_percent": null,
  "cloud_percent": null,
  "mean": null,
  "median": null,
  "p10": null,
  "p90": null,
  "status": "USABLE | CLOUDY | UNAVAILABLE"
}
```
Additive to existing `NdviObservation` (`date, mean, median, source_id`) — backward compatible.

### 7.3 ML → evidence: `WaterAnalysis` (proposed extension of `FloodAnalysis`)
```json
{
  "status": "NOT_ANALYSED | LOW | MODERATE | HIGH | INCONCLUSIVE",
  "s1_acquired_at": "ISO-8601",
  "s1_source_id": "S1 GRD product id",
  "s2_acquired_at": null,
  "field_water_fraction": null,
  "valid_pixel_count": null,
  "permanent_water_fraction": null,
  "new_water_fraction": null,
  "reference_water_layer": "JRC Global Surface Water | farm dry-season baseline | null",
  "model": {
    "model_id": "sen1floods11-unet-s1",
    "experiment": "exp2_augmented",
    "checkpoint_sha256": "...",
    "input_channels": ["S1_VV", "S1_VH"],
    "threshold": 0.5,
    "benchmark": {"dataset": "Sen1Floods11 hand-labelled test", "iou": null, "dice": null},
    "trained_on": "Sen1Floods11 (11 global events), not Indian smallholder fields"
  },
  "limitations": [
    "Surface water is not proof of crop damage; paddy fields are flooded intentionally.",
    "Model benchmarked on global flood events, not validated on Indian farms."
  ]
}
```
`status` thresholds on `field_water_fraction` must be agreed and documented; the existing
`FloodStatus` enum and `indicator` field remain valid (`indicator` = `field_water_fraction`).

### 7.4 Stored report (Backend ↔ Frontend)
Existing `AgentResult` (`job_id, status, report, validation_errors, validation_warnings, sources`) plus:
`report_id, farm_id, boundary_version, created_at, language, evidence_snapshot` (the exact validated
evidence used, so a historical report can be re-displayed and audited), `acquisition_dates`,
`imagery_quality`, `model_provenance`, `disclaimers`.

### 7.5 Agent invocation
Proposal: the worker imports and calls
`agents-devesh.orchestrator.pipeline.run_agent_pipeline(payload, production_mode=True)` in-process
(Python worker), returning `AgentResult.to_dict()`. An HTTP wrapper is only needed if the worker is
not Python. **Decision: Amit + Devesh.**

### 7.6 Language
`Language` enum is `en`, `ta` today. Extension: add BCP-47 codes (`hi`, `te`, `kn`, `ml`, `mr`, …) with
per-language deterministic templates; LLM output for a language is allowed only if the output validator
supports it and a template fallback exists.

---

## 8. Product & scientific safeguards → where enforced

| Principle | Enforcement point |
|---|---|
| Never invent missing measurements | `null` semantics in all contracts; `input_validator` (exists); geospatial returns `UNAVAILABLE` not interpolated values |
| Cloudy/unavailable S2 never valid | SCL mask (L2A) in geospatial; `valid_pixel_percent` + status per date; ML validity mask/channel (exists for benchmark) |
| Permanent vs possible flood water | `permanent_water_fraction` vs `new_water_fraction` using JRC GSW or farm baseline (F14) |
| Water ≠ crop damage; paddy caveat | Fixed limitation text in `WaterAnalysis.limitations`; reporter wording "possible waterlogging signal" |
| No disease diagnosis / no chemicals | Reporter templates + output validator (exists); model card states scope |
| Show acquisition dates & quality | Required fields in §7.2/7.3; frontend must render them next to every indicator |
| Satellite supplements field inspection | Mandatory disclaimer in every report |
| Evidence-grounded reports | Output validator numeric check (exists); `evidence_snapshot` stored |
| EN/TA + extensibility | `Language` enum + templates (exists for EN/TA) |
| Reports stay with the right farm | `farm_id` + `boundary_version` on job and report; boundary edits create a new version; authorisation checks `farmer_id` owns `farm_id` |
| Small-farm pixel limits | `pixel_count`/`valid_pixel_count`; `INSUFFICIENT` confidence below agreed minimum |

---

## 9. Decisions requiring team approval

1. Database: PostGIS vs DynamoDB (Amit). 2. Auth method (Amit). 3. Worker/queue runtime (Amit).
4. CDSE access path & PU budget (Amit + Snehendu). 5. Basemap provider & licence (Mehul + Amit).
6. Geocoder (Amit + Mehul). 7. Geometry limits & minimum valid pixels (Snehendu + Devesh).
8. Additive evidence fields §7.2/§7.3 (Snehendu + Devesh) → then publish in `shared/api_schemas/`.
9. External API §6 (Amit + Mehul). 10. Agent invocation method §7.5 (Amit + Devesh).
11. Open-Meteo plan if commercial (Amit + Devesh). 12. Which water model is promoted to inference
(Devesh, after validation — Exp 2 vs Exp 3 vs Exp 4) and the water-fraction status thresholds.

## 10. Next steps per member

- **Mehul**: choose Leaflet + Leaflet-Geoman vs MapLibre; prototype search → draw → preview area with a
  licensed basemap; mock the §6 API with static JSON; design report view showing dates, quality,
  confidence, limitations.
- **Amit**: decide DB (PostGIS recommended), auth, queue/worker; implement `POST/GET /farms` with
  boundary versioning; register CDSE OAuth client (secrets in a secret store); geocoding proxy.
- **Snehendu**: geometry validation + geodesic area function; CDSE S2 L2A NDVI statistics for one test
  polygon with SCL masking and pixel counts; S1 GRD window preprocessing matching Sen1Floods11 (dB, 10 m);
  agree §7.2 fields.
- **Devesh**: finish model selection on validation (Exp 3 → Exp 4); build an `ml/inference.py` that takes
  a model-ready window + polygon mask and returns §7.3 `WaterAnalysis` with provenance; extend agent
  schemas additively once §7.2/7.3 are approved; weather risk rules (F16); keep EN/TA templates in sync.
