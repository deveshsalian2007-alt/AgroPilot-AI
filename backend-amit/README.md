# backend-amit: AgroPilot AI backend (Member 1)

FastAPI service: `GET /api/health`, `POST /api/analyze`, `GET /api/analyze/{job_id}`, `GET /api/results/{job_id}`,
`GET /api/results/{job_id}/maps/{map_id}` (PNG). The analysis runs synchronously inside `POST /api/analyze`.

## Run locally (from this folder)

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate elsewhere
pip install -r requirements.txt
uvicorn main:app --reload
```

Real request against the real Sentinel-1 demo field (PowerShell: use `curl.exe`):

```bash
# terminal 1 (point S1_RESULTS_DIR at the ONE approved run folder, outputs/demo_final, or leave it unset)
S1_RESULTS_DIR=C:/AgroPilot-worktrees/geospatial/geospatial-snehendu/outputs/demo_final uvicorn main:app --port 8000
# terminal 2
curl -s localhost:8000/api/health
curl -s -X POST localhost:8000/api/analyze -H "Content-Type: application/json" --data @examples/real_field_request.json
curl -s localhost:8000/api/analyze/<job_id>
curl -s localhost:8000/api/results/<job_id>
curl -s -o map.png localhost:8000/api/results/<job_id>/maps/sigma0_threshold
```

## Environment variables (no secrets; Lambda uses its IAM role)

| Variable | Default | Meaning |
|---|---|---|
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://localhost:3000` | Comma-separated browser origins allowed by CORS. Add the deployed frontend URL. Do not also enable CORS on the Function URL / API Gateway (duplicate headers break browsers). |
| `GEOSPATIAL_MODE` | `fixture` | Only `fixture` (labelled SYNTHETIC NDVI + gamma0) works; the live engine needs rasterio and is not wired yet. |
| `S1_RESULTS_DIR` | unset (off) | Folder of precomputed REAL S1 sigma0 runs (`result.json` per run). Used only when the request polygon matches a run's boundary and the acquisition date is inside the period. Relative paths are relative to this folder; on Lambda use `s1_results` with `build_lambda.py --s1-results`. |
| `WEATHER_ENABLED` | `true` | Open-Meteo, fetched once per job; failure gives `UNAVAILABLE`, not an error. |
| `STORAGE_BACKEND` / `JOBS_TABLE` | `memory` / `agropilot-jobs` | `dynamodb` on Lambda (in-memory jobs vanish between Lambda instances). |
| `AGROPILOT_PRODUCTION_MODE` | `false` | Passed to the agent (rejects synthetic evidence when `true`, so keep `false` while geospatial is fixture). |

Lambda: `python build_lambda.py [--s1-results <geospatial-snehendu/outputs/demo_final>]` → `dist/agropilot-backend.zip`, handler `handler.handler`,
Python 3.13 x86_64, timeout ≥ 30 s (weather call has a 5 s timeout), memory 512 MB.

## Result: water methods are separate

`analysis.water` has `gamma0_flood_screening` (the only one the report uses), `sigma0_threshold` and `ml_surface_water`
(EXPERIMENTAL; field statistics only, never the ML adapter's whole-chip numbers). An unavailable optional source shows
`status: NOT_AVAILABLE` with a `reason`; the job still completes. `data_labels` says which parts are REAL / SYNTHETIC /
EXPERIMENTAL. Older keys (`job_status`, `evidence`, `agent_results`, ...) are unchanged.

## Tests

```bash
python -m unittest discover -s backend_tests -t .
```

The test package is called `backend_tests`, not `tests`: the backend imports `agents-devesh/tests`
(synthetic fixtures) at runtime, and a backend package with the same name would shadow it.

## Request body

`geometry` (GeoJSON Polygon, `[lon, lat]`, closed, one ring, 0.05-500 ha, not self-intersecting) and the optional
`analysis_period` `{start, end}` (`YYYY-MM-DD`, start ≥ 2017-03-28, end ≤ today UTC, at most 400 days). The aliases `field` and `date_range` are also accepted; sending both
names for the same value is rejected.

## Design

See `docs/DYNAMIC_ANALYSIS_ARCHITECTURE.md` (proposal: async jobs, satellite retrieval, result schema).
