# frontend-mehul: AgroPilot AI web app (Member 4)

Farmer-facing web app: draw a paddy field, choose a period and report language, start an analysis, follow its progress, then read the result on a map, in charts and in a plain-language report (English or Tamil).

**Stack:** React 19, Vite, TypeScript, Tailwind CSS 4, Leaflet with Geoman (drawing), Recharts (charts), lucide-react (icons).

## Run it

You need Node.js 20.19 or newer (22 LTS recommended).

```bash
cd frontend-mehul
npm install
npm run dev            # http://localhost:5173
```

The app starts in **demo mode**, which needs no backend. To try it:
1. Click **Use the sample field**.
2. Pick a **Demo scenario**.
3. Click **Analyse field**.

Other commands:

```bash
npm run typecheck      # TypeScript only
npm run build          # type-check + production build into dist/
npm run preview        # serve dist/ locally
```

## Connect to the real backend

Create `frontend-mehul/.env.local`. It is git-ignored and blocked by the secret-scan hooks.

```
VITE_API_BASE_URL=https://<api-id>.execute-api.ap-south-1.amazonaws.com/<stage>
VITE_USE_MOCK=false
VITE_REQUEST_STYLE=contract     # or "blueprint", see below
```

Then restart `npm run dev`. The header shows **Server connected** when `GET /api/health` answers.

> **Never put AWS keys, Bedrock keys or any secret in a `VITE_*` variable.** Vite compiles them into public JavaScript. The browser only needs the API URL; credentials stay with the backend (IAM role).

### API calls the app makes

| Call | When |
|---|---|
| `POST /api/analyze` | **Analyse field**. Returns `{ job_id, status }`. |
| `GET /api/analyze/{job_id}` | Every 2.5 s until `COMPLETED`, `PARTIAL` or `FAILED`. Gives up after 8 min. `stage` drives the progress list. |
| `GET /api/results/{job_id}` | Once the job is done. |
| `GET /api/health` | On load, for the header status dot. |

What the frontend expects from the backend is proposed in `docs/integration/FRONTEND_INTEGRATION.md`.

### Request style

The team has two drafts. Until Amit locks one, it is a setting (`VITE_REQUEST_STYLE`):

- `contract` (default) follows `docs/architecture/API_CONTRACT.md`:
  `{ field_id, crop, language, field: <GeoJSON Polygon>, date_range: { start, end } }`
- `blueprint` follows the blueprint and `geospatial-snehendu/examples/sample_request.json`:
  `{ field_id, crop, language, geometry: <GeoJSON Polygon>, analysis_period: { start, end } }`

Coordinates are GeoJSON `[longitude, latitude]` with the first point repeated at the end.

## Demo data (honest by design)

`public/mock/<scenario>/result.json` and the map PNGs beside it were **generated, not hand-written**:

1. Member 2's real `analyse_field()` was run on SYNTHETIC rasters (the fake sources from `geospatial-snehendu/tests/conftest.py`).
2. Member 3's real `run_agent_pipeline()` was run on the resulting evidence, in English and Tamil.

So the demo uses the teammates' exact field names, statuses, limitations and report text. Every scene ID carries `SYNTHETIC`, so the reports say they are test data. The app shows a **Demo data** badge and a "synthetic test data" banner.

The scenarios are the blueprint's five test cases plus a failure:

| Scenario | Imagery | Vegetation flag | Water | Job status / report confidence |
|---|---|---|---|---|
| Healthy field | USABLE | STABLE | LOW | COMPLETED / HIGH |
| Greenness drop | USABLE | UNUSUAL_DECLINE | LOW | COMPLETED / HIGH |
| Possible standing water | USABLE | STABLE | HIGH (37%) | COMPLETED / HIGH |
| Monsoon clouds | CLOUDY (0 of 24 passes clear) | INSUFFICIENT_DATA | LOW | PARTIAL / INSUFFICIENT |
| No satellite data | UNAVAILABLE | INSUFFICIENT_DATA | NOT_ANALYSED | PARTIAL / INSUFFICIENT |
| Server failure | — | — | — | job FAILED with an error message |

To regenerate the demo data after Member 2 or 3 change their output (needs `feature/geospatial` merged and its requirements installed), run this from the repo root:

```bash
python frontend-mehul/scripts/generate_demo_fixtures.py . frontend-mehul/public/mock
```

## Where things are

| Path | What it does |
|---|---|
| `src/api/types.ts` | Raw backend shapes, mirrored from `agents-devesh/schemas/evidence.py` and `geospatial-snehendu/agropilot_geo/engine.py` |
| `src/api/adapter.ts` | **The only file that knows backend field names.** Builds the request body and turns results into a `ViewModel`. |
| `src/api/client.ts` | Real HTTP calls, timeouts, the `{ error: { code, message, details } }` error shape |
| `src/api/mock.ts` | Demo backend (stages, PARTIAL/FAILED cases) |
| `src/hooks/useAnalysisJob.ts` | Create job → poll → fetch results |
| `src/components/FieldMap.tsx` | Satellite basemap, draw and edit the field, map image overlays |
| `src/components/MapLayerCard.tsx` | Layer switcher; legends built from the engine's own colour stops |
| `src/components/PlanPanel.tsx` | Steps 1–3 and the Analyse button |
| `src/components/ResultsView.tsx` | Headline verdict, confidence, Overview tab |
| `src/components/SatelliteVisits.tsx` | Every optical and radar pass on one time axis (clear vs cloud) |
| `src/components/NdviTrend.tsx` | Field-median NDVI through the season, cloudy passes marked |
| `src/components/ReportTab.tsx` | Agent report: summary, findings (measured vs what it may mean), limitations, disclaimers, read-aloud, print |
| `src/components/EvidenceTab.tsx` | Dates, quality, methods, sources, processing notes |
| `src/lib/i18n.ts` | All interface text in English and Tamil |
| `src/config.ts` | Demo field (Member 2's sample), validation limits (same as the geospatial engine) |

## Rules this app follows (from AGENTS.md and the blueprint)

- **Missing stays missing:** `null` is shown as "Not available", never as 0.
- **No new numbers:** the app only shows values the backend measured. The headline is picked from measured flags (`UNUSUAL_DECLINE`, flood `HIGH`/`MODERATE`, `CLOUDY`, `UNAVAILABLE`). It adds no diagnosis.
- **Two kinds of change, labelled separately:** "Change since last clear pass" (`details.vegetation.recent_*`) and "Change across the period" (`evidence.ndvi.change`).
- **Always visible:** observation dates, confidence, limitations and disclaimers.
- **No secrets:** none are bundled, and demo data is always labelled.

## Before the demo

- [ ] A fluent Tamil speaker reviews `src/lib/i18n.ts` (the `ta` block).
- [ ] Member 2 confirms the sample field is a real paddy plot; update `src/config.ts` and his `sample_request.json` together if not.
- [ ] Test with `VITE_USE_MOCK=false` against the deployed API in a clean (incognito) browser.
- [ ] Deploy `npm run build` → `dist/` with Amit (S3 + CloudFront or Amplify). `vite.config.ts` uses relative paths, so any sub-path works.

## Git

Work on `feature/frontend`, open a pull request into `main`, and never push to `main` directly. Run `sh scripts/setup_git_hooks.sh` once per clone (Member 2's secret-scan hooks) so `.env` files and keys cannot be committed.
