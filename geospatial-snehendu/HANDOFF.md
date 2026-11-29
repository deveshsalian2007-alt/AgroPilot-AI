# Geospatial handoff (Snehendu)

Kept here, not in `docs/development/HANDOFF.md`, so it never conflicts with other members' branches.

## Checkpoint — Member 2 (geospatial + secrets)
- Date/time: 2026-11-28T01:30+05:30
- Person/AI: Member 2 (Snehendu) / Claude
- Branch: `feature/geospatial` (from `main` @ 0393849)
- Goal: Implement the geospatial engine and stop credentials from ever reaching GitHub.
- Files created:
  - `geospatial-snehendu/agropilot_geo/` — `__init__.py`, `config.py`, `errors.py`, `geometry.py`, `stac.py`, `raster_io.py`, `sentinel2.py`, `ndvi.py`, `anomaly.py`, `sentinel1.py`, `maps.py`, `evidence.py`, `engine.py`
  - `geospatial-snehendu/run_analysis.py`, `requirements.txt`, `pyproject.toml`, `README.md` (replaced empty file), `examples/sample_request.json`
  - `geospatial-snehendu/tests/` — `conftest.py`, `test_geo_units.py`, `test_geo_scenarios.py`, `test_geo_raster_io.py`
  - `scripts/secret_scan.py`, `scripts/test_secret_scan.py`, `scripts/setup_git_hooks.sh`, `.githooks/pre-commit`, `.githooks/pre-push`, `.github/workflows/secret-scan.yml`, `docs/development/SECRETS_POLICY.md`
- Files modified: `.gitignore` (credential + raster patterns appended), `.env.example` (placeholders only), `docs/integration/GEOSPATIAL_INTEGRATION.md`, `docs/development/{TASK_TRACKER,PROJECT_STATUS,DECISIONS,KNOWN_ISSUES}.md` (shared `HANDOFF.md` left untouched to avoid conflicts; this file is the handoff)
- Not modified: anything in `agents-devesh/`, `backend-amit/`, `frontend-mehul/`, `infrastructure-amit/`.
- Tests and exact results:
  - `python -m pytest geospatial-snehendu/tests -q` -> 22 passed (synthetic; includes real agents-devesh validator + pipeline and a GDAL read of local GeoTIFFs)
  - `python -m pytest scripts/test_secret_scan.py -q` -> 9 passed (incl. hooks blocking `.env`, an AWS key, and a `--no-verify` commit at push time)
  - `cd agents-devesh && python -m pytest -q` -> 22 passed (unchanged)
  - `python scripts/secret_scan.py --history` -> no credentials in full git history
  - Offline CLI run -> evidence `UNAVAILABLE`/`NOT_ANALYSED` with honest limitations; `smoke_test.py` on it -> `SMOKE OK ... status=PARTIAL confidence=INSUFFICIENT`
- Live data: STAC catalogue queries (via web fetch) confirmed Sentinel-2 L2A scenes (tiles 44PLS/44PLT, clear on 2026-11-20) and Sentinel-1 RTC every 12 days (descending orbit 92) over the demo area. **Pixel reads against live data have not been run** (sandbox had no network route to the COG hosts).
- Exact next task: on a networked laptop run
  `python geospatial-snehendu/run_analysis.py --request geospatial-snehendu/examples/sample_request.json --job-id demo-001 --out geospatial-snehendu/outputs/demo-001 -v`,
  open the PNGs, confirm the candidate field is a paddy plot (or redraw), then
  `python agents-devesh/tests/smoke_test.py geospatial-snehendu/outputs/demo-001/evidence.json`.
- Decisions awaiting team: D-003 data sources, D-004 demo geography, D-005 secret scanning (see DECISIONS.md); Amit to choose worker runtime (container Lambda vs job worker) and S3 layout.

## Checkpoint: real Sentinel-1 VV + VH Sigma0 pipeline (2026-11-30)
- Branch: `feature/s1-sigma0` (from `main` @ 11cc35b). Requested by Devesh (priorities 1-5 of his brief).
- New: `gee/export_s1_vv_vh.js`, `agropilot_geo/s1_sigma0.py`, `agropilot_geo/water_stats.py`, `agropilot_geo/s1_field_pipeline.py`, `validate_s1_pair.py`, `run_s1_field_analysis.py`, `S1_SIGMA0_PIPELINE.md`, `tests/test_geo_s1_sigma0.py`. Modified: `agropilot_geo/geometry.py` (added `to_wgs84`, `declared_crs`; existing functions unchanged).
- Tests: `python -m pytest geospatial-snehendu/tests -q` -> 40 passed (18 new, synthetic GEE-style rasters). agents-devesh 22 passed. Secret scan clean. GEE script passes a JS syntax check, but has **not been run in Earth Engine yet**.
- Not verified yet: real GEE export; Devesh's ML adapter (not pushed to GitHub) against real VV/VH; result.json field names agreed with Amit.
- Next: run the GEE script, attach the exported VV/VH/metadata, run `run_s1_field_analysis.py`, send VV/VH to Devesh for adapter inference, rerun with `--ml-mask/--ml-prob/--ml-result`.
