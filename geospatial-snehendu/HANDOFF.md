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

## Checkpoint: first real Sentinel-1 data + validator hardening (2026-11-30)
- Branch: `feature/geospatial-integration` (uncommitted changes; nothing committed, pushed or merged).
- Real inputs (originals untouched): `C:\AgroPilot-data\Needamangalam\` -> copied (sha256 identical) to the gitignored
  `geospatial-snehendu/data/gee_s1/needamangalam/`:
  - `latest_{VV,VH}_20261121.tif` + `latest_metadata_20261121.csv`: `S1D_IW_GRDH_1SDV_20261121T003150_..._00AA46_F82E`
  - `previous_{VV,VH}_20261109.tif` + `previous_metadata_20261109.csv`: `S1D_IW_GRDH_1SDV_20261109T003151_..._00A43F_CC3F`
  - Both DESCENDING, relative orbit 92 (written by GEE as `92.0`), Sentinel-1D, 256x256 float32, EPSG:32644,
    transform `10,0,326040,0,-10,1193460`, NoData -9999 (0 NoData pixels).
- Validation: `validate_s1_pair.py` exit 0 for both pairs, 0 errors, 0 warnings, including new cross-checks (file
  dates = acquisition_start = product-ID date; roles; band descriptions VV/VH; metadata CRS/transform = raster).
  Negative check latest VV + previous VH -> exit 1 with 4 errors.
- Field analysis (threshold only; field = **unverified candidate polygon** from `examples/sample_request.json`, 2.359 ha):
  output `geospatial-snehendu/outputs/real_s1_threshold/field_demo_field_cauvery_delta_01/` (gitignored).
  status COMPLETED, provenance REAL, coverage 1.0, 224/224 field pixels valid, NoData 0%; both dates
  NO_SURFACE_WATER_DETECTED (field VV median -10.39 dB latest / -9.51 dB previous; 0 raw pixels < -18 dB);
  temporal COMPARED, NO_CLEAR_CHANGE; warning that the field boundary is not recorded as verified.
- Code changes: `agropilot_geo/s1_sigma0.py` (check_acquisition_consistency, check_metadata_grid, band description),
  `agropilot_geo/s1_field_pipeline.py` (relative_orbit normalised to int; `field_boundary_verified` + warning),
  `gee/export_s1_vv_vh.js` (FIELD_VERIFIED guard default false; full preprocessing note; `field_verified` column),
  `validate_s1_pair.py` (docstring), `tests/test_geo_s1_sigma0.py` (+13 tests), `S1_SIGMA0_PIPELINE.md`.
- Tests: `python -m pytest geospatial-snehendu/tests -q` -> 54 passed; agents-devesh -> 22 passed; `node --check` OK.
  (Run in a scratch venv: Python 3.13 + requirements.txt + pytest; the system Pythons lack rasterio/pytest.)
- Not done: ML outputs (Devesh's inference adapter not on any branch); visual verification of the field polygon;
  backend mapping of result.json; dynamic field retrieval (architecture only).

## Checkpoint: real ML outputs integrated + acceptance safeguards (2026-11-30, later)
- Branch `feature/geospatial-integration`; all changes uncommitted (nothing committed, pushed or merged).
- ML inputs (read in place, not copied): `<agents worktree>/agents-devesh/ml/outputs/real_s1/needamangalam_{20261121,20261109}/`
  (`water_mask.tif`, `probability.tif`, `ml_result.json`). Both adapter status COMPLETED, within_validated_domain true,
  checkpoint `s1_unet_exp2_seed7@sha256:cd378a974d5a`, threshold 0.5. The ML runs used the DEFLATE copies in
  `C:\AgroPilot-data\Needamangalam\deflate_copies\`, which are pixel-identical to the raw LZW exports (checked).
- New `agropilot_geo/ml_integration.py`: (a) product ID, date/time, CRS/transform/size checks (off-grid masks rejected,
  not resampled); (b) only status COMPLETED accepted, FAILED/NO_VALID_DATA reported as such; (c) `--prev-ml-result`
  with same checkpoint_id and threshold; (d) `experimental` labels, `scope: field` vs `scope: chip` (`chip_*` keys).
  `s1_field_pipeline.py` and `run_s1_field_analysis.py` use it (`--prev-ml-result`, `--prev-ml-prob`).
  The raw `adapter_result` is no longer embedded in result.json (the file is in `water/ml_result.json`).
- Tests: geospatial 77 passed (54 before + 23 new in `tests/test_geo_ml_integration.py`; 2 old ML tests rewritten to the
  new contract: minimal ml_result.json no longer accepted, off-grid mask now rejected). agents-devesh 22 passed,
  secret-scan tests 9 passed, `secret_scan.py --all` clean, `node --check` OK.
- Real run (demo field, unverified polygon): `outputs/real_s1_ml/field_demo_field_cauvery_delta_01/`. Threshold 0 px both
  dates; ML field 54/224 px (24.11%) on 09 Nov, 3/224 px (1.34%) on 21 Nov, comparison COMPARED/DECREASE (experimental).
  The ML chip figures (27.52% / 16.42%) cover the whole raster, not the field. ML-water pixels in the field have VV median
  -10.6 dB (09 Nov), consistent with the documented low-VH false-positive mode; no ground truth to decide.
- Open: verify or redraw the field; ground truth for the Cauvery delta; result.json -> flood_analysis mapping (Members 1/2/3);
  commit the adapter (Devesh) so the contract is in git; dynamic field retrieval.

## Checkpoint 2026-11-30: submission demo run (no new features)

- **Clean rerun:** `outputs/demo_final/field_demo_field_cauvery_delta_01/` (gitignored).
  - Both validators exit 0.
  - Analysis exit 0.
  - `pytest tests` 77 passed.
- **Command:** see `S1_SIGMA0_PIPELINE.md` §5.5, with `--out geospatial-snehendu/outputs/demo_final`.
- **Dependencies:** `geospatial-snehendu/requirements.txt` (numpy, rasterio, shapely, Pillow, requests). No Smart App Control block observed.
- **Backend status:**
  - `backend_amit` `evidence_service._geospatial_part` still uses the synthetic fixture (`GEOSPATIAL_MODE=fixture`; any other mode raises NotImplementedError).
  - `result.json` therefore reaches nobody until Amit adds the `water.sigma0_threshold` / `water.ml_surface_water` mapping drafted in his `docs/RESULT_AND_JOB_CONTRACT.md`. Its keys already exist in `result.json`.
  - Note for that mapping:
    - ML model fields are in `water_analysis.ml_segmentation.provenance`, not `adapter_result`.
    - ML status can be `COMPLETED | FAILED | NO_VALID_DATA | REJECTED`.
    - Chip numbers are in `chip_statistics` (scope "chip"; never field).

## Checkpoint 2026-11-30: dynamic processing for any polygon

- **Contract for Amit:** `GEOSPATIAL_CONTRACT.md`.
- **New files:**
  - `agropilot_geo/gee_s1.py`: `fetch_s1_sigma0_pair`, a Python port of `gee/export_s1_vv_vh.js`.
  - `agropilot_geo/field_request.py`: `analyse_field_request` and the manifest.
  - `run_field_request.py`
  - `tests/test_geo_gee_s1.py`: 22 tests.
- **Changed files:**
  - `s1_field_pipeline.py`: `acquisition.field_boundary_source` / `retrieval_method`; a request-polygon warning replaces the demo warning.
  - `__init__.py`: exports.
  - `pyproject.toml`: `[ee]` extra.
- **Tests:** geospatial 99 passed; agents 22 passed; secret scan clean. The Needamangalam demo rerun gives identical `water_analysis` and `temporal_comparison`.
- **Live (2026-11-30), Ludhiana PB (EPSG:32643, 8.5 ha) and Bhimavaram AP (EPSG:32644, 4.4 ha):**
  - S2 and gamma0 are real.
  - All 15 scene footprints cover their field.
  - 0 output pixels outside the polygon.
  - 8 invalid-input cases rejected; ocean and monsoon cases give `CLOUDY` / `NOT_ANALYSED`.
- **BLOCKED:** live Earth Engine returns "Earth Engine API has not been used in project … or it is disabled". The user must enable or register an EE project. `gee_s1` is tested offline only.
- **Open bug, not fixed (needs approval):** clear dark water gives NDVI NaN, which is reported as `CLOUDY` (`ndvi.py` `analyse_scene`).

## Checkpoint 2026-11-30: optional ML field inference integrated

- **New files:**
  - `agropilot_geo/ml_field.py`: lazy adapter loading via `AGROPILOT_ML_PATH`, one load per process; metadata from the CSV; `run_field_ml`; `check_ml_field_result`.
  - `tests/test_geo_ml_field.py`: 30 tests.
- **Changed files:**
  - `s1_field_pipeline.py`: `ml_field_result=` / `prev_ml_field_result=`; agreed keys `ml_field_result`, `ml_field_result_rejected`, `cross_check`, `statistics: null`; field-based comparison with `comparison_max_report_confidence`.
  - `field_request.py`: runs ML after the fetch; manifest `ml_surface_water`.
  - `run_field_request.py`: `--ml`, `--no-ml`, `--ml-path`.
  - `run_s1_field_analysis.py`: `--ml-field-result`, `--prev-ml-field-result`.
  - `GEOSPATIAL_CONTRACT.md`: §3a.
- **Tests:** geospatial 129 passed; agents 22 passed; secret scan clean. The demo without the new options gives identical `water_analysis`, `temporal_comparison`, warnings and `map_layers`.
- **Real-model check:** real exports plus Devesh's real checkpoint through `analyse_field_request`, using an injected source (not live Earth Engine).
  - Both dates accepted via `geometry_sha256`; deltas 0/0/0.
  - Field water: 1.27 % (21 Nov) and 24.59 % (9 Nov). Comparison `DECREASE`, confidence `LOW`.
  - Torch was installed into the scratch test venv only.
- **Bug found and fixed during the real run:** the date check compared `YYYYMMDD` with `YYYY-MM-DD` and wrongly rejected both real results.

## Checkpoint 2026-11-30: LIVE Earth Engine + automatic ML verified

- **Earth Engine:** works with the user's Earth Engine project, passed as `--ee-project`. Credentials are in `~/.config/earthengine`; the gcloud default project is NOT Earth Engine-enabled.
- **Live runs** (outputs gitignored):
  - `outputs/gee-ml-live-verification-001`: Needamangalam, ML. Downloads are pixel-identical to the manual exports; ML 1.27 % / 24.59 %, `DECREASE`, LOW.
  - `outputs/gee-ml-live-verification-002`: Bhimavaram, ML. Orbit 19, 28 Nov / 16 Nov; ML 0 % / 0 %, `NO_CLEAR_CHANGE`, LOW.
  - `-000-projectvenv` and `-002-noml`: baselines. Gamma0, sigma0 and `evidence.json` are identical with and without ML.
- **Environment gap:** the project `.venv` has `ee` and `rasterio` but no `torch`/`tifffile`, so ML reports `FAILED` there and everything else completes. The full ML chain ran in a venv with CPU torch and tifffile. Fix: install `torch` (CPU) and `tifffile` into the worker or project environment.
- **Minor gap:** the manifest `maps` list omits the ML overlay. It exists in `sigma0/field_<id>/result.json` `map_layers.ml`.
