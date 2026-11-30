# Task Tracker

Statuses: TODO / IN_PROGRESS / BLOCKED / DONE. Do not mark DONE without evidence.

## Cross-team
- [ ] Confirm folder ownership and branch names — All
- [ ] Agree API contract — Members 1, 2, 3, 4
- [ ] Agree geospatial evidence schema, units, dates and null semantics — Members 2 and 3
- [ ] Agree backend-to-agent invocation — Members 1 and 3
- [ ] Verify demo crop, district, dates and usable imagery — Members 2 and 3
- [ ] Verify AWS permissions, budget alerts and deployment approach — Member 1

## Member 1 — Backend and Cloud
- [ ] Confirm backend framework/runtime.
- [ ] Define request validation and job lifecycle.
- [ ] Define persistence model and access patterns.
- [ ] Implement agreed API endpoints.
- [ ] Configure secure AWS infrastructure and deployment.
- [ ] Add logging, error handling and budget monitoring.

## Member 2 — Geospatial
- [ ] Confirm initial area, crop and date range. (PROPOSED: Cauvery delta near Needamangalam, paddy, Aug-Nov 2026; catalogue availability checked 2026-11-28; candidate field still to be confirmed on imagery)
- [ ] Verify Sentinel-2 observations and data access. (Catalogue queries confirmed scenes exist; pixel reads from a networked machine still pending)
- [x] Implement geometry validation and imagery quality checks. (`geometry.py`, `evidence.imagery_quality`; tested)
- [x] Calculate NDVI with documented aggregation. (SCL mask + 20 m cloud buffer, BOA offset, field median/mean; tested)
- [x] Implement historical comparison/anomaly logic. (`anomaly.py`, `median_diff`, UNUSUAL_DECLINE flag; tested)
- [ ] Evaluate Sentinel-1 potential inundation method. (Implemented RTC VV threshold + same-orbit change test; needs visual check on a real flooded date)
- [x] Return evidence using agreed schema. (Validated by the real agents-devesh validator and pipeline in tests)
- [x] Map outputs for frontend: PNG overlays + Leaflet bounds + GeoTIFFs.
- [x] Secret-scanning hooks, CI workflow and hardened `.gitignore`.
- [x] Export real Sentinel-1 VV/VH Sigma0 dB from GEE and validate both pairs (2026-11-30; validator exit 0, all cross-checks match).
- [x] Threshold field analysis on real S1 pairs (2026-11-30; demo field only: NO_SURFACE_WATER_DETECTED both dates, COMPARED, NO_CLEAR_CHANGE).
- [x] Validator: file-name date/role/polarisation vs metadata, metadata CRS/transform vs raster; GEE `FIELD_VERIFIED` export guard (tested).
- [ ] Visually verify or redraw the demo field polygon, then re-export with `FIELD_VERIFIED = true`.
- [x] Rerun field analysis with Devesh's real ML outputs, both dates (2026-11-30; demo field; ML EXPERIMENTAL: field 54 px on 09 Nov, 3 px on 21 Nov; threshold 0 px both dates; no ground truth).
- [x] ML acceptance safeguards: same acquisition and grid, adapter status, `--prev-ml-result` with same checkpoint and threshold, experimental + chip/field labels (`ml_integration.py`, 23 new tests).
- [ ] Ground truth or independent check for the Cauvery delta before ML output is shown to farmers.
- [ ] Agree `result.json` -> `evidence.flood_analysis` mapping with Members 1 and 3.
- [ ] Design and implement dynamic field retrieval (any drawn polygon; S1 + S2): architecture proposed 2026-11-30.

## Member 3 — AI and Agents
- [x] Inspect existing `agents-devesh/` code and dependencies.
- [ ] Agree evidence schema with Member 2.
- [ ] Agree invocation interface with Member 1.
- [x] Implement input validation and normalisation.
- [x] Implement deterministic report fallback.
- [ ] Verify Bedrock access; add provider adapter if feasible. (Interface & placeholder `BedrockLLMProvider` added; live Bedrock call pending verification)
- [x] Implement orchestrator and report generation. (Deterministic pipeline complete; live LLM integration pending)
- [x] Add evidence-grounding and output-validation tests.
- [x] Test English and Tamil output. (Verified with synthetic test fixtures)
- [ ] Integrate with backend and test failure paths.
- [x] ML water-screening baseline: Python 3.13 CUDA env verified on RTX 4050; all 431 official hand-labelled Sen1Floods11 pairs downloaded (`0` failures); augmentation ablation complete — `exp1_no_aug` (test `IoU=0.5333`, `Dice=0.6956`) vs `exp2_augmented` (test `IoU=0.5402`, `Dice=0.7015`). Augmented model preferred (`Precision +1.59%`). Next: threshold tuning or longer training (Exp 3).
- [x] Sentinel-2 data pipeline (2026-11-29): all 431 official-split `S2Hand` chips downloaded and audited (431/431 grid-aligned with S1/labels; L1C TOA, 13 bands); B4/B8 reflectance, nodata + cloud-suspect masking, NaN-safe NDVI, provenance/dates; paired S1+S2 dataset with validity masks; 5-channel U-Net config; controlled training + comparison scripts; 12 tests OK; GPU pass + smoke run verified.
- [x] Exp 3 `exp3_multimodal_s1s2` trained (656 s) and compared with `exp2_augmented` on valid: all IoU 0.6442 vs 0.5071; S2-valid 0.6923 vs 0.5114; S2-invalid 0.3764 vs 0.4702 (worse). Not promoted; high epoch variance, single seed.
- [x] Exp 4 (S1+S2, no validity channel) trained (561 s) and compared: overall IoU 0.5251 (Exp 2 0.5071, Exp 3 0.6442); clear S2 0.5448; cloudy S2 0.2670 (recall 0.33). Validity channel helps; neither multimodal model robust without S2.
- [x] Seed-7 runs for Exp 2/3/4 (403 / 627 / 617 s) + six-model validation comparison: IoU Exp 2 0.5071/0.5174, Exp 3 0.6442/0.4641, Exp 4 0.5251/0.5404 (s42/s7). Exp 3 pooled gain not reproduced; Exp 2 remains reference.
- [ ] Approval pending: reduce training/selection instability (smoothed/loss-based selection, LR schedule) + S2-dropout for cloud robustness, ≥ 3 seeds; routing evaluation only if a stable multimodal model emerges; test split once after model choice.
- [x] S1 inference pipeline (2026-11-29): `inference.py`, `geotiff_io.py`, `field_stats.py`, `infer_s1.py` CLI, `inference_demo.py`; provisional model Exp 2 seed 7. Pooled counts over 86 valid chips identical to existing evaluation; georeferenced GeoTIFF outputs aligned; exact field-area stats; 19 new tests (31/31 ML tests OK). See `agents-devesh/ml/INFERENCE.md`.
- [ ] Run one real operational Sentinel-1 GRD scene (σ⁰ dB, VV+VH) end-to-end — blocked on retrieval code (geospatial module empty) and CDSE/Sentinel Hub credentials.
- [ ] Map inference output to the agent `FloodAnalysis`/proposed `WaterAnalysis` evidence (after contract approval).
- [x] pyproj not needed: WGS84 polygon -> WGS84 UTM projection in pure numpy (`geo_projection.py`, < 1 mm vs Snyder; reproduces the GEE grid exactly) (2026-11-30).
- [x] Real Needamangalam S1 pairs (2026-11-21, 2026-11-09) run end to end; GEE LZW read by a built-in lossless decoder, bit-identical to the verified DEFLATE copies (2026-11-30).
- [x] Field-level inference for any farm polygon: `run_field` / `ml_adapter.py --field` / `run_field_batch.py`; `ml_field_result.json` contract in `agents-devesh/ml/FIELD_INFERENCE_CONTRACT.md`; 17 new tests (66/66 ML OK). Demo field matches the geospatial module (224 px, 3 water px, 2.359 ha) (2026-11-30).
- [x] Confidence caps (2026-11-30): synthetic evidence -> LOW, experimental/ML water method -> LOW, no provenance sources -> MEDIUM; an LLM report claiming more confidence than the evidence supports is rejected (24/24 agent tests OK).
- [ ] Team agreement on the `ml_field_result.json` v1 contract (Amit, Snehendu); answers to the backend's six questions sent 2026-11-30.
- [ ] Package `agents-devesh/ml` as an importable package (top-level module names may collide in a shared worker) - needs approval.
- [ ] Local validation (field visits / optical cross-checks) for Cauvery-delta fields; no local accuracy claim is possible yet.
- [ ] Team review of `agents-devesh/ml/proposals/PRODUCT_INTEGRATION_PROPOSAL.md` (ownership matrix, architecture, API/contracts) — All.

## Member 4 — Frontend
- [ ] Confirm frontend framework and run instructions.
- [ ] Implement field selection/drawing.
- [ ] Add crop, date and language inputs.
- [ ] Integrate create-job/status/result APIs.
- [ ] Display approved indicators and observation dates.
- [ ] Display report, confidence and limitations.
- [ ] Test loading, error and responsive states.

## End-to-end acceptance
- [ ] Valid field request creates a job.
- [ ] Geospatial returns real quality-checked observations.
- [ ] Weather is included or clearly marked unavailable.
- [ ] Reporter uses only supplied evidence.
- [ ] Frontend displays metrics, report and limitations.
- [ ] No secrets are committed. (Pre-commit/pre-push scanner + CI added 2026-11-28; each member must run `sh scripts/setup_git_hooks.sh`; owner should enable GitHub push protection)
- [ ] Demo can be repeated reliably.
