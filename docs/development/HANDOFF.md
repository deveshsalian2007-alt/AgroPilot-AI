# Development Handoff

Last updated: 2026-11-27

## Project
AgroPilot AI — satellite-based crop-risk advisor for small Indian farms.

## Ownership
- Member 1: `backend-amit/`, `infrastructure-amit/`
- Member 2: `geospatial-snehendu/`
- Member 3: `agents-devesh/`
- Member 4: `frontend-mehul/`
- `shared/` and architecture contracts require coordination.

## Last verified repository state
A VS Code Explorer screenshot showed the top-level folders and AI subfolders. This confirms visible folder names only. The actual code contents and Git status have not been inspected for this handoff.

## Current objective
Agree module boundaries and API/evidence interfaces before implementing tightly coupled features.

## Next steps
1. Inspect actual files and dependencies in every module.
2. Confirm backend and frontend framework/runtime.
3. Review `API_CONTRACT.md` with all members.
4. Members 2 and 3 finalise geospatial evidence schema.
5. Members 1 and 3 agree how backend invokes agents.
6. Member 3 builds a small deterministic reporter and tests it.
7. Update this file with actual changed files and test outcomes.

## Important cautions
The architecture/API docs are proposals until approved. Example JSON is placeholder data. Bedrock and satellite access must be verified. Inspect `git status` before switching branches or tools; preserve uncommitted work.

## Session checkpoint template
- Date/time: 2026-11-27T10:10+05:30
- Person/AI: Member 3 / Antigravity
- Branch: `feature/agents`
- Goal: Real data audit, production data safeguards (`production_mode`), and ML dataset feasibility assessment
- Files created/modified/deleted:
  - Created (this phase): `docs/development/DATA_AUDIT_AND_ML_DATASETS.md`
  - Modified (this phase): `agents-devesh/tools/input_validator.py`, `agents-devesh/orchestrator/pipeline.py`, `agents-devesh/tests/test_agent_pipeline.py`, `docs/development/HANDOFF.md`
- Completed / Integration readiness:
  - Audited all data sources in `agents-devesh/` (synthetic fixtures strictly isolated to `tests/`).
  - Added `production_mode=True` safeguard to `validate_raw_evidence()` and `run_agent_pipeline()` (rejects synthetic/mock/fixture markers and requires `provenance.sources` for measured values); non-production mode explicitly labels synthetic data in `validation_warnings` and `report.limitations`.
  - Documented ML dataset feasibility for crop stress (Sentinel-2 L2A / Planetary Computer / GEE, AI4Copernicus/Zenodo) and flood/water detection (`Sen1Floods11`).
- Tests and exact results:
  - `python -m unittest discover -s agents-devesh/tests -t agents-devesh -v` -> Ran 22 tests in 0.007s, OK (offline synthetic fixtures).
  - `python agents-devesh/tests/smoke_test.py` -> `SMOKE OK [SYNTHETIC_INTEGRATION_EVIDENCE]: job_id=synthetic-job-001 status=COMPLETED confidence=HIGH mode=deterministic`.
- Decisions awaiting Amit & Snehendu:
  - Amit: runtime/framework, direct Python call vs HTTP wrapper, Open-Meteo ownership, `AgentResult` -> API/DB mapping, job trigger/retrieval flow.
  - Snehendu: satellite evidence generation, exact NDVI/flood/imagery-quality/provenance/null fields, sample Sentinel-2/1 JSON payload.
- Errors/blockers: `boto3`/Bedrock unverified; `backend-amit/` and `geospatial-snehendu/` not yet implemented.
- Exact next task: Test Snehendu's first real or sample Sentinel-2/1 evidence JSON using `python agents-devesh/tests/smoke_test.py <path/to/evidence.json>` and lock the schema in `shared/api_schemas/`.

## ML checkpoint — 2026-11-28

- Goal: first Sentinel-1 water-segmentation baseline using the official Sen1Floods11 hand-labelled benchmark and a lightweight U-Net in `agents-devesh/ml/`.
- Repository state before work: four untracked ML files existed (`__init__.py`, `unet.py`, `explore_dataset.py`, `download_dataset.py`). They are not committed or staged.
- Verified hardware/runtime: `python` is Python 3.14.7; the launcher shows no Python 3.13 installation; the active interpreter has no `torch`, `torchvision`, `numpy`, `tifffile`, or `matplotlib`. `nvidia-smi` reports an NVIDIA GeForce RTX 4050 Laptop GPU with 6,141 MiB VRAM, driver 592.82, and CUDA 13.1. Therefore CUDA/PyTorch has not been verified and `python agents-devesh/ml/unet.py` fails at `import torch`.
- Verified official data access: the GCS split CSVs at `gs://sen1floods11/v1.1/splits/flood_handlabeled/` were accessible. They contain 252 train, 89 validation, and 90 test pairs. C: has 170,856,984,576 bytes (~159 GiB) free.
- Changed `agents-devesh/ml/download_dataset.py`: replaced unverified HuggingFace mirror probing and hard-coded overlapping split lists with official GCS v1.1 manifest parsing. The script is manifest-only by default and requires `--download` before retrieving any GeoTIFFs.
- Data created: only three official CSV manifests in `agents-devesh/ml/data/splits/` (23,236 bytes total); no `.tif` imagery, checkpoints, model weights, or training outputs were created.
- Tests/checks: `python -m py_compile agents-devesh/ml/download_dataset.py agents-devesh/ml/explore_dataset.py agents-devesh/ml/unet.py` passed. `python agents-devesh/ml/download_dataset.py --probe-only` retrieved and validated the three manifests. `python -m unittest discover -s agents-devesh/tests -t agents-devesh -v` ran 22 tests in 0.008s: OK.
## ML checkpoint — 2026-11-28 (continued)

- **Environment verified (`agents-devesh/ml/.venv`)**: Python 3.13, `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `numpy 2.5.4`, `tifffile 2026.11.26`, `matplotlib 3.11.2`. `torch.cuda.is_available() == True` on `NVIDIA GeForce RTX 4050 Laptop GPU` (6 GB VRAM).
- **Bounded real data sample downloaded**: 6 official Sen1Floods11 v1.1 `S1Hand` + `LabelHand` pairs (2 train: `Ghana_103272`, `Ghana_1078550`; 2 valid: `Ghana_24858`, `Ghana_5079`; 2 test: `Ghana_313799`, `Ghana_895194`), 0 failures.
- **Data exploration findings (`agents-devesh/ml/explore_dataset.py`)**:
  - Shapes/dtypes: `S1Hand` `[512, 512, 2]` `float32`, `LabelHand` `[512, 512]` `int16`, 0 `NaN`s in S1 bands.
  - Global value ranges: VV `[-39.31, 8.59]` dB, VH `[-47.43, -1.38]` dB.
  - Pixel distribution: 27,079 water (`1`), 1,253,648 non-water (`0`), 292,137 nodata (`-1`) -> 2.11% water (~1:46.3 class imbalance).
  - Critical finding: `Ghana_5079` is 100% nodata (`-1`, 262,144/262,144 pixels); `dataset.py` skips all-nodata chips (`skip_all_nodata=True`) to avoid NaN loss.
  - Saved 6 preview PNGs under `agents-devesh/ml/data/previews/` and visually confirmed spatial alignment of VV/VH water bodies with masks.
- **U-Net & training pipeline prepared**:
  - Validated `UNet` (7,762,753 params) on RTX 4050: `256x256` batch=2 forward pass peak VRAM `375.06 MB`; `512x512` batch=2 forward pass peak VRAM `1,750.82 MB`.
  - Created `agents-devesh/ml/dataset.py`, `agents-devesh/ml/train.py`, and `agents-devesh/ml/evaluate.py` (fixed S1 dB clip/standardization, official CSV split isolation, `-1` nodata masking, masked BCE+Dice loss with `pos_weight`, AMP mixed precision).
  - Dry-run single-batch forward+backward on RTX 4050 (`Ghana_103272`, `256x256`) succeeded: `loss=0.7775`, peak VRAM `222.45 MB`.
  - Existing agent suite: `python -m unittest discover -s agents-devesh/tests -t agents-devesh -v` -> 22 tests OK.
- **Full hand-labelled training & test evaluation (2026-11-28)**:
  - Pre-training checks: official split CSVs verified disjoint (`train=252`, `valid=89`, `test=90`, `0` overlaps); all-nodata chips excluded (`train=251`, `valid=86`, `test=89`); `masked_bce_dice_loss` verified to ignore masked/`-1` pixels.
  - Downloaded all 431 official hand-labelled Sen1Floods11 `S1Hand` + `LabelHand` pairs (`failures=0`; no weakly labelled data downloaded).
  - Trained `UNet(in_channels=2, base_channels=32, num_levels=4)` (`7,762,753` params) for 15 epochs (`batch_size=2`, `crop_size=256`, `AdamW lr=1e-3`, `pos_weight=10.0`, CUDA AMP on RTX 4050).
  - Best validation checkpoint (Epoch 15): `train_loss=0.7538`, `val_loss=0.6461`, `val_IoU=0.5071`, `val_Dice=0.6730`, `val_Precision=0.5519`, `val_Recall=0.8622`.
  - Held-out `test` evaluation (`89` chips, `threshold=0.5`, after model selection): `test_loss=0.6739`, `IoU=0.5402`, `Dice=0.7015`, `Precision=0.5916`, `Recall=0.8615`.
  - Artifacts saved: `agents-devesh/ml/checkpoints/unet_best.pt`, `agents-devesh/ml/checkpoints/training_history.json`, `agents-devesh/ml/checkpoints/eval/metrics_test.json`, and 4 preview PNGs under `agents-devesh/ml/checkpoints/eval/`.
- **Augmentation ablation (2026-11-29)**:
  - Root cause finding: original `train.py` hardcoded `augment=True`, so the first run already used augmentation; a proper ablation was run retroactively.
  - `exp1_no_aug` (`--no-augment`, 15 epochs, seed 42): Best val (Epoch 10) `IoU=0.5000`, `Dice=0.6667`, `P=0.5357`, `R=0.8822`. Test: `IoU=0.5333`, `Dice=0.6956`, `P=0.5757`, `R=0.8787`.
  - `exp2_augmented` (`--augment`, 15 epochs, seed 42): Best val (Epoch 15) `IoU=0.5071`, `Dice=0.6730`, `P=0.5519`, `R=0.8622`. Test: `IoU=0.5402`, `Dice=0.7015`, `P=0.5916`, `R=0.8615`.
  - Augmentation impact (test): IoU `+0.70%`, Dice `+0.59%`, Precision `+1.59%`, Recall `−1.72%`. Augmented model selected as the preferred baseline.
  - Artifacts: `checkpoints/exp1_no_aug/unet_best.pt`, `checkpoints/exp2_augmented/unet_best.pt`, respective `training_history.json` and `eval/metrics_test.json` files and 4 prediction PNGs each.
- **Exact next step**: Threshold tuning on `valid` split, or longer training with LR scheduling (`Experiment 3`), before integrating surface-water screening inference into `geospatial-snehendu/` / `agents-devesh/`.

## ML checkpoint — 2026-11-29 (Sentinel-2 pipeline; Member 3 / Claude Code, took over from Antigravity)

- **Branch**: `feature/agents`. Nothing committed/pushed. Work only in `agents-devesh/ml/` + `docs/development/`.
- **Verified before work**: `exp1_no_aug` (best epoch 10, val Dice 0.6667, test IoU 0.5333/Dice 0.6956) and `exp2_augmented` (epoch 15, val Dice 0.6730, test IoU 0.5402/Dice 0.7015) checkpoints load and match the README; CUDA available on the RTX 4050.
- **Data downloaded**: all 431 official-split `S2Hand` chips (`agents-devesh/ml/data/S2Hand/`, ~939 MB, 0 failures) + `data/metadata/Sen1Floods11_Metadata.geojson`. Split CSVs unchanged (byte-identical). Full audit in `DATA_AUDIT_AND_ML_DATASETS.md` §5.
- **Files created** (`agents-devesh/ml/`): `s2_preprocessing.py`, `multimodal_dataset.py`, `multimodal_unet.py`, `train_multimodal.py`, `evaluate_multimodal.py`, `validate_s2_pipeline.py`, `visualize_multimodal.py`, `test_s2_pipeline.py`, `.gitignore` (ignores downloaded imagery + `wheelhouse/` only).
- **Files modified**: `agents-devesh/ml/download_dataset.py` (new opt-in `--modalities`, `--metadata`, `--workers`; default S1Hand+LabelHand behaviour unchanged), `agents-devesh/ml/README.md`, this file, `TASK_TRACKER.md`, `PROJECT_STATUS.md`, `DATA_AUDIT_AND_ML_DATASETS.md`. `dataset.py`, `train.py`, `unet.py`, `evaluate.py` and all checkpoints untouched.
- **Tests / checks (actual results)**:
  - `.venv/Scripts/python.exe -m unittest agents-devesh/ml/test_s2_pipeline.py agents-devesh/ml/test_ml_pipeline.py` → 12 tests OK (9 new, 3 existing).
  - `validate_s2_pipeline.py --stats` → 431/431 S2 present, grid-aligned, band order OK, inside event polygon; 0 problems; NDVI range −0.597…0.886; train Red/NIR mean `[0.1011, 0.2517]`, std `[0.0465, 0.0846]`.
  - Real batch (train, crop 256, augment): image `(2,5,256,256)` finite; NDVI finite ⇔ `s2_valid_mask`. GPU forward+backward (AMP) OK: 5-ch 253 MB peak, 4-ch 305 MB peak.
  - Smoke run `train_multimodal.py --epochs 1 --max-train-batches 20` (scratch dir, discarded) completed; `evaluate_multimodal.py --split valid` reproduced `exp2_augmented` val IoU 0.5071 / Dice 0.6730 / P 0.5519 / R 0.8622 exactly.
  - 12 real-chip previews in `agents-devesh/ml/outputs/s2_previews/` visually checked (alignment of river/flood features across NIR, NDVI and mask; cloud/nodata hatched with no values).
- **Not done**: the full multimodal training run; test-split comparison. No claim that S1+S2 is better.
- **Open decisions**: whether to commit the ~30 MB `.pt` checkpoints and `outputs/` PNGs (not ignored); whether S2 L1C-derived NDVI should ever reach farmer reports (recommend no — production NDVI should come from L2A via Member 2).
- **Exact next steps**:
  1. `agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/train_multimodal.py --checkpoint-dir agents-devesh/ml/checkpoints/exp3_multimodal_s1s2` (same settings as exp2; ~same runtime as exp2).
  2. `agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/evaluate_multimodal.py --split valid --multimodal-checkpoint agents-devesh/ml/checkpoints/exp3_multimodal_s1s2/unet_best.pt` — compare `all`, `s2_valid`, `s2_invalid`.
  3. Optional ablations on valid only: `--no-s2-validity-channel` (4-ch), `--no-cloud-mask`, `--warm-start-from agents-devesh/ml/checkpoints/exp2_augmented/unet_best.pt`; ideally ≥ 2 seeds each since val differences so far are < 1%.
  4. Only after fixing the model choice on valid: run once with `--split test`.

## ML checkpoint — 2026-11-29 (Exp 3 training + integration proposal; Member 3 / Claude Code)

- **Branch**: `feature/agents`; previous S2 work was committed by the owner as `27b3efb`. Nothing new committed/pushed.
- **Readiness checks done**: 431 S1/S2/label files present; split CSVs unchanged; `train_multimodal.py` defaults compared field-by-field with the args stored in `exp2_augmented/unet_best.pt` (identical except intended S2 inputs/validity channel/cloud mask); 12 ML unit tests OK; GPU idle (0/6141 MiB); exp3 dir did not exist before training.
- **Exp 3 trained**: `train_multimodal.py --checkpoint-dir agents-devesh/ml/checkpoints/exp3_multimodal_s1s2` → exit 0, 656 s. Best val epoch 6: train_loss 0.7314, val_loss 0.5176, IoU 0.6442, Dice 0.7836, P 0.6894, R 0.9075 (Exp 2 best: epoch 15, IoU 0.5071, Dice 0.6730).
- **Same-pixel comparison** (`evaluate_multimodal.py --split valid`, saved `checkpoints/exp3_multimodal_s1s2/comparison_valid.json`): S2-valid IoU 0.6923 vs 0.5114 (Exp 3 better); **S2-invalid IoU 0.3764 vs 0.4702 (Exp 3 worse, FP +48%)**. S2-invalid val pixels are 7.6% and 51% come from 3 Paraguay cirrus chips.
- **Variance caveat**: val Dice swings 0.48–0.78 (Exp 3) and 0.46–0.67 (Exp 2) between epochs; epoch-mean Dice 0.6099 vs 0.5687. Single seed each. Best-epoch numbers are optimistic.
- **Decision recorded**: Exp 3 not promoted; Exp 2 remains reference. Test split NOT used.
- **S1 checkpoints untouched**: sha256 prefixes unchanged (`unet_best.pt` 2720033dc4b5bbeb, `exp1_no_aug` 1efdcbaadbde4967, `exp2_augmented` 3712c417371b5352); `git status` shows no modified tracked files.
- **Created**: `agents-devesh/ml/checkpoints/exp3_multimodal_s1s2/` (4 files), `agents-devesh/ml/proposals/PRODUCT_INTEGRATION_PROPOSAL.md` (ownership matrix, architecture, data flow, external services, proposed API/contracts — **proposal only, nothing implemented outside agents-devesh**; move to `docs/architecture/` after team approval).
- **Modified**: `agents-devesh/ml/README.md`, this file, `TASK_TRACKER.md`, `PROJECT_STATUS.md`, `DATA_AUDIT_AND_ML_DATASETS.md`.
- **Exact next steps**:
  1. With approval, Exp 4: `train_multimodal.py --no-s2-validity-channel --checkpoint-dir agents-devesh/ml/checkpoints/exp4_multimodal_s1s2_no_validity` (~11 min), then `evaluate_multimodal.py --split valid ... --output .../exp4_multimodal_s1s2_no_validity/comparison_valid.json`.
  2. Second seed (`--seed 7`) for Exp 2/3/4 to measure variance before choosing.
  3. Evaluate a routing rule on validation (Exp 3 where S2 valid, Exp 2 where invalid) — needs a small addition to `evaluate_multimodal.py`.
  4. Team review of the integration proposal; then build `agents-devesh/ml/inference.py` returning the proposed `WaterAnalysis` evidence.

## ML checkpoint — 2026-11-29 (Exp 4; Member 3 / Claude Code)

- **Pre-checks**: branch `feature/agents`; Exp 2/Exp 3 checkpoints present; Exp 3 args confirmed (`s2_validity_channel=True`, `cloud_mask=True`, seed 42, Exp 2 hyperparameters); `--no-s2-validity-channel` supported; GPU idle; system RAM 1.2 GB free of 15.2 GB (10.6 GB virtual free; OneDrive using ~1.5 GB) — training ran fine.
- **Exp 4 trained**: `train_multimodal.py --no-s2-validity-channel --checkpoint-dir agents-devesh/ml/checkpoints/exp4_multimodal_s1s2_no_validity` → exit 0, 561 s, no warnings. Best epoch 11: train_loss 0.7987, val_loss 0.5704, IoU 0.5251, Dice 0.6886, P 0.5585, R 0.8977.
- **New script**: `agents-devesh/ml/compare_experiments.py` (pooled + per-event + per-chip comparison of N checkpoints on identical pixels). Output `agents-devesh/ml/outputs/experiment_comparison_valid.json`. Reproduces earlier Exp 2/Exp 3 numbers exactly.
- **Results (valid)**: overall IoU Exp 2 0.5071 / Exp 3 0.6442 / Exp 4 0.5251. Clear S2 (92.4%): 0.5114 / 0.6923 / 0.5448. Cloudy/missing S2 (7.6%): 0.4702 / 0.3764 / 0.2670 (Exp 4 recall 0.33 — misses water under cirrus, mainly Paraguay). Epoch-mean val Dice: 0.5687 / 0.6099 / 0.5325.
- **Conclusion**: validity channel helps use of genuine optical data; neither multimodal model is robust when S2 is missing. Candidate strategy: Exp 3 on clear S2 + Exp 2 S1-only fallback (derived routing IoU 0.6636, optimistic). Not adopted until seed replication.
- **Checkpoints untouched**: sha256 prefixes `exp2_augmented` 3712c417371b5352, `exp3_multimodal_s1s2` f132a680c4b74fc7, `exp1_no_aug` 1efdcbaadbde4967, `unet_best.pt` 2720033dc4b5bbeb. Test split not used.
- **Next (awaiting approval)**: seed-7 runs of Exp 2/3/4 sequentially (~30–35 min total; commands in `agents-devesh/ml/README.md`), then implement routing evaluation in code, then one test-split evaluation of the chosen strategy.

## ML checkpoint — 2026-11-29 (seed-7 replication; Member 3 / Claude Code)

- **Pre-checks**: branch `feature/agents`; seed-42 training args read from each checkpoint's stored `args` — identical except modality flags; `train.py`/`train_multimodal.py` committed and unmodified since training; GPU idle. Seed-42 checkpoints MD5-verified unchanged after the runs.
- **Trained (sequential, only `--seed 7` changed)**: `train.py --augment --seed 7 --checkpoint-dir agents-devesh/ml/checkpoints/exp2_seed7` (403 s, exit 0); `train_multimodal.py --seed 7 --checkpoint-dir .../exp3_seed7` (627 s, exit 0); `train_multimodal.py --no-s2-validity-channel --seed 7 --checkpoint-dir .../exp4_seed7` (617 s, exit 0). No warnings.
- **Evaluated**: `compare_experiments.py --split valid --output agents-devesh/ml/outputs/experiment_comparison_valid_seeds.json --checkpoints exp2_s42=... exp2_s7=... exp3_s42=... exp3_s7=... exp4_s42=... exp4_s7=...`; new `agents-devesh/ml/summarize_seeds.py` → `outputs/seed_summary_valid.json`. Seed-42 numbers reproduced exactly.
- **Results (valid IoU, seed 42 / 7 / mean)**: Exp 2 0.5071 / 0.5174 / 0.5123; Exp 3 0.6442 / **0.4641** / 0.5541; Exp 4 0.5251 / 0.5404 / 0.5327 (Exp 4 s7 selected at epoch 1). Clear S2 mean: 0.5170 / 0.6213 / 0.5649. Cloudy S2 mean: 0.4722 / 0.2858 / 0.1336. Chip wins Exp 3 vs Exp 2: 69–6, 56–21.
- **Conclusion**: Exp 3's pooled gain did not reproduce (s7 over-predicts, FP 2.39 M); clear-sky/chip-level direction still favours Exp 3. Validity channel not consistently beneficial on pooled metrics. Both multimodal models fail under cloud in both seeds. Exp 2 S1-only remains the reference. Two seeds = preliminary evidence only. Details: `agents-devesh/ml/README.md` § Seed-7 replication.
- **Next (awaiting approval)**: address training/checkpoint-selection instability (smoothed or loss-based selection, LR schedule) and S2-dropout training for cloud robustness, with ≥ 3 seeds; test split remains untouched.

## ML checkpoint — 2026-11-29 (S1 inference + geospatial output; Member 3 / Claude Code)

- **Model**: Exp 2 seed 7 (`agents-devesh/ml/checkpoints/exp2_seed7/unet_best.pt`) provisional; Exp 2 seed 42 retained for comparison. No training run; no checkpoint modified (seed-42 hashes verified).
- **Created** (all in `agents-devesh/ml/`): `inference.py` (load/predict; reuses `UNet` + `preprocess_s1`; CPU/CUDA; tiling; nodata-safe; rejects multimodal checkpoints and linear-power input), `geotiff_io.py` (copies source geo tags verbatim; no invented CRS/transform), `field_stats.py` (exact WGS84 equal-area field and predicted-water areas with per-pixel polygon clipping), `inference_viz.py`, `infer_s1.py` (CLI), `inference_demo.py`, `test_inference.py` (19 tests), `INFERENCE.md`. README updated.
- **Commands**: `infer_s1.py --chip-id India_1018317 --field-geojson agents-devesh/ml/outputs/inference_demo/test_fields_India_1018317.geojson --output-dir agents-devesh/ml/outputs/inference_demo/cli_example/India_1018317`; `inference_demo.py`; `python -m unittest test_ml_pipeline.py test_s2_pipeline.py test_inference.py` → 31/31 OK.
- **Results**: pooled TP/FP/FN/TN over 86 validation chips identical to `compare_experiments.py` (seed 7 IoU 0.5174, seed 42 0.5071). 0.04 s/chip CUDA, 0.7 s CPU. India_1018317 (valid): IoU 0.853; synthetic test polygons 1.30 ha (100 % predicted water), 154.35 ha (88.7 %), 21.38 ha partly outside chip (53.3 %, flagged inconclusive). Error analysis: FP 1.43 M vs FN 0.34 M; 63 % of FN at label edges; most FP are dark-VH land (dry land, low cross-pol crop parcels) — relevant risk for paddy areas.
- **Outputs**: `agents-devesh/ml/outputs/inference_demo/` (`error_analysis_valid.json`, `per_chip_valid.csv`, `visualizations/` 8 PNGs, `cli_example/` GeoTIFFs + summaries + overlays).
- **Blocked**: no real operational S1 scene processed — `geospatial-snehendu/` and `shared/` are empty; CDSE/Sentinel Hub credentials not set up. Requirements for compatible input documented in `agents-devesh/ml/INFERENCE.md` §6. No pyproj: polygon must be in the raster CRS (EPSG:4326 exact).
- **Next**: (1) team decision on S1 retrieval (CDSE/Sentinel Hub, σ⁰ dB, EPSG:4326 10 m) and credentials; (2) run one real Cauvery-delta scene end to end; (3) map outputs to the evidence contract after approval.

## ML checkpoint — 2026-11-30 (field-level inference for any farm polygon; Member 3 / Claude Code)

- **Goal**: make S1 ML inference work for any farmer-selected polygon on the geospatial module's GEE VV/VH exports; define the contract for backend and geospatial; stop synthetic or experimental evidence from producing HIGH-confidence reports.
- **Created** (`agents-devesh/ml/`):
  - `geo_projection.py`: WGS84 <-> UTM with the Krueger 6th-order series. Under 1 mm against Snyder's series, matches the meridian-arc integral, and reproduces the GEE grid 326040/1193460 exactly. pyproj could not be used because Smart App Control blocks its DLL; this was not bypassed.
  - `field_inference.py`: `run_field`, writing `ml_field_result.json`, `field_water_mask.tif` and `field_coverage.tif`, with reliability flags and `max_report_confidence` LOW/INSUFFICIENT.
  - `run_field_batch.py`.
  - `test_field_inference.py` (17 tests).
  - `FIELD_INFERENCE_CONTRACT.md`.
- **Modified**:
  - `geotiff_io.py`: built-in TIFF LZW decoder, and `GeoReference.window`.
  - `ml_adapter.py`:
    - falls back to the LZW decoder automatically;
    - adds `run_field`, and `_run_core` returning arrays;
    - adds CLI `--field/--field-id/--field-crs`;
    - `ml_result.json` v1 is unchanged.
  - `field_stats.py`:
    - WGS84 polygons on UTM grids;
    - exact coverage computed only for boundary cells, equal to clipping every cell (tested);
    - centre-pixel counts;
    - probability statistics.
  - `test_ml_adapter.py`: the compression test now uses LERC.
  - In `agents-devesh/`:
    - `tools/input_validator.py`, `reporter/deterministic_reporter.py`, `reporter/output_validator.py`: confidence caps and the LLM over-claim check.
    - `tests/synthetic_fixtures.py`: `make_unmarked_evidence`.
    - `tests/test_agent_pipeline.py`, `tests/test_weather_tool.py`.
  - README, INFERENCE.md, TASK_TRACKER, PROJECT_STATUS.
- **Commands**:
  - `agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/run_field_batch.py agents-devesh/ml/outputs/field_runs/jobs.json --summary agents-devesh/ml/outputs/field_runs/summary.json` (9 jobs, all COMPLETED, CUDA).
  - Unit tests: ML 66/66 OK; agents (`python -m unittest discover -s agents-devesh/tests -t agents-devesh`) 24/24 OK.
- **Real results** (EXPERIMENTAL predicted surface water; original LZW GEE files; Exp 2 seed 7; threshold 0.5):

  | Field | 2026-11-09 | 2026-11-21 |
  |---|---|---|
  | demo_field_cauvery_delta_01 (2.359 ha) | 0.580 ha (24.6 %) | 0.030 ha (1.3 %) |
  | test_ne_parcel (4.410 ha, test polygon) | 3.289 ha (74.6 %) | 1.383 ha (31.4 %) |
  | test_south_block (6.740 ha, test polygon) | 0 ha (0.0 %) | 0 ha (0.0 %) |

  - `HIGH_MODEL_AMBIGUITY` is flagged on demo 11-09 and on both ne_parcel runs.
  - The demo field on 11-21 matches the geospatial module's independent result: 224 centre pixels and 3 water pixels.
  - Sen1Floods11 validation chip India_1018317, against hand labels: shoreline polygon 88.7 % predicted vs 74.2 % labelled; partly-outside polygon 100 % vs 88.8 %. The model over-predicts at mixed boundaries.
  - CPU timings: model load 0.2 s; field job 0.44-0.74 s; cold `import torch` 45 s.
- **Outputs**: `agents-devesh/ml/outputs/field_runs/` (polygons/, jobs.json, summary.json, 9 run folders, needamangalam_fields.png, sen1floods11_label_check.json). The original satellite files and the checkpoint are unchanged.
- **Limitations**:
  - No local ground truth.
  - The training data contains one Indian event (Assam, 2016) and no paddy cycle.
  - Most predicted "water" at Needamangalam is moderately dark parcels, not open water.
  - test_ne_parcel and test_south_block are test shapes, not farm boundaries.
  - Nothing is committed.
- **Next**:
  1. Backend and geospatial agree the `ml_field_result.json` v1 contract.
  2. Decide the package layout for the ML worker.
  3. Collect local validation data (field visits, optical cross-checks) before any accuracy claim.
