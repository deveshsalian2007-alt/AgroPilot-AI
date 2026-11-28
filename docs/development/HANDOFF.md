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
