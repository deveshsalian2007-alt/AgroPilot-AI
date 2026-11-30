# AgroPilot AI — Sentinel-1 Water-Segmentation ML Pipeline (`agents-devesh/ml/`)

This module trains and evaluates a lightweight U-Net for binary surface-water screening on Sentinel-1 VV/VH backscatter (`Sen1Floods11` hand-labelled benchmark).

> **Agricultural Caveat:** Surface-water detection is not equivalent to crop-damage confirmation (for example, paddy rice fields are intentionally flooded during early growth stages).

## Environment

Uses the isolated Python 3.13 virtual environment at `agents-devesh/ml/.venv` (PyTorch CUDA 12.8 on RTX 4050 6 GB VRAM).

## Data & Exploration

Download only the official hand-labelled split pairs (`252` train, `89` valid, `90` test):

```powershell
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/download_dataset.py --download
```

Explore downloaded imagery and masks:

```powershell
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/explore_dataset.py --data-dir agents-devesh/ml/data --visualize 6
```

## Preprocessing, Augmentation & Nodata Handling

- **Split isolation**: Reads official CSVs in `agents-devesh/ml/data/splits/` (`0` overlap between train/valid/test).
- **Nodata (`-1`) handling**:
  - Chips with zero valid pixels (e.g., `Ghana_5079`) are skipped when `skip_all_nodata=True`.
  - Pixel-level `-1` labels and non-finite S1 pixels are masked out via `valid_mask` in both `masked_bce_dice_loss` and `evaluate_split`.
- **Normalization**: Fixed Sentinel-1 dB clipping (`VV` `[-30, 5]`, `VH` `[-35, 0]`) and standardization (`mean=[-10, -16]`, `std=[5, 5]`).
- **Training augmentations** (`--augment` / `--no-augment`):
  - Random horizontal flip (`p=0.5`)
  - Random vertical flip (`p=0.5`)
  - Random 90-degree rotations (`k ∈ {0, 1, 2, 3}`)
  - Applied identically to Sentinel-1 VV/VH image, target mask, and `valid_mask`.

## Configurable Training Options (`train.py`)

- `--batch-size` (default `2`)
- `--lr` (default `1e-3`)
- `--epochs` (default `15`)
- `--crop-size` (default `256`)
- `--augment` / `--no-augment` (default `--augment`)
- `--checkpoint-dir` (default `agents-devesh/ml/checkpoints`)
- `--pos-weight` (default `10.0`)
- `--base-channels` (default `32`)
- `--seed` (default `42`)

## Experiment Results

> **Important finding**: The original `train.py` hardcoded `augment=True`, so the first run already used augmentation. A proper ablation was performed retroactively: `exp1_no_aug` is the true no-augmentation baseline.

| Experiment | Augmentation | Best Val Epoch | Val IoU | Val Dice | Val P | Val R | Checkpoint |
|---|---|---|---|---|---|---|---|
| `exp1_no_aug` | ✗ No | 10 | 0.5000 | 0.6667 | 0.5357 | 0.8822 | `checkpoints/exp1_no_aug/unet_best.pt` |
| `exp2_augmented` | ✓ Yes | 15 | 0.5071 | 0.6730 | 0.5519 | 0.8622 | `checkpoints/exp2_augmented/unet_best.pt` |

**Test-split results** (`threshold=0.5`, held out until after model selection):

| Experiment | Test IoU | Test Dice | Test P | Test R |
|---|---|---|---|---|
| `exp1_no_aug` | 0.5333 | 0.6956 | 0.5757 | 0.8787 |
| `exp2_augmented` | **0.5402** | **0.7015** | **0.5916** | 0.8615 |

**Augmentation impact (test split):** IoU `+0.70%`, Dice `+0.59%`, Precision `+1.59%`, Recall `−1.72%`.

**Observations**: Augmentation provides a consistent, modest improvement in Dice and IoU, and notably higher Precision (fewer false water alarms). The trade-off is slightly lower Recall (more missed water). For AgroPilot's surface-water screening use case — where false positives incorrectly alarming farmers are more harmful than cautious under-detection — the augmented model is preferred. The no-aug model converged to its best checkpoint at epoch 10 vs epoch 15 for the augmented model, suggesting augmentation keeps the model improving later in training.

## Running Further Experiments

Always use a dedicated `--checkpoint-dir` to preserve previous checkpoints:

```powershell
# No augmentation (Exp 1 true baseline)
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/train.py --no-augment --epochs 15 --batch-size 2 --lr 1e-3 --checkpoint-dir agents-devesh/ml/checkpoints/exp1_no_aug

# With augmentation (Exp 2)
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/train.py --augment --epochs 15 --batch-size 2 --lr 1e-3 --checkpoint-dir agents-devesh/ml/checkpoints/exp2_augmented

# Further experiments: adjust lr, epochs, base-channels, etc.
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/train.py --augment --epochs 25 --batch-size 2 --lr 5e-4 --checkpoint-dir agents-devesh/ml/checkpoints/exp3_longer
```

## ML Unit Tests

```powershell
agents-devesh/ml/.venv/Scripts/python.exe -m unittest agents-devesh/ml/test_ml_pipeline.py agents-devesh/ml/test_s2_pipeline.py agents-devesh/ml/test_inference.py agents-devesh/ml/test_ml_adapter.py agents-devesh/ml/test_field_inference.py -v
```

Last run (2026-11-30): 66 tests, all pass (12 pipeline/S2 + 19 inference + 18 adapter + 17 field inference), none skipped.

## Field-level inference for any farm polygon (added 2026-11-30) - contract in [FIELD_INFERENCE_CONTRACT.md](FIELD_INFERENCE_CONTRACT.md)

`S1WaterSegmentationAdapter.run_field(vv, vh, field_geojson, output_dir, metadata=...)` (or `ml_adapter.py --field`, or `run_field_batch.py`) predicts on the whole VV/VH chip and reports EXPERIMENTAL predicted surface water inside a WGS84 farm polygon: `ml_field_result.json`, `field_water_mask.tif`, `field_coverage.tif`. WGS84 polygons are projected to UTM grids without pyproj (`geo_projection.py`); GEE LZW exports are read by a built-in lossless decoder (`geotiff_io.read_lzw_single_band`). Farmer-facing confidence from this output is capped at LOW.

---

## S1 Inference Pipeline (added 2026-11-29) — details in [INFERENCE.md](INFERENCE.md)

Provisional model: **Exp 2 seed 7** (`checkpoints/exp2_seed7/unet_best.pt`, S1 VV+VH only); Exp 2 seed 42 kept for comparison.
`inference.py` (load + predict, reuses `UNet` and `preprocess_s1`), `geotiff_io.py` (georeference read / GeoTIFF write, nothing invented),
`field_stats.py` (exact ellipsoidal field area and predicted-water %), `infer_s1.py` (CLI), `inference_demo.py` (validation error analysis).

```powershell
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/infer_s1.py --chip-id India_1018317 --field-geojson agents-devesh/ml/outputs/inference_demo/test_fields_India_1018317.geojson --output-dir agents-devesh/ml/outputs/inference_demo/cli_example/India_1018317
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/inference_demo.py
```

Verified on validation data only: pooled counts over 86 chips identical to `compare_experiments.py`; GeoTIFF outputs aligned with source grids;
field-area tests pass. **Not yet run on operational Sentinel-1 imagery** (no retrieval code or credentials yet). Output = predicted surface water, not crop or flood damage.

**Backend adapter (added 2026-11-30):** `ml_adapter.py` (`S1WaterSegmentationAdapter`) loads the model once and takes separate VV and VH
GeoTIFFs. It validates bands, units, grids and the declared metadata, then writes `water_mask.tif`, `probability.tif` and `ml_result.json`.
Its output is kept separate from the geospatial team's water screening. See [INFERENCE.md §8](INFERENCE.md).

---

## Sentinel-2 + Sentinel-1 Multimodal Pipeline (added 2026-11-29)

**Status:** data downloaded and audited; code implemented and tested; **Exp 3 (S1 + S2 + validity) and Exp 4 (S1 + S2, no validity) trained and evaluated on validation only, with seeds 42 and 7 (2026-11-29)** — see results below. Exp 3's seed-42 gain was not reproduced at seed 7. Test split not used. Neither promoted to inference; Exp 2 remains the reference.

### Data actually available (official `S2Hand`, verified)

| Property | Value |
|---|---|
| Coverage | All 431 official split chips have `S2Hand` (252/89/90); 0 download failures; ~939 MB |
| Product | Sentinel-2 **L1C** (B10 cirrus present), TOA reflectance × 10000, `int16`, shape `(13, 512, 512)` |
| Band order | `B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B10 B11 B12` (verified from GDAL band descriptions in every file) → Red = index 3, NIR = index 7 |
| Nodata | `GDAL_NODATA = 0` (partial swath edges; 23 chips have some, 1 test chip is 100% nodata) |
| Cloud mask | **None provided** (no QA60/SCL). A documented heuristic is used instead (below) |
| Grid | Identical to `S1Hand` and `LabelHand` for all 431 chips: EPSG:4326, ~10 m (8.983e-5°), same origin |
| Dates | Per event from official `Sen1Floods11_Metadata.geojson`; S2 − S1 gap is −2…+1 days |
| Event mapping | Chip prefix → event; `Mekong` → `Cambodia`. Verified: all 431 chip footprints fall inside their event polygon bbox |

### Preprocessing (`s2_preprocessing.py`)

- Reflectance = DN / 10000; DN ≤ 0 → `NaN` (nodata, never filled with a plausible value).
- **Cloud-suspect heuristic** (TOA): `B2 ≥ 0.20` **or** `B10 ≥ 0.02`. Calibrated against label `-1` as a *proxy*: B2 ≥ 0.20 flags ~64% of label-nodata vs ~6.6% of labelled pixels; B10 ≥ 0.02 fires ~only on the Paraguay event, which has a real cirrus layer (B10 median 0.036–0.118 on fully flagged chips). Disable with `CloudHeuristicConfig(enabled=False)` / `--no-cloud-mask`.
- NDVI = (B8 − B4)/(B8 + B4) only where both valid, not cloud-suspect, and |B8 + B4| > 1e-6; otherwise `NaN`. Real-data range: −0.597 … 0.886.
- Model input normalisation uses fixed constants from **train-split** valid pixels only (54,950,200 px): mean `[0.1011, 0.2517]`, std `[0.0465, 0.0846]`. Invalid optical pixels are filled with `0.0` **and** flagged in the validity mask/channel.

### Paired dataset (`multimodal_dataset.py`)

`Sen1Floods11MultimodalDataset` subclasses `Sen1Floods11Dataset` (S1-only class untouched):

- Same chips as the baseline (train 251 / valid 86 / test 89); chips are never dropped for missing/cloudy S2.
- Same crop/augmentation RNG sequence as the baseline for the same seed (unit-tested).
- `valid_mask` (loss + metrics) is identical to the baseline. Optical quality is separate: `s2_valid_mask`, `s2_cloud_suspect`, `ndvi` (NaN where invalid), `s2_available`.
- Input channels: `S1_VV, S1_VH, S2_B4_red, S2_B8_nir` + optional `S2_valid_mask` (default on) so the network can tell filled pixels from measurements. `provenance(i)` returns files, event, S1/S2 dates, product level and cloud settings.

Usable optical data on labelled pixels: 244/251 train, 83/86 valid, 86/89 test chips have some; 236/81/81 have ≥ 50%. 12 Paraguay chips are 100% cirrus-flagged (S2 invalid, S1 still used).

### Model, training and evaluation

- `multimodal_unet.py`: same `UNet` with `in_channels=5` (or 4 with `--no-s2-validity-channel`), 7,763,617 params. Optional `init_from_s1_checkpoint` warm start (unit-tested to reproduce the S1 model exactly); **off** for the controlled comparison.
- `train_multimodal.py`: defaults identical to `exp2_augmented` (15 epochs, batch 2, crop 256, AdamW 1e-3, pos_weight 10, seed 42, augment, val-Dice checkpoint selection). Never touches test.
- `evaluate_multimodal.py`: S1 baseline vs S1+S2 on identical pixels, split into `all` / `s2_valid` / `s2_invalid`. Verified: re-scoring `exp2_augmented` on valid reproduces its recorded IoU 0.5071 / Dice 0.6730.

### Commands

```powershell
# Download S2 for the official manifests + event metadata (skips existing files)
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/download_dataset.py --download --modalities S2Hand --metadata --workers 8
# Audit pairing / alignment / clouds / NDVI (+ train-only normalisation stats)
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/validate_s2_pipeline.py --stats
# Real-sample previews (VV, VH, Red, NIR, NDVI, mask)
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/visualize_multimodal.py --split valid
# Controlled training (NOT yet run)
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/train_multimodal.py --checkpoint-dir agents-devesh/ml/checkpoints/exp3_multimodal_s1s2
# Compare on validation
agents-devesh/ml/.venv/Scripts/python.exe agents-devesh/ml/evaluate_multimodal.py --split valid --multimodal-checkpoint agents-devesh/ml/checkpoints/exp3_multimodal_s1s2/unet_best.pt
```

### Outputs

- `outputs/s2_audit/paired_manifest.csv` — per-chip provenance, alignment, nodata/cloud/valid fractions, NDVI stats.
- `outputs/s2_audit/audit_summary.json` — aggregate audit, cloud calibration percentiles, train stats.
- `outputs/s2_previews/*.png` — 12 real-chip 6-panel previews (one per event + fully cirrus-flagged Paraguay chips).

### Exp 3 results (validation split only, 2026-11-29)

Command (documented defaults, identical to Exp 2 except the inputs): `train_multimodal.py --checkpoint-dir agents-devesh/ml/checkpoints/exp3_multimodal_s1s2` — 15 epochs, 656 s wall time on the RTX 4050, exit 0. Artifacts: `checkpoints/exp3_multimodal_s1s2/{unet_best.pt, training_history.json, train.log, comparison_valid.json}`.

Best checkpoints, same 86 validation chips, same 20,274,154 pixels, threshold 0.5 (`evaluate_multimodal.py --split valid`):

| Model | Best epoch | Train loss | Val loss | Val IoU | Val Dice | Val P | Val R |
|---|---|---|---|---|---|---|---|
| Exp 2 S1-only (augmented) | 15 | 0.7538 | 0.6461 | 0.5071 | 0.6730 | 0.5519 | 0.8622 |
| Exp 3 S1+S2+validity | 6 | 0.7314 | 0.5176 | 0.6442 | 0.7836 | 0.6894 | 0.9075 |

Both models use the same masked BCE+Dice loss on the same pixels, so val loss is comparable; checkpoints were selected on val Dice, not loss.

Region breakdown (same pixels for both models):

| Region | Pixels | Exp 2 IoU / Dice / P / R | Exp 3 IoU / Dice / P / R |
|---|---|---|---|
| all | 20,274,154 | 0.5071 / 0.6730 / 0.5519 / 0.8622 | 0.6442 / 0.7836 / 0.6894 / 0.9075 |
| S2-valid (92.4%) | 18,730,083 | 0.5114 / 0.6768 / 0.5558 / 0.8651 | 0.6923 / 0.8181 / 0.7377 / 0.9183 |
| S2-invalid (7.6%) | 1,544,071 | **0.4702** / 0.6397 / 0.5179 / 0.8363 | **0.3764** / 0.5470 / 0.4130 / 0.8096 |

Robustness view (all 15 epochs, single seed each): val Dice mean 0.6099 (Exp 3) vs 0.5687 (Exp 2); median 0.6040 vs 0.5710; last-5-epoch mean 0.5897 vs 0.5485. Only 2 of 15 Exp 3 epochs exceed Exp 2's best (0.6730).

**Interpretation**
- On pixels with clear S2, adding Red/NIR gives a large improvement at the selected checkpoint (IoU +0.18, false positives −53%). The epoch-averaged gain is smaller (~+0.04 Dice), so the true gain is somewhere between; the best-epoch figure is optimistic (selected on the same validation set, single seed, and validation Dice swings 0.48–0.78 between epochs for Exp 3 and 0.46–0.67 for Exp 2).
- On S2-invalid pixels the multimodal model is **worse than S1-only** (IoU −0.094, false positives +48%). This subset is dominated by 3 cirrus-covered Paraguay chips (51%) and Pakistan chips, so it is weak evidence about cloud conditions in general — but the direction matters because cloudy monsoon scenes are AgroPilot's main use case.
- Hand labels were drawn with optical imagery, which favours S2 inputs on this benchmark. Exp 3 uses L1C TOA reflectance and a heuristic cloud mask; neither matches an operational L2A pipeline.
- **Decision: do not promote Exp 3.** Exp 2 stays the reference model. A clear-sky-only routing (use Exp 3 where S2 is valid, Exp 2 elsewhere) is an option to test on validation, not a conclusion.

### Exp 4 results — S1 + S2 without validity channel (validation only, 2026-11-29)

Command: `train_multimodal.py --no-s2-validity-channel --checkpoint-dir agents-devesh/ml/checkpoints/exp4_multimodal_s1s2_no_validity` (only change vs Exp 3: 4 inputs `S1_VV, S1_VH, S2_B4_red, S2_B8_nir`; invalid optical pixels still zero-filled = train mean, but not flagged). 561 s, exit 0, no warnings. Artifacts: `checkpoints/exp4_multimodal_s1s2_no_validity/{unet_best.pt, training_history.json, train.log}`.

Three-way comparison: `compare_experiments.py --split valid` → `outputs/experiment_comparison_valid.json` (pooled, per-event, per-chip). Same 86 chips, same 20,274,154 pixels, threshold 0.5, same metric code; Exp 2/Exp 3 numbers reproduce `comparison_valid.json` exactly.

| Model | Best epoch | Train loss | Val loss | IoU | Dice | P | R | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| Exp 2 S1-only | 15 | 0.7538 | 0.6461 | 0.5071 | 0.6730 | 0.5519 | 0.8622 | 1,562,185 | 307,444 |
| Exp 3 S1+S2+validity | 6 | 0.7314 | 0.5176 | **0.6442** | **0.7836** | 0.6894 | 0.9075 | 912,069 | 206,394 |
| Exp 4 S1+S2, no validity | 11 | 0.7987 | 0.5704 | 0.5251 | 0.6886 | 0.5585 | 0.8977 | 1,583,407 | 228,343 |
| *Routing (derived)*: Exp 3 on clear S2, Exp 2 elsewhere | — | — | — | *0.6636* | *0.7978* | *0.7101* | *0.9102* | *829,237* | *200,449* |

Routing row is computed arithmetically from the measured per-region counts (regions partition the pixels); it was chosen after seeing validation results, so it is optimistic.

| Region | Pixels | Exp 2 IoU / P / R | Exp 3 IoU / P / R | Exp 4 IoU / P / R |
|---|---|---|---|---|
| Clear S2 | 18,730,083 (92.4%) | 0.5114 / 0.5558 / 0.8651 | **0.6923** / 0.7377 / 0.9183 | 0.5448 / 0.5572 / 0.9610 |
| Cloudy/missing S2 | 1,544,071 (7.6%) | **0.4702** / 0.5179 / 0.8363 | 0.3764 / 0.4130 / 0.8096 | 0.2670 / 0.5956 / 0.3262 |

Cloudy-region FP / FN: Exp 2 173,232 / 36,431; Exp 3 256,064 / 42,376; Exp 4 49,273 / 149,958.

Chip-level (chips with ≥ 1,000 region pixels; wins/losses by chip IoU): overall Exp 3 beats Exp 2 on 69/75 decided chips and Exp 4 on 61/76; Exp 4 beats Exp 2 on 55/76. Cloudy region (46 chips, 10 events, mean chip IoU only 0.12–0.13 for all models): Exp 4 beats Exp 2 on 20/27 and Exp 3 on 17/25 decided chips, but loses heavily on Paraguay (pooled cloudy IoU 0.102 vs Exp 2 0.699), which holds 51% of cloudy pixels.

Epoch stability (val Dice over 15 epochs, single seed): Exp 2 mean 0.5687 (sd 0.069), Exp 3 0.6099 (sd 0.081), Exp 4 **0.5325** (sd 0.080) — Exp 4's epoch-average is below S1-only.

**Interpretation**
- Removing the validity channel loses most of Exp 3's gain: overall IoU 0.5251 vs 0.6442; on clear S2 0.5448 vs 0.6923 (clear-S2 precision falls back to the S1-only level). Exp 4's best epoch beats Exp 2 by only +0.018 IoU, while its epoch-mean Dice is lower than Exp 2's — no reliable improvement over S1-only.
- Under clouds the two multimodal models fail differently: Exp 3 over-predicts water (FP +48% vs S1), Exp 4 under-predicts (recall 0.33, FN ×4). Exp 4's miss pattern is concentrated in fully cirrus-covered Paraguay chips, where the zero-fill (= average land reflectance) is presented as if it were a real measurement. Outside Paraguay Exp 4 is often the best on cloudy pixels, but those pixels contain little water and few chips.
- The validity channel therefore helps the network use optical data when it is genuine; it does **not** make the network robust when optical data is missing.
- Strongest candidate on current evidence: Exp 3 on clear-S2 pixels with **S1-only (Exp 2) fallback** on cloudy/missing pixels. Requires seed replication before adoption; S1-only fallback remains necessary for monsoon conditions. *(Superseded by the seed-7 replication below: not reproduced.)*

### Seed-7 replication (validation only, 2026-11-29)

Exp 2/3/4 retrained with **only the seed changed** (42 → 7); all other args verified identical from the stored checkpoint `args` (15 epochs, batch 2, crop 256, AdamW lr 1e-3 / wd 1e-4, pos_weight 10, base 32, augment on, cloud config B2 ≥ 0.20 / B10 ≥ 0.02, best-val-Dice selection). Run sequentially; seed-42 checkpoints hash-verified unchanged afterwards.

| Run | Checkpoint dir | Wall time | Exit |
|---|---|---:|---|
| Exp 2 seed 7 | `checkpoints/exp2_seed7/` | 403 s | 0 |
| Exp 3 seed 7 | `checkpoints/exp3_seed7/` | 627 s | 0 |
| Exp 4 seed 7 | `checkpoints/exp4_seed7/` | 617 s | 0 |

Evaluation: `compare_experiments.py` on all six checkpoints in one pass (same 86 chips, 20,274,154 pixels, threshold 0.5, correct 2/4/5-channel prefixes) → `outputs/experiment_comparison_valid_seeds.json`; `summarize_seeds.py` → `outputs/seed_summary_valid.json`. Seed-42 results reproduced exactly (Exp 2 0.5071/0.6730, Exp 3 0.6442/0.7836, Exp 4 0.5251/0.6886 IoU/Dice).

**Measured — all valid pixels**

| Model | Seed | Best ep. | Val loss | IoU | Dice | P | R | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp 2 S1 | 42 | 15 | 0.6461 | 0.5071 | 0.6730 | 0.5519 | 0.8622 | 1,562,185 | 307,444 |
| Exp 2 S1 | 7 | 11 | 0.6483 | 0.5174 | 0.6819 | 0.5703 | 0.8480 | 1,425,759 | 339,209 |
| Exp 2 S1 | mean | | | 0.5123 | 0.6775 | 0.5611 | 0.8551 | 1,493,972 | 323,326 |
| Exp 3 S1+S2+valid | 42 | 6 | 0.5176 | 0.6442 | 0.7836 | 0.6894 | 0.9075 | 912,069 | 206,394 |
| Exp 3 S1+S2+valid | 7 | 10 | 0.5019 | 0.4641 | 0.6340 | 0.4730 | 0.9613 | 2,390,076 | 86,448 |
| Exp 3 S1+S2+valid | mean | | | 0.5541 | 0.7088 | 0.5812 | 0.9344 | 1,651,072 | 146,421 |
| Exp 4 S1+S2 | 42 | 11 | 0.5704 | 0.5251 | 0.6886 | 0.5585 | 0.8977 | 1,583,407 | 228,343 |
| Exp 4 S1+S2 | 7 | **1** | 0.8771 | 0.5404 | 0.7016 | 0.6948 | 0.7086 | 694,375 | 650,236 |
| Exp 4 S1+S2 | mean | | | 0.5327 | 0.6951 | 0.6267 | 0.8031 | 1,138,891 | 439,290 |

**Measured — by S2 region (IoU / P / R)**

| Model | Seed | Clear S2 (18,730,083 px, 92.4%) | Cloudy/missing S2 (1,544,071 px, 7.6%) |
|---|---|---|---|
| Exp 2 | 42 / 7 | 0.5114 / 0.5558 / 0.8651 · 0.5225 / 0.5756 / 0.8500 | 0.4702 / 0.5179 / 0.8363 · 0.4741 / 0.5250 / 0.8301 |
| Exp 3 | 42 / 7 | 0.6923 / 0.7377 / 0.9183 · 0.5504 / 0.5637 / 0.9587 | 0.3764 / 0.4130 / 0.8096 · 0.1952 / 0.1958 / 0.9847 (FP 899,838) |
| Exp 4 | 42 / 7 | 0.5448 / 0.5572 / 0.9610 · 0.5849 / 0.6949 / 0.7870 | 0.2670 / 0.5956 / 0.3262 · 0.0003 / 0.2417 / 0.0003 (FN 222,484) |
| mean IoU | | Exp 2 0.5170 · Exp 3 **0.6213** · Exp 4 0.5649 | Exp 2 **0.4722** · Exp 3 0.2858 · Exp 4 0.1336 |

**Measured — chip level** (chips with ≥ 1,000 region px and defined IoU for all six models; same-seed wins/losses):

- Mean chip IoU, all (81 chips): Exp 2 0.350 / 0.359; Exp 3 **0.483 / 0.425**; Exp 4 0.384 / 0.397 (seed 42 / 7).
- Mean chip IoU, cloudy (34 chips): Exp 2 0.177 / 0.181; Exp 3 0.162 / 0.127; Exp 4 0.161 / 0.037.
- Exp 3 vs Exp 2, all: 69–6 (s42), 56–21 (s7). Exp 3 vs Exp 4, all: 61–15 (s42), 43–34 (s7).
- Cloudy: Exp 2 beats Exp 3 25–4 at s7 (11–16 at s42); Exp 2 beats Exp 4 24–3 at s7 (7–20 at s42).
- Per event (all pixels, IoU s42 / s7): Exp 2 is within ±0.05 on every event across seeds. Exp 3 is ≥ Exp 2 on 10/10 events at s42 and 8/10 at s7 (below on Pakistan 0.112 vs 0.257 and Paraguay 0.331 vs 0.518; Somalia ≈ equal 0.094 vs 0.092); its seed-7 drop is concentrated in Paraguay (0.543 → 0.331), USA (0.632 → 0.425), Spain (0.761 → 0.588), Sri Lanka (0.731 → 0.542).
- Exp 4 seed 7 was selected at **epoch 1** (val Dice 0.702 on epoch 1, never exceeded; later epochs 0.45–0.68). It predicts almost no water under cloud.

Derived (post-hoc, optimistic): Exp 3 on clear + Exp 2 on cloudy → IoU 0.6636 (s42), 0.5427 (s7).

**Interpretation (two seeds = preliminary evidence, not statistical significance)**
- Exp 2 (S1-only) is highly reproducible: IoU 0.507 / 0.517, epoch-mean Dice 0.569 / 0.582.
- Exp 3's pooled advantage over Exp 2 is **not reproduced**: seed 7 pooled IoU 0.464 is below both Exp 2 runs, driven by heavy over-prediction (FP 2.39 M; 0.90 M under cloud). At chip level and on clear-S2 pixels Exp 3 still beats Exp 2 in both seeds (clear IoU 0.692 / 0.550 vs 0.511 / 0.523; chip wins 69–6 and 56–21), so the direction of the clear-sky benefit is consistent but its size is strongly seed-dependent (pooled IoU spread 0.18 vs 0.01 for Exp 2).
- The validity channel is **not consistently beneficial** on pooled metrics (Exp 3 > Exp 4 at s42, < at s7); it wins on chip counts both times (61–15, 43–34). Exp 4 s7's result comes from an epoch-1 checkpoint, which shows that single-checkpoint selection on noisy validation Dice is itself a major source of variance.
- Both multimodal models remain unreliable under cloud in both seeds; the failure mode (Exp 3 over-predicts, Exp 4 under-predicts) reproduced and worsened at seed 7.
- Leading candidate: **Exp 2 (S1-only) remains the reference and production baseline**. S1+S2 with validity is a promising clear-sky option but is not yet stable enough to adopt; the routing strategy must not be adopted on this evidence.

Next step (not started — needs approval): reduce training/selection instability before further modality experiments, e.g. selection on a smoothed or loss-based criterion and/or an LR schedule, plus S2-dropout during training (randomly invalidating optical input) to make the multimodal model fall back to S1 behaviour under cloud; evaluate on ≥ 3 seeds. Test split stays untouched.

### Limitations

- NDVI here is **TOA (L1C)**, not L2A surface reflectance; values are not directly comparable with crop-monitoring NDVI.
- The cloud mask is a heuristic, not a validated cloud product; cloud shadows are not detected.
- S1/S2 acquisitions differ by up to 2 days; water extent can change between them.
- Hand labels were drawn with optical imagery, so S2 may make the benchmark look easier than real cloudy-monsoon conditions; report `s2_invalid` metrics separately.
