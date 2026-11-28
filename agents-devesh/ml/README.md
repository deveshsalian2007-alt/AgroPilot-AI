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
agents-devesh/ml/.venv/Scripts/python.exe -m unittest agents-devesh/ml/test_ml_pipeline.py agents-devesh/ml/test_s2_pipeline.py -v
```

---

## Sentinel-2 + Sentinel-1 Multimodal Pipeline (added 2026-11-29)

**Status:** data downloaded and audited, preprocessing/dataset/model/training/evaluation code implemented and tested. **The multimodal model has NOT been trained yet** — no claim is made that it beats the S1 baseline.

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

### Limitations

- NDVI here is **TOA (L1C)**, not L2A surface reflectance; values are not directly comparable with crop-monitoring NDVI.
- The cloud mask is a heuristic, not a validated cloud product; cloud shadows are not detected.
- S1/S2 acquisitions differ by up to 2 days; water extent can change between them.
- Hand labels were drawn with optical imagery, so S2 may make the benchmark look easier than real cloudy-monsoon conditions; report `s2_invalid` metrics separately.
