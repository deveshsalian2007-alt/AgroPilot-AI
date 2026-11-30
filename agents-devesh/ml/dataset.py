"""PyTorch Dataset and reproducible preprocessing for Sen1Floods11 S1Hand.

- Uses official split CSVs in ``data/splits/`` to prevent train/valid/test leakage.
- Preserves ``-1`` (nodata) pixels via an explicit boolean ``valid_mask``.
- Skips chips with zero valid labelled pixels (e.g., all-nodata chips) when requested.
- Applies fixed, reproducible Sentinel-1 dB clipping and standardization.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

# Fixed Sentinel-1 dB preprocessing constants (no dataset-wide fitting -> zero leakage)
VV_CLIP_MIN, VV_CLIP_MAX = -30.0, 5.0
VH_CLIP_MIN, VH_CLIP_MAX = -35.0, 0.0
S1_MEAN = np.array([-10.0, -16.0], dtype=np.float32)
S1_STD = np.array([5.0, 5.0], dtype=np.float32)

SPLIT_FILENAMES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
}


def load_s1_chw(path: Path) -> np.ndarray:
    """Load a Sentinel-1 GeoTIFF as float32 with shape (2, H, W)."""
    img = tifffile.imread(str(path)).astype(np.float32)
    if img.ndim == 2:
        img = img[np.newaxis, :, :]
    elif img.ndim == 3 and img.shape[0] != 2 and img.shape[2] == 2:
        img = np.transpose(img, (2, 0, 1))
    if img.shape[0] != 2:
        raise ValueError(f"Expected 2 S1 bands (VV, VH) in {path}, got shape {img.shape}")
    return img


def load_label_hw(path: Path) -> np.ndarray:
    """Load a LabelHand GeoTIFF as int16 with shape (H, W)."""
    label = tifffile.imread(str(path)).astype(np.int16)
    if label.ndim == 3:
        label = label[0] if label.shape[0] == 1 else label[:, :, 0]
    return label


def preprocess_s1(s1_chw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clip and standardize Sentinel-1 VV/VH bands (2, H, W).

    Returns:
        normalized: float32 array (2, H, W)
        finite_mask: bool array (H, W) indicating both bands were finite
    """
    finite_mask = np.isfinite(s1_chw[0]) & np.isfinite(s1_chw[1])
    vv = np.where(np.isfinite(s1_chw[0]), s1_chw[0], VV_CLIP_MIN)
    vh = np.where(np.isfinite(s1_chw[1]), s1_chw[1], VH_CLIP_MIN)

    vv = np.clip(vv, VV_CLIP_MIN, VV_CLIP_MAX)
    vh = np.clip(vh, VH_CLIP_MIN, VH_CLIP_MAX)

    stacked = np.stack([vv, vh], axis=0).astype(np.float32)
    normalized = (stacked - S1_MEAN[:, None, None]) / S1_STD[:, None, None]
    return normalized, finite_mask


def load_split_pairs(
    data_dir: str | Path,
    split: str,
    skip_all_nodata: bool = True,
) -> list[tuple[str, Path, Path]]:
    """Return available (chip_id, s1_path, label_path) tuples for an official split."""
    if split not in SPLIT_FILENAMES:
        raise ValueError(f"Unknown split '{split}'. Expected one of {list(SPLIT_FILENAMES)}")

    root = Path(data_dir)
    csv_path = root / "splits" / SPLIT_FILENAMES[split]
    if not csv_path.exists():
        raise FileNotFoundError(f"Official split manifest not found: {csv_path}")

    s1_dir = root / "S1Hand"
    label_dir = root / "LabelHand"
    pairs: list[tuple[str, Path, Path]] = []

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for s1_name, label_name in csv.reader(handle):
            s1_path = s1_dir / s1_name
            label_path = label_dir / label_name
            if not (s1_path.exists() and label_path.exists()):
                continue
            if skip_all_nodata:
                label = load_label_hw(label_path)
                if not np.any((label == 0) | (label == 1)):
                    continue
            chip_id = s1_name.replace("_S1Hand.tif", "")
            pairs.append((chip_id, s1_path, label_path))

    return pairs


def apply_geometric_augmentations(
    image: np.ndarray,
    target: np.ndarray,
    valid_mask: np.ndarray,
    hflip: bool = False,
    vflip: bool = False,
    rot90_k: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply identical spatial transforms to (C, H, W) image and (H, W) masks."""
    if hflip:
        image = image[:, :, ::-1]
        target = target[:, ::-1]
        valid_mask = valid_mask[:, ::-1]
    if vflip:
        image = image[:, ::-1, :]
        target = target[::-1, :]
        valid_mask = valid_mask[::-1, :]
    k = int(rot90_k) % 4
    if k:
        image = np.rot90(image, k=k, axes=(1, 2))
        target = np.rot90(target, k=k)
        valid_mask = np.rot90(valid_mask, k=k)
    return image, target, valid_mask


class Sen1Floods11Dataset(Dataset):
    """PyTorch Dataset for Sen1Floods11 Sentinel-1 water segmentation."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        crop_size: Optional[int] = None,
        augment: bool = False,
        skip_all_nodata: bool = True,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.crop_size = crop_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.pairs = load_split_pairs(self.data_dir, split, skip_all_nodata=skip_all_nodata)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        chip_id, s1_path, label_path = self.pairs[index]
        s1_raw = load_s1_chw(s1_path)
        label_raw = load_label_hw(label_path)

        image, finite_mask = preprocess_s1(s1_raw)
        valid_mask = ((label_raw == 0) | (label_raw == 1)) & finite_mask
        target = (label_raw == 1).astype(np.float32)

        if self.crop_size is not None:
            image, target, valid_mask = self._crop(image, target, valid_mask, self.crop_size)

        if self.augment:
            image, target, valid_mask = self._augment(image, target, valid_mask)

        return {
            "chip_id": chip_id,
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "target": torch.from_numpy(np.ascontiguousarray(target)).unsqueeze(0),
            "valid_mask": torch.from_numpy(np.ascontiguousarray(valid_mask)).unsqueeze(0),
        }

    def _crop(
        self,
        image: np.ndarray,
        target: np.ndarray,
        valid_mask: np.ndarray,
        size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, height, width = image.shape
        if height < size or width < size:
            raise ValueError(f"Crop size {size} exceeds image size {(height, width)}")
        if self.split == "train":
            # Bias toward crops that contain at least some valid pixels
            for _ in range(5):
                top = int(self.rng.integers(0, height - size + 1))
                left = int(self.rng.integers(0, width - size + 1))
                if np.any(valid_mask[top : top + size, left : left + size]):
                    break
        else:
            top = (height - size) // 2
            left = (width - size) // 2

        return (
            image[:, top : top + size, left : left + size],
            target[top : top + size, left : left + size],
            valid_mask[top : top + size, left : left + size],
        )

    def _augment(
        self,
        image: np.ndarray,
        target: np.ndarray,
        valid_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return apply_geometric_augmentations(
            image,
            target,
            valid_mask,
            hflip=bool(self.rng.random() < 0.5),
            vflip=bool(self.rng.random() < 0.5),
            rot90_k=int(self.rng.integers(0, 4)),
        )
