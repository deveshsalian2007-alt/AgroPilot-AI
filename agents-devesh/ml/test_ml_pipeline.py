"""Unit tests for Sen1Floods11 ML dataset augmentation and nodata handling.

Run with:
    agents-devesh/ml/.venv/Scripts/python.exe -m unittest agents-devesh/ml/test_ml_pipeline.py -v
"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import Sen1Floods11Dataset, apply_geometric_augmentations
from train import evaluate_split, masked_bce_dice_loss


class _FixedLogitModel(torch.nn.Module):
    """Constant-logit dummy model for deterministic evaluation tests."""

    def __init__(self, logit_value: float) -> None:
        super().__init__()
        self.logit_value = logit_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (x.shape[0], 1, x.shape[2], x.shape[3]),
            self.logit_value,
            dtype=x.dtype,
            device=x.device,
        )


class TestMLPipeline(unittest.TestCase):
    def test_geometric_augmentations_keep_image_and_masks_aligned(self) -> None:
        # Asymmetric 4x4 grid with distinct VV/VH values, water (1), and nodata (False)
        image = np.zeros((2, 4, 4), dtype=np.float32)
        target = np.zeros((4, 4), dtype=np.float32)
        valid_mask = np.ones((4, 4), dtype=bool)

        # Place an asymmetric water marker at (0, 1) and (1, 1)
        water_coords = [(0, 1), (1, 1)]
        for r, c in water_coords:
            image[0, r, c] = 2.0
            image[1, r, c] = -2.0
            target[r, c] = 1.0

        # Place nodata marker at (3, 0)
        image[:, 3, 0] = -9.0
        valid_mask[3, 0] = False

        for hflip in (False, True):
            for vflip in (False, True):
                for k in (0, 1, 2, 3):
                    aug_img, aug_tgt, aug_mask = apply_geometric_augmentations(
                        image, target, valid_mask, hflip=hflip, vflip=vflip, rot90_k=k
                    )
                    # Water pixels in target must match VV==2.0 and VH==-2.0
                    np.testing.assert_array_equal(aug_tgt == 1.0, aug_img[0] == 2.0)
                    np.testing.assert_array_equal(aug_tgt == 1.0, aug_img[1] == -2.0)
                    # Nodata pixel in valid_mask must match sentinel -9.0 in both bands
                    np.testing.assert_array_equal(~aug_mask, aug_img[0] == -9.0)
                    np.testing.assert_array_equal(~aug_mask, aug_img[1] == -9.0)
                    self.assertEqual(int(aug_tgt.sum()), 2)
                    self.assertEqual(int((~aug_mask).sum()), 1)

    def test_dataset_nodata_masking_and_all_nodata_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "splits").mkdir()
            (root / "S1Hand").mkdir()
            (root / "LabelHand").mkdir()

            # Valid chip with water (1), non-water (0), and nodata (-1)
            s1_valid = np.full((2, 8, 8), -12.0, dtype=np.float32)
            lbl_valid = np.zeros((8, 8), dtype=np.int16)
            lbl_valid[0:2, 0:2] = 1
            lbl_valid[6:8, 6:8] = -1
            tifffile.imwrite(root / "S1Hand" / "ChipA_S1Hand.tif", s1_valid)
            tifffile.imwrite(root / "LabelHand" / "ChipA_LabelHand.tif", lbl_valid)

            # All-nodata chip (should be skipped)
            s1_empty = np.full((2, 8, 8), -10.0, dtype=np.float32)
            lbl_empty = np.full((8, 8), -1, dtype=np.int16)
            tifffile.imwrite(root / "S1Hand" / "ChipB_S1Hand.tif", s1_empty)
            tifffile.imwrite(root / "LabelHand" / "ChipB_LabelHand.tif", lbl_empty)

            with (root / "splits" / "flood_train_data.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["ChipA_S1Hand.tif", "ChipA_LabelHand.tif"])
                writer.writerow(["ChipB_S1Hand.tif", "ChipB_LabelHand.tif"])

            ds = Sen1Floods11Dataset(root, "train", crop_size=None, augment=True, seed=7)
            self.assertEqual(len(ds), 1)
            sample = ds[0]
            self.assertEqual(sample["chip_id"], "ChipA")
            self.assertEqual(int(sample["valid_mask"].sum()), 60)
            self.assertEqual(int(sample["target"].sum()), 4)
            # Nodata pixels must remain masked out and zeroed in target
            nodata_targets = sample["target"][~sample["valid_mask"]]
            self.assertTrue(torch.all(nodata_targets == 0.0))

    def test_loss_and_evaluation_ignore_nodata_pixels(self) -> None:
        logits = torch.full((1, 1, 4, 4), 5.0)  # sigmoid ~ 0.993 -> predicts water everywhere
        targets = torch.zeros((1, 1, 4, 4))
        targets[0, 0, :2, :2] = 1.0  # 4 water, 12 non-water
        valid_mask = torch.ones((1, 1, 4, 4), dtype=torch.bool)
        valid_mask[0, 0, 2:, 2:] = False  # 4 nodata pixels

        loss_clean = masked_bce_dice_loss(logits, targets, valid_mask)
        corrupted_targets = targets.clone()
        corrupted_targets[~valid_mask] = 999.0
        loss_corrupted = masked_bce_dice_loss(logits, corrupted_targets, valid_mask)
        self.assertTrue(torch.allclose(loss_clean, loss_corrupted))

        # Evaluation metrics must count only the 12 valid pixels (TP=4, FP=8, FN=0, TN=0)
        batch = {
            "image": torch.zeros((1, 2, 4, 4)),
            "target": targets,
            "valid_mask": valid_mask,
        }
        loader = DataLoader([batch], batch_size=None)
        metrics = evaluate_split(
            _FixedLogitModel(5.0), loader, device=torch.device("cpu"), pos_weight=10.0
        )
        self.assertEqual(metrics["tp"], 4)
        self.assertEqual(metrics["fp"], 8)
        self.assertEqual(metrics["fn"], 0)
        self.assertEqual(metrics["tn"], 0)


if __name__ == "__main__":
    unittest.main()
