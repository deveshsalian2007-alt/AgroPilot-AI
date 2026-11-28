"""Unit tests for Sentinel-2 preprocessing, NDVI, and the paired S1+S2 dataset.

Small synthetic arrays are used ONLY to verify arithmetic and masking logic;
they are never used as observations. Real-data checks live in
``validate_s2_pipeline.py``.

Run with:
    agents-devesh/ml/.venv/Scripts/python.exe -m unittest agents-devesh/ml/test_s2_pipeline.py -v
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

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import Sen1Floods11Dataset
from multimodal_dataset import Sen1Floods11MultimodalDataset, chip_event_name
from multimodal_unet import MultimodalUNetConfig, build_multimodal_unet, init_from_s1_checkpoint
from s2_preprocessing import (
    S2_BAND_INDEX,
    S2_RED_NIR_MEAN,
    S2_RED_NIR_STD,
    CloudHeuristicConfig,
    compute_ndvi,
    compute_s2_quality_masks,
    dn_to_reflectance,
    grids_aligned,
    preprocess_s2_red_nir,
)
from unet import UNet


def _s2_dn(h: int = 4, w: int = 4, red: int = 1000, nir: int = 3000) -> np.ndarray:
    """Clear-sky-like DN cube: B2=500 (0.05), B10=20 (0.002), given Red/NIR."""
    dn = np.full((13, h, w), 800, dtype=np.int16)
    dn[S2_BAND_INDEX["B2"]] = 500
    dn[S2_BAND_INDEX["B10"]] = 20
    dn[S2_BAND_INDEX["B4"]] = red
    dn[S2_BAND_INDEX["B8"]] = nir
    return dn


class TestS2Preprocessing(unittest.TestCase):
    def test_dn_to_reflectance_scaling_and_nodata(self) -> None:
        refl = dn_to_reflectance(np.array([0, 2500, 10000, -5], dtype=np.int16))
        self.assertTrue(np.isnan(refl[0]))
        self.assertAlmostEqual(float(refl[1]), 0.25, places=6)
        self.assertAlmostEqual(float(refl[2]), 1.0, places=6)
        self.assertTrue(np.isnan(refl[3]))

    def test_ndvi_known_values_and_undefined_cases(self) -> None:
        red = np.array([0.1, 0.2, 0.0, np.nan, 0.3, 0.1], dtype=np.float32)
        nir = np.array([0.5, 0.2, 0.0, 0.4, 0.1, 0.5], dtype=np.float32)
        mask = np.array([True, True, True, True, True, False])
        ndvi = compute_ndvi(red, nir, valid_mask=mask)
        self.assertAlmostEqual(float(ndvi[0]), (0.5 - 0.1) / 0.6, places=6)
        self.assertAlmostEqual(float(ndvi[1]), 0.0, places=6)
        self.assertTrue(np.isnan(ndvi[2]), "zero denominator must be NaN, not 0")
        self.assertTrue(np.isnan(ndvi[3]), "NaN input must stay NaN")
        self.assertAlmostEqual(float(ndvi[4]), -0.5, places=6)
        self.assertTrue(np.isnan(ndvi[5]), "masked pixel must be NaN")
        finite = ndvi[np.isfinite(ndvi)]
        self.assertTrue(np.all((finite >= -1) & (finite <= 1)))

    def test_quality_masks_cloud_and_nodata(self) -> None:
        dn = _s2_dn()
        dn[S2_BAND_INDEX["B2"], 0, 0] = 2500          # bright blue -> cloud-suspect
        dn[S2_BAND_INDEX["B10"], 0, 1] = 200          # cirrus 0.02 -> cloud-suspect
        dn[S2_BAND_INDEX["B8"], 0, 2] = 0             # NIR nodata
        dn[S2_BAND_INDEX["B2"], 0, 3] = 0             # B2 nodata only: not a cloud flag
        masks = compute_s2_quality_masks(dn)
        self.assertTrue(masks["cloud_suspect"][0, 0])
        self.assertTrue(masks["cloud_suspect"][0, 1])
        self.assertTrue(masks["red_nir_nodata"][0, 2])
        self.assertFalse(masks["cloud_suspect"][0, 2])
        self.assertFalse(masks["cloud_suspect"][0, 3])
        self.assertEqual(masks["valid"][0].tolist(), [False, False, False, True])
        self.assertTrue(masks["valid"][1:].all())

        off = compute_s2_quality_masks(dn, CloudHeuristicConfig(enabled=False))
        self.assertFalse(off["cloud_suspect"].any())
        self.assertEqual(off["valid"][0].tolist(), [True, True, False, True])

    def test_preprocess_fills_invalid_and_normalises_valid(self) -> None:
        dn = _s2_dn(red=1000, nir=3000)
        dn[S2_BAND_INDEX["B4"], 1, 1] = 0
        res = preprocess_s2_red_nir(dn)
        self.assertEqual(res.normalized.shape, (2, 4, 4))
        self.assertFalse(res.valid_mask[1, 1])
        self.assertTrue(np.all(res.normalized[:, 1, 1] == 0.0))
        self.assertTrue(np.isnan(res.ndvi[1, 1]))
        expected = (np.array([0.1, 0.3]) - S2_RED_NIR_MEAN) / S2_RED_NIR_STD
        np.testing.assert_allclose(res.normalized[:, 0, 0], expected, rtol=1e-5)
        self.assertAlmostEqual(float(res.ndvi[0, 0]), 0.5, places=6)
        self.assertTrue(np.isfinite(res.normalized).all())

    def test_grid_alignment(self) -> None:
        g = {"shape": (512, 512), "pixel_scale": (8.98e-05, 8.98e-05), "origin": (10.0, 5.0), "epsg": 4326}
        self.assertTrue(grids_aligned(g, dict(g)))
        self.assertFalse(grids_aligned(g, {**g, "origin": (10.0 + 8.98e-05, 5.0)}))
        self.assertFalse(grids_aligned(g, {**g, "shape": (256, 512)}))
        self.assertFalse(grids_aligned(g, {**g, "epsg": 32643}))

    def test_mekong_maps_to_cambodia_event(self) -> None:
        self.assertEqual(chip_event_name("Mekong_1111068"), "Cambodia")
        self.assertEqual(chip_event_name("Sri-Lanka_101973"), "Sri-Lanka")


class TestMultimodalDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        for sub in ("S1Hand", "S2Hand", "LabelHand", "splits"):
            (root / sub).mkdir()
        rng = np.random.default_rng(0)
        rows = []
        for chip in ("Ghana_1", "Ghana_2"):
            s1 = rng.uniform(-25, -5, size=(2, 8, 8)).astype(np.float32)
            label = (rng.random((8, 8)) > 0.7).astype(np.int16)
            label[0, :3] = -1
            tifffile.imwrite(root / "S1Hand" / f"{chip}_S1Hand.tif", s1)
            tifffile.imwrite(root / "LabelHand" / f"{chip}_LabelHand.tif", label)
            rows.append((f"{chip}_S1Hand.tif", f"{chip}_LabelHand.tif"))
        # Only Ghana_1 has an S2 file; one pixel cloudy, one pixel nodata.
        dn = _s2_dn(8, 8)
        dn[S2_BAND_INDEX["B4"]] = rng.integers(300, 1500, size=(8, 8))
        dn[S2_BAND_INDEX["B2"], 2, 5] = 3000
        dn[S2_BAND_INDEX["B8"], 6, 1] = 0
        tifffile.imwrite(root / "S2Hand" / "Ghana_1_S2Hand.tif", dn)
        with (root / "splits" / "flood_train_data.csv").open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        self.root = root

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_shapes_masks_and_missing_s2(self) -> None:
        ds = Sen1Floods11MultimodalDataset(self.root, "train")
        base = Sen1Floods11Dataset(self.root, "train")
        self.assertEqual(len(ds), len(base))
        self.assertEqual(ds.missing_s2, ["Ghana_2_S2Hand.tif"])

        s = ds[0]
        self.assertEqual(tuple(s["image"].shape), (5, 8, 8))
        self.assertTrue(torch.equal(s["valid_mask"], base[0]["valid_mask"]))
        self.assertTrue(torch.equal(s["image"][:2], base[0]["image"]))
        s2v = s["s2_valid_mask"][0]
        self.assertFalse(s2v[2, 5]) ; self.assertFalse(s2v[6, 1])
        self.assertTrue(s["s2_cloud_suspect"][0, 2, 5])
        self.assertEqual(int(s2v.sum()), 62)
        self.assertTrue(torch.equal(s["image"][4] > 0.5, s2v))
        self.assertTrue(torch.equal(torch.isfinite(s["ndvi"][0]), s2v))
        self.assertTrue(torch.all(s["image"][2:4, ~s2v] == 0))

        missing = ds[1]
        self.assertFalse(bool(missing["s2_available"]))
        self.assertFalse(missing["s2_valid_mask"].any())
        self.assertTrue(torch.isnan(missing["ndvi"]).all())
        self.assertTrue(torch.all(missing["image"][2:] == 0))

        with self.assertRaises(FileNotFoundError):
            Sen1Floods11MultimodalDataset(self.root, "train", require_s2=True)

        four = Sen1Floods11MultimodalDataset(self.root, "train", include_s2_validity_channel=False)
        self.assertEqual(tuple(four[0]["image"].shape), (4, 8, 8))
        self.assertEqual(four.in_channels, 4)

    def test_crop_and_augment_match_s1_baseline_and_stay_aligned(self) -> None:
        mm = Sen1Floods11MultimodalDataset(self.root, "train", crop_size=4, augment=True, seed=7)
        base = Sen1Floods11Dataset(self.root, "train", crop_size=4, augment=True, seed=7)
        for _ in range(5):
            for i in range(len(mm)):
                a, b = mm[i], base[i]
                self.assertTrue(torch.equal(a["image"][:2], b["image"]))
                self.assertTrue(torch.equal(a["target"], b["target"]))
                self.assertTrue(torch.equal(a["valid_mask"], b["valid_mask"]))
                self.assertTrue(torch.equal(a["image"][4] > 0.5, a["s2_valid_mask"][0]))
                self.assertTrue(torch.equal(torch.isfinite(a["ndvi"][0]), a["s2_valid_mask"][0]))

    def test_warm_start_reproduces_s1_model(self) -> None:
        torch.manual_seed(0)
        s1 = UNet(in_channels=2, base_channels=8, num_levels=2).eval()
        path = self.root / "s1.pt"
        torch.save({"model_state_dict": s1.state_dict(), "epoch": 1}, path)
        mm = build_multimodal_unet(MultimodalUNetConfig(base_channels=8, num_levels=2))
        info = init_from_s1_checkpoint(mm, path)
        mm.eval()
        self.assertEqual(info["source_epoch"], 1)
        x = torch.randn(1, 5, 16, 16)
        with torch.no_grad():
            torch.testing.assert_close(mm(x), s1(x[:, :2]))


if __name__ == "__main__":
    unittest.main()
