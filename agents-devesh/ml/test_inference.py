"""Tests for S1 inference, GeoTIFF output and field-level water statistics.

Real-checkpoint/real-chip tests use the validation split only and are skipped if the
checkpoint or data are absent. Synthetic arrays are used only to check arithmetic and
masking logic, never as observations.

Run with:
    agents-devesh/ml/.venv/Scripts/python.exe -m unittest agents-devesh/ml/test_inference.py -v
"""

from __future__ import annotations

import math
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

from dataset import Sen1Floods11Dataset, load_label_hw, load_split_pairs
from field_stats import (bbox_polygon, ellipsoid_surface_area_m2, field_water_statistics,
                         lonlat_cell_area_m2, parse_field_polygon)
from geotiff_io import GeoReference, read_georeference, read_gdal_nodata, read_s1_geotiff, write_raster
from inference import load_s1_model, predict_s1
from inference_viz import compare_with_label
from s2_preprocessing import grids_aligned, read_geotiff_grid
from train import evaluate_split

DATA_DIR = ML_DIR / "data"
CANDIDATE = ML_DIR / "checkpoints" / "exp2_seed7" / "unet_best.pt"
MULTIMODAL = ML_DIR / "checkpoints" / "exp3_multimodal_s1s2" / "unet_best.pt"
HAVE_REAL = CANDIDATE.exists() and (DATA_DIR / "splits" / "flood_valid_data.csv").exists()


def _geo4326(h: int, w: int, lon0: float = 79.0, lat0: float = 11.0, px: float = 1e-4) -> GeoReference:
    """Synthetic EPSG:4326 grid for arithmetic tests (Cauvery-delta-like latitude)."""
    return GeoReference(shape=(h, w), epsg=4326, transform=(px, 0.0, lon0, 0.0, -px, lat0),
                        raster_type="area", geo_tags=(), source_path="synthetic")


@unittest.skipUnless(HAVE_REAL, "Exp 2 seed-7 checkpoint or validation data not available")
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_s1_model(CANDIDATE, device="auto")
        cls.pairs = load_split_pairs(DATA_DIR, "valid")[:3]

    def test_checkpoint_loads_two_channel_unet(self):
        self.assertEqual(self.model.model.encoders[0].block[0].weight.shape[1], 2)
        self.assertEqual(self.model.train_args.get("seed"), 7)
        self.assertEqual(len(self.model.checkpoint_sha256), 64)

    def test_multimodal_checkpoint_rejected(self):
        if not MULTIMODAL.exists():
            self.skipTest("multimodal checkpoint absent")
        with self.assertRaises(ValueError):
            load_s1_model(MULTIMODAL, device="cpu")

    def test_output_shape_range_and_nodata(self):
        _, s1_path, _ = self.pairs[0]
        s1, _, _ = read_s1_geotiff(s1_path)
        s1 = s1.copy()
        s1[0, 10:20, 30:40] = np.nan          # injected invalid block
        s1[1, 100, 100] = np.inf
        pred = predict_s1(self.model, s1)
        self.assertEqual(pred.probability.shape, s1.shape[1:])
        valid = pred.valid_mask
        self.assertFalse(valid[10:20, 30:40].any())
        self.assertFalse(valid[100, 100])
        self.assertTrue(np.isnan(pred.probability[~valid]).all())
        p = pred.probability[valid]
        self.assertTrue(np.isfinite(p).all() and p.min() >= 0.0 and p.max() <= 1.0)
        self.assertFalse(pred.water_mask[~valid].any())
        s = pred.summary()
        self.assertEqual(s["valid_pixels"] + s["nodata_pixels"], s["total_pixels"])
        self.assertEqual(s["nodata_pixels"], 101)
        self.assertEqual(s["water_pixels"], int(pred.water_mask.sum()))
        m = pred.mask_uint8()
        self.assertTrue((m[~valid] == 255).all() and set(np.unique(m[valid])) <= {0, 1})

    def test_preprocessing_matches_training_dataset(self):
        ds = Sen1Floods11Dataset(DATA_DIR, "valid", crop_size=None, augment=False)
        sample = ds[0]
        s1, _, _ = read_s1_geotiff(ds.pairs[0][1])
        from dataset import preprocess_s1
        normalized, finite = preprocess_s1(s1)
        np.testing.assert_array_equal(normalized, sample["image"].numpy())

    def test_consistent_with_existing_evaluation(self):
        ds = Sen1Floods11Dataset(DATA_DIR, "valid", crop_size=None, augment=False)
        ds.pairs = self.pairs
        loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)
        ref = evaluate_split(self.model.model, loader, self.model.device, pos_weight=10.0, threshold=0.5)
        tot = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for _, s1_path, label_path in self.pairs:
            s1, _, _ = read_s1_geotiff(s1_path)
            pred = predict_s1(self.model, s1, threshold=0.5)
            c = compare_with_label(pred.water_mask, pred.valid_mask, load_label_hw(label_path))
            for k in tot:
                tot[k] += c[k]
        self.assertEqual(tot, {k: ref[k] for k in tot})

    def test_cpu_and_cuda_agree(self):
        _, s1_path, _ = self.pairs[1]
        s1, _, _ = read_s1_geotiff(s1_path)
        cpu = predict_s1(load_s1_model(CANDIDATE, device="cpu"), s1)
        self.assertEqual(str(load_s1_model(CANDIDATE, device="cpu").device), "cpu")
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        gpu = predict_s1(load_s1_model(CANDIDATE, device="cuda"), s1)
        v = cpu.valid_mask
        self.assertLess(float(np.abs(cpu.probability[v] - gpu.probability[v]).max()), 1e-3)
        self.assertGreater(float((cpu.water_mask == gpu.water_mask).mean()), 0.9999)

    def test_tiling_preserves_dimensions_and_agrees(self):
        _, s1_path, _ = self.pairs[2]
        s1, _, _ = read_s1_geotiff(s1_path)
        whole = predict_s1(self.model, s1, tile_size=512)
        tiled = predict_s1(self.model, s1, tile_size=256, tile_overlap=64)
        self.assertEqual(tiled.probability.shape, (512, 512))
        self.assertGreater(float((whole.water_mask == tiled.water_mask).mean()), 0.98)
        odd = s1[:, :301, :277]                     # not a multiple of 16 -> padded internally
        pred_odd = predict_s1(self.model, odd)
        self.assertEqual(pred_odd.probability.shape, (301, 277))

    def test_linear_units_rejected(self):
        _, s1_path, _ = self.pairs[0]
        s1, _, _ = read_s1_geotiff(s1_path)
        with self.assertRaises(ValueError):
            predict_s1(self.model, (10 ** (s1 / 10)).astype(np.float32))

    def test_geotiff_output_aligns_with_source(self):
        chip_id, s1_path, label_path = self.pairs[0]
        s1, georef, _ = read_s1_geotiff(s1_path)
        pred = predict_s1(self.model, s1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mask.tif"
            self.assertTrue(write_raster(out, pred.mask_uint8(), georef, nodata=255))
            back = read_georeference(out)
            self.assertEqual(back.transform, georef.transform)
            self.assertEqual(back.epsg, georef.epsg)
            self.assertEqual(back.shape, georef.shape)
            self.assertTrue(back.aligned_with(read_georeference(label_path)))
            self.assertTrue(grids_aligned(read_geotiff_grid(out), read_geotiff_grid(s1_path)))
            np.testing.assert_array_equal(tifffile.imread(str(out)), pred.mask_uint8())
            self.assertEqual(read_gdal_nodata(out), 255.0)
            prob = Path(tmp) / "prob.tif"
            write_raster(prob, pred.probability, georef, nodata=float("nan"))
            np.testing.assert_array_equal(np.isnan(tifffile.imread(str(prob))), np.isnan(pred.probability))


class GeoTiffNoMetadataTests(unittest.TestCase):
    def test_plain_tiff_has_no_invented_georeference(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "plain_S1Hand.tif"
            tifffile.imwrite(str(src), np.full((2, 32, 32), -12.0, dtype=np.float32))
            s1, georef, warnings = read_s1_geotiff(src)
            self.assertIsNone(georef)
            self.assertTrue(any("no georeferencing" in w for w in warnings))
            out = Path(tmp) / "mask.tif"
            self.assertFalse(write_raster(out, np.zeros((32, 32), np.uint8), None))
            self.assertIsNone(read_georeference(out))
            with self.assertRaises(ValueError):
                field_water_statistics(np.zeros((32, 32), bool), np.ones((32, 32), bool),
                                       bbox_polygon(0, 0, 1, 1), None)

    def test_numeric_nodata_becomes_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "nd_S1Hand.tif"
            arr = np.full((2, 16, 16), -12.0, dtype=np.float32)
            arr[:, 0, 0] = -9999.0
            tifffile.imwrite(str(src), arr, extratags=[(42113, "s", 0, "-9999", True)])
            s1, _, _ = read_s1_geotiff(src)
            self.assertTrue(np.isnan(s1[:, 0, 0]).all())
            self.assertEqual(int(np.isnan(s1).sum()), 2)


class FieldStatsTests(unittest.TestCase):
    def test_ellipsoid_area_matches_wgs84(self):
        # WGS84 ellipsoid surface area 510,065,621.724 km^2 (standard reference value)
        self.assertAlmostEqual(ellipsoid_surface_area_m2() / 1e6, 510065621.724, delta=1.0)

    def test_cell_area_close_to_local_approximation(self):
        lat, d = 11.0, 1e-4
        approx = (math.radians(d) * 6378137 * math.cos(math.radians(lat)) / math.sqrt(1 - 0.00669438 * math.sin(math.radians(lat)) ** 2)
                  * math.radians(d) * 6378137 * (1 - 0.00669438) / (1 - 0.00669438 * math.sin(math.radians(lat)) ** 2) ** 1.5)
        exact = lonlat_cell_area_m2(79.0, 79.0 + d, lat - d / 2, lat + d / 2)
        self.assertLess(abs(exact - approx) / approx, 1e-6)

    def test_pixel_aligned_rectangle_is_exact(self):
        g = _geo4326(40, 40)
        water = np.zeros((40, 40), bool)
        water[10:20, 10:15] = True                  # 50 water pixels inside a 10x20 field
        valid = np.ones((40, 40), bool)
        lon0, lat0, px = 79.0, 11.0, 1e-4
        poly = bbox_polygon(lon0 + 10 * px, lat0 - 20 * px, lon0 + 30 * px, lat0 - 10 * px)
        res = field_water_statistics(water, valid, poly, g)
        cell_sum = sum(lonlat_cell_area_m2(lon0 + c * px, lon0 + (c + 1) * px, lat0 - (r + 1) * px, lat0 - r * px)
                       for r in range(10, 20) for c in range(10, 30))
        water_sum = sum(lonlat_cell_area_m2(lon0 + c * px, lon0 + (c + 1) * px, lat0 - (r + 1) * px, lat0 - r * px)
                        for r in range(10, 20) for c in range(10, 15))
        self.assertAlmostEqual(res["field_area_m2"], cell_sum, delta=1e-6 * cell_sum)
        self.assertAlmostEqual(res["predicted_water_area_m2"], water_sum, delta=1e-6 * water_sum)
        self.assertAlmostEqual(res["water_percent_of_field"], 25.0, delta=1e-3)
        self.assertEqual(res["pixels_touched"], 200)
        self.assertAlmostEqual(res["unobserved_area_m2"], 0.0, delta=1e-6)

    def test_half_pixel_offset_gives_fractional_coverage(self):
        g = _geo4326(10, 10)
        water = np.zeros((10, 10), bool)
        water[:, 5] = True
        valid = np.ones((10, 10), bool)
        px = 1e-4
        # field spans columns 4.5..6.5 (half of col 4, all of col 5, half of col 6), rows 2..4
        poly = bbox_polygon(79.0 + 4.5 * px, 11.0 - 4 * px, 79.0 + 6.5 * px, 11.0 - 2 * px)
        res = field_water_statistics(water, valid, poly, g)
        self.assertAlmostEqual(res["water_percent_of_field"], 50.0, delta=1e-3)

    def test_rotated_polygon_matches_supersampling(self):
        g = _geo4326(60, 60)
        rng = np.random.default_rng(0)
        water = rng.random((60, 60)) < 0.3
        valid = np.ones((60, 60), bool)
        px, cx, cy = 1e-4, 79.0 + 30e-4, 11.0 - 30e-4
        ang = math.radians(27)
        corners = [(-18, -9), (18, -9), (18, 9), (-18, 9)]
        ring = [[cx + px * (x * math.cos(ang) - y * math.sin(ang)), cy + px * (x * math.sin(ang) + y * math.cos(ang))]
                for x, y in corners]
        poly = {"type": "Polygon", "coordinates": [ring + [ring[0]]]}
        res = field_water_statistics(water, valid, poly, g)
        # brute force: 16x16 sub-samples per pixel, point-in-polygon in lon/lat (cells ~ equal area locally)
        from matplotlib.path import Path as MplPath
        path = MplPath(np.asarray(ring))
        n = 16
        sub = (np.arange(n) + 0.5) / n
        inside_frac = np.zeros((60, 60))
        for r in range(60):
            ys = 11.0 - (r + sub) * px
            for c in range(60):
                xs = 79.0 + (c + sub) * px
                pts = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
                inside_frac[r, c] = path.contains_points(pts).mean()
        approx_pct = 100 * (inside_frac * water).sum() / inside_frac.sum()
        self.assertAlmostEqual(res["water_percent_of_field"], approx_pct, delta=0.5)
        self.assertAlmostEqual(res["field_area_m2"] / (36 * 18 * lonlat_cell_area_m2(79, 79 + px, cy, cy + px)), 1.0,
                               delta=1e-3)

    def test_hole_partial_outside_and_nodata(self):
        g = _geo4326(20, 20)
        water = np.ones((20, 20), bool)
        valid = np.ones((20, 20), bool)
        valid[0:5, :] = False
        px = 1e-4
        outer = [[79.0 - 10 * px, 11.0 - 10 * px], [79.0 + 10 * px, 11.0 - 10 * px],
                 [79.0 + 10 * px, 11.0 + 0 * px], [79.0 - 10 * px, 11.0 + 0 * px], [79.0 - 10 * px, 11.0 - 10 * px]]
        hole = [[79.0 + 2 * px, 11.0 - 8 * px], [79.0 + 2 * px, 11.0 - 6 * px], [79.0 + 4 * px, 11.0 - 6 * px],
                [79.0 + 4 * px, 11.0 - 8 * px], [79.0 + 2 * px, 11.0 - 8 * px]]
        res = field_water_statistics(water, valid, {"type": "Polygon", "coordinates": [outer, hole]}, g)
        # field = 20x10 px minus 2x2 hole = 196 px; half (100 px) outside raster (west of lon 79); 5 rows nodata
        f = res["field_area_m2"] / lonlat_cell_area_m2(79, 79 + px, 11 - 5 * px, 11 - 4 * px)
        self.assertAlmostEqual(f, 196, delta=0.05)
        self.assertAlmostEqual(res["outside_raster_area_m2"] / res["field_area_m2"], 100 / 196, delta=1e-3)
        self.assertAlmostEqual(res["nodata_area_m2"] / res["field_area_m2"], 50 / 196, delta=1e-3)
        self.assertAlmostEqual(res["water_percent_of_observed"], 100.0, delta=1e-6)
        self.assertTrue(any("outside the raster" in w for w in res["warnings"]))
        self.assertTrue(any("inconclusive" in w for w in res["warnings"]))

    def test_invalid_geometries_rejected(self):
        bowtie = {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]}
        with self.assertRaises(ValueError):
            parse_field_polygon(bowtie)
        with self.assertRaises(ValueError):
            parse_field_polygon({"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1]]]})  # open
        with self.assertRaises(ValueError):
            parse_field_polygon({"type": "Polygon", "coordinates": [[[11, 95], [12, 95], [12, 96], [11, 95]]]})
        with self.assertRaises(ValueError):
            parse_field_polygon({"type": "Point", "coordinates": [0, 0]})

    def test_crs_mismatch_not_guessed(self):
        g = _geo4326(10, 10)
        with self.assertRaises(NotImplementedError):
            field_water_statistics(np.zeros((10, 10), bool), np.ones((10, 10), bool),
                                   bbox_polygon(0, 0, 10, 10), g, polygon_crs="EPSG:32644")


if __name__ == "__main__":
    unittest.main()
