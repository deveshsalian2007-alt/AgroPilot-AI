"""Tests for the backend integration adapter (ml_adapter.py).

Inputs are Sen1Floods11 *validation* chips split into single-band VV/VH GeoTIFFs in a
temporary directory, or deterministic transformations of them (linear power, shifted
grid, NaN-filled, integer-cast) to exercise the validation paths. The test split is
never used. Skipped if the Exp 2 seed-7 checkpoint or validation data are absent.

Run with:
    agents-devesh/ml/.venv/Scripts/python.exe -m unittest agents-devesh/ml/test_ml_adapter.py -v
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import ml_adapter  # noqa: E402
from field_stats import lonlat_to_equal_area  # noqa: E402
from geotiff_io import GeoReference, read_georeference, read_s1_geotiff, write_raster  # noqa: E402
from inference import predict_s1  # noqa: E402
from ml_adapter import (OUTPUT_FILES, S1InputMetadata, S1WaterSegmentationAdapter,  # noqa: E402
                        split_s1_stack)

DATA_DIR = ML_DIR / "data"
CHECKPOINT = ML_DIR / "checkpoints" / "exp2_seed7" / "unet_best.pt"
VALID_CSV = DATA_DIR / "splits" / "flood_valid_data.csv"
CHIP_WET, CHIP_DRY = "India_1018317", "Ghana_5079"
HAVE_REAL = CHECKPOINT.exists() and VALID_CSV.exists() and all(
    (DATA_DIR / "S1Hand" / f"{c}_S1Hand.tif").exists() for c in (CHIP_WET, CHIP_DRY))
SIGMA0 = S1InputMetadata(backscatter="sigma0", units="dB", speckle_filtered=False)


def _validation_chips() -> set[str]:
    with VALID_CSV.open(encoding="utf-8", newline="") as fh:
        return {row[0].replace("_S1Hand.tif", "") for row in csv.reader(fh) if row}


def _write_plain(path: Path, arr: np.ndarray, extratags=()) -> Path:
    """Non-georeferenced TIFF (no geo tags at all)."""
    tifffile.imwrite(str(path), arr, photometric="minisblack", extratags=list(extratags), metadata=None)
    return path


def _gdal_items(description: str, items: dict[str, str]) -> tuple:
    xml = (f'<GDALMetadata><Item name="DESCRIPTION" sample="0" role="description">{description}</Item>'
           + "".join(f'<Item name="{k}">{v}</Item>' for k, v in items.items()) + "</GDALMetadata>")
    return (42112, "s", 0, xml, True)


@unittest.skipUnless(HAVE_REAL, "Exp 2 seed-7 checkpoint or validation chips not available")
class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        valid = _validation_chips()
        assert CHIP_WET in valid and CHIP_DRY in valid, "fixtures must come from the validation split"
        cls.adapter = S1WaterSegmentationAdapter(CHECKPOINT, device="auto")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.stack = DATA_DIR / "S1Hand" / f"{CHIP_WET}_S1Hand.tif"
        cls.vv, cls.vh = split_s1_stack(cls.stack, cls.root / "inputs")
        cls.s1, cls.georef, _ = read_s1_geotiff(cls.stack)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _out(self, name: str) -> Path:
        return self.root / "out" / name

    def _assert_failed(self, result: dict, code: str, out: Path):
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["error"]["code"], code)
        self.assertIsNone(result["prediction"])
        self.assertFalse((out / OUTPUT_FILES["water_mask"]).exists())
        self.assertFalse((out / OUTPUT_FILES["probability"]).exists())
        on_disk = json.loads((out / OUTPUT_FILES["result"]).read_text(encoding="utf-8"))
        self.assertEqual(on_disk["error"]["code"], code)

    # ------------------------------------------------------------------ happy path
    def test_validation_chip_matches_inference_pipeline(self):
        out = self._out("wet")
        r = self.adapter.run(self.vv, self.vh, out, metadata=SIGMA0)
        self.assertEqual(r["status"], "COMPLETED")
        ref = predict_s1(self.adapter.loaded, self.s1, threshold=0.5)
        self.assertEqual(r["prediction"]["water_pixels"], int(ref.water_mask.sum()))
        self.assertEqual(r["prediction"]["valid_pixels"], int(ref.valid_mask.sum()))
        self.assertAlmostEqual(r["prediction"]["water_percent_of_valid"],
                               round(100 * ref.water_mask.sum() / ref.valid_mask.sum(), 4))
        mask = tifffile.imread(str(out / "water_mask.tif"))
        np.testing.assert_array_equal(mask, ref.mask_uint8())
        prob = tifffile.imread(str(out / "probability.tif"))
        np.testing.assert_allclose(prob, ref.probability, atol=1e-6, equal_nan=True)
        for name in ("water_mask.tif", "probability.tif"):
            self.assertTrue(read_georeference(out / name).aligned_with(self.georef))
        self.assertTrue(r["outputs"]["georeferenced"])
        self.assertTrue(r["input_validation"]["co_registered"])
        self.assertIs(r["input_validation"]["within_validated_domain"], True)
        on_disk = json.loads((out / "ml_result.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["prediction"], r["prediction"])

    def test_json_fields_and_separation_from_geospatial(self):
        r = self.adapter.run(self.vv, self.vh, self._out("fields"), metadata=SIGMA0)
        self.assertEqual(r["result_type"], "ml_s1_surface_water_segmentation")
        self.assertEqual(r["model"]["name"], "s1_unet_exp2_seed7")
        self.assertTrue(r["model"]["checkpoint_id"].startswith("s1_unet_exp2_seed7@sha256:"))
        self.assertEqual(len(r["model"]["checkpoint_sha256"]), 64)
        self.assertEqual(r["threshold"], 0.5)
        for key in ("water_mask", "probability", "result_json"):
            self.assertTrue(Path(r["outputs"][key]).exists())
        # Not shaped as the shared evidence block owned by the geospatial/agent contract.
        for key in ("flood_analysis", "imagery_quality", "ndvi", "provenance"):
            self.assertNotIn(key, r)
        self.assertIn("not confirmed flooding", r["scope"])

    def test_water_area_matches_independent_equal_area_sum(self):
        r = self.adapter.run(self.vv, self.vh, self._out("area"), metadata=SIGMA0)
        ref = predict_s1(self.adapter.loaded, self.s1)
        a, _, c, _, e, f = self.georef.transform
        h, w = self.georef.shape
        x, _ = lonlat_to_equal_area(np.array([c, c + a * w]), np.zeros(2))
        _, y = lonlat_to_equal_area(np.zeros(h + 1), f + e * np.arange(h + 1))
        cell = abs(x[1] - x[0]) / w * np.abs(np.diff(y))          # m2 per pixel, per row
        expected_ha = float((ref.water_mask * cell[:, None]).sum()) / 1e4
        self.assertAlmostEqual(r["area"]["predicted_water_area_ha"], expected_ha, places=2)
        self.assertLessEqual(r["area"]["predicted_water_area_ha"], r["area"]["valid_area_ha"])

    def test_dry_chip_has_no_water_and_numbers_not_invented(self):
        vv, vh = split_s1_stack(DATA_DIR / "S1Hand" / f"{CHIP_DRY}_S1Hand.tif", self.root / "dry_in")
        r = self.adapter.run(vv, vh, self._out("dry"), metadata=SIGMA0)
        self.assertEqual(r["status"], "COMPLETED")
        self.assertEqual(r["prediction"]["water_pixels"], 0)
        self.assertEqual(r["prediction"]["water_percent_of_valid"], 0.0)
        self.assertEqual(r["area"]["predicted_water_area_ha"], 0.0)

    # ------------------------------------------------------------------ load once
    def test_model_loaded_once_and_reused(self):
        model_obj = self.adapter.loaded.model
        with mock.patch.object(ml_adapter, "load_s1_model") as loader:
            for i in range(2):
                self.adapter.run(self.vv, self.vh, self._out(f"reuse{i}"), metadata=SIGMA0)
            loader.assert_not_called()
        self.assertIs(self.adapter.loaded.model, model_obj)

    # ------------------------------------------------------------------ dates
    def test_acquisition_date_only_from_caller_or_explicit_metadata(self):
        r = self.adapter.run(self.vv, self.vh, self._out("nodate"), metadata=SIGMA0)
        self.assertIsNone(r["acquisition"]["date"])
        self.assertIn("Acquisition date unknown.", r["warnings"])

        md = S1InputMetadata(backscatter="sigma0", units="dB", speckle_filtered=False,
                             acquisition_date="2026-11-20T00:43:12Z", acquisition_date_source="test catalogue")
        r = self.adapter.run(self.vv, self.vh, self._out("caller_date"), metadata=md)
        self.assertEqual(r["acquisition"]["date"], "2026-11-20")
        self.assertEqual(r["acquisition"]["datetime"], "2026-11-20T00:43:12Z")
        self.assertEqual(r["acquisition"]["source"], "test catalogue")

        bad = S1InputMetadata(acquisition_date="20/11/2026")
        self._assert_failed(self.adapter.run(self.vv, self.vh, self._out("bad_date"), metadata=bad),
                            "INVALID_METADATA", self._out("bad_date"))

    def test_date_read_from_gdal_metadata_item_but_not_tiff_datetime(self):
        vv_arr, vh_arr = self.s1[0], self.s1[1]
        d = self.root / "dated"
        d.mkdir(exist_ok=True)
        vv = _write_plain(d / "vv.tif", vv_arr, [_gdal_items("VV", {"ACQUISITION_DATE": "2016-08-12"})])
        vh = _write_plain(d / "vh.tif", vh_arr, [_gdal_items("VH", {"ACQUISITION_DATE": "2016-08-12"})])
        r = self.adapter.run(vv, vh, self._out("dated"), metadata=SIGMA0)
        self.assertEqual(r["acquisition"]["date"], "2016-08-12")
        self.assertIn("ACQUISITION_DATE", r["acquisition"]["source"])
        # tifffile writes a TIFF DateTime tag by default; it must not be used as a date.
        vv2, vh2 = d / "vv_dt.tif", d / "vh_dt.tif"
        tifffile.imwrite(str(vv2), vv_arr, datetime=True, metadata=None)
        tifffile.imwrite(str(vh2), vh_arr, datetime=True, metadata=None)
        with tifffile.TiffFile(str(vv2)) as tif:
            self.assertIn(306, tif.pages[0].tags)  # the DateTime tag really is present
        r = self.adapter.run(vv2, vh2, self._out("tiff_datetime"), metadata=SIGMA0)
        self.assertIsNone(r["acquisition"]["date"])
        # Conflicting explicit dates in VV and VH are not resolved by guessing.
        vh3 = _write_plain(d / "vh_other.tif", vh_arr, [_gdal_items("VH", {"ACQUISITION_DATE": "2016-08-13"})])
        r = self.adapter.run(vv, vh3, self._out("conflict"), metadata=SIGMA0)
        self.assertIsNone(r["acquisition"]["date"])
        self.assertTrue(any("different acquisition dates" in w for w in r["warnings"]))

    # ------------------------------------------------------------------ georeferencing
    def test_no_georeference_gives_no_area_and_plain_outputs(self):
        d = self.root / "plain"
        d.mkdir(exist_ok=True)
        vv = _write_plain(d / "vv.tif", self.s1[0])
        vh = _write_plain(d / "vh.tif", self.s1[1])
        r = self.adapter.run(vv, vh, self._out("plain"), metadata=SIGMA0)
        self.assertEqual(r["status"], "COMPLETED")
        self.assertFalse(r["outputs"]["georeferenced"])
        self.assertIsNone(r["input"]["georeference"])
        self.assertIsNone(r["area"]["predicted_water_area_ha"])
        self.assertIsNotNone(r["prediction"]["water_percent_of_valid"])
        self.assertIsNone(read_georeference(self._out("plain") / "water_mask.tif"))

    def test_grid_mismatches_rejected(self):
        a, b, c, d_, e, f = self.georef.transform
        shifted = GeoReference(shape=self.georef.shape, epsg=4326, transform=(a, b, c + 10 * a, d_, e, f),
                               raster_type="area", geo_tags=(
                                   (33550, "d", (a, -e, 0.0)), (33922, "d", (0.0, 0.0, 0.0, c + 10 * a, f, 0.0)),
                                   *[t for t in self.georef.geo_tags if t[0] not in (33550, 33922)]),
                               source_path="shifted")
        vh_shift = self.root / "vh_shift.tif"
        write_raster(vh_shift, self.s1[1], shifted, nodata=float("nan"), description="VH")
        self.assertFalse(read_georeference(vh_shift).aligned_with(self.georef))
        self._assert_failed(self.adapter.run(self.vv, vh_shift, self._out("shift")), "GRID_MISMATCH",
                            self._out("shift"))

        vh_plain = _write_plain(self.root / "vh_plain.tif", self.s1[1])
        self._assert_failed(self.adapter.run(self.vv, vh_plain, self._out("half_geo")), "GRID_MISMATCH",
                            self._out("half_geo"))

        vh_small = _write_plain(self.root / "vh_small.tif", self.s1[1][:256])
        vv_plain = _write_plain(self.root / "vv_plain.tif", self.s1[0])
        self._assert_failed(self.adapter.run(vv_plain, vh_small, self._out("size")), "GRID_MISMATCH",
                            self._out("size"))

    # ------------------------------------------------------------------ invalid input
    def test_missing_and_unreadable_inputs(self):
        self._assert_failed(self.adapter.run(self.root / "nope_vv.tif", self.vh, self._out("missing")),
                            "INPUT_NOT_FOUND", self._out("missing"))
        junk = self.root / "junk.tif"
        junk.write_text("not a tiff", encoding="utf-8")
        self._assert_failed(self.adapter.run(junk, self.vh, self._out("junk")), "INPUT_UNREADABLE",
                            self._out("junk"))

    def test_band_count_swap_dtype_and_units(self):
        self._assert_failed(self.adapter.run(self.stack, self.vh, self._out("two_band")), "INVALID_BAND_COUNT",
                            self._out("two_band"))
        self._assert_failed(self.adapter.run(self.vh, self.vv, self._out("swapped")), "BAND_MISMATCH",
                            self._out("swapped"))
        ints = _write_plain(self.root / "vv_int.tif", np.nan_to_num(self.s1[0]).astype(np.int16))
        vh_plain = _write_plain(self.root / "vh_plain2.tif", self.s1[1])
        self._assert_failed(self.adapter.run(ints, vh_plain, self._out("int")), "INVALID_DTYPE", self._out("int"))
        lin_vv = _write_plain(self.root / "vv_lin.tif", (10 ** (self.s1[0] / 10)).astype(np.float32))
        lin_vh = _write_plain(self.root / "vh_lin.tif", (10 ** (self.s1[1] / 10)).astype(np.float32))
        self._assert_failed(self.adapter.run(lin_vv, lin_vh, self._out("linear")), "UNSUPPORTED_UNITS",
                            self._out("linear"))
        declared_linear = S1InputMetadata(units="linear")
        self._assert_failed(self.adapter.run(self.vv, self.vh, self._out("decl_lin"), metadata=declared_linear),
                            "UNSUPPORTED_UNITS", self._out("decl_lin"))

    def test_out_of_domain_declarations_are_flagged_not_hidden(self):
        md = S1InputMetadata(backscatter="gamma0", units="dB", speckle_filtered=True)
        r = self.adapter.run(self.vv, self.vh, self._out("gamma0"), metadata=md)
        self.assertEqual(r["status"], "COMPLETED")
        self.assertIs(r["input_validation"]["within_validated_domain"], False)
        self.assertTrue(any("gamma0" in w for w in r["warnings"]))
        self.assertTrue(any("speckle" in w for w in r["warnings"]))
        r = self.adapter.run(self.vv, self.vh, self._out("undeclared"))
        self.assertIsNone(r["input_validation"]["within_validated_domain"])
        self.assertEqual(r["input_validation"]["units"], "dB (inferred from values; not declared)")

    def test_nodata_handling(self):
        vv = self.s1[0].copy()
        vv[:100] = -9999.0
        nodata_tag = (42113, "s", 0, "-9999", True)
        vv_p = _write_plain(self.root / "vv_nd.tif", vv, [nodata_tag])
        vh_p = _write_plain(self.root / "vh_nd.tif", self.s1[1])
        r = self.adapter.run(vv_p, vh_p, self._out("nodata"), metadata=SIGMA0)
        self.assertEqual(r["prediction"]["nodata_pixels"], 100 * 512)
        mask = tifffile.imread(str(self._out("nodata") / "water_mask.tif"))
        self.assertTrue((mask[:100] == 255).all())
        self.assertTrue(np.isnan(tifffile.imread(str(self._out("nodata") / "probability.tif"))[:100]).all())

        nan_vv = _write_plain(self.root / "vv_nan.tif", np.full((64, 64), np.nan, np.float32))
        nan_vh = _write_plain(self.root / "vh_nan.tif", np.full((64, 64), np.nan, np.float32))
        r = self.adapter.run(nan_vv, nan_vh, self._out("all_nan"), metadata=SIGMA0)
        self.assertEqual(r["status"], "NO_VALID_DATA")
        self.assertIsNone(r["prediction"]["water_percent_of_valid"])
        self.assertTrue((tifffile.imread(str(self._out("all_nan") / "water_mask.tif")) == 255).all())

    def test_threshold_and_existing_outputs(self):
        self._assert_failed(self.adapter.run(self.vv, self.vh, self._out("thr"), threshold=1.5),
                            "INVALID_THRESHOLD", self._out("thr"))
        out = self._out("exists")
        first = self.adapter.run(self.vv, self.vh, out, metadata=SIGMA0)
        before = (out / "ml_result.json").read_text(encoding="utf-8")
        again = self.adapter.run(self.vv, self.vh, out, metadata=SIGMA0)
        self.assertEqual(again["error"]["code"], "OUTPUT_EXISTS")
        self.assertEqual((out / "ml_result.json").read_text(encoding="utf-8"), before)  # untouched
        redo = self.adapter.run(self.vv, self.vh, out, metadata=SIGMA0, threshold=0.7, overwrite=True)
        self.assertEqual(redo["status"], "COMPLETED")
        self.assertLessEqual(redo["prediction"]["water_pixels"], first["prediction"]["water_pixels"])

    # ------------------------------------------------------------------ real-export format
    def test_utm_grid_like_gee_export(self):
        """EPSG:32644 / 10 m / -9999 nodata, laid out like the GEE S1_GRD export.

        Pixel values are the validation chip's own (not real Cauvery data); only the
        container format matches the real export.
        """
        vv, vh = self.s1[0, :256, :256].copy(), self.s1[1, :256, :256].copy()
        vv[:5] = -9999.0  # an edge strip with no data, on one band only
        x0, y0 = 326040.0, 1193460.0
        keys = (1, 1, 0, 4, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32644, 3076, 0, 1, 9001)
        geo = [(33550, "d", 3, (10.0, 10.0, 0.0), True), (33922, "d", 6, (0, 0, 0, x0, y0, 0), True),
               (34735, "H", len(keys), keys, True), (42113, "s", 0, "-9999", True)]
        paths = {}
        for name, arr in (("VV", vv), ("VH", vh)):
            paths[name] = self.root / f"utm_{name}.tif"
            tifffile.imwrite(str(paths[name]), arr.astype(np.float32), tile=(256, 256), compression="zlib",
                             photometric="minisblack", metadata=None,
                             extratags=geo + [_gdal_items(name, {})])
        out = self._out("utm")
        r = self.adapter.run(paths["VV"], paths["VH"], out, metadata=SIGMA0)
        self.assertEqual(r["status"], "COMPLETED")
        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(OUTPUT_FILES.values()))
        self.assertIs(r["input_validation"]["within_validated_domain"], True)
        self.assertEqual(r["input_validation"]["pixel_size_m"], 10.0)

        gin = read_georeference(paths["VV"])
        for name in ("water_mask.tif", "probability.tif"):
            g = read_georeference(out / name)
            self.assertEqual(g.epsg, 32644)
            self.assertEqual(g.transform, (10.0, 0.0, x0, 0.0, -10.0, y0))
            self.assertEqual(g.shape, (256, 256))
            self.assertEqual(dict((c, v) for c, _, v in g.geo_tags)[34735],
                             dict((c, v) for c, _, v in gin.geo_tags)[34735])

        ref_in = np.stack([np.where(vv == -9999.0, np.nan, vv), vh]).astype(np.float32)
        ref = predict_s1(self.adapter.loaded, ref_in, threshold=0.5)
        mask = tifffile.imread(str(out / "water_mask.tif"))
        prob = tifffile.imread(str(out / "probability.tif"))
        np.testing.assert_array_equal(mask, ref.mask_uint8())
        self.assertTrue((mask[:5] == 255).all())          # nodata stays nodata ...
        self.assertTrue(np.isnan(prob[:5]).all())
        self.assertEqual(r["prediction"]["nodata_pixels"], 5 * 256)
        self.assertEqual(r["prediction"]["valid_pixels"], 256 * 256 - 5 * 256)
        self.assertEqual(r["prediction"]["water_pixels"], int((mask == 1).sum()))  # ... and is never water
        self.assertTrue(r["area"]["method"].startswith("planar pixel area in EPSG:32644"))
        self.assertAlmostEqual(r["area"]["valid_area_ha"], r["prediction"]["valid_pixels"] * 100 / 1e4, places=4)
        self.assertAlmostEqual(r["area"]["predicted_water_area_ha"],
                               r["prediction"]["water_pixels"] * 100 / 1e4, places=4)

    def test_plain_dict_metadata(self):
        as_dict = {"backscatter": "sigma0", "units": "dB", "speckle_filtered": False,
                   "acquisition_date": "2016-08-12T00:31:50Z", "acquisition_date_source": "test"}
        r = self.adapter.run(self.vv, self.vh, self._out("dict_ok"), metadata=as_dict)
        self.assertEqual(r["status"], "COMPLETED")
        self.assertIs(r["input_validation"]["within_validated_domain"], True)
        self.assertEqual(r["acquisition"]["date"], "2016-08-12")
        self.assertEqual(r["input"]["declared_metadata"]["backscatter"], "sigma0")
        for i, bad in enumerate(({"backscatter": "sigma0", "speckle_filter": "none"},   # unknown key
                                 {"speckle_filtered": "no"},                             # wrong type
                                 {"units": 10},                                          # wrong type
                                 ["sigma0", "dB"])):                                     # not a mapping
            out = self._out(f"dict_bad_{i}")
            self._assert_failed(self.adapter.run(self.vv, self.vh, out, metadata=bad), "INVALID_METADATA", out)
        # An invalid dict must not overwrite an existing result either.
        out = self._out("dict_ok")
        before = (out / "ml_result.json").read_text(encoding="utf-8")
        again = self.adapter.run(self.vv, self.vh, out, metadata={"bogus": 1})
        self.assertEqual(again["error"]["code"], "OUTPUT_EXISTS")
        self.assertEqual((out / "ml_result.json").read_text(encoding="utf-8"), before)

    def test_unsupported_compression_is_reported_clearly(self):
        # LERC (34887) needs imagecodecs and has no built-in fallback (plain LZW now has one,
        # see test_field_inference.LzwTests).
        try:
            tifffile.TIFF.DECOMPRESSORS[34887]
            self.skipTest("imagecodecs is installed, so LERC decodes here")
        except KeyError:
            pass
        # Write an uncompressed copy, then mark it LERC in the header (the check runs before
        # any pixel is decoded, so the payload never matters).
        path = _write_plain(self.root / "lerc_vv.tif", self.s1[0])
        with tifffile.TiffFile(str(path)) as tif:
            offset = tif.pages[0].tags[259].valueoffset
        with path.open("r+b") as fh:
            fh.seek(offset)
            fh.write((34887).to_bytes(2, "little"))
        with tifffile.TiffFile(str(path)) as tif:
            self.assertEqual(int(tif.pages[0].compression), 34887)
        out = self._out("lerc")
        r = self.adapter.run(path, self.vh, out, metadata=SIGMA0)
        self._assert_failed(r, "UNSUPPORTED_COMPRESSION", out)
        self.assertIn("LERC", r["error"]["message"])
        self.assertIn("imagecodecs", r["error"]["message"])

    # ------------------------------------------------------------------ CLI
    def test_cli_stack_and_failure_exit_codes(self):
        out = self._out("cli")
        with mock.patch.object(ml_adapter, "S1WaterSegmentationAdapter", return_value=self.adapter):
            code = ml_adapter.main(["--s1-stack", str(self.stack), "--output-dir", str(out),
                                    "--backscatter", "sigma0", "--units", "dB", "--speckle-filtered", "no",
                                    "--acquisition-date", "2016-08-12",
                                    "--acquisition-date-source", "Sen1Floods11 event-level s1_date"])
            self.assertEqual(code, 0)
            r = json.loads((out / "ml_result.json").read_text(encoding="utf-8"))
            self.assertEqual(r["acquisition"]["date"], "2016-08-12")
            code = ml_adapter.main(["--vv", str(self.root / "missing.tif"), "--vh", str(self.vh),
                                    "--output-dir", str(self._out("cli_fail"))])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
