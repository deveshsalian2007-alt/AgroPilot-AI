"""Tests for field-level inference on arbitrary farm polygons (field_inference.py) and the
pieces it relies on: WGS84 <-> UTM projection, exact polygon coverage, windowed GeoTIFF
output and the built-in LZW decoder.

Model tests use the Sen1Floods11 *validation* chip India_1018317 (never the test split),
re-packaged in the Google Earth Engine export layout (EPSG:32644, 10 m, -9999 nodata).
Real-data tests use the Needamangalam GEE exports when present on this machine.

Run with:
    agents-devesh/ml/.venv/Scripts/python.exe -m unittest agents-devesh/ml/test_field_inference.py -v
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from field_stats import (_clip_ring_to_rect, _shoelace, coverage_statistics, field_coverage,  # noqa: E402
                         field_water_statistics)
from geo_projection import K0, WGS84_A, WGS84_F, lonlat_to_utm, utm_to_lonlat  # noqa: E402
from geotiff_io import (GeoReference, lzw_decode, read_georeference, read_lzw_single_band,  # noqa: E402
                        read_s1_geotiff, write_raster)

DATA_DIR = ML_DIR / "data"
CHECKPOINT = ML_DIR / "checkpoints" / "exp2_seed7" / "unet_best.pt"
VALID_CSV = DATA_DIR / "splits" / "flood_valid_data.csv"
CHIP = "India_1018317"
HAVE_MODEL = CHECKPOINT.exists() and (DATA_DIR / "S1Hand" / f"{CHIP}_S1Hand.tif").exists()
NEEDA = Path("C:/AgroPilot-data/Needamangalam")
HAVE_NEEDA = HAVE_MODEL and (NEEDA / "latest_VV_20261121.tif").exists() and (NEEDA / "deflate_copies").exists()
X0, Y0 = 326040.0, 1193460.0   # grid of the real Needamangalam GEE export
GEO_KEYS = (1, 1, 0, 4, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32644, 3076, 0, 1, 9001)
SIGMA0_REAL = {"backscatter": "sigma0", "units": "dB", "speckle_filtered": False,
               "acquisition_date": "2026-11-21T00:31:50Z",
               "acquisition_date_source": "latest_metadata_20261121.csv acquisition_start",
               "product_id": "S1D_IW_GRDH_1SDV_20261121T003150_20261121T003215_005558_00AA46_F82E"}


# ---------------------------------------------------------------- helpers
def lzw_encode(data: bytes) -> bytes:
    """Reference TIFF LZW encoder (MSB-first, early change, clear at table full) for tests."""
    out, acc, nacc = bytearray(), 0, 0

    def emit(code, nbits):
        nonlocal acc, nacc
        acc, nacc = (acc << nbits) | code, nacc + nbits
        while nacc >= 8:
            nacc -= 8
            out.append((acc >> nacc) & 0xFF)
        acc &= (1 << nacc) - 1

    def reset():
        return {bytes([i]): i for i in range(256)}, 258, 9

    table, nxt, nbits = reset()
    emit(256, nbits)
    w = b""
    for b in data:
        wc = w + bytes([b])
        if wc in table:
            w = wc
            continue
        emit(table[w], nbits)
        table[wc] = nxt
        nxt += 1
        if nxt == 4094:
            emit(256, nbits)
            table, nxt, nbits = reset()
        elif nxt >= (1 << nbits):
            nbits += 1
        w = bytes([b])
    if w:
        emit(table[w], nbits)
        nxt += 1
        if nxt >= (1 << nbits) and nbits < 12:
            nbits += 1
    emit(257, nbits)
    if nacc:
        out.append((acc << (8 - nacc)) & 0xFF)
    return bytes(out)


def rewrite_as_lzw(path: Path) -> None:
    """Re-compress every strip/tile of an uncompressed TIFF in place with LZW (pixels unchanged)."""
    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        assert int(page.compression) == 1
        off_tag = page.tags[324 if page.is_tiled else 273]
        cnt_tag = page.tags[325 if page.is_tiled else 279]
        comp_off = page.tags[259].valueoffset
        chunks = []
        for o, c in zip(page.dataoffsets, page.databytecounts):
            tif.filehandle.seek(o)
            chunks.append(tif.filehandle.read(c))
        fmt = {4: "I", 3: "H", 16: "Q"}[int(off_tag.dtype)]
        cfmt = {4: "I", 3: "H", 16: "Q"}[int(cnt_tag.dtype)]
    with path.open("r+b") as fh:
        fh.seek(0, 2)
        new_off, new_cnt = [], []
        for ch in chunks:
            enc = lzw_encode(ch)
            new_off.append(fh.tell())
            new_cnt.append(len(enc))
            fh.write(enc)
        fh.seek(off_tag.valueoffset)
        fh.write(struct.pack("<" + fmt * len(new_off), *new_off))
        fh.seek(cnt_tag.valueoffset)
        fh.write(struct.pack("<" + cfmt * len(new_cnt), *new_cnt))
        fh.seek(comp_off)
        fh.write((5).to_bytes(2, "little"))


def utm_geotiff(path: Path, arr: np.ndarray, name: str, tile=(256, 256), compression="zlib", x0=X0, y0=Y0) -> Path:
    xml = f'<GDALMetadata><Item name="DESCRIPTION" sample="0" role="description">{name}</Item></GDALMetadata>'
    tags = [(33550, "d", 3, (10.0, 10.0, 0.0), True), (33922, "d", 6, (0, 0, 0, x0, y0, 0), True),
            (34735, "H", len(GEO_KEYS), GEO_KEYS, True), (42113, "s", 0, "-9999", True), (42112, "s", 0, xml, True)]
    tifffile.imwrite(str(path), arr.astype(np.float32), tile=tile, compression=compression,
                     photometric="minisblack", metadata=None, extratags=tags)
    return path


def pixel_polygon(corners, x0=X0, y0=Y0, ndigits=None) -> dict:
    """WGS84 GeoJSON polygon from (col, row) pixel-corner coordinates on a 10 m UTM 44N grid."""
    xs = [x0 + 10 * c for c, _ in corners]
    ys = [y0 - 10 * r for _, r in corners]
    lon, lat = utm_to_lonlat(xs, ys, 44, False)
    ring = [[float(a), float(b)] for a, b in zip(lon, lat)]
    if ndigits is not None:
        ring = [[round(a, ndigits), round(b, ndigits)] for a, b in ring]
    return {"type": "Polygon", "coordinates": [ring + [ring[0]]]}


def brute_force_coverage(rings, xe, ye):
    """Clip every cell (the original O(cells x vertices) method) for comparison."""
    cov = np.zeros((len(ye) - 1, len(xe) - 1))
    for r in range(len(ye) - 1):
        y0, y1 = min(ye[r], ye[r + 1]), max(ye[r], ye[r + 1])
        for c in range(len(xe) - 1):
            part = 0.0
            o = _clip_ring_to_rect([tuple(p) for p in rings[0]], xe[c], xe[c + 1], y0, y1)
            if len(o) >= 3:
                part = abs(_shoelace(np.asarray(o)))
                for hole in rings[1:]:
                    hc = _clip_ring_to_rect([tuple(p) for p in hole], xe[c], xe[c + 1], y0, y1)
                    if len(hc) >= 3:
                        part -= abs(_shoelace(np.asarray(hc)))
            cov[r, c] = max(part, 0.0)
    return cov


# ---------------------------------------------------------------- projection
class ProjectionTests(unittest.TestCase):
    def test_matches_snyder_series_and_meridian_arc(self):
        e2 = WGS84_F * (2 - WGS84_F)
        ep2 = e2 / (1 - e2)

        def snyder(lon, lat, zone):  # USGS PP 1395 eqs. 8-9, 8-10 (independent formulation)
            lam0, phi = math.radians(-183 + 6 * zone), math.radians(lat)
            n = WGS84_A / math.sqrt(1 - e2 * math.sin(phi) ** 2)
            t, c = math.tan(phi) ** 2, ep2 * math.cos(phi) ** 2
            a = (math.radians(lon) - lam0) * math.cos(phi)
            m = WGS84_A * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
                           - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * phi)
                           + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * phi)
                           - (35 * e2 ** 3 / 3072) * math.sin(6 * phi))
            x = K0 * n * (a + (1 - t + c) * a ** 3 / 6 + (5 - 18 * t + t * t + 72 * c - 58 * ep2) * a ** 5 / 120)
            y = K0 * (m + n * math.tan(phi) * (a * a / 2 + (5 - t + 9 * c + 4 * c * c) * a ** 4 / 24
                                              + (61 - 58 * t + t * t + 600 * c - 330 * ep2) * a ** 6 / 720))
            return x + 500000, y
        for lon, lat in ((79.42, 10.78), (78.1, 13.0), (80.9, 30.0), (81.0, 0.5)):
            x, y = lonlat_to_utm(lon, lat, 44, False)
            xs, ys = snyder(lon, lat, 44)
            self.assertLess(math.hypot(float(x) - xs, float(y) - ys), 1e-3)   # < 1 mm
        phi = np.linspace(0, math.radians(10.78), 100001)
        arc = np.trapezoid(WGS84_A * (1 - e2) / (1 - e2 * np.sin(phi) ** 2) ** 1.5, phi)
        self.assertAlmostEqual(float(lonlat_to_utm(81.0, 10.78, 44, False)[1]), K0 * arc, delta=1e-4)

    def test_round_trip_both_hemispheres(self):
        rng = np.random.default_rng(1)
        for zone, south in ((44, False), (43, False), (23, True)):
            lon = -183 + 6 * zone + rng.uniform(-3, 3, 200)
            lat = rng.uniform(-60, -0.1, 200) if south else rng.uniform(0.1, 60, 200)
            x, y = lonlat_to_utm(lon, lat, zone, south)
            lo, la = utm_to_lonlat(x, y, zone, south)
            self.assertLess(float(np.max(np.abs(lo - lon))), 1e-9)
            self.assertLess(float(np.max(np.abs(la - lat))), 1e-9)

    def test_reproduces_the_real_gee_export_grid(self):
        # GEE snapped the chip to the 10 m UTM grid around the field centroid (PROJ inside GEE).
        cx, cy = lonlat_to_utm(79.42075, 10.78065, 44, False)
        self.assertEqual(math.floor((float(cx) - 1280) / 10) * 10, 326040)
        self.assertEqual(math.ceil((float(cy) + 1280) / 10) * 10, 1193460)


# ---------------------------------------------------------------- coverage
def _utm_georef(h, w, x0=X0, y0=Y0) -> GeoReference:
    tags = ((33550, "d", (10.0, 10.0, 0.0)), (33922, "d", (0.0, 0.0, 0.0, x0, y0, 0.0)), (34735, "H", GEO_KEYS))
    return GeoReference(shape=(h, w), epsg=32644, transform=(10.0, 0.0, x0, 0.0, -10.0, y0), raster_type="area",
                        geo_tags=tags, source_path="memory")


class CoverageTests(unittest.TestCase):
    def test_fast_coverage_equals_clipping_every_cell(self):
        g = _utm_georef(80, 80)
        rng = np.random.default_rng(7)
        shapes = []
        for k in range(6):   # random star-shaped (concave) polygons, some with a hole
            n = int(rng.integers(5, 14))
            ang = np.sort(rng.uniform(0, 2 * np.pi, n))
            rad = rng.uniform(80, 280, n)
            cx, cy = X0 + rng.uniform(300, 500), Y0 - rng.uniform(300, 500)
            outer = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1)
            rings = [outer]
            if k % 2:
                rings.append(np.array([[cx - 30, cy - 30], [cx - 30, cy + 25], [cx + 35, cy + 25], [cx + 35, cy - 30]]))
            shapes.append(rings)
        shapes.append([np.array([[X0 - 200, Y0 - 300], [X0 + 150, Y0 - 300], [X0 + 150, Y0 + 40], [X0 - 200, Y0 + 40]])])
        for rings in shapes:   # last one sticks out of the raster (north-west corner)
            gj = {"type": "Polygon", "coordinates": [np.vstack([r, r[:1]]).tolist() for r in rings]}
            cov = field_coverage(gj, g, polygon_crs="EPSG:32644")
            # reference in a local origin too (absolute UTM coordinates lose ~1e-4 m2 in shoelace sums)
            xe, ye = 10.0 * np.arange(81), -10.0 * np.arange(81)
            ref = brute_force_coverage([r - [X0, Y0] for r in rings], xe, ye)
            full = np.zeros((80, 80))
            if cov.coverage_m2.size:
                rs, cs = cov.window_slices()
                full[rs, cs] = cov.coverage_m2
            np.testing.assert_allclose(full, ref, atol=1e-6)

    def test_wgs84_polygon_on_utm_grid_pixel_aligned(self):
        g = _utm_georef(256, 256)
        water = np.zeros((256, 256), bool)
        water[80:95, 100:120] = True
        valid = np.ones((256, 256), bool)
        poly = pixel_polygon([(100, 80), (120, 80), (120, 110), (100, 110)])
        s = field_water_statistics(water, valid, poly, g, probability=np.where(water, 0.95, 0.05))
        self.assertAlmostEqual(s["field_area_m2"], 20 * 30 * 100, delta=0.05)   # projection round trip
        self.assertAlmostEqual(s["predicted_water_area_m2"], 15 * 20 * 100, delta=0.05)
        self.assertEqual(s["pixels_centre_inside"], 600)
        self.assertEqual(s["water_pixels_centre_inside"], 300)
        self.assertAlmostEqual(s["water_percent_of_observed"], 50.0, delta=1e-4)
        self.assertAlmostEqual(s["probability"]["mean_probability"], 0.5, delta=1e-4)
        self.assertAlmostEqual(s["probability"]["area_fraction_probability_ge_0_9"], 0.5, delta=1e-4)
        self.assertTrue(s["method"].startswith("WGS84 polygon densified"))

    def test_lonlat_edges_are_straight_in_lonlat_not_in_utm(self):
        # A long diagonal lon/lat edge: densification keeps it straight in lon/lat (RFC 7946).
        lon0, lat0 = 79.40, 10.76
        poly = {"type": "Polygon", "coordinates": [[[lon0, lat0], [lon0 + 0.02, lat0 + 0.015],
                                                     [lon0, lat0 + 0.015], [lon0, lat0]]]}
        g = _utm_georef(300, 300, x0=324000.0, y0=1192000.0)
        cov = field_coverage(poly, g)
        ring = cov.rings_raster_crs[0][0]
        self.assertGreater(len(ring), 3 * 10)   # edges were densified
        # every densified point lies on the lon/lat segment it came from (inverse projection)
        lo, la = utm_to_lonlat(ring[:, 0], ring[:, 1], 44, False)
        on_diag = np.abs((la - lat0) - 0.75 * (lo - lon0)) < 1e-9
        on_other = (np.abs(la - (lat0 + 0.015)) < 1e-9) | (np.abs(lo - lon0) < 1e-9)
        self.assertTrue(bool(np.all(on_diag | on_other)))

    def test_feature_collection_and_unsupported_crs(self):
        g = _utm_georef(50, 50)
        feat = {"type": "Feature", "geometry": pixel_polygon([(10, 10), (20, 10), (20, 20), (10, 20)])}
        a = field_coverage({"type": "FeatureCollection", "features": [feat]}, g)
        self.assertAlmostEqual(a.field_area_m2, 10000.0, delta=0.05)
        with self.assertRaises(ValueError):
            field_coverage({"type": "FeatureCollection", "features": [feat, feat]}, g)
        with self.assertRaises(NotImplementedError):
            field_coverage(feat, g, polygon_crs="EPSG:3857")

    def test_window_georeference_and_write(self):
        g = _utm_georef(256, 256)
        w = g.window(121, 120, 16, 18)
        self.assertEqual(w.transform, (10.0, 0.0, X0 + 1200, 0.0, -10.0, Y0 - 1210))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "w.tif"
            write_raster(p, np.zeros((16, 18), np.uint8), w, nodata=255)
            back = read_georeference(p)
            self.assertEqual(back.transform, w.transform)
            self.assertEqual(back.epsg, 32644)
            self.assertEqual(back.shape, (16, 18))
        with self.assertRaises(ValueError):
            g.window(250, 0, 16, 16)


# ---------------------------------------------------------------- LZW
class LzwTests(unittest.TestCase):
    def test_round_trip_streams(self):
        rng = np.random.default_rng(3)
        cases = [b"", b"A", b"ABABABA" * 50, bytes(rng.integers(0, 256, 70000, dtype=np.uint8)),
                 bytes(rng.integers(0, 4, 200000, dtype=np.uint8)),   # long runs: table fills, clear codes
                 np.linspace(-30, 5, 50000, dtype=np.float32).tobytes()]
        for data in cases:
            self.assertEqual(lzw_decode(lzw_encode(data)), data)
        with self.assertRaises(ValueError):
            lzw_decode(bytes([0x80, 0x1F, 0xFF, 0xFF, 0xFF]))   # clear, then an undefined code

    def test_tiled_and_stripped_files(self):
        rng = np.random.default_rng(4)
        arr = rng.normal(-12, 4, (100, 70)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            for kw in ({"tile": (32, 32)}, {"rowsperstrip": 16}):
                p = Path(tmp) / f"lzw_{'tile' if 'tile' in kw else 'strip'}.tif"
                tifffile.imwrite(str(p), arr, photometric="minisblack", metadata=None, **kw)
                rewrite_as_lzw(p)
                with tifffile.TiffFile(str(p)) as tif:
                    self.assertEqual(int(tif.pages[0].compression), 5)
                np.testing.assert_array_equal(read_lzw_single_band(p).view(np.uint32), arr.view(np.uint32))

    @unittest.skipUnless((NEEDA / "deflate_copies").exists(), "Needamangalam GEE exports not on this machine")
    def test_real_gee_exports_bit_identical_to_verified_copies(self):
        expected = {"latest_VV_20261121": "623f5ff7", "latest_VH_20261121": "3594c164",
                    "previous_VV_20261109": "d0c14c45", "previous_VH_20261109": "cebbf8f0"}
        for name, prefix in expected.items():
            a = read_lzw_single_band(NEEDA / f"{name}.tif")
            b = tifffile.imread(str(NEEDA / "deflate_copies" / f"{name}.tif"))
            np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
            self.assertTrue(hashlib.sha256(a.tobytes()).hexdigest().startswith(prefix))


# ---------------------------------------------------------------- end to end (model)
@unittest.skipUnless(HAVE_MODEL, "Exp 2 seed-7 checkpoint or validation chip not available")
class RunFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import csv
        with VALID_CSV.open(encoding="utf-8", newline="") as fh:
            assert any(row and row[0].startswith(CHIP) for row in csv.reader(fh)), "fixture must be validation"
        from ml_adapter import S1WaterSegmentationAdapter
        cls.adapter = S1WaterSegmentationAdapter(CHECKPOINT, device="auto")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        s1, _, _ = read_s1_geotiff(DATA_DIR / "S1Hand" / f"{CHIP}_S1Hand.tif")
        vv, vh = s1[0, :256, :256].copy(), s1[1, :256, :256].copy()
        vv[:, :4] = -9999.0                    # a nodata strip on the west edge
        cls.vv = utm_geotiff(cls.root / "VV.tif", vv, "VV")
        cls.vh = utm_geotiff(cls.root / "VH.tif", vh, "VH")
        cls.md = dict(SIGMA0_REAL, product_id="S1A_IW_GRDH_1SDV_TESTPRODUCT", acquisition_date="2016-08-12",
                      acquisition_date_source="Sen1Floods11 event-level s1_date")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_field_statistics_match_chip_mask(self):
        out = self.root / "f1"
        poly = pixel_polygon([(100, 80), (120, 80), (120, 110), (100, 110)])
        r = self.adapter.run_field(self.vv, self.vh, poly, out, metadata=self.md, field_id="f1")
        self.assertEqual(r["status"], "COMPLETED")
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         sorted(["water_mask.tif", "probability.tif", "ml_result.json", "ml_field_result.json",
                                 "field_water_mask.tif", "field_coverage.tif"]))
        chip_mask = tifffile.imread(str(out / "water_mask.tif"))
        water = int((chip_mask[80:110, 100:120] == 1).sum())
        fs = r["field_statistics"]
        self.assertEqual(fs["pixels"]["centre_inside_field"], 600)
        self.assertEqual(fs["pixels"]["water_centre_inside_field"], water)
        self.assertAlmostEqual(fs["field_area_ha"], 6.0, delta=1e-5)
        self.assertAlmostEqual(fs["predicted_water_area_ha"], water * 100 / 1e4, delta=1e-5)
        self.assertAlmostEqual(fs["water_percent_of_observed_area"], 100 * water / 600, delta=1e-3)
        fmask = tifffile.imread(str(out / "field_water_mask.tif"))
        # lon/lat-straight edges bow by ~mm in UTM, so a few neighbouring pixels are touched by slivers
        self.assertEqual(int((fmask == 1).sum()), fs["pixels"]["water_touching_field"])
        self.assertGreaterEqual(fs["pixels"]["water_touching_field"], water)
        g = read_georeference(out / "field_water_mask.tif")
        w = r["context"]["field_window"]
        self.assertEqual(fmask.shape, (w["rows"], w["cols"]))
        self.assertEqual(g.transform[2], X0 + 10 * w["col0"])
        self.assertEqual(g.transform[5], Y0 - 10 * w["row0"])
        win = chip_mask[w["row0"]:w["row0"] + w["rows"], w["col0"]:w["col0"] + w["cols"]]
        np.testing.assert_array_equal(fmask[fmask != 255], win[fmask != 255])
        # experimental labelling and confidence cap
        self.assertTrue(r["experimental"])
        self.assertIn("Not verified flooding", r["experimental_label"])
        self.assertEqual(r["reliability"]["max_report_confidence"], "LOW")
        self.assertIn("NO_LOCAL_VALIDATION", r["reliability"]["flags"])
        self.assertEqual(r["data_provenance"]["class"], "UNVERIFIED")   # not a GRD product-ID pattern
        self.assertEqual(r["model"]["checkpoint_id"].split("@")[0], "s1_unet_exp2_seed7")
        # chip-level ml_result.json keeps its v1 contract
        chip = json.loads((out / "ml_result.json").read_text(encoding="utf-8"))
        self.assertEqual(chip["schema"], "agropilot.ml.s1_water_segmentation/v1")
        self.assertEqual(chip["prediction"]["shape"], [256, 256])

    def test_nodata_edge_partial_and_outside_fields(self):
        # field over the nodata strip, touching the west edge
        r = self.adapter.run_field(self.vv, self.vh, pixel_polygon([(0, 50), (10, 50), (10, 60), (0, 60)]),
                                   self.root / "edge", metadata=self.md)
        self.assertEqual(r["status"], "COMPLETED")
        fs = r["field_statistics"]
        self.assertAlmostEqual(fs["nodata_area_ha"], 0.4, delta=1e-5)
        self.assertAlmostEqual(fs["observed_area_ha"], 0.6, delta=1e-5)
        self.assertIn("FIELD_HAS_NODATA", r["reliability"]["flags"])
        self.assertIn("NEAR_RASTER_EDGE", r["reliability"]["flags"])
        self.assertEqual(r["reliability"]["max_report_confidence"], "INSUFFICIENT")   # 40 % unobserved
        # a 3 x 3 pixel field: too few pixels for a meaningful percentage
        r = self.adapter.run_field(self.vv, self.vh, pixel_polygon([(120, 120), (123, 120), (123, 123), (120, 123)]),
                                   self.root / "tiny", metadata=self.md)
        self.assertIn("FEW_PIXELS", r["reliability"]["flags"])
        self.assertEqual(r["field_statistics"]["pixels"]["centre_inside_field"], 9)
        # entirely nodata -> NO_VALID_DATA
        r = self.adapter.run_field(self.vv, self.vh, pixel_polygon([(0, 50), (4, 50), (4, 60), (0, 60)]),
                                   self.root / "nd", metadata=self.md)
        self.assertEqual(r["status"], "NO_VALID_DATA")
        # half outside the raster
        r = self.adapter.run_field(self.vv, self.vh, pixel_polygon([(240, 100), (270, 100), (270, 120), (240, 120)]),
                                   self.root / "half", metadata=self.md)
        self.assertEqual(r["status"], "COMPLETED")
        self.assertAlmostEqual(r["field_statistics"]["outside_raster_area_ha"], 14 * 20 * 100 / 1e4, delta=1e-4)
        self.assertIn("FIELD_PARTLY_OUTSIDE_RASTER", r["reliability"]["flags"])
        # fully outside
        r = self.adapter.run_field(self.vv, self.vh, pixel_polygon([(300, 10), (320, 10), (320, 30), (300, 30)]),
                                   self.root / "out", metadata=self.md)
        self.assertEqual(r["status"], "FIELD_NOT_COVERED")
        self.assertIsNone(r["outputs"]["field_water_mask"])
        self.assertEqual(r["reliability"]["max_report_confidence"], "INSUFFICIENT")

    def test_invalid_geometry_fails_before_inference_and_outputs_are_kept(self):
        out = self.root / "bad"
        runs = self.adapter.runs
        bowtie = {"type": "Polygon", "coordinates": [[[79.42, 10.78], [79.43, 10.79], [79.43, 10.78],
                                                       [79.42, 10.79], [79.42, 10.78]]]}
        r = self.adapter.run_field(self.vv, self.vh, bowtie, out, metadata=self.md)
        self.assertEqual((r["status"], r["error"]["code"]), ("FAILED", "INVALID_FIELD_GEOMETRY"))
        self.assertEqual(self.adapter.runs, runs)                       # model not run
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["ml_field_result.json"])
        r = self.adapter.run_field(self.vv, self.vh, str(self.root / "missing.geojson"), self.root / "bad2")
        self.assertEqual(r["error"]["code"], "INVALID_FIELD_GEOMETRY")
        # existing outputs are never overwritten
        out = self.root / "keep"
        poly = pixel_polygon([(100, 80), (120, 80), (120, 110), (100, 110)])
        self.adapter.run_field(self.vv, self.vh, poly, out, metadata=self.md)
        before = (out / "ml_field_result.json").read_bytes()
        again = self.adapter.run_field(self.vv, self.vh, poly, out, metadata=self.md)
        self.assertEqual(again["error"]["code"], "OUTPUT_EXISTS")
        self.assertEqual((out / "ml_field_result.json").read_bytes(), before)

    def test_synthetic_provenance_and_undeclared_domain(self):
        md = dict(self.md, product_id="SYNTHETIC_S1_FIXTURE")
        r = self.adapter.run_field(self.vv, self.vh, pixel_polygon([(100, 80), (120, 80), (120, 110), (100, 110)]),
                                   self.root / "syn", metadata=md)
        self.assertEqual(r["data_provenance"]["class"], "SYNTHETIC")
        self.assertIn("SYNTHETIC_INPUT", r["reliability"]["flags"])
        self.assertEqual(r["reliability"]["max_report_confidence"], "INSUFFICIENT")
        r = self.adapter.run_field(self.vv, self.vh, pixel_polygon([(100, 80), (120, 80), (120, 110), (100, 110)]),
                                   self.root / "undeclared")
        self.assertIn("TRAINING_INPUT_DOMAIN_UNCONFIRMED", r["reliability"]["flags"])
        self.assertIn("ACQUISITION_DATE_UNKNOWN", r["reliability"]["flags"])
        for res in (r,):
            self.assertNotIn(res["reliability"]["max_report_confidence"], ("MEDIUM", "HIGH"))

    def test_lzw_input_gives_identical_result_and_small_raster_flag(self):
        s1, _, _ = read_s1_geotiff(DATA_DIR / "S1Hand" / f"{CHIP}_S1Hand.tif")
        vv = utm_geotiff(self.root / "lzwVV.tif", s1[0, :256, :256], "VV", tile=(128, 128), compression=None)
        vh = utm_geotiff(self.root / "lzwVH.tif", s1[1, :256, :256], "VH", tile=(128, 128), compression=None)
        ref_vv = utm_geotiff(self.root / "refVV.tif", s1[0, :256, :256], "VV")
        ref_vh = utm_geotiff(self.root / "refVH.tif", s1[1, :256, :256], "VH")
        rewrite_as_lzw(vv)
        rewrite_as_lzw(vh)
        poly = pixel_polygon([(30, 30), (60, 30), (60, 60), (30, 60)])
        a = self.adapter.run_field(vv, vh, poly, self.root / "lzw", metadata=self.md)
        b = self.adapter.run_field(ref_vv, ref_vh, poly, self.root / "ref", metadata=self.md)
        self.assertEqual(a["status"], "COMPLETED")
        self.assertEqual(a["field_statistics"], b["field_statistics"])
        chip = json.loads((self.root / "lzw" / "ml_result.json").read_text(encoding="utf-8"))
        self.assertIn("built-in lossless LZW", chip["input"]["vv"]["decoder"])
        # A raster cut down to the field gives the model too little context: flagged.
        small_vv = utm_geotiff(self.root / "sVV.tif", s1[0, 20:68, 20:68], "VV", x0=X0 + 200, y0=Y0 - 200)
        small_vh = utm_geotiff(self.root / "sVH.tif", s1[1, 20:68, 20:68], "VH", x0=X0 + 200, y0=Y0 - 200)
        c = self.adapter.run_field(small_vv, small_vh, poly, self.root / "small", metadata=self.md)
        self.assertIn("SMALL_RASTER_CONTEXT", c["reliability"]["flags"])


@unittest.skipUnless(HAVE_NEEDA, "Needamangalam GEE exports or checkpoint not on this machine")
class RealNeedamangalamTests(unittest.TestCase):
    def test_demo_field_matches_geospatial_module(self):
        """Original LZW GEE files, Snehendu's demo field polygon (WGS84).

        Reference values from geospatial-snehendu outputs/real_s1_ml (rasterio/shapely/pyproj,
        pixel-centre convention, 2026-11-21): field 2.359 ha, 224 pixels, 3 water pixels.
        """
        from ml_adapter import S1WaterSegmentationAdapter
        adapter = S1WaterSegmentationAdapter(CHECKPOINT, device="auto")
        poly = {"type": "Polygon", "coordinates": [[[79.42, 10.78], [79.4215, 10.78], [79.4215, 10.7813],
                                                     [79.42, 10.7813], [79.42, 10.78]]]}
        with tempfile.TemporaryDirectory() as tmp:
            r = adapter.run_field(NEEDA / "latest_VV_20261121.tif", NEEDA / "latest_VH_20261121.tif", poly,
                                  Path(tmp) / "o", metadata=SIGMA0_REAL, field_id="demo_field_cauvery_delta_01")
        self.assertEqual(r["status"], "COMPLETED")
        fs = r["field_statistics"]
        self.assertAlmostEqual(fs["field_area_ha"], 2.359, delta=0.0005)
        self.assertEqual(fs["pixels"]["centre_inside_field"], 224)
        self.assertEqual(fs["pixels"]["water_centre_inside_field"], 3)
        self.assertEqual(r["data_provenance"]["class"], "REAL")
        self.assertIs(r["input_validation"]["within_validated_domain"], True)
        self.assertEqual(r["reliability"]["max_report_confidence"], "LOW")


if __name__ == "__main__":
    unittest.main()
