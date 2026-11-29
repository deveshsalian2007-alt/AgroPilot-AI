"""Unit tests for masking, NDVI maths, geometry validation, STAC parsing and radar screening."""

from __future__ import annotations

import numpy as np
import pytest

from agropilot_geo.anomaly import compare_observations
from agropilot_geo.errors import GeometryError
from agropilot_geo.geometry import parse_field_geometry, utm_crs_for
from agropilot_geo.ndvi import SceneResult, compute_ndvi, dilate, scl_masks, to_reflectance
from agropilot_geo.sentinel1 import classify, screen_surface_water, speckle_filter
from agropilot_geo.sentinel2 import scene_from_item, select_scenes
from conftest import FIELD, dn


def test_reflectance_applies_scale_and_offset():
    refl = to_reflectance(np.array([[0, 1000, 5000]], dtype=np.uint16), 1e-4, -0.1, 0)
    assert np.isnan(refl[0, 0])
    assert refl[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert refl[0, 2] == pytest.approx(0.4, abs=1e-6)


def test_ndvi_known_values_and_invalid_pixels():
    red = np.array([[0.05, 0.10, 0.0, np.nan]], dtype=np.float32)
    nir = np.array([[0.45, 0.10, 0.3, 0.3]], dtype=np.float32)
    ndvi = compute_ndvi(red, nir)
    assert ndvi[0, 0] == pytest.approx(0.8, abs=1e-6)
    assert ndvi[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(ndvi[0, 2]) and np.isnan(ndvi[0, 3])


def test_offset_matters_for_ndvi():
    """Ignoring the -0.1 BOA offset biases NDVI: guards against a common Sentinel-2 mistake."""
    red_dn, nir_dn = dn(0.05), dn(0.45)
    right = compute_ndvi(to_reflectance(red_dn, 1e-4, -0.1, 0), to_reflectance(nir_dn, 1e-4, -0.1, 0))
    wrong = compute_ndvi(to_reflectance(red_dn, 1e-4, 0.0, 0), to_reflectance(nir_dn, 1e-4, 0.0, 0))
    assert float(right) == pytest.approx(0.8, abs=1e-3)
    assert float(wrong) < 0.6


def test_scl_masks_and_cloud_buffer(config):
    scl = np.full((9, 9), 4, dtype=np.uint8)
    scl[4, 4] = 9  # one cloud pixel
    scl[0, 0] = 0  # no data
    valid, cloud, nodata = scl_masks(scl, config)
    assert cloud.sum() == 1 and nodata[0, 0]
    # 2-pixel dilation removes a 5x5 block around the cloud
    assert not valid[2:7, 2:7].any()
    assert valid[1, 4] and valid[7, 4]


def test_dilate_iterations():
    m = np.zeros((7, 7), bool)
    m[3, 3] = True
    assert dilate(m, 1).sum() == 9 and dilate(m, 2).sum() == 25 and dilate(m, 0).sum() == 1


def test_geometry_validation(config):
    f = parse_field_geometry({"type": "Feature", "geometry": FIELD, "properties": {}}, config)
    assert f.utm_crs == "EPSG:32644" and 2.0 < f.area_ha < 3.0
    bowtie = {"type": "Polygon", "coordinates": [[[79.42, 10.78], [79.43, 10.79], [79.43, 10.78],
                                                   [79.42, 10.79], [79.42, 10.78]]]}
    tiny = {"type": "Polygon", "coordinates": [[[79.42, 10.78], [79.42001, 10.78], [79.42001, 10.78001],
                                                 [79.42, 10.78]]]}
    swapped = {"type": "Polygon", "coordinates": [[[10.78, 179.42], [10.79, 179.42], [10.79, 179.43],
                                                    [10.78, 179.42]]]}
    for bad in (bowtie, tiny, swapped, {"type": "Point", "coordinates": [79.4, 10.7]}, "nope"):
        with pytest.raises(GeometryError):
            parse_field_geometry(bad, config)
    assert utm_crs_for(-70.0, -33.0) == "EPSG:32719"


EARTH_SEARCH_ITEM = {
    "id": "S2C_44PLT_20261120_0_L2A",
    "geometry": {"type": "Polygon", "coordinates": [[[79.0, 10.5], [80.0, 10.5], [80.0, 11.5], [79.0, 11.5],
                                                     [79.0, 10.5]]]},
    "properties": {"datetime": "2026-11-20T05:14:00Z", "eo:cloud_cover": 21.1, "s2:processing_baseline": "05.11",
                   "mgrs:utm_zone": 44, "mgrs:latitude_band": "P", "mgrs:grid_square": "LT", "platform": "sentinel-2c"},
    "assets": {
        "red": {"href": "https://example/B04.tif", "raster:bands": [{"nodata": 0, "scale": 0.0001, "offset": -0.1}]},
        "nir": {"href": "https://example/B08.tif", "raster:bands": [{"nodata": 0, "scale": 0.0001, "offset": -0.1}]},
        "scl": {"href": "https://example/SCL.tif", "raster:bands": [{"nodata": 0}]},
    },
}


def test_scene_from_earth_search_item():
    s = scene_from_item(EARTH_SEARCH_ITEM)
    assert s.date == "2026-11-20" and s.tile == "44PLT"
    assert (s.red.scale, s.red.offset) == (0.0001, -0.1)


def test_scene_from_planetary_computer_style_item_uses_baseline_offset():
    item = {"id": "pc", "geometry": None,
            "properties": {"datetime": "2021-06-01T05:00:00Z", "s2:processing_baseline": "03.00"},
            "assets": {"B04": {"href": "a"}, "B08": {"href": "b"}, "SCL": {"href": "c"}}}
    assert scene_from_item(item).red.offset == 0.0
    item["properties"] = {"datetime": "2026-06-01T05:00:00Z", "s2:processing_baseline": "05.11"}
    assert scene_from_item(item).red.offset == -0.1
    assert scene_from_item({"id": "x", "properties": {"datetime": "2026-01-01"}, "assets": {}}) is None


def test_select_scenes_one_per_date_prefers_covering_tile(field_geom, config):
    covering = scene_from_item(EARTH_SEARCH_ITEM)
    other = dict(EARTH_SEARCH_ITEM, id="S2C_44PLS_20261120_0_L2A",
                 geometry={"type": "Polygon", "coordinates": [[[79.0, 10.0], [80.0, 10.0], [80.0, 10.7801],
                                                               [79.0, 10.7801], [79.0, 10.0]]]})
    other["properties"] = dict(EARTH_SEARCH_ITEM["properties"], **{"eo:cloud_cover": 1.0})
    cloudy = dict(EARTH_SEARCH_ITEM, id="cloudy")
    cloudy["properties"] = dict(EARTH_SEARCH_ITEM["properties"], datetime="2026-11-25T05:00:00Z",
                                **{"eo:cloud_cover": 99.0})
    chosen = select_scenes([scene_from_item(other), covering, scene_from_item(cloudy)], field_geom, config)
    assert [c.scene_id for c in chosen] == [covering.scene_id]


def _result(scene_date, median, grid, ndvi_value=None):
    from agropilot_geo.sentinel2 import BandAsset, S2Scene
    sc = S2Scene(f"SYNTHETIC_{scene_date}", scene_date, scene_date, 0, None, None,
                 BandAsset("r"), BandAsset("n"), BandAsset("s"))
    arr = np.full(grid.shape, ndvi_value if ndvi_value is not None else median, dtype=np.float32)
    return SceneResult(sc, "USABLE", grid.field_pixels, grid.field_pixels, 100.0, 0.0, median, median,
                       ndvi=arr, valid_mask=grid.field_mask.copy())


def test_change_flags(grid, config):
    stable = compare_observations([_result("2026-10-01", 0.70, grid), _result("2026-11-01", 0.68, grid)], config)
    assert stable.vegetation_status == "STABLE" and stable.absolute == -0.02 and stable.percent == -2.86
    drop = compare_observations([_result("2026-09-01", 0.70, grid), _result("2026-10-01", 0.72, grid),
                                 _result("2026-11-01", 0.45, grid)], config)
    assert drop.vegetation_status == "UNUSUAL_DECLINE" and drop.absolute == -0.25 and drop.recent_absolute == -0.27
    assert drop.pixel_decline_fraction == 1.0
    near_zero = compare_observations([_result("2026-07-01", 0.02, grid), _result("2026-08-01", 0.40, grid)], config)
    assert near_zero.percent is None and near_zero.vegetation_status == "INCREASE"
    assert compare_observations([_result("2026-07-01", 0.5, grid)], config).method is None


def test_speckle_filter_removes_single_outlier():
    img = np.full((5, 5), -10.0, dtype=np.float32)
    img[2, 2] = -30.0
    assert speckle_filter(img, 3)[2, 2] == pytest.approx(-10.0)


def test_surface_water_screen_requires_change_from_reference(grid, config):
    fm = grid.field_mask
    wet = np.full(grid.shape, 10 ** (-10 / 10), dtype=np.float32)
    rows = np.where(fm.any(axis=1))[0]
    top = rows[: len(rows) // 2]
    wet[top, :] = 10 ** (-22 / 10)
    dry = np.full(grid.shape, 10 ** (-10 / 10), dtype=np.float32)
    s = screen_surface_water(wet, [dry, dry], fm, 10.0, config)
    assert s["method"] == "s1_rtc_vv_threshold_change" and 0.3 < s["flagged_fraction"] < 0.6
    # already water in the reference (e.g. a pond / permanently flooded plot) -> not "new" inundation
    s2 = screen_surface_water(wet, [wet], fm, 10.0, config)
    assert s2["flagged_fraction"] == 0.0 and s2["standing_fraction"] > 0.3
    assert classify(0.05, config) == "LOW" and classify(0.2, config) == "MODERATE"
    assert classify(0.5, config) == "HIGH" and classify(None, config) == "INCONCLUSIVE"


def test_vegetation_status_contract_check():
    from agropilot_geo.evidence import check_evidence
    base = {"job_id": "x", "imagery_quality": {"status": "USABLE", "valid_pixel_percent": 90.0, "limitations": []},
            "flood_analysis": {"status": "NOT_ANALYSED", "indicator": None}, "weather": {}, "provenance": {}}
    two = [{"date": "2026-10-01", "mean": 0.6, "median": 0.6}, {"date": "2026-11-01", "mean": 0.4, "median": 0.4}]
    assert check_evidence({**base, "ndvi": {"observations": two, "change": None, "vegetation_status": "UNUSUAL_DECLINE"}}) == []
    assert check_evidence({**base, "ndvi": {"observations": two, "change": None}}) == []  # optional
    assert check_evidence({**base, "ndvi": {"observations": two, "vegetation_status": "DYING"}})
    assert check_evidence({**base, "ndvi": {"observations": two[:1], "vegetation_status": "STABLE"}})
    assert check_evidence({**base, "ndvi": {"observations": two, "vegetation_status": "INSUFFICIENT_DATA"}})
