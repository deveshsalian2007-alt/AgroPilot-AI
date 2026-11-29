"""Tests for the GEE Sentinel-1 VV+VH Sigma0 dB field pipeline.

Rasters mimic Earth Engine exports (UTM 44N, 10 m, float32 dB, NoData -9999).
All values are SYNTHETIC; product IDs say so and the pipeline must report it.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

from agropilot_geo.s1_field_pipeline import analyse_s1_field
from agropilot_geo.s1_sigma0 import load_metadata, validate_pair
from conftest import FIELD, GEO_DIR

X0, Y0, N = 326050.0, 1193440.0, 256  # 2.56 km chip around the test field (UTM 44N)
FIELD_ROWS = slice(116, 138)  # rows/cols inside the field polygon (checked in a test)
FIELD_COLS = slice(116, 140)


def _tif(path, arr, crs="EPSG:32644", transform=None, nodata=-9999.0, dtype="float32"):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                       dtype=dtype, crs=crs, transform=transform or from_origin(X0, Y0, 10, 10),
                       nodata=nodata) as dst:
        dst.write(arr.astype(dtype))
    return str(path)


def _meta(path, date="2026-11-21T00:31:10Z", orbit="92", pass_="DESCENDING", pid=None):
    pid = pid or f"SYNTHETIC_S1_{date[:10].replace('-', '')}"
    path.write_text(
        "system:index,acquisition_start,backscatter,crs,field_id,orbit_pass,platform,polarisations,product_id,"
        "relative_orbit,role,source,speckle_filter,units,.geo\n"
        f"0,{date},sigma0,EPSG:32644,f1,{pass_},Sentinel-1A,\"VV,VH\",{pid},{orbit},latest,"
        "Google Earth Engine COPERNICUS/S1_GRD,none,dB,\n", encoding="utf-8")
    return str(path)


def _scene(tmp_path, tag, water_frac=0.0, vv_land=-9.0, vh_land=-16.0, nodata_rows=0):
    rng = np.random.default_rng(1)
    vv = np.full((N, N), vv_land, np.float32) + rng.normal(0, 0.5, (N, N)).astype(np.float32)
    vh = np.full((N, N), vh_land, np.float32) + rng.normal(0, 0.5, (N, N)).astype(np.float32)
    rows = np.arange(N)[FIELD_ROWS]
    wet = rows[: int(len(rows) * water_frac)]
    vv[wet[:, None], np.arange(N)[FIELD_COLS]] = -23.0
    vh[wet[:, None], np.arange(N)[FIELD_COLS]] = -28.0
    if nodata_rows:
        vv[FIELD_ROWS.start:FIELD_ROWS.start + nodata_rows, :] = -9999.0
        vh[FIELD_ROWS.start:FIELD_ROWS.start + nodata_rows, :] = -9999.0
    d = tmp_path / tag
    d.mkdir()
    return _tif(d / "VV.tif", vv), _tif(d / "VH.tif", vh), d


def test_field_window_matches_polygon(field_geom):
    geom = transform_geom("EPSG:4326", "EPSG:32644", field_geom.geojson)
    from rasterio.features import geometry_mask
    m = geometry_mask([geom], (N, N), from_origin(X0, Y0, 10, 10), invert=True)
    r, c = np.where(m)
    assert FIELD_ROWS.start <= r.min() and r.max() < FIELD_ROWS.stop
    assert FIELD_COLS.start <= c.min() and c.max() < FIELD_COLS.stop


def test_valid_pair_passes_and_reports_grid(tmp_path):
    vv, vh, d = _scene(tmp_path, "ok")
    rep, *_ = validate_pair(vv, vh, load_metadata(_meta(d / "m.csv")))
    assert rep.ok, rep.errors
    assert rep.info["crs"] == "EPSG:32644" and rep.info["resolution_m"] == [10.0, 10.0]
    assert -10 < rep.info["vv_db"]["median"] < -8 and rep.info["valid_pixel_percent"] == 100.0


@pytest.mark.parametrize("case,expect", [
    ("linear", "LINEAR"), ("log10_no_x10", "near zero"), ("log_of_db", "no valid pixels"),
    ("grid", "transforms differ"),
    ("two_band", "expected 1 band"), ("geographic", "geographic"), ("integer", "floating point"),
])
def test_validation_catches_bad_inputs(tmp_path, case, expect):
    vv = np.full((N, N), -9.0, np.float32)
    vh = np.full((N, N), -16.0, np.float32)
    kw_vv, kw_vh = {}, {}
    if case == "linear":
        vv, vh = 10 ** (vv / 10), 10 ** (vh / 10)
    elif case == "log10_no_x10":
        vv, vh = np.log10(10 ** (vv / 10)), np.log10(10 ** (vh / 10))
    elif case == "log_of_db":
        with np.errstate(invalid="ignore"):
            vv, vh = 10 * np.log10(vv), 10 * np.log10(vh)
    elif case == "grid":
        kw_vh["transform"] = from_origin(X0 + 10, Y0, 10, 10)
    elif case == "two_band":
        vv = np.stack([vv, vh])
    elif case == "geographic":
        kw_vv = kw_vh = {"crs": "EPSG:4326", "transform": from_origin(79.40, 10.80, 0.0001, 0.0001)}
    elif case == "integer":
        kw_vv = {"dtype": "int16"}
    rep, *_ = validate_pair(_tif(tmp_path / "VV.tif", vv, **kw_vv), _tif(tmp_path / "VH.tif", vh, **kw_vh))
    assert not rep.ok and any(expect in e for e in rep.errors), rep.errors


def test_metadata_checks_and_gee_csv(tmp_path):
    vv, vh, d = _scene(tmp_path, "m")
    md = load_metadata(_meta(d / "m.csv"))
    assert md["polarisations"] == "VV,VH" and "system:index" not in md and ".geo" not in md
    bad = dict(md, units="linear")
    rep, *_ = validate_pair(vv, vh, bad)
    assert not rep.ok and any("units" in e for e in rep.errors)


def test_field_analysis_threshold_outputs_and_stats(tmp_path):
    vv, vh, d = _scene(tmp_path, "s", water_frac=0.5)
    out = tmp_path / "out"
    res = analyse_s1_field(vv=vv, vh=vh, metadata=_meta(d / "m.csv"), field_geometry=FIELD, field_id="f1",
                           out_dir=out)
    assert res["status"] == "COMPLETED"
    st = res["water_analysis"]["threshold_sigma0_vv"]["statistics"]
    assert st["valid_pixel_count"] == st["field_pixel_count"] > 200
    assert 40 < st["water_percentage_of_valid_area"] < 60 and st["surface_water_detected"] is True
    assert st["water_area_ha"] == pytest.approx(st["water_pixel_count"] * 0.01)
    assert 2.0 < st["total_field_area_ha"] < 3.0 and st["nodata_percentage"] == 0.0
    assert res["acquisition"]["data_provenance"] == "SYNTHETIC"
    assert any("SYNTHETIC" in w for w in res["warnings"])
    assert res["water_analysis"]["ml_segmentation"]["status"] == "NOT_PROVIDED"
    assert res["temporal_comparison"]["status"] == "INSUFFICIENT_DATA"
    root = out / "field_f1"
    for f in ("sentinel1/VV.tif", "sentinel1/VH.tif", "sentinel1/metadata.json", "field/field_boundary.geojson",
              "field/raster_footprint.geojson", "water/geospatial_water_mask.tif",
              "maps/water_overlay_threshold.png", "maps/water_overlay_threshold.tif", "maps/vv_quicklook.png",
              "result.json"):
        assert (root / f).exists(), f
    # standardised VV keeps the exact dB values and grid; only -9999 -> NaN would change
    with rasterio.open(vv) as a, rasterio.open(root / "sentinel1/VV.tif") as b:
        assert a.transform == b.transform and a.crs == b.crs and np.isnan(b.nodata)
        assert np.array_equal(a.read(1), b.read(1))
        assert b.tags(1)["units"] == "dB" and b.tags(1)["backscatter_coefficient"] == "sigma0"


def test_nodata_lowers_valid_area_and_can_make_insufficient(tmp_path):
    vv, vh, _ = _scene(tmp_path, "nd", nodata_rows=8)
    st = analyse_s1_field(vv=vv, vh=vh, field_geometry=FIELD, field_id="f2",
                          out_dir=tmp_path / "o")["water_analysis"]["threshold_sigma0_vv"]["statistics"]
    assert 20 < st["nodata_percentage"] < 50 and st["valid_pixel_count"] < st["field_pixel_count"]
    vv, vh, _ = _scene(tmp_path, "nd2", nodata_rows=18)
    res = analyse_s1_field(vv=vv, vh=vh, field_geometry=FIELD, field_id="f3", out_dir=tmp_path / "o")
    st = res["water_analysis"]["threshold_sigma0_vv"]["statistics"]
    assert res["status"] == "PARTIAL" and st["status"] == "INSUFFICIENT_DATA" and st["surface_water_detected"] is None


def test_ml_outputs_are_read_separately(tmp_path):
    vv, vh, d = _scene(tmp_path, "ml", water_frac=0.5)
    mask = np.zeros((N, N), np.uint8)
    mask[FIELD_ROWS.start:FIELD_ROWS.start + 5, :] = 1
    mask[0, 0] = 255
    prob = np.where(mask == 1, 0.9, 0.1).astype(np.float32)
    (d / "ml_result.json").write_text(json.dumps({"result_type": "ml_s1_surface_water_segmentation"}))
    res = analyse_s1_field(vv=vv, vh=vh, field_geometry=FIELD, field_id="f4", out_dir=tmp_path / "o",
                           ml_mask=_tif(d / "water_mask.tif", mask, nodata=255, dtype="uint8"),
                           ml_probability=_tif(d / "probability.tif", prob, nodata=None),
                           ml_result=str(d / "ml_result.json"))
    ml = res["water_analysis"]["ml_segmentation"]
    thr = res["water_analysis"]["threshold_sigma0_vv"]["statistics"]
    assert ml["status"] == "COMPLETED" and ml["adapter_result"]["result_type"] == "ml_s1_surface_water_segmentation"
    assert ml["statistics"]["water_pixel_count"] < thr["water_pixel_count"]  # two methods, two answers
    assert 0.1 < ml["statistics"]["mean_water_probability"] < 0.9
    root = tmp_path / "o" / "field_f4"
    assert (root / "water/ml_water_mask.tif").exists() and (root / "maps/water_overlay_ml.png").exists()


def test_ml_mask_on_other_grid_is_resampled_with_warning(tmp_path):
    vv, vh, d = _scene(tmp_path, "rs")
    mask = np.zeros((N // 2, N // 2), np.uint8)
    res = analyse_s1_field(vv=vv, vh=vh, field_geometry=FIELD, field_id="f5", out_dir=tmp_path / "o",
                           ml_mask=_tif(d / "m.tif", mask, nodata=255, dtype="uint8",
                                        transform=from_origin(X0, Y0, 20, 20)))
    assert any("resampled" in w for w in res["warnings"])
    assert res["water_analysis"]["ml_segmentation"]["statistics"]["water_pixel_count"] == 0


def test_temporal_comparison_same_orbit_and_mismatch(tmp_path):
    pvv, pvh, pd = _scene(tmp_path, "prev", water_frac=0.1)
    lvv, lvh, ld = _scene(tmp_path, "late", water_frac=0.6)
    res = analyse_s1_field(vv=lvv, vh=lvh, metadata=_meta(ld / "m.csv"), field_geometry=FIELD, field_id="f6",
                           out_dir=tmp_path / "o", prev_vv=pvv, prev_vh=pvh,
                           prev_metadata=_meta(pd / "m.csv", date="2026-11-09T00:31:10Z"))
    t = res["temporal_comparison"]["threshold_sigma0_vv"]
    assert t["status"] == "COMPARED" and t["direction"] == "INCREASE" and t["water_area_change_ha"] > 0.5
    res2 = analyse_s1_field(vv=lvv, vh=lvh, metadata=_meta(ld / "m.csv"), field_geometry=FIELD, field_id="f7",
                            out_dir=tmp_path / "o", prev_vv=pvv, prev_vh=pvh,
                            prev_metadata=_meta(pd / "m2.csv", date="2026-11-12T12:40:00Z", orbit="19",
                                                pass_="ASCENDING"))
    t2 = res2["temporal_comparison"]["threshold_sigma0_vv"]
    assert t2["status"] == "INSUFFICIENT_DATA" and any("orbit" in r for r in t2["reasons"])


def test_field_polygon_in_utm_is_reprojected(tmp_path):
    vv, vh, _ = _scene(tmp_path, "utm")
    utm = transform_geom("EPSG:4326", "EPSG:32644", FIELD)
    utm["crs"] = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32644"}}
    a = analyse_s1_field(vv=vv, vh=vh, field_geometry=FIELD, field_id="g", out_dir=tmp_path / "o")
    b = analyse_s1_field(vv=vv, vh=vh, field_geometry=utm, field_id="u", out_dir=tmp_path / "o")
    sa = a["water_analysis"]["threshold_sigma0_vv"]["statistics"]
    sb = b["water_analysis"]["threshold_sigma0_vv"]["statistics"]
    assert sa["field_pixel_count"] == sb["field_pixel_count"]
    assert sa["total_field_area_ha"] == pytest.approx(sb["total_field_area_ha"], abs=1e-3)


def test_failed_validation_writes_result_but_no_stats(tmp_path):
    vv = _tif(tmp_path / "VV.tif", np.full((N, N), 0.12, np.float32))
    vh = _tif(tmp_path / "VH.tif", np.full((N, N), 0.03, np.float32))
    res = analyse_s1_field(vv=vv, vh=vh, field_geometry=FIELD, field_id="bad", out_dir=tmp_path / "o")
    assert res["status"] == "FAILED" and "water_analysis" not in res
    assert (tmp_path / "o" / "field_bad" / "result.json").exists()


def test_validate_cli_exit_codes(tmp_path):
    vv, vh, _ = _scene(tmp_path, "cli")
    ok = subprocess.run([sys.executable, str(GEO_DIR / "validate_s1_pair.py"), vv, vh], capture_output=True)
    lin = _tif(tmp_path / "lin.tif", np.full((N, N), 0.1, np.float32))
    bad = subprocess.run([sys.executable, str(GEO_DIR / "validate_s1_pair.py"), lin, vh], capture_output=True)
    assert ok.returncode == 0 and bad.returncode == 1
