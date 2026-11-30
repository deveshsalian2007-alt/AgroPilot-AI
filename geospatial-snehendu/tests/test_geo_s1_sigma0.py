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


def _tif(path, arr, crs="EPSG:32644", transform=None, nodata=-9999.0, dtype="float32", desc=None):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                       dtype=dtype, crs=crs, transform=transform or from_origin(X0, Y0, 10, 10),
                       nodata=nodata) as dst:
        dst.write(arr.astype(dtype))
        if desc:
            dst.set_band_description(1, desc)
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


def _adapter_doc(path, *, date="2026-11-21T00:31:10Z", pid=None, status="COMPLETED", checkpoint="ckpt@sha256:aaa",
                 threshold=0.5, transform=None, shape=(N, N), crs="EPSG:32644", chip_water_pct=16.4215, error=None,
                 domain=True, **drop):
    """ml_result.json shaped like the real ML adapter output (schema agropilot.ml.s1_water_segmentation/v1)."""
    pid = pid or f"SYNTHETIC_S1_{date[:10].replace('-', '')}"
    tr = list(transform) if transform is not None else [10.0, 0.0, X0, 0.0, -10.0, Y0]
    doc = {
        "schema": "agropilot.ml.s1_water_segmentation/v1", "result_type": "ml_s1_surface_water_segmentation",
        "status": status, "error": error,
        "model": {"name": "s1_unet_test", "checkpoint_id": checkpoint, "checkpoint_sha256": "aaa"},
        "input": {"declared_metadata": {"product_id": pid, "acquisition_date": date},
                  "georeference": {"shape": list(shape), "epsg": 32644, "crs": crs, "transform": tr}},
        "input_validation": {"within_validated_domain": domain},
        "acquisition": {"date": date[:10], "datetime": date},
        "threshold": threshold,
        "prediction": {"shape": list(shape), "valid_pixels": shape[0] * shape[1],
                       "water_pixels": int(shape[0] * shape[1] * chip_water_pct / 100),
                       "water_percent_of_valid": chip_water_pct},
        "area": {"method": "planar pixel area in EPSG:32644", "valid_area_ha": shape[0] * shape[1] / 100,
                 "predicted_water_area_ha": shape[0] * shape[1] / 100 * chip_water_pct / 100,
                 "water_percent_of_valid_area": chip_water_pct},
        "warnings": ["Areas use planar UTM pixel size."],
        "scope": "Predicted surface water from Sentinel-1 backscatter only.",
    }
    for k in drop:
        doc.pop(k, None)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def _ml_files(d, rows=5, prob=True, mask_transform=None):
    mask = np.zeros((N, N), np.uint8)
    mask[FIELD_ROWS.start:FIELD_ROWS.start + rows, :] = 1
    mask[0, 0] = 255
    m = _tif(d / "water_mask.tif", mask, nodata=255, dtype="uint8", transform=mask_transform)
    p = _tif(d / "probability.tif", np.where(mask == 1, 0.9, 0.1).astype(np.float32), nodata=None) if prob else None
    return m, p


def test_ml_outputs_are_read_separately(tmp_path):
    vv, vh, d = _scene(tmp_path, "ml", water_frac=0.5)
    mask, prob = _ml_files(d)
    res = analyse_s1_field(vv=vv, vh=vh, metadata=_meta(d / "m.csv"), field_geometry=FIELD, field_id="f4",
                           out_dir=tmp_path / "o", ml_mask=mask, ml_probability=prob,
                           ml_result=_adapter_doc(d / "ml_result.json"))
    ml = res["water_analysis"]["ml_segmentation"]
    thr = res["water_analysis"]["threshold_sigma0_vv"]["statistics"]
    assert ml["status"] == "COMPLETED" and ml["accepted"] is True and ml["experimental"] is True
    assert ml["statistics"]["water_pixel_count"] < thr["water_pixel_count"]  # two methods, two answers
    assert 0.1 < ml["statistics"]["mean_water_probability"] < 0.9
    root = tmp_path / "o" / "field_f4"
    assert (root / "water/ml_water_mask.tif").exists() and (root / "maps/water_overlay_ml.png").exists()
    assert (root / "water/ml_result.json").exists()


def test_ml_mask_on_other_grid_is_rejected_not_resampled(tmp_path):
    vv, vh, d = _scene(tmp_path, "rs")
    mask = _tif(d / "m.tif", np.zeros((N // 2, N // 2), np.uint8), nodata=255, dtype="uint8",
                transform=from_origin(X0, Y0, 20, 20))
    res = analyse_s1_field(vv=vv, vh=vh, metadata=_meta(d / "m.csv"), field_geometry=FIELD, field_id="f5",
                           out_dir=tmp_path / "o", ml_mask=mask, ml_result=_adapter_doc(d / "r.json"))
    ml = res["water_analysis"]["ml_segmentation"]
    assert ml["status"] == "REJECTED" and ml["statistics"] is None
    assert any("ML mask file" in e for e in ml["validation"]["errors"])
    assert not any("resampled" in w for w in res["warnings"])
    assert "ml" not in res["map_layers"]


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


# ---------------------------------------------------------------------------
# Acquisition consistency and metadata-vs-raster checks (real GEE export layout)
# ---------------------------------------------------------------------------
GEE_COLS = ("system:index,acquisition_start,backscatter,crs,crs_transform,field_id,field_verified,instrument_mode,"
            "nodata,orbit_pass,platform,polarisations,product_id,relative_orbit,resolution_meters,role,source,"
            "speckle_filter,units,.geo")


def _gee_meta(path, day="20261121", role="latest", crs="EPSG:32644", transform=f"10,0,{X0:g},0,-10,{Y0:g}",
              acq=None, pid_day=None, orbit="92.0", verified="", pid=None):
    """Metadata CSV with the exact columns of a real Earth Engine export (values synthetic)."""
    acq = acq or f"{day[:4]}-{day[4:6]}-{day[6:]}T00:31:50Z"
    pid = pid or f"S1D_IW_GRDH_1SDV_{pid_day or day}T003150_{pid_day or day}T003215_005558_00AA46_TEST"
    path.write_text(f"{GEE_COLS}\n0,{acq},sigma0,{crs},\"{transform}\",f1,{verified},IW,-9999,DESCENDING,"
                    f"Sentinel-1D,\"VV,VH\",{pid},{orbit},10.0,{role},Google Earth Engine COPERNICUS/S1_GRD,"
                    "none,dB,\"{\"\"type\"\":\"\"MultiPoint\"\",\"\"coordinates\"\":[]}\"\n", encoding="utf-8")
    return str(path)


def _named_pair(tmp_path, vv_name="latest_VV_20261121.tif", vh_name="latest_VH_20261121.tif",
                vv_desc="VV", vh_desc="VH"):
    rng = np.random.default_rng(3)
    vv = (np.full((N, N), -9.0) + rng.normal(0, 0.5, (N, N))).astype(np.float32)
    vh = (np.full((N, N), -16.0) + rng.normal(0, 0.5, (N, N))).astype(np.float32)
    return _tif(tmp_path / vv_name, vv, desc=vv_desc), _tif(tmp_path / vh_name, vh, desc=vh_desc)


def test_real_layout_pair_passes_with_all_cross_checks(tmp_path):
    vv, vh = _named_pair(tmp_path)
    rep, *_ = validate_pair(vv, vh, load_metadata(_gee_meta(tmp_path / "latest_metadata_20261121.csv")))
    assert rep.ok, rep.errors
    assert rep.warnings == [], rep.warnings
    assert rep.info["metadata_grid_check"] == {"crs_match": True, "transform_match": True}
    ac = rep.info["acquisition_consistency"]
    assert ac["file_dates"] == {"VV": "20261121", "VH": "20261121"} and ac["metadata_acquisition_day"] == "20261121"


@pytest.mark.parametrize("case,expect", [
    ("vv_vh_dates", "file-name dates differ"),
    ("file_vs_metadata_date", "does not match metadata acquisition_start"),
    ("product_id_date", "does not match the product ID date"),
    ("roles", "file-name roles differ"),
    ("metadata_role", "does not match metadata role"),
    ("swapped_names", "look swapped"),
    ("swapped_descriptions", "band description"),
    ("metadata_crs", "Metadata CRS"),
    ("metadata_transform", "crs_transform"),
])
def test_acquisition_and_grid_mismatches_are_errors(tmp_path, case, expect):
    names = {"vv_name": "latest_VV_20261121.tif", "vh_name": "latest_VH_20261121.tif"}
    meta = {}
    if case == "vv_vh_dates":
        names["vh_name"] = "latest_VH_20261109.tif"
    elif case == "file_vs_metadata_date":
        meta = {"day": "20261109"}
    elif case == "product_id_date":
        meta = {"pid_day": "20261109"}
    elif case == "roles":
        names["vh_name"] = "previous_VH_20261121.tif"
    elif case == "metadata_role":
        meta = {"role": "previous"}
    elif case == "swapped_names":
        names = {"vv_name": "latest_VH_20261121.tif", "vh_name": "latest_VV_20261121.tif",
                 "vv_desc": None, "vh_desc": None}
    elif case == "swapped_descriptions":
        names.update(vv_desc="VH", vh_desc="VV")
    elif case == "metadata_crs":
        meta = {"crs": "EPSG:32643"}
    elif case == "metadata_transform":
        meta = {"transform": f"10,0,{X0 + 10:g},0,-10,{Y0:g}"}
    vv, vh = _named_pair(tmp_path, **names)
    rep, *_ = validate_pair(vv, vh, load_metadata(_gee_meta(tmp_path / "m.csv", **meta)))
    assert not rep.ok and any(expect in e for e in rep.errors), rep.errors


def test_undated_names_and_bad_metadata_transform_only_warn(tmp_path):
    vv, vh = _named_pair(tmp_path, "VV.tif", "VH.tif", None, None)
    rep, *_ = validate_pair(vv, vh, load_metadata(_gee_meta(tmp_path / "m.csv", transform="10,0,1")))
    assert rep.ok, rep.errors
    assert any("date missing" in w for w in rep.warnings) and any("not 6 numbers" in w for w in rep.warnings)


def test_relative_orbit_float_string_and_field_verification(tmp_path):
    lvv, lvh, ld = _scene(tmp_path, "late", water_frac=0.6)
    pvv, pvh, pd = _scene(tmp_path, "prev", water_frac=0.1)
    latest = _gee_meta(ld / "m.csv", orbit="92.0")                       # as Earth Engine writes it
    prev = _gee_meta(pd / "m.csv", day="20261109", role="latest", orbit="92")
    res = analyse_s1_field(vv=lvv, vh=lvh, metadata=latest, field_geometry=FIELD, field_id="o", out_dir=tmp_path / "o",
                           prev_vv=pvv, prev_vh=pvh, prev_metadata=prev)
    assert res["acquisition"]["relative_orbit"] == 92 and res["previous_acquisition"]["relative_orbit"] == 92
    assert res["temporal_comparison"]["threshold_sigma0_vv"]["status"] == "COMPARED"
    assert res["acquisition"]["field_boundary_verified"] is None
    assert any("verified field boundary" in w for w in res["warnings"])
    ok = analyse_s1_field(vv=lvv, vh=lvh, metadata=_gee_meta(ld / "v.csv", verified="true"), field_geometry=FIELD,
                          field_id="v", out_dir=tmp_path / "o")
    assert ok["acquisition"]["field_boundary_verified"] is True
    assert not any("verified field boundary" in w for w in ok["warnings"])


def test_gee_script_exports_only_when_field_verified():
    js = (GEO_DIR / "gee" / "export_s1_vv_vh.js").read_text(encoding="utf-8")
    assert "var FIELD_VERIFIED = false;" in js  # shipped default must block exports
    guard = js.index("if (FIELD_VERIFIED !== true)")
    calls = [i for i in range(len(js)) if js.startswith("exportPair(", i)]
    assert calls and all(i > guard for i in calls)  # no export before the guard
    assert js.index("Export.image.toDrive") > js.index("function exportPair")  # exports only inside the helper
    assert "field_verified: FIELD_VERIFIED" in js and "border noise" in js
    import shutil
    node = shutil.which("node")
    if node:
        assert subprocess.run([node, "--check", str(GEO_DIR / "gee" / "export_s1_vv_vh.js")]).returncode == 0
