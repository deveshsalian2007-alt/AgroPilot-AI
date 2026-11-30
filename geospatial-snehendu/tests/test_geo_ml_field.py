"""Optional field-level ML integration (ml_field.py, field_request.py, s1_field_pipeline.py).

All rasters are SYNTHETIC. ``FakeAdapter`` mimics the agents-devesh adapter's file formats (chip ml_result.json
v1, water_mask.tif, probability.tif, ml_field_result.json v1); the real adapter was exercised separately on the
real Needamangalam exports. Fault switches let each acceptance check be tested.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio

from agropilot_geo import analyse_field_request
from agropilot_geo.config import GeoConfig
from agropilot_geo.geometry import build_grid, parse_field_geometry
from agropilot_geo.ml_field import (ENV_ML_PATH, MLUnavailable, clear_adapter_cache, geometry_sha256,
                                    get_ml_adapter, ml_metadata_from_csv, run_field_ml)
from agropilot_geo.s1_sigma0 import load_metadata
from agropilot_geo.water_stats import field_mask_on_grid
from conftest import FakeS1Source, FakeS2Source
from test_geo_gee_s1 import BHIMAVARAM, LUDHIANA, FakeSigma, _scene

CFG = GeoConfig(max_workers=2)


class FakeAdapter:
    """SYNTHETIC stand-in for S1WaterSegmentationAdapter.run_field (same output files and keys)."""

    def __init__(self, *, reliability="LOW", field_id=None, sha=None, area_delta=0.0, water_px_delta=0,
                 status="COMPLETED", raise_exc=None, pid=None, checkpoint="s1_unet_test@sha256:abc"):
        self.kw = dict(reliability=reliability, field_id=field_id, sha=sha, area_delta=area_delta,
                       water_px_delta=water_px_delta, status=status, raise_exc=raise_exc, pid=pid)
        self.checkpoint = checkpoint
        self.calls: list[dict] = []

    def run_field(self, vv, vh, field_geometry, output_dir, metadata=None, field_id=None, **_):
        k = self.kw
        self.calls.append({"vv": vv, "out": output_dir, "metadata": dict(metadata), "field_id": field_id})
        if k["raise_exc"]:
            raise k["raise_exc"]
        out = Path(output_dir)
        out.mkdir(parents=True)
        with rasterio.open(vv) as ds:
            vvd, prof, crs, tr, shp = ds.read(1), ds.profile, ds.crs.to_string(), ds.transform, ds.shape
        valid = vvd != -9999
        water = valid & (vvd < -15)  # SYNTHETIC "prediction"
        mask = np.where(valid, water.astype(np.uint8), 255).astype(np.uint8)
        prob = np.where(valid, np.where(water, 0.9, 0.1), np.nan).astype(np.float32)
        prof.update(count=1, compress="deflate")
        with rasterio.open(out / "water_mask.tif", "w", **{**prof, "dtype": "uint8", "nodata": 255}) as d:
            d.write(mask, 1)
        with rasterio.open(out / "probability.tif", "w", **{**prof, "dtype": "float32", "nodata": None}) as d:
            d.write(prob, 1)
        dt = metadata["acquisition_date"]
        pid = k["pid"] or metadata["product_id"]
        model = {"name": "s1_unet_test", "checkpoint_id": self.checkpoint, "checkpoint_sha256": "abc"}
        chip = {"schema": "agropilot.ml.s1_water_segmentation/v1", "result_type": "ml_s1_surface_water_segmentation",
                "status": "COMPLETED" if k["status"] != "FAILED" else "FAILED", "error": None, "model": model,
                "input": {"declared_metadata": {"product_id": pid, "acquisition_date": dt},
                          "georeference": {"shape": list(shp), "crs": crs, "transform": list(tr)[:6]}},
                "input_validation": {"within_validated_domain": True},
                "acquisition": {"date": dt[:10], "datetime": dt}, "threshold": 0.5,
                "prediction": {"shape": list(shp), "valid_pixels": int(valid.sum()), "water_pixels": int(water.sum()),
                               "water_percent_of_valid": 100.0 * water.sum() / max(valid.sum(), 1)},
                "area": {"method": "planar", "valid_area_ha": valid.sum() / 100,
                         "predicted_water_area_ha": water.sum() / 100,
                         "water_percent_of_valid_area": 100.0 * water.sum() / max(valid.sum(), 1)},
                "warnings": [], "scope": "SYNTHETIC test"}
        (out / "ml_result.json").write_text(json.dumps(chip), encoding="utf-8")
        fg = parse_field_geometry(field_geometry, CFG)
        fm = field_mask_on_grid(fg.geojson, crs, tr, shp)
        n_f, n_v, n_w = int(fm.sum()), int((fm & valid).sum()), int((fm & water).sum()) + k["water_px_delta"]
        from shapely.geometry import shape
        doc = {
            "schema": "agropilot.ml.s1_field_water/v1", "result_type": "ml_s1_field_surface_water",
            "experimental": True, "experimental_label": "EXPERIMENTAL (SYNTHETIC test)", "status": k["status"],
            "error": {"code": "GRID_MISMATCH", "message": "synthetic failure"} if k["status"] == "FAILED" else None,
            "field": {"field_id": k["field_id"] or field_id, "polygon_crs": "EPSG:4326",
                      "geometry_sha256": k["sha"] or geometry_sha256(field_geometry),
                      "area_ha": round(fg.area_ha + k["area_delta"], 6),
                      "bbox_lonlat": [round(v, 7) for v in shape(field_geometry).bounds]},
            "chip_result": {"schema": chip["schema"], "status": chip["status"],
                            "result_json": str(out / "ml_result.json"), "water_mask": str(out / "water_mask.tif"),
                            "probability": str(out / "probability.tif")},
            "model": model, "threshold": 0.5, "acquisition": {"date": dt[:10], "datetime": dt},
            "data_provenance": {"class": "SYNTHETIC"},
            "field_statistics": None if k["status"] != "COMPLETED" else {
                "field_area_ha": fg.area_ha, "observed_area_ha": n_v / 100, "predicted_water_area_ha": n_w / 100,
                "water_percent_of_observed_area": round(100.0 * n_w / max(n_v, 1), 4),
                "pixels": {"centre_inside_field": n_f, "valid_centre_inside_field": n_v,
                           "water_centre_inside_field": n_w}},
            "reliability": {"level": "EXPERIMENTAL", "max_report_confidence":
                            k["reliability"] if k["status"] == "COMPLETED" else "INSUFFICIENT",
                            "flags": ["NO_LOCAL_VALIDATION", "SYNTHETIC_INPUT"]},
            "outputs": {}, "warnings": [], "scope": "field only"}
        (out / "ml_field_result.json").write_text(json.dumps(doc), encoding="utf-8")
        return doc


def _s1_gamma0(geom):
    """SYNTHETIC gamma0 scenes on the engine grid of this field: dry target and references -> LOW."""
    grid = build_grid(parse_field_geometry(geom, CFG), CFG)
    s1 = FakeS1Source()
    for d in ("2026-11-24", "2026-11-12", "2026-10-31", "2026-10-19"):
        s1.add(d, grid, -9.0, orbit=136)
    return s1


def _run(tmp, geom=LUDHIANA, fid="farm_1", scenes=("2026-11-24", "2026-11-12"), adapter=None, job="job-1",
         **kw):
    req = {"field_id": fid, "crop": "paddy", "geometry": geom,
           "analysis_period": {"start": "2026-10-01", "end": "2026-11-29"}}
    sig = FakeSigma([_scene(s) for s in scenes], water=True)
    return analyse_field_request(req, job, tmp, sigma_source=sig, s2_source=FakeS2Source(),
                                 s1_source=_s1_gamma0(geom), config=CFG, ml_adapter=adapter, **kw)


def _res(tmp, m):
    return json.loads((Path(tmp) / m["ml_surface_water"].get("result_file", m["sigma0_threshold"]["result_file"]))
                      .read_text())


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV_ML_PATH, raising=False)
    clear_adapter_cache()


# ------------------------------------------------------------------------- disabled / unchanged output

def test_ml_disabled_by_default_and_reported_not_run(tmp_path):
    m = _run(tmp_path)
    assert m["ml_surface_water"]["status"] == "NOT_RUN" and "not configured" in m["ml_surface_water"]["reason"]
    assert m["sigma0_threshold"]["status"] == "COMPLETED"
    res = json.loads((tmp_path / m["sigma0_threshold"]["result_file"]).read_text())
    assert res["water_analysis"]["ml_segmentation"]["status"] == "NOT_PROVIDED"
    assert not (tmp_path / "ml").exists()


def test_explicit_disable_wins_over_adapter(tmp_path):
    ad = FakeAdapter()
    m = _run(tmp_path, adapter=ad, include_ml=False)
    assert m["ml_surface_water"]["status"] == "NOT_RUN" and ad.calls == []


def test_existing_outputs_identical_with_and_without_ml(tmp_path):
    off = _run(tmp_path / "off")
    on = _run(tmp_path / "on", adapter=FakeAdapter())
    assert on["ml_surface_water"]["status"] == "COMPLETED"
    for key in ("vegetation", "gamma0_flood_screening", "field", "period"):
        assert off[key] == on[key], key
    for k in ("status", "field_statistics", "temporal_comparison"):
        assert off["sigma0_threshold"][k] == on["sigma0_threshold"][k], k
    ev_off = json.loads((tmp_path / "off" / off["evidence_file"]).read_text())
    ev_on = json.loads((tmp_path / "on" / on["evidence_file"]).read_text())
    for ev in (ev_off, ev_on):
        ev["provenance"].pop("generated_at", None)
    assert ev_off == ev_on
    r_off, r_on = _res(tmp_path / "off", off), _res(tmp_path / "on", on)
    assert r_off["water_analysis"]["threshold_sigma0_vv"] == r_on["water_analysis"]["threshold_sigma0_vv"]
    assert r_off["temporal_comparison"]["threshold_sigma0_vv"] == r_on["temporal_comparison"]["threshold_sigma0_vv"]


def test_experimental_ml_never_changes_gamma0_or_evidence(tmp_path):
    m = _run(tmp_path, adapter=FakeAdapter())
    assert m["ml_surface_water"]["latest"]["ml_field_result"]["field_statistics"]["predicted_water_area_ha"] > 0
    g = m["gamma0_flood_screening"]
    assert g["status"] == "LOW" and g["indicator"] == 0.0 and g["used_in_evidence"] is True
    ev = json.loads((tmp_path / m["evidence_file"]).read_text())
    assert ev["flood_analysis"]["status"] == "LOW"
    assert "ml" not in json.dumps(ev["flood_analysis"]["method"]).lower()
    assert m["ml_surface_water"]["used_in_evidence"] is False and m["ml_surface_water"]["experimental"] is True
    assert "not proof of flooding" in m["ml_surface_water"]["note"]


# ------------------------------------------------------------------------- success

def test_latest_only_success_is_embedded_and_authoritative(tmp_path):
    ad = FakeAdapter()
    m = _run(tmp_path, scenes=("2026-11-24",), adapter=ad)
    ml = m["ml_surface_water"]
    assert ml["status"] == "COMPLETED" and ml["latest"]["accepted"] is True and "previous" not in ml
    fr = ml["latest"]["ml_field_result"]
    assert fr["identity_rule"] == "geometry_sha256" and fr["reliability"]["max_report_confidence"] == "LOW"
    assert (tmp_path / fr["field_result_file"]).exists()
    seg = _res(tmp_path, m)["water_analysis"]["ml_segmentation"]
    assert seg["statistics"] is None and "authoritative" in seg["statistics_source"]  # no competing ML numbers
    assert all(seg["cross_check"][k]["delta"] == 0 for k in ("field", "valid", "water"))
    assert seg["chip_statistics"]["scope"] == "chip" and "ml_field_result_rejected" not in seg
    # metadata passed to the adapter came from the real (here: synthetic) metadata CSV
    md = ad.calls[0]["metadata"]
    assert md["backscatter"] == "sigma0" and md["units"] == "dB" and md["speckle_filtered"] is False
    assert md["product_id"].startswith("SYNTHETIC_") and md["acquisition_date"].startswith("2026-11-24T00:51:10")
    assert ad.calls[0]["field_id"] == "farm_1"


def test_two_dates_compared_with_low_confidence_and_separate_dirs(tmp_path):
    ad = FakeAdapter()
    m = _run(tmp_path, geom=BHIMAVARAM, adapter=ad)
    ml = m["ml_surface_water"]
    assert ml["latest"]["status"] == ml["previous"]["status"] == "COMPLETED"
    c = ml["temporal_comparison"]
    assert c["status"] == "COMPARED" and c["comparison_max_report_confidence"] == "LOW"
    assert c["statistics_source"].startswith("ml_field_result") and c["experimental"] is True
    outs = {Path(x["out"]).name for x in ad.calls}
    assert outs == {"latest_20261124", "previous_20261112"} and len(ad.calls) == 2


def test_comparison_confidence_insufficient_if_either_date_is(tmp_path):
    class Mixed(FakeAdapter):
        def run_field(self, *a, **kw):
            self.kw["reliability"] = "INSUFFICIENT" if "previous" in str(a[3]) else "LOW"
            return super().run_field(*a, **kw)
    c = _run(tmp_path, adapter=Mixed())["ml_surface_water"]["temporal_comparison"]
    assert c["comparison_max_report_confidence"] == "INSUFFICIENT"


def test_rerun_into_same_folder_uses_a_fresh_ml_directory(tmp_path):
    ad = FakeAdapter()
    _run(tmp_path, scenes=("2026-11-24",), adapter=ad, job="j1")
    _run(tmp_path, scenes=("2026-11-24",), adapter=ad, job="j1")
    assert [Path(c["out"]).name for c in ad.calls] == ["latest_20261124", "latest_20261124_run2"]


# ------------------------------------------------------------------------- rejection

@pytest.mark.parametrize("kw,needle", [
    (dict(field_id="someone_else"), "field_id"),
    (dict(sha="0" * 64, area_delta=0.5), "field area"),
    (dict(water_px_delta=5), "centre-pixel count"),
    (dict(pid="S1A_IW_GRDH_1SDV_20260101T000000_20260101T000000_000000_000000_XXXX"), "product"),
])
def test_identity_and_integrity_mismatches_are_rejected(tmp_path, kw, needle):
    m = _run(tmp_path, scenes=("2026-11-24",), adapter=FakeAdapter(**kw))
    ml = m["ml_surface_water"]
    assert ml["status"] == "REJECTED" and ml["latest"]["accepted"] is False
    assert needle in ml["reason"].lower() or needle in ml["reason"]
    assert "ml_field_result" not in ml["latest"]
    seg = _res(tmp_path, m)["water_analysis"]["ml_segmentation"]
    assert "ml_field_result" not in seg and seg["ml_field_result_rejected"]["reasons"]
    assert seg["statistics"] is None
    assert "ml" not in _res(tmp_path, m)["map_layers"]  # nothing farmer-facing
    assert any("ML field result NOT used" in w for w in _res(tmp_path, m)["warnings"])


def test_geometry_hash_mismatch_accepted_only_through_agreed_fallback(tmp_path):
    m = _run(tmp_path, scenes=("2026-11-24",), adapter=FakeAdapter(sha="f" * 64))
    fr = m["ml_surface_water"]["latest"]["ml_field_result"]
    assert fr["identity_rule"] == "area_bbox_fallback"


def test_one_pixel_difference_is_within_tolerance_and_recorded(tmp_path):
    m = _run(tmp_path, scenes=("2026-11-24",), adapter=FakeAdapter(water_px_delta=1))
    assert m["ml_surface_water"]["status"] == "COMPLETED"
    assert _res(tmp_path, m)["water_analysis"]["ml_segmentation"]["cross_check"]["water"]["delta"] == 1


def test_comparison_refused_when_previous_rejected(tmp_path):
    class PrevBad(FakeAdapter):
        def run_field(self, *a, **kw):
            self.kw["field_id"] = "wrong" if "previous" in str(a[3]) else None
            return super().run_field(*a, **kw)
    ml = _run(tmp_path, adapter=PrevBad())["ml_surface_water"]
    assert ml["latest"]["status"] == "COMPLETED" and ml["previous"]["status"] == "REJECTED"
    c = ml["temporal_comparison"]
    assert c["status"] == "INSUFFICIENT_DATA" and c["comparison_max_report_confidence"] == "INSUFFICIENT"
    assert "direction" not in c


# ------------------------------------------------------------------------- failures never break the analysis

def test_model_exception_reports_failed_and_keeps_other_results(tmp_path):
    m = _run(tmp_path, adapter=FakeAdapter(raise_exc=RuntimeError("CUDA out of memory")))
    ml = m["ml_surface_water"]
    assert ml["status"] == "FAILED" and "RuntimeError" in ml["reason"]
    assert m["sigma0_threshold"]["status"] == "COMPLETED" and m["gamma0_flood_screening"]["status"] == "LOW"


def test_adapter_failed_status_is_reported_with_its_code(tmp_path):
    m = _run(tmp_path, scenes=("2026-11-24",), adapter=FakeAdapter(status="FAILED"))
    ml = m["ml_surface_water"]
    assert ml["status"] in ("FAILED", "REJECTED") and "GRID_MISMATCH" in json.dumps(ml)
    assert m["sigma0_threshold"]["status"] == "COMPLETED"


def test_configured_but_unloadable_ml_is_failed_not_crash(tmp_path, monkeypatch):
    bad = tmp_path / "mlpkg"
    bad.mkdir()
    (bad / "ml_adapter.py").write_text("raise ImportError('No module named torch')\n", encoding="utf-8")
    monkeypatch.setenv(ENV_ML_PATH, str(bad))
    m = _run(tmp_path / "o")
    assert m["ml_surface_water"]["status"] == "FAILED" and "torch" in m["ml_surface_water"]["reason"]
    assert m["sigma0_threshold"]["status"] == "COMPLETED"


def test_no_sigma0_means_ml_not_run(tmp_path):
    req = {"field_id": "f", "geometry": LUDHIANA, "analysis_period": {"start": "2026-10-01", "end": "2026-11-29"}}
    ad = FakeAdapter()
    m = analyse_field_request(req, "j", tmp_path, sigma_source=FakeSigma([]), s2_source=FakeS2Source(),
                              s1_source=FakeS1Source(), config=CFG, ml_adapter=ad)
    assert m["ml_surface_water"]["status"] == "NOT_RUN" and "No sigma0 input" in m["ml_surface_water"]["reason"]
    assert ad.calls == []


# ------------------------------------------------------------------------- metadata and loading

def _csv(path, **over):
    row = {"product_id": "SYNTHETIC_IW_GRDH_1SDV_20261124T005110_X", "acquisition_start": "2026-11-24T00:51:10Z",
           "backscatter": "sigma0", "units": "dB", "speckle_filter": "none", "source": "Google Earth Engine test"}
    row.update(over)
    row = {k: v for k, v in row.items() if v is not None}
    path.write_text(",".join(row) + "\n" + ",".join(str(v) for v in row.values()) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("over,needle", [
    (dict(product_id=None), "product_id"),
    (dict(acquisition_start="last tuesday"), "acquisition_start"),
    (dict(backscatter="gamma0"), "sigma0"),
    (dict(units="linear"), "dB"),
    (dict(speckle_filter="refined_lee"), "speckle"),
])
def test_invalid_acquisition_metadata_never_reaches_the_model(tmp_path, over, needle):
    ad = FakeAdapter()
    r = run_field_ml(ad, vv="vv.tif", vh="vh.tif", metadata=_csv(tmp_path / "m.csv", **over),
                     field_geometry=LUDHIANA, field_id="f", out_root=tmp_path, role="latest")
    assert r["status"] == "NOT_RUN" and needle in r["reason"] and ad.calls == []


def test_missing_metadata_file_never_reaches_the_model(tmp_path):
    ad = FakeAdapter()
    r = run_field_ml(ad, vv="vv.tif", vh="vh.tif", metadata=tmp_path / "nope.csv", field_geometry=LUDHIANA,
                     field_id="f", out_root=tmp_path, role="latest")
    assert r["status"] == "NOT_RUN" and "missing" in r["reason"] and ad.calls == []


def test_metadata_mapping_matches_adapter_fields(tmp_path):
    md, errs = ml_metadata_from_csv(_csv(tmp_path / "m.csv"))
    assert errs == [] and set(md) == {"backscatter", "units", "speckle_filtered", "acquisition_date",
                                      "acquisition_date_source", "product_id", "source"}
    assert md["acquisition_date"] == load_metadata(tmp_path / "m.csv")["acquisition_start"]


def test_adapter_loaded_once_per_process_and_path(tmp_path, monkeypatch):
    pkg = tmp_path / "mlpkg_once"
    pkg.mkdir()
    (pkg / "ml_adapter.py").write_text(
        "LOADS = []\nclass S1WaterSegmentationAdapter:\n    def __init__(self):\n        LOADS.append(1)\n",
        encoding="utf-8")
    monkeypatch.setenv(ENV_ML_PATH, str(pkg))
    a, b = get_ml_adapter(), get_ml_adapter()
    import ml_adapter  # the fake module loaded from AGROPILOT_ML_PATH
    assert a is b and ml_adapter.LOADS == [1]
    monkeypatch.delitem(__import__("sys").modules, "ml_adapter")


def test_ml_path_must_contain_the_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_ML_PATH, str(tmp_path))
    with pytest.raises(MLUnavailable):
        get_ml_adapter()


def test_geometry_hash_follows_the_agreed_recipe():
    feat = {"type": "Feature", "properties": {"x": 1}, "geometry": LUDHIANA}
    fc = {"type": "FeatureCollection", "features": [feat]}
    assert geometry_sha256(LUDHIANA) == geometry_sha256(feat) == geometry_sha256(fc)
    import hashlib
    canon = json.dumps({"type": "Polygon", "coordinates": LUDHIANA["coordinates"]}, separators=(",", ":"))
    assert geometry_sha256(LUDHIANA) == hashlib.sha256(canon.encode()).hexdigest()


def test_field_result_checkpoint_must_match_its_chip_result(tmp_path):
    class CkptSwap(FakeAdapter):
        def run_field(self, vv, vh, geom, out, **kw):
            doc = super().run_field(vv, vh, geom, out, **kw)
            p = Path(out) / "ml_field_result.json"
            d = json.loads(p.read_text())
            d["model"]["checkpoint_id"] = "other_model@sha256:zzz"
            p.write_text(json.dumps(d))
            return d
    ml = _run(tmp_path, scenes=("2026-11-24",), adapter=CkptSwap())["ml_surface_water"]
    assert ml["status"] == "REJECTED" and "checkpoint" in ml["reason"]


def test_manifest_lists_ml_overlay_only_when_accepted(tmp_path):
    m = _run(tmp_path / "ok", scenes=("2026-11-24",), adapter=FakeAdapter())
    lay = m["maps"]["ml_surface_water"]
    assert (tmp_path / "ok" / lay["png"]).exists() and (tmp_path / "ok" / lay["geotiff"]).exists()
    assert lay["experimental"] is True and lay["used_in_evidence"] is False
    assert lay["max_report_confidence"] == "LOW" and lay["date"].startswith("2026-11-24")
    assert lay["bounds"] and "EXPERIMENTAL" in json.dumps(lay["legend"])
    assert "ml_surface_water" not in _run(tmp_path / "off", scenes=("2026-11-24",))["maps"]
    rej = _run(tmp_path / "rej", scenes=("2026-11-24",), adapter=FakeAdapter(field_id="other"))
    assert rej["ml_surface_water"]["status"] == "REJECTED" and "ml_surface_water" not in rej["maps"]
