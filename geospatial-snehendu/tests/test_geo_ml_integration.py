"""Safeguards for consuming the ML adapter output (approved changes a-d).

a. same acquisition (product ID, date/time, CRS, transform, size)   b. adapter status
c. previous-date run: --prev-ml-result, same checkpoint + threshold   d. experimental + chip/field scope labels

All rasters and ml_result.json files here are SYNTHETIC, shaped like the real adapter output.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from agropilot_geo.ml_integration import EXPERIMENTAL_LABEL
from agropilot_geo.s1_field_pipeline import analyse_s1_field
from conftest import FIELD, GEO_DIR
from test_geo_s1_sigma0 import X0, Y0, N, _adapter_doc, _meta, _ml_files, _scene, _tif

PREV_DATE = "2026-11-09T00:31:10Z"


def _run(tmp_path, tag="r", meta_kw=None, doc_kw=None, files_kw=None, **kw):
    vv, vh, d = _scene(tmp_path, tag, water_frac=0.5)
    mask, prob = _ml_files(d, **(files_kw or {}))
    res = analyse_s1_field(vv=vv, vh=vh, metadata=_meta(d / "m.csv", **(meta_kw or {})), field_geometry=FIELD,
                           field_id=tag, out_dir=tmp_path / "o", ml_mask=mask, ml_probability=prob,
                           ml_result=_adapter_doc(d / "ml_result.json", **(doc_kw or {})), **kw)
    return res, tmp_path / "o" / f"field_{tag}"


def _ml(res):
    return res["water_analysis"]["ml_segmentation"]


def _assert_not_used(res, root, status):
    ml = _ml(res)
    assert ml["status"] == status and ml["accepted"] is False
    assert ml["statistics"] is None and ml["chip_statistics"] is None
    assert "ml" not in res["map_layers"]
    assert not (root / "water/ml_water_mask.tif").exists()
    assert any(f"ML segmentation NOT used (status {status})" in w for w in res["warnings"])


# ---------------------------------------------------------------- a. same acquisition
def test_matching_run_is_accepted_with_provenance(tmp_path):
    res, root = _run(tmp_path)
    ml = _ml(res)
    assert ml["status"] == "COMPLETED" and ml["accepted"] is True and ml["validation"]["errors"] == []
    assert ml["provenance"]["checkpoint_id"] == "ckpt@sha256:aaa" and ml["provenance"]["threshold"] == 0.5
    assert ml["provenance"]["product_id"] == res["acquisition"]["product_id"]
    assert any(w.startswith("ML adapter: ") for w in res["warnings"])  # adapter warnings are passed through
    assert (root / "water/ml_result.json").exists() and (root / "water/probability.tif").exists()


@pytest.mark.parametrize("case,doc_kw,files_kw,expect", [
    ("product_id", {"pid": "SYNTHETIC_S1_OTHER"}, None, "product ID"),
    ("date", {"date": PREV_DATE}, None, "acquisition date"),
    ("time", {"date": "2026-11-21T12:40:00Z", "pid": "SYNTHETIC_S1_20261121"}, None, "acquisition time"),
    ("crs", {"crs": "EPSG:32643"}, None, "ML input CRS"),
    ("transform", {"transform": [10.0, 0.0, X0 + 10, 0.0, -10.0, Y0]}, None, "ML input transform"),
    ("size", {"shape": (N // 2, N // 2)}, None, "size"),
    ("mask_file_grid", None, {"mask_transform": __import__("rasterio").transform.from_origin(X0 + 10, Y0, 10, 10)},
     "ML mask file transform"),
    ("no_georeference", {"input": None}, None, "georeference"),
])
def test_mismatched_run_is_rejected(tmp_path, case, doc_kw, files_kw, expect):
    if case == "no_georeference":
        vv, vh, d = _scene(tmp_path, case)
        mask, prob = _ml_files(d)
        p = d / "ml_result.json"
        _adapter_doc(p)
        doc = json.loads(p.read_text())
        del doc["input"]["georeference"]
        p.write_text(json.dumps(doc))
        res = analyse_s1_field(vv=vv, vh=vh, metadata=_meta(d / "m.csv"), field_geometry=FIELD, field_id=case,
                               out_dir=tmp_path / "o", ml_mask=mask, ml_probability=prob, ml_result=str(p))
        root = tmp_path / "o" / f"field_{case}"
    else:
        res, root = _run(tmp_path, case, doc_kw=doc_kw, files_kw=files_kw)
    _assert_not_used(res, root, "REJECTED")
    assert any(expect in e for e in _ml(res)["validation"]["errors"]), _ml(res)["validation"]["errors"]
    assert (root / "water/ml_result.json").exists()  # kept for traceability
    assert res["status"] == "COMPLETED"  # the threshold evidence is unaffected


def test_missing_result_json_or_metadata_rejects(tmp_path):
    vv, vh, d = _scene(tmp_path, "nr")
    mask, _ = _ml_files(d, prob=False)
    res = analyse_s1_field(vv=vv, vh=vh, metadata=_meta(d / "m.csv"), field_geometry=FIELD, field_id="nr",
                           out_dir=tmp_path / "o", ml_mask=mask)
    _assert_not_used(res, tmp_path / "o" / "field_nr", "REJECTED")
    assert any("ml_result.json not supplied" in e for e in _ml(res)["validation"]["errors"])
    res2 = analyse_s1_field(vv=vv, vh=vh, field_geometry=FIELD, field_id="nm", out_dir=tmp_path / "o",
                            ml_mask=mask, ml_result=_adapter_doc(d / "r.json"))  # no S1 metadata
    assert _ml(res2)["status"] == "REJECTED" and any("Product ID missing" in e
                                                     for e in _ml(res2)["validation"]["errors"])


def test_mask_with_unexpected_values_is_rejected(tmp_path):
    vv, vh, d = _scene(tmp_path, "mv")
    mask = _tif(d / "water_mask.tif", np.full((N, N), 7, np.uint8), nodata=255, dtype="uint8")
    res = analyse_s1_field(vv=vv, vh=vh, metadata=_meta(d / "m.csv"), field_geometry=FIELD, field_id="mv",
                           out_dir=tmp_path / "o", ml_mask=mask, ml_result=_adapter_doc(d / "r.json"))
    assert _ml(res)["status"] == "REJECTED" and any("values" in e for e in _ml(res)["validation"]["errors"])


# ---------------------------------------------------------------- b. adapter status
@pytest.mark.parametrize("status,expected", [("FAILED", "FAILED"), ("NO_VALID_DATA", "NO_VALID_DATA"),
                                             ("RUNNING", "REJECTED"), (None, "REJECTED")])
def test_unsuccessful_adapter_status_is_never_reported_as_success(tmp_path, status, expected):
    err = {"code": "UNSUPPORTED_COMPRESSION", "message": "LZW needs imagecodecs"} if status == "FAILED" else None
    res, root = _run(tmp_path, f"s{status}", doc_kw={"status": status, "error": err})
    _assert_not_used(res, root, expected)
    ml = _ml(res)
    assert ml["provenance"]["adapter_status"] == status
    if status == "FAILED":
        assert any("UNSUPPORTED_COMPRESSION" in e for e in ml["validation"]["errors"])


# ---------------------------------------------------------------- c. previous-date run
def _temporal(tmp_path, tag, prev_doc_kw=None, with_prev_result=True, prev_status="COMPLETED"):
    lvv, lvh, ld = _scene(tmp_path, f"{tag}_late", water_frac=0.6)
    pvv, pvh, pd = _scene(tmp_path, f"{tag}_prev", water_frac=0.1)
    lmask, lprob = _ml_files(ld, rows=12)
    pmask, pprob = _ml_files(pd, rows=2)
    kw = {"date": PREV_DATE, "status": prev_status, **(prev_doc_kw or {})}
    return analyse_s1_field(
        vv=lvv, vh=lvh, metadata=_meta(ld / "m.csv"), field_geometry=FIELD, field_id=tag, out_dir=tmp_path / "o",
        ml_mask=lmask, ml_probability=lprob, ml_result=_adapter_doc(ld / "r.json"),
        prev_vv=pvv, prev_vh=pvh, prev_metadata=_meta(pd / "m.csv", date=PREV_DATE),
        prev_ml_mask=pmask, prev_ml_probability=pprob,
        prev_ml_result=_adapter_doc(pd / "r.json", **kw) if with_prev_result else None)


def test_same_checkpoint_and_threshold_are_compared(tmp_path):
    res = _temporal(tmp_path, "ok")
    t = res["temporal_comparison"]["ml_segmentation"]
    assert t["status"] == "COMPARED" and t["direction"] == "INCREASE"
    assert t["checkpoint_id"] == "ckpt@sha256:aaa" and t["threshold"] == 0.5
    assert t["scope"] == "field" and t["experimental"] is True
    assert res["previous_ml_segmentation"]["status"] == "COMPLETED"
    assert (tmp_path / "o" / "field_ok" / "water/previous/ml_water_mask.tif").exists()


@pytest.mark.parametrize("tag,kw,with_result,prev_status,expect", [
    ("ckpt", {"checkpoint": "other@sha256:bbb"}, True, "COMPLETED", "Different ML checkpoints"),
    ("thr", {"threshold": 0.6}, True, "COMPLETED", "Different ML thresholds"),
    ("nores", None, False, "COMPLETED", "Previous ML run not accepted"),
    ("failed", None, True, "FAILED", "Previous ML run not accepted (FAILED"),
    ("wrongdate", {"date": "2026-11-21T00:31:10Z"}, True, "COMPLETED", "Previous ML run not accepted (REJECTED"),
])
def test_before_after_comparison_refused(tmp_path, tag, kw, with_result, prev_status, expect):
    res = _temporal(tmp_path, tag, kw, with_result, prev_status)
    t = res["temporal_comparison"]["ml_segmentation"]
    assert t["status"] == "INSUFFICIENT_DATA" and any(expect in r for r in t["reasons"]), t["reasons"]
    assert "direction" not in t and "water_area_change_ha" not in t
    assert any("ML before/after comparison refused" in w for w in res["warnings"])
    assert res["temporal_comparison"]["threshold_sigma0_vv"]["status"] == "COMPARED"  # threshold path unaffected


# ---------------------------------------------------------------- d. scope + experimental labelling
def test_chip_and_field_statistics_are_separate_and_labelled(tmp_path):
    res, root = _run(tmp_path, "scope", doc_kw={"chip_water_pct": 42.5})
    ml = _ml(res)
    field, chip = ml["statistics"], ml["chip_statistics"]
    assert field["scope"] == "field" and chip["scope"] == "chip" and "NOT the field" in chip["scope_description"]
    assert chip["chip_water_percent_of_valid_area"] == 42.5
    assert field["water_percentage_of_valid_area"] != 42.5  # computed over the polygon, not copied from the adapter
    assert not any(k.startswith("water_") for k in chip)  # chip keys can never be mistaken for field keys
    assert not any(k.startswith("chip_") for k in field)
    assert "adapter_result" not in ml  # raw chip numbers are not embedded unlabelled
    assert ml["experimental"] is True and field["experimental"] is True and chip["experimental"] is True
    assert ml["label"] == EXPERIMENTAL_LABEL and "ground truth" in ml["label"]
    legend = [c["label"] for c in res["map_layers"]["ml"]["legend"]["classes"]]
    assert all("EXPERIMENTAL" in lbl for lbl in legend)
    assert res["water_analysis"]["threshold_sigma0_vv"]["statistics"]["scope"] == "field"
    assert any("EXPERIMENTAL" in w for w in res["warnings"])
    on_disk = json.loads((root / "result.json").read_text())
    assert on_disk["water_analysis"]["ml_segmentation"]["chip_statistics"]["scope"] == "chip"


def test_cli_labels_ml_output_and_accepts_prev_ml_result(tmp_path):
    vv, vh, d = _scene(tmp_path, "cli", water_frac=0.5)
    mask, prob = _ml_files(d)
    field = tmp_path / "field.json"
    field.write_text(json.dumps({"field_id": "cli", "geometry": FIELD}))
    out = subprocess.run([sys.executable, str(GEO_DIR / "run_s1_field_analysis.py"), "--vv", vv, "--vh", vh,
                          "--metadata", _meta(d / "m.csv"), "--field", str(field), "--out", str(tmp_path / "o"),
                          "--ml-mask", mask, "--ml-prob", prob, "--ml-result", _adapter_doc(d / "r.json"),
                          "--prev-ml-result", _adapter_doc(d / "p.json")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    summary = json.loads(out.stdout)
    ml = summary["ml_segmentation_EXPERIMENTAL"]
    assert ml["status"] == "COMPLETED" and ml["field_statistics"]["scope"] == "field"
    assert ml["chip_statistics_NOT_FIELD"]["scope"] == "chip"
    assert any("without previous VV/VH" in w for w in summary["warnings"])
