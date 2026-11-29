"""End-to-end engine tests for the blueprint's five scenarios, checked against the real agents-devesh pipeline.

All imagery is SYNTHETIC; scene IDs carry the SYNTHETIC marker so agents-devesh labels reports accordingly.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from agropilot_geo import RequestError, analyse_field
from conftest import FIELD, REPO_DIR

AGENTS_DIR = REPO_DIR / "agents-devesh"
END = "2026-11-25"


def _offline_weather(url, timeout):
    raise OSError("offline in tests")


@pytest.fixture(scope="module")
def agents():
    if str(AGENTS_DIR) not in sys.path:
        sys.path.insert(0, str(AGENTS_DIR))
    from orchestrator.pipeline import run_agent_pipeline
    from tools.input_validator import validate_raw_evidence
    return validate_raw_evidence, run_agent_pipeline


def _run(s2, s1, config, **kw):
    return analyse_field(FIELD, kw.pop("start", "2026-09-01"), kw.pop("end", END), job_id="test-job",
                         s2_source=s2, s1_source=s1, config=config, **kw)


def _assert_agent_accepts(agents, evidence):
    validate, pipeline = agents
    check = validate(json.loads(json.dumps(evidence)))  # JSON round-trip like the real API
    assert check.is_valid, check.errors
    result = pipeline(evidence, weather_fetcher=_offline_weather)
    assert result.status in {"COMPLETED", "PARTIAL"}, (result.validation_errors, result.validation_warnings)
    assert result.report is not None
    return result


def test_scenario_normal_field(s2, s1, grid, config, agents, tmp_path):
    for d, v in [("2026-09-20", 0.62), ("2026-10-15", 0.70), ("2026-11-20", 0.71)]:
        s2.add(d, grid, v)
    for d in ["2026-10-04", "2026-10-16", "2026-10-28", "2026-11-09", "2026-11-21"]:
        s1.add(d, grid, -9.0)
    res = _run(s2, s1, config, output_dir=tmp_path)
    ev = res.evidence
    assert ev["imagery_quality"] == {"status": "USABLE", "valid_pixel_percent": 100.0, "limitations": []}
    assert [o["median"] for o in ev["ndvi"]["observations"]] == pytest.approx([0.62, 0.70, 0.71], abs=2e-4)
    assert ev["ndvi"]["change"]["method"] == "median_diff"
    assert ev["ndvi"]["change"]["absolute"] == pytest.approx(0.09, abs=3e-4)
    assert res.details["vegetation"]["vegetation_status"] == "STABLE"
    assert ev["ndvi"]["vegetation_status"] == "STABLE"
    assert ev["flood_analysis"]["status"] == "LOW" and ev["flood_analysis"]["indicator"] == 0.0
    assert ev["flood_analysis"]["method"] == "s1_rtc_vv_threshold_change"
    assert "SYNTHETIC_S1_20261121" in ev["provenance"]["sources"]
    assert ev["field_location"]["latitude"] == pytest.approx(10.78065, abs=1e-4)
    for name in ("evidence.json", "result.json", "ndvi_latest.png", "ndvi_latest.tif", "ndvi_change.png",
                 "surface_water.png"):
        assert (tmp_path / name).exists(), name
    bounds = res.details["maps"]["ndvi_latest"]["bounds"]
    assert bounds[0][0] < 10.7800 < 10.7813 < bounds[1][0] and bounds[0][1] < 79.42 < 79.4215 < bounds[1][1]
    out = _assert_agent_accepts(agents, ev)
    assert out.report.confidence in {"HIGH", "MEDIUM"}


def test_scenario_vegetation_decline(s2, s1, grid, config, agents):
    for d, v in [("2026-09-20", 0.74), ("2026-10-25", 0.72), ("2026-11-20", 0.45)]:
        s2.add(d, grid, v)
    res = _run(s2, s1, config)
    ch = res.evidence["ndvi"]["change"]
    assert ch["absolute"] == pytest.approx(-0.29, abs=3e-4) and ch["percent"] == pytest.approx(-39.19, abs=0.1)
    assert res.details["vegetation"]["vegetation_status"] == "UNUSUAL_DECLINE"
    assert res.details["api_summary"]["vegetation_status"] == "UNUSUAL_DECLINE"
    assert res.evidence["ndvi"]["vegetation_status"] == "UNUSUAL_DECLINE"
    out = _assert_agent_accepts(agents, res.evidence)
    assert any("declin" in f.interpretation.lower() for f in out.report.findings)


def test_scenario_potential_flooding(s2, s1, grid, config, agents):
    s2.add("2026-11-20", grid, 0.55)
    for d in ["2026-10-16", "2026-10-28", "2026-11-09"]:
        s1.add(d, grid, -9.0)
    wet = np.full(grid.shape, -9.0, dtype=np.float32)
    rows = np.where(grid.field_mask.any(axis=1))[0]
    wet[rows[: int(len(rows) * 0.6)], :] = -21.0
    s1.add("2026-11-21", grid, wet)
    res = _run(s2, s1, config, crop="paddy")
    fa = res.evidence["flood_analysis"]
    assert fa["status"] == "HIGH" and 0.4 < fa["indicator"] < 0.7
    assert any("managed irrigation" in lim for lim in fa["limitations"])
    assert res.details["flood"]["reference_scenes"] and res.details["flood"]["affected_area_ha"] > 0.5
    assert res.evidence["ndvi"]["vegetation_status"] == "INSUFFICIENT_DATA"  # one optical date only
    assert res.evidence["imagery_quality"]["limitations"]  # single optical scene is disclosed
    _assert_agent_accepts(agents, res.evidence)


def test_scenario_cloudy_imagery(s2, s1, grid, config, agents):
    for d in ["2026-10-20", "2026-11-05", "2026-11-20"]:
        s2.add(d, grid, 0.7, scl=9)
    res = _run(s2, s1, config)
    iq = res.evidence["imagery_quality"]
    assert iq["status"] == "CLOUDY" and iq["valid_pixel_percent"] == 0.0
    assert res.evidence["ndvi"] == {"observations": [], "change": None, "vegetation_status": "INSUFFICIENT_DATA"}
    assert "inconclusive" in iq["limitations"][0]
    out = _assert_agent_accepts(agents, res.evidence)
    assert out.report.confidence in {"LOW", "INSUFFICIENT"}


def test_scenario_missing_data(s2, s1, config, agents):
    res = _run(s2, s1, config)
    ev = res.evidence
    assert ev["imagery_quality"]["status"] == "UNAVAILABLE" and ev["imagery_quality"]["valid_pixel_percent"] is None
    assert ev["ndvi"]["observations"] == [] and ev["ndvi"]["change"] is None
    assert ev["ndvi"]["vegetation_status"] == "INSUFFICIENT_DATA"
    assert ev["flood_analysis"] == {"status": "NOT_ANALYSED", "indicator": None, "method": None,
                                    "limitations": [ev["flood_analysis"]["limitations"][0]]}
    assert ev["provenance"]["sources"] == []
    out = _assert_agent_accepts(agents, ev)
    assert out.status == "PARTIAL" and out.report.confidence == "INSUFFICIENT"


def test_catalogue_outage_is_reported_not_invented(s2, s1, config, agents):
    s2.catalogue_down = True
    res = _run(s2, s1, config)
    assert res.evidence["imagery_quality"]["status"] == "UNAVAILABLE"
    assert "could not be reached" in res.evidence["imagery_quality"]["limitations"][0]
    _assert_agent_accepts(agents, res.evidence)


def test_partial_cloud_stale_and_read_errors(s2, s1, grid, config, agents):
    scl = np.full(grid.shape, 4, dtype=np.uint8)
    rows = np.where(grid.field_mask.any(axis=1))[0]
    scl[rows[0]: rows[0] + 2, :] = 8  # thin cloud band along the north edge
    s2.add("2026-09-10", grid, 0.6)
    s2.add("2026-10-01", grid, 0.65, scl=scl)
    bad = s2.add("2026-10-10", grid, 0.65)
    s2.failing.add(f"{bad}/scl")
    res = _run(s2, s1, config)
    iq = res.evidence["imagery_quality"]
    assert iq["status"] == "STALE"  # latest usable 2026-10-01 is 55 days before END
    assert 60.0 <= iq["valid_pixel_percent"] < 90.0
    text = " ".join(iq["limitations"])
    assert "could not be read" in text and "partly cloudy" in text
    _assert_agent_accepts(agents, res.evidence)


def test_tamil_request_and_unsupported_crop(s2, s1, grid, config, agents):
    s2.add("2026-11-20", grid, 0.66)
    res = _run(s2, s1, config, language="ta", crop="Sugarcane")
    assert res.evidence["language"] == "ta" and res.evidence["crop"] == "sugarcane"
    assert any("paddy" in lim for lim in res.evidence["imagery_quality"]["limitations"])
    out = _assert_agent_accepts(agents, res.evidence)
    assert out.report.language == "ta"


def test_request_validation(s2, s1, config):
    with pytest.raises(RequestError):
        _run(s2, s1, config, start="2026-12-01", end="2026-11-01")
    with pytest.raises(RequestError):
        _run(s2, s1, config, start="2020-01-01", end="2026-11-01")
    with pytest.raises(RequestError):
        _run(s2, s1, config, language="fr")
