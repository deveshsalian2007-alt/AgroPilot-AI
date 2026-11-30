"""Offline tests for dynamic sigma0 retrieval (gee_s1) and the any-field runner (field_request).

Earth Engine is never contacted: a fake source returns SYNTHETIC GeoTIFFs on the requested grid. Fields are
deliberately outside the Cauvery delta (Punjab and Andhra Pradesh) to show nothing is location-specific.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone

import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine

from agropilot_geo import GeometryError, RequestError, analyse_field_request, fetch_s1_sigma0_pair
from agropilot_geo.config import GeoConfig
from agropilot_geo.gee_s1 import S1Scene, chip_grid, field_inside_chip, select_pair
from agropilot_geo.geometry import parse_field_geometry
from agropilot_geo.s1_sigma0 import load_metadata, validate_pair
from conftest import FakeS1Source, FakeS2Source, ndvi_bands  # noqa: F401

LUDHIANA = {"type": "Polygon", "coordinates": [[[75.9300, 30.8700], [75.9332, 30.8702], [75.9330, 30.8726],
                                                [75.9305, 30.8728], [75.9298, 30.8712], [75.9300, 30.8700]]]}
BHIMAVARAM = {"type": "Polygon", "coordinates": [[[81.5150, 16.5480], [81.5172, 16.5480], [81.5172, 16.5497],
                                                  [81.5150, 16.5497], [81.5150, 16.5480]]]}
CFG = GeoConfig(max_workers=2)


def _ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp() * 1000)


def _scene(day: str, *, orbit=136, pas="DESCENDING", covers=True, pol=("VV", "VH"), mode="IW", res=10.0):
    stamp = day.replace("-", "") + "T005110"
    return S1Scene(product_id=f"SYNTHETIC_IW_GRDH_1SDV_{stamp}_{stamp}_000000_000000_TEST",
                   time_start_ms=_ms(f"{day}T00:51:10"), orbit_pass=pas, relative_orbit=orbit,
                   platform_number="D", instrument_mode=mode, polarisations=list(pol), resolution_meters=res,
                   covers_chip=covers)


class FakeSigma:
    """SYNTHETIC Earth Engine stand-in: VV -9 dB / VH -16 dB (dry), optional water block at -22 dB."""

    name = "synthetic-gee"

    def __init__(self, scenes, *, shift_px=0, water=False, fail_download=False):
        self.scenes, self.shift_px, self.water, self.fail_download = scenes, shift_px, water, fail_download
        self.downloads: list[tuple[str, str]] = []

    def list_scenes(self, chip, start, end_exclusive):
        lo, hi = _ms(f"{start.isoformat()}T00:00:00"), _ms(f"{end_exclusive.isoformat()}T00:00:00")
        return [s for s in self.scenes if lo <= s.time_start_ms < hi]

    def download_band(self, product_id, band, chip):
        if self.fail_download:
            raise ConnectionError("synthetic network failure")
        self.downloads.append((product_id, band))
        n = chip.size_px
        a = np.full((n, n), -9.0 if band == "VV" else -16.0, dtype=np.float32)
        if self.water:
            a[n // 2 - 20:n // 2 + 20, n // 2 - 20:n // 2 + 20] = -22.0 if band == "VV" else -28.0
        a[0, :3] = -9999.0
        t = Affine(10, 0, chip.x0 + 10 * self.shift_px, 0, -10, chip.y0)
        with MemoryFile() as mf:
            with mf.open(driver="GTiff", width=n, height=n, count=1, dtype="float32", crs=chip.crs,
                         transform=t, nodata=-9999.0) as ds:
                ds.write(a, 1)
            return mf.read()


# --------------------------------------------------------------------- pure logic

@pytest.mark.parametrize("geom,crs", [(LUDHIANA, "EPSG:32643"), (BHIMAVARAM, "EPSG:32644")])
def test_chip_grid_uses_the_fields_own_utm_zone_and_snaps_to_10m(geom, crs):
    fg = parse_field_geometry(geom, CFG)
    chip = chip_grid(fg)
    assert chip.crs == crs
    assert chip.x0 % 10 == 0 and chip.y0 % 10 == 0
    assert field_inside_chip(fg, chip)
    assert chip.crs_transform == [10, 0, chip.x0, 0, -10, chip.y0]


def test_select_pair_latest_covering_and_same_orbit_previous():
    scenes = [_scene("2026-11-24"), _scene("2026-11-18", orbit=63),  # other orbit
              _scene("2026-11-27", covers=False),                      # newest but partial -> skipped
              _scene("2026-11-20"),                                    # same orbit, only 4 days earlier
              _scene("2026-11-12"), _scene("2026-10-31"),
              _scene("2026-11-06", pas="ASCENDING"), _scene("2026-11-01", pol=("VV",))]
    latest, prev, reasons = select_pair(scenes)
    assert latest.product_id.endswith(latest.product_id[-4:]) and "20261124" in latest.product_id
    assert "20261112" in prev.product_id
    assert reasons == []


def test_select_pair_without_previous_explains_why():
    latest, prev, reasons = select_pair([_scene("2026-11-24"), _scene("2026-11-20")])
    assert "20261124" in latest.product_id and prev is None
    assert "same pass" in reasons[0] and "11 days" in reasons[0]


def test_select_pair_nothing_covering():
    assert select_pair([_scene("2026-11-24", covers=False)])[:2] == (None, None)


# --------------------------------------------------------------------- fetch

def test_fetch_writes_a_pair_that_passes_the_existing_validator(tmp_path):
    src = FakeSigma([_scene("2026-11-24"), _scene("2026-11-12"), _scene("2026-11-18", orbit=63)])
    r = fetch_s1_sigma0_pair(LUDHIANA, "2026-10-01", "2026-11-29", tmp_path, field_id="ludhiana", source=src)
    assert r.status == "OK", r.reasons
    assert r.selected["latest"]["acquisition_start"].startswith("2026-11-24")
    assert r.selected["previous"]["acquisition_start"].startswith("2026-11-12")
    for role in ("latest", "previous"):
        files = getattr(r, role)
        rep = validate_pair(files["vv"], files["vh"], load_metadata(files["metadata"]))[0]
        assert rep.ok, rep.errors
        with rasterio.open(files["vv"]) as ds:
            assert ds.crs.to_string() == "EPSG:32643" and ds.nodata == -9999 and ds.descriptions == ("VV",)
            assert ds.width == ds.height == 256
        with open(files["metadata"], newline="", encoding="utf-8") as fh:
            md = next(csv.DictReader(fh))
        assert md["role"] == role and md["backscatter"] == "sigma0" and md["units"] == "dB"
        assert md["field_boundary_source"] == "request_polygon" and md["retrieval_method"] == "AUTOMATED_API"
        assert md["crs"] == "EPSG:32643"


def test_fetch_no_imagery(tmp_path):
    r = fetch_s1_sigma0_pair(BHIMAVARAM, "2026-10-01", "2026-10-20", tmp_path,
                             source=FakeSigma([_scene("2026-10-10", covers=False)]))
    assert r.status == "NO_IMAGERY" and r.latest is None
    assert "covers the whole" in r.reasons[0] and "1 scene(s) intersect" in r.reasons[0]


def test_fetch_rejects_off_grid_download_instead_of_resampling(tmp_path):
    r = fetch_s1_sigma0_pair(LUDHIANA, "2026-11-01", "2026-11-29", tmp_path,
                             source=FakeSigma([_scene("2026-11-24")], shift_px=1))
    assert r.status == "UNAVAILABLE" and "transform" in r.reasons[-1]


def test_fetch_download_failure_is_unavailable_not_a_crash(tmp_path):
    r = fetch_s1_sigma0_pair(LUDHIANA, "2026-11-01", "2026-11-29", tmp_path,
                             source=FakeSigma([_scene("2026-11-24")], fail_download=True))
    assert r.status == "UNAVAILABLE" and "ConnectionError" in r.reasons[-1]


def test_fetch_without_earth_engine_project_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.delenv("AGROPILOT_EE_PROJECT", raising=False)
    r = fetch_s1_sigma0_pair(LUDHIANA, "2026-11-01", "2026-11-29", tmp_path)
    assert r.status == "UNAVAILABLE" and "Earth Engine is unavailable" in r.reasons[0]


def test_error_text_never_contains_the_project_id(tmp_path):
    class Boom(FakeSigma):
        def list_scenes(self, *a):
            raise RuntimeError("API disabled in project my-secret-proj-123")
    r = fetch_s1_sigma0_pair(LUDHIANA, "2026-11-01", "2026-11-29", tmp_path, project="my-secret-proj-123",
                             source=Boom([]))
    assert r.status == "UNAVAILABLE" and "my-secret-proj-123" not in json.dumps(r.to_dict())


@pytest.mark.parametrize("kw,exc", [
    (dict(geometry={"type": "Point", "coordinates": [75.9, 30.9]}), GeometryError),
    (dict(start="2026-11-29", end="2026-11-01"), RequestError),
    (dict(start="2014-01-01", end="2014-02-01"), RequestError),
    (dict(start="yesterday"), RequestError),
])
def test_fetch_invalid_input_raises_before_contacting_earth_engine(tmp_path, kw, exc):
    src = FakeSigma([_scene("2026-11-24")])
    args = dict(geometry=LUDHIANA, start="2026-11-01", end="2026-11-29")
    args.update(kw)
    with pytest.raises(exc):
        fetch_s1_sigma0_pair(args["geometry"], args["start"], args["end"], tmp_path, source=src)
    assert src.downloads == []


# --------------------------------------------------------------------- any-field runner

def _sources():
    s2, s1 = FakeS2Source(), FakeS1Source()
    return s2, s1


def _request(geom, fid):
    return {"field_id": fid, "crop": "paddy", "language": "en", "geometry": geom,
            "analysis_period": {"start": "2026-10-01", "end": "2026-11-29"}}


@pytest.mark.parametrize("geom,fid,crs", [(LUDHIANA, "ludhiana_t", "EPSG:32643"),
                                          (BHIMAVARAM, "bhimavaram_t", "EPSG:32644")])
def test_field_request_keeps_methods_separate_and_clips_sigma0(tmp_path, geom, fid, crs):
    s2, s1 = _sources()  # empty: optical/gamma0 sections must report missing imagery honestly
    sig = FakeSigma([_scene("2026-11-24"), _scene("2026-11-12")], water=True)
    m = analyse_field_request(_request(geom, fid), "job-1", tmp_path, sigma_source=sig, s2_source=s2,
                              s1_source=s1, config=CFG)
    assert m["field"]["utm_crs"] == crs
    assert m["vegetation"]["status"] in ("UNAVAILABLE", "NO_DATA", "CLOUDY") or m["vegetation"]["scenes_found"] == 0
    assert m["gamma0_flood_screening"]["status"] == "NOT_ANALYSED" and m["gamma0_flood_screening"]["used_in_evidence"]
    st = m["sigma0_threshold"]
    assert st["status"] == "COMPLETED" and st["used_in_evidence"] is False
    assert st["temporal_comparison"]["status"] == "COMPARED"
    assert m["ml_surface_water"]["status"] == "NOT_RUN" and m["ml_surface_water"]["experimental"] is True
    # sigma0 statistics are field-level: pixel count equals the polygon's pixel count, not the 256x256 chip
    assert st["field_statistics"]["field_pixel_count"] < 256 * 256 / 10
    res = json.loads((tmp_path / st["result_file"]).read_text())
    assert res["acquisition"]["field_boundary_source"] == "request_polygon"
    assert res["acquisition"]["data_provenance"] == "SYNTHETIC"
    assert not any("demo" in w for w in res["warnings"])
    # the evidence file for the agents is the optical/gamma0 one only
    ev = json.loads((tmp_path / m["evidence_file"]).read_text())
    assert "sigma0" not in json.dumps(ev["flood_analysis"]).lower()
    # map paths resolve to real files
    for layer in m["maps"].values():
        assert (tmp_path / layer["png"]).exists()
    assert json.loads((tmp_path / "geospatial_manifest.json").read_text())["job_id"] == "job-1"


def test_field_request_without_earth_engine_still_returns_other_sections(tmp_path, monkeypatch):
    monkeypatch.delenv("AGROPILOT_EE_PROJECT", raising=False)
    s2, s1 = _sources()
    m = analyse_field_request(_request(LUDHIANA, "x1"), "job-2", tmp_path, s2_source=s2, s1_source=s1, config=CFG)
    assert m["sigma0_threshold"]["status"] == "NOT_AVAILABLE"
    assert "Earth Engine" in m["sigma0_threshold"]["reason"]
    assert m["vegetation"] and m["gamma0_flood_screening"]


@pytest.mark.parametrize("req,job", [
    ({"geometry": LUDHIANA}, "j"),
    ({"analysis_period": {"start": "2026-10-01", "end": "2026-11-29"}}, "j"),
    (_request(LUDHIANA, "ok"), "../etc"),
    (_request(LUDHIANA, "bad id/with slash"), "j"),
])
def test_field_request_invalid_input(tmp_path, req, job):
    with pytest.raises(RequestError):
        analyse_field_request(req, job, tmp_path, include_sigma0=False)
