"""Precomputed Sentinel-1 sigma0 results: matching, separation of the three water
methods, optional-source behaviour, map serving, CORS and the Lambda path.

The fixture below is SYNTHETIC test data shaped like geospatial-snehendu's
result.json (result_type geospatial_s1_field_water_analysis). Values are made up.
"""
import base64
import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import main
from database.job_store import store
from services import evidence_service, result_builder
from backend_tests.test_api import VALID, fake_ok

RING = [[79.42, 10.78], [79.4215, 10.78], [79.4215, 10.7813], [79.42, 10.7813], [79.42, 10.78]]
PNG_1PX = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def field_stats(status, water_ha, **extra):
    return {"total_field_area_ha": 2.359, "valid_observed_area_ha": 2.24, "water_area_ha": water_ha,
            "status": status, "scope": "field", **extra}


def s1_doc(ml_status="COMPLETED", ml_accepted=True):
    return {
        "result_type": "geospatial_s1_field_water_analysis", "generated_at": "2026-11-30T01:00:00Z",
        "field_id": "synthetic_field", "status": "COMPLETED",
        "field": {"boundary_file": "field/field_boundary.geojson"},
        "acquisition": {"product_id": "SYNTHETIC-S1-20261121", "acquisition_start": "2026-11-21T00:31:50Z",
                        "platform": "Sentinel-1D", "orbit_pass": "DESCENDING", "backscatter_coefficient": "sigma0",
                        "units": "dB", "data_provenance": "SYNTHETIC"},
        "interpretation_note": "Detected surface water is not confirmed flooding.",
        "water_analysis": {
            "threshold_sigma0_vv": {"method": "threshold_sigma0_vv", "threshold_db": -18.0,
                                    "statistics": field_stats("NO_SURFACE_WATER_DETECTED", 0.0)},
            "ml_segmentation": {
                "status": ml_status, "accepted": ml_accepted, "experimental": True, "label": "EXPERIMENTAL test label",
                "statistics": field_stats("SURFACE_WATER_DETECTED", 0.03, experimental=True),
                "chip_statistics": {"scope": "chip", "chip_predicted_water_area_ha": 107.62},
                "provenance": {"model_name": "test_model", "checkpoint_id": "test@sha256:0", "threshold": 0.5,
                               "within_validated_domain": True},
                "validation": {"errors": [] if ml_accepted else ["model output rejected"]}},
        },
        "temporal_comparison": {"threshold_sigma0_vv": {"direction": "NO_CLEAR_CHANGE"},
                                "ml_segmentation": {"direction": "DECREASE"}},
        "map_layers": {"threshold": {"png": "maps/water_overlay_threshold.png", "bounds": [[10.7, 79.4], [10.8, 79.5]]},
                       "ml": {"png": "maps/water_overlay_ml.png", "bounds": [[10.7, 79.4], [10.8, 79.5]]}},
        "warnings": ["Synthetic fixture warning."],
    }


def write_run(root: Path, name: str, doc: dict, ring=RING) -> Path:
    run = root / name
    (run / "field").mkdir(parents=True)
    (run / "maps").mkdir()
    (run / "result.json").write_text(json.dumps(doc), encoding="utf-8")
    (run / "field" / "field_boundary.geojson").write_text(json.dumps(
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {}}))
    for png in ("water_overlay_threshold.png", "water_overlay_ml.png"):
        (run / "maps" / png).write_bytes(PNG_1PX)
    return run


class S1Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        env = mock.patch.dict(os.environ, {"S1_RESULTS_DIR": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        evidence_service.weather_fetcher = fake_ok
        self.client = TestClient(main.app)

    def analyze(self, ring=RING, period=None, key="geometry"):
        body = copy.deepcopy(VALID)
        body.pop("geometry")
        body[key] = {"type": "Polygon", "coordinates": [ring]}
        if period:
            body["analysis_period"] = {"start": period[0], "end": period[1]}
        r = self.client.post("/api/analyze", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        jid = r.json()["job_id"]
        return (r.json(), self.client.get(f"/api/analyze/{jid}").json(),
                self.client.get(f"/api/results/{jid}").json())

    def stage(self, status, name):
        return next(s for s in status["stages"] if s["stage"] == name)


class TestMatchedField(S1Base):
    def setUp(self):
        super().setUp()
        write_run(self.root, "run_a", s1_doc())

    def test_three_water_sections_stay_separate(self):
        post, status, res = self.analyze(key="field")
        self.assertEqual(post["status"], "COMPLETED")
        water = res["analysis"]["water"]
        self.assertEqual(set(water), {"gamma0_flood_screening", "sigma0_threshold", "ml_surface_water"})
        self.assertTrue(water["gamma0_flood_screening"]["used_in_report"])
        self.assertFalse(water["sigma0_threshold"]["used_in_report"])
        self.assertFalse(water["ml_surface_water"]["used_in_report"])
        self.assertTrue(water["ml_surface_water"]["experimental"])
        self.assertEqual(water["sigma0_threshold"]["status"], "NO_SURFACE_WATER_DETECTED")
        self.assertEqual(water["ml_surface_water"]["status"], "SURFACE_WATER_DETECTED")
        self.assertEqual(water["ml_surface_water"]["statistics"]["water_area_ha"], 0.03)
        self.assertEqual(water["sigma0_threshold"]["acquisition"]["date"], "2026-11-21")
        self.assertEqual(res["data_labels"]["sigma0_threshold"], "SYNTHETIC")   # copied from the file, not assumed
        self.assertEqual(res["data_labels"]["ml_surface_water"], "EXPERIMENTAL")
        self.assertEqual(self.stage(status, "S1_SIGMA0_THRESHOLD")["outcome"], "DONE")

    def test_chip_statistics_never_reach_the_client(self):
        _, _, res = self.analyze()
        text = json.dumps(res)
        self.assertNotIn("chip_statistics", text)
        self.assertNotIn("107.62", text)

    def test_ml_does_not_change_agent_input_or_flood_flag(self):
        _, _, res = self.analyze()
        self.assertEqual(res["evidence"]["flood_analysis"]["status"], "LOW")   # fixture value, untouched
        self.assertNotIn("ml_surface_water", json.dumps(res["evidence"]))
        self.assertNotIn("sigma0", json.dumps(res["evidence"]))
        self.assertEqual(res["analysis"]["water"]["gamma0_flood_screening"]["status"], "LOW")

    def test_vertex_order_does_not_matter(self):
        reversed_ring = list(reversed(RING))
        _, _, res = self.analyze(ring=reversed_ring)
        self.assertTrue(res["analysis"]["water"]["sigma0_threshold"]["available"])

    def test_maps_are_served_as_png(self):
        _, _, res = self.analyze()
        self.assertEqual({m["id"] for m in res["maps"]}, {"sigma0_threshold", "ml_surface_water"})
        for m in res["maps"]:
            r = self.client.get(m["url"])
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers["content-type"], "image/png")
            self.assertEqual(r.content, PNG_1PX)
        self.assertNotIn("map_files", res)                 # internal file index is never returned
        self.assertNotIn(str(self.root), json.dumps(res))  # no server paths leak

    def test_unknown_or_tampered_map_is_404(self):
        _, _, res = self.analyze()
        jid = res["job_id"]
        self.assertEqual(self.client.get(f"/api/results/{jid}/maps/nope").json()["error"]["code"], "MAP_NOT_FOUND")
        job = store.get(jid)
        job["map_files"]["sigma0_threshold"] = "../../etc/passwd"
        store.save(job)
        self.assertEqual(self.client.get(f"/api/results/{jid}/maps/sigma0_threshold").status_code, 404)

    def test_period_containing_acquisition_matches(self):
        _, _, res = self.analyze(period=("2026-11-01", "2026-11-30"))
        self.assertTrue(res["analysis"]["water"]["sigma0_threshold"]["available"])

    def test_period_excluding_acquisition_is_not_available(self):
        _, status, res = self.analyze(period=("2026-09-01", "2026-10-31"))
        s = res["analysis"]["water"]["sigma0_threshold"]
        self.assertEqual(s["status"], "NOT_AVAILABLE")
        self.assertIn("2026-11-21", s["reason"])
        self.assertEqual(self.stage(status, "S1_SIGMA0_THRESHOLD")["outcome"], "UNAVAILABLE")
        self.assertEqual(res["status"], "COMPLETED")

    def test_newest_run_wins(self):
        newer = s1_doc()
        newer["generated_at"] = "2026-11-30T09:00:00Z"
        newer["water_analysis"]["threshold_sigma0_vv"]["threshold_db"] = -17.0
        write_run(self.root, "run_b", newer)
        _, _, res = self.analyze()
        self.assertEqual(res["analysis"]["water"]["sigma0_threshold"]["threshold_db"], -17.0)


class TestOptionalSourceUnavailable(S1Base):
    def assert_not_available(self, res, outcome, status):
        for name in ("sigma0_threshold", "ml_surface_water"):
            sec = res["analysis"]["water"][name]
            self.assertEqual(sec["status"], "NOT_AVAILABLE")
            self.assertIsNone(sec["statistics"])
            self.assertTrue(sec["reason"])
        self.assertEqual(res["maps"], [])
        self.assertEqual(res["status"], "COMPLETED")
        self.assertIsNotNone(res["report"])
        self.assertEqual(self.stage(status, "S1_SIGMA0_THRESHOLD")["outcome"], outcome)

    def test_not_configured(self):
        with mock.patch.dict(os.environ, {"S1_RESULTS_DIR": ""}):
            _, status, res = self.analyze()
        self.assert_not_available(res, "SKIPPED", status)
        self.assertIsNone(res["data_labels"]["sigma0_threshold"])

    def test_folder_missing(self):
        with mock.patch.dict(os.environ, {"S1_RESULTS_DIR": str(self.root / "missing")}):
            _, status, res = self.analyze()
        self.assert_not_available(res, "UNAVAILABLE", status)

    def test_other_field(self):
        write_run(self.root, "run_a", s1_doc())
        _, status, res = self.analyze(ring=VALID["geometry"]["coordinates"][0])
        self.assert_not_available(res, "UNAVAILABLE", status)
        self.assertIn("No Sentinel-1", res["analysis"]["water"]["sigma0_threshold"]["reason"])

    def test_corrupt_result_file_is_skipped(self):
        run = write_run(self.root, "run_a", s1_doc())
        (run / "result.json").write_text("{not json", encoding="utf-8")
        _, status, res = self.analyze()
        self.assert_not_available(res, "UNAVAILABLE", status)

    def test_builder_crash_does_not_fail_the_job(self):
        write_run(self.root, "run_a", s1_doc())
        with mock.patch.object(result_builder, "_sigma0_threshold", side_effect=TypeError("bad file")):
            _, status, res = self.analyze()
        self.assert_not_available(res, "UNAVAILABLE", status)

    def test_rejected_ml_is_hidden_but_threshold_kept(self):
        write_run(self.root, "run_a", s1_doc(ml_status="FAILED", ml_accepted=False))
        _, status, res = self.analyze()
        water = res["analysis"]["water"]
        self.assertTrue(water["sigma0_threshold"]["available"])
        self.assertFalse(water["ml_surface_water"]["available"])
        self.assertIsNone(water["ml_surface_water"]["statistics"])
        self.assertEqual(water["ml_surface_water"]["validation_errors"], ["model output rejected"])
        self.assertEqual([m["id"] for m in res["maps"]], ["sigma0_threshold"])
        self.assertEqual(self.stage(status, "ML_SURFACE_WATER")["outcome"], "UNAVAILABLE")
        self.assertEqual(res["status"], "COMPLETED")


class TestResultConvenienceFields(S1Base):
    def test_report_weather_and_synthetic_label(self):
        _, _, res = self.analyze()
        self.assertEqual(res["status"], res["job_status"])
        self.assertEqual(res["report"], res["agent_results"][res["language"]]["report"])
        self.assertEqual(res["weather"], res["evidence"]["weather"])
        self.assertEqual(res["data_labels"]["vegetation"], "SYNTHETIC")
        self.assertTrue(any("SYNTHETIC" in w for w in res["warnings"]))


class TestDeploymentSurface(S1Base):
    def test_health_reports_config_without_paths(self):
        body = self.client.get("/api/health").json()
        self.assertEqual(body["config"]["s1_sigma0_results"], "enabled")
        self.assertEqual(body["config"]["job_mode"], "sync")
        self.assertNotIn(str(self.root), json.dumps(body))

    def test_cors_preflight_allowed_origin(self):
        r = self.client.options("/api/analyze", headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["access-control-allow-origin"], "http://localhost:5173")

    def test_cors_other_origin_not_allowed(self):
        r = self.client.get("/api/health", headers={"Origin": "https://evil.example"})
        self.assertNotIn("access-control-allow-origin", r.headers)

    def test_map_through_lambda_handler_is_base64_png(self):
        write_run(self.root, "run_a", s1_doc())
        _, _, res = self.analyze()
        from handler import handler
        from backend_tests.test_store_and_handler import TestHandler
        event = TestHandler._event(None, "GET", res["maps"][0]["url"])
        resp = handler(event, None)
        self.assertEqual(resp["statusCode"], 200)
        self.assertTrue(resp["isBase64Encoded"])
        self.assertEqual(base64.b64decode(resp["body"]), PNG_1PX)


if __name__ == "__main__":
    unittest.main()
