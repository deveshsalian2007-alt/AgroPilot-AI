"""Arbitrary farm polygons: live engine integration, async jobs, claims, worker, farm metadata.

The live engine is replaced by a TEST DOUBLE package 'agropilot_geo' written to a temp folder.
It mimics the interface Snehendu confirmed on 2026-11-30:
  analyse_field(geometry, start, end, job_id, crop, language, output_dir) -> obj(evidence, details, output_dir)
  details.maps = {layer: {png, bounds, legend, date|from_date/to_date}}; RequestError for bad input.
Its numbers are made up and only exercise the plumbing.
"""
import base64
import copy
import json
import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import main
from database.job_store import DynamoDBJobStore, InMemoryJobStore, store
from models import requests as req_models
from services import agent_service, dispatcher, evidence_service, geospatial_service, job_service
from backend_tests.test_api import VALID, fake_ok

TODAY = date(2026, 11, 30)
PNG_1PX = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
# An arbitrary farm (not the demo field): ~3 ha near Thanjavur.
FARM_RING = [[79.1300, 10.7800], [79.1320, 10.7800], [79.1320, 10.7813], [79.1300, 10.7813], [79.1300, 10.7800]]

FAKE_ENGINE = textwrap.dedent('''
    """TEST DOUBLE of geospatial-snehendu/agropilot_geo (interface only; numbers are made up)."""
''')
FAKE_ERRORS = textwrap.dedent('''
    class GeoEngineError(Exception): pass
    class RequestError(GeoEngineError, ValueError): pass
    class GeometryError(RequestError): pass
''')
FAKE_ENGINE_MODULE = textwrap.dedent('''
    import base64, os
    from dataclasses import dataclass
    from pathlib import Path
    from .errors import RequestError, GeometryError
    CALLS = []
    PNG = base64.b64decode("%s")

    @dataclass
    class GeoAnalysisResult:
        evidence: dict
        details: dict
        output_dir: str = None

    def analyse_field(geometry, start, end, job_id, crop="paddy", language="en", output_dir=None,
                      include_flood=True, **_):
        CALLS.append(dict(geometry=geometry, start=start, end=end, job_id=job_id, crop=crop,
                          language=language, output_dir=output_dir))
        scenario = os.environ.get("FAKE_ENGINE_SCENARIO", "ok")
        if scenario == "reject":
            raise GeometryError("Field polygon is too small for analysis (0.01 ha).")
        if scenario == "crash":
            raise RuntimeError("internal contract self-check failed at C:/engine/secret.py")
        no_img = scenario == "no_imagery"
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        maps = {}
        if not no_img:
            for name in ("ndvi_latest", "ndvi_change", "surface_water"):
                (out / (name + ".png")).write_bytes(PNG)
            b = [[10.78, 79.13], [10.7813, 79.132]]
            maps = {"ndvi_latest": {"png": "ndvi_latest.png", "bounds": b, "date": "2026-11-20", "legend": {}},
                    "ndvi_change": {"png": "ndvi_change.png", "bounds": b, "from_date": "2026-10-01",
                                    "to_date": "2026-11-20", "legend": {}},
                    "surface_water": {"png": "surface_water.png", "bounds": b, "date": "2026-11-18", "legend": {}}}
        evidence = {
            "job_id": job_id, "crop": crop, "language": language,
            "imagery_quality": {"status": "UNAVAILABLE" if no_img else "USABLE",
                                "valid_pixel_percent": None if no_img else 91.0,
                                "limitations": ["No usable Sentinel-2 scenes."] if no_img else []},
            "ndvi": {"observations": [] if no_img else [
                         {"date": "2026-10-01", "mean": 0.55, "median": 0.56, "source_id": "S2B_MSIL2A_20261001_T44PLV"},
                         {"date": "2026-11-20", "mean": 0.66, "median": 0.67, "source_id": "S2A_MSIL2A_20261120_T44PLV"}],
                     "change": {"absolute": None if no_img else 0.11, "percent": None if no_img else 19.6,
                                "method": "median_diff"}},
            "flood_analysis": {"status": "NOT_ANALYSED" if no_img else "LOW", "indicator": None if no_img else 0.02,
                               "method": "s1_rtc_gamma0_vv_change", "limitations": []},
            "weather": {"status": "UNAVAILABLE", "provider": None, "rainfall_mm": None},
            "provenance": {"generated_at": "2026-11-30T00:00:00Z", "processing_version": "0.1.0",
                           "sources": [] if no_img else ["S2B_MSIL2A_20261001_T44PLV", "S2A_MSIL2A_20261120_T44PLV"]},
            "field_location": {"latitude": 10.78, "longitude": 79.131},
            "date_range": {"start": str(start), "end": str(end)},
        }
        details = {"processing_version": "0.1.0", "runtime_seconds": 1.0,
                   "field": {"area_ha": 3.0}, "period": {"start": str(start), "end": str(end)},
                   "sentinel2": {"scenes_found": 0 if no_img else 5, "scenes_usable": 0 if no_img else 2,
                                 "catalogue_error": None, "timeline": [], "scenes": [{"big": "x" * 10}]},
                   "vegetation": {}, "api_summary": {"vegetation_status": None if no_img else "STABLE",
                                                     "observation_dates": [] if no_img else ["2026-10-01", "2026-11-20"]},
                   "flood": {"affected_area_percent": None if no_img else 2.0, "affected_area_ha": None if no_img else 0.06,
                             "target_scene": None if no_img else {"date": "2026-11-18"}, "error": None},
                   "maps": maps}
        return GeoAnalysisResult(evidence=evidence, details=details, output_dir=str(out))
''') % base64.b64encode(PNG_1PX).decode()


class RecordingDispatcher:
    def __init__(self):
        self.queued = []

    def enqueue(self, job_id):
        self.queued.append(job_id)


class DynamicBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        pkg = self.tmp / "engine_src" / "agropilot_geo"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(FAKE_ENGINE)
        (pkg / "errors.py").write_text(FAKE_ERRORS)
        (pkg / "engine.py").write_text(FAKE_ENGINE_MODULE)
        env = mock.patch.dict(os.environ, {"GEOSPATIAL_MODE": "live", "GEOSPATIAL_ENGINE_PATH": str(pkg.parent),
                                           "ARTIFACTS_DIR": str(self.tmp / "artifacts"), "S1_RESULTS_DIR": "",
                                           "JOB_MODE": "sync"})
        env.start()
        self.addCleanup(env.stop)
        today = mock.patch.object(req_models, "utc_today", return_value=TODAY)
        today.start()
        self.addCleanup(today.stop)
        self.addCleanup(self._unload_engine)
        self._unload_engine()
        evidence_service.weather_fetcher = fake_ok
        self.client = TestClient(main.app)

    def _unload_engine(self):
        geospatial_service._engine_cache.clear()
        for name in [m for m in sys.modules if m == "agropilot_geo" or m.startswith("agropilot_geo.")]:
            del sys.modules[name]
        sys.path[:] = [p for p in sys.path if not p.startswith(str(self.tmp))]

    def engine_calls(self):
        return sys.modules["agropilot_geo.engine"].CALLS

    def body(self, **extra):
        b = copy.deepcopy(VALID)
        b["geometry"] = {"type": "Polygon", "coordinates": [FARM_RING]}
        b["language"] = "en"
        b.update(extra)
        return b

    def run_job(self, **extra):
        r = self.client.post("/api/analyze", json=self.body(**extra))
        self.assertIn(r.status_code, (200, 202), r.text)
        jid = r.json()["job_id"]
        return r, self.client.get(f"/api/analyze/{jid}").json(), self.client.get(f"/api/results/{jid}")


class TestLiveEngineArbitraryField(DynamicBase):
    def test_arbitrary_polygon_full_result(self):
        r, status, res = self.run_job(analysis_period={"start": "2026-09-01", "end": "2026-11-30"})
        res = res.json()
        self.assertEqual(r.json()["status"], "COMPLETED")
        call = self.engine_calls()[-1]
        self.assertEqual((call["start"], call["end"]), ("2026-09-01", "2026-11-30"))
        self.assertEqual(call["geometry"]["coordinates"], [FARM_RING])
        self.assertIn("attempt-1", call["output_dir"])
        veg = res["analysis"]["vegetation"]
        self.assertEqual(veg["data_provenance"], "REAL")
        self.assertEqual((veg["scenes_found"], veg["scenes_usable"], veg["vegetation_status"]), (5, 2, "STABLE"))
        self.assertEqual(veg["map_ids"], ["ndvi_latest", "ndvi_change"])
        gamma0 = res["analysis"]["water"]["gamma0_flood_screening"]
        self.assertEqual((gamma0["status"], gamma0["map_id"], gamma0["affected_area_ha"]), ("LOW", "gamma0_surface_water", 0.06))
        self.assertEqual(res["period"], {"start": "2026-09-01", "end": "2026-11-30", "source": "REQUEST"})
        self.assertGreater(res["field"]["area_ha"], 2)

    def test_maps_are_served_and_ids_stable(self):
        _, _, res = self.run_job()
        res = res.json()
        self.assertEqual([m["id"] for m in res["maps"]], ["ndvi_latest", "ndvi_change", "gamma0_surface_water"])
        for m in res["maps"]:
            got = self.client.get(m["url"])
            self.assertEqual((got.status_code, got.headers["content-type"], got.content), (200, "image/png", PNG_1PX))
        self.assertNotIn(str(self.tmp), json.dumps(res))   # no server paths leak

    def test_sigma0_and_ml_unavailable_for_new_field_but_job_completes(self):
        _, status, res = self.run_job()
        water = res.json()["analysis"]["water"]
        for name in ("sigma0_threshold", "ml_surface_water"):
            self.assertEqual(water[name]["status"], "NOT_AVAILABLE")
            self.assertFalse(water[name]["used_in_report"])
        self.assertTrue(water["ml_surface_water"]["experimental"])
        self.assertEqual(res.json()["status"], "COMPLETED")
        stages = {s["stage"]: s["outcome"] for s in status["stages"]}
        self.assertEqual(stages, {"GEOSPATIAL_ANALYSIS": "DONE", "WEATHER": "DONE", "S1_SIGMA0_THRESHOLD": "SKIPPED",
                                  "ML_SURFACE_WATER": "SKIPPED", "REPORT": "DONE"})

    def test_default_period_is_last_90_days(self):
        _, _, res = self.run_job()
        self.assertEqual(res.json()["period"], {"start": str(TODAY - timedelta(days=90)), "end": str(TODAY),
                                                "source": "DEFAULT"})
        self.assertEqual(self.engine_calls()[-1]["start"], str(TODAY - timedelta(days=90)))

    def test_agent_receives_only_contract_keys(self):
        seen = []
        real = agent_service.run_agent_pipeline

        def spy(payload, **kw):
            seen.append(set(payload))
            return real(payload, **kw)

        with mock.patch.object(agent_service, "run_agent_pipeline", spy):
            _, _, res = self.run_job()
        for keys in seen:
            self.assertEqual(keys, set(agent_service.AGENT_KEYS) | {"language"})
        self.assertIn("field_location", res.json()["evidence"])   # kept in the stored evidence

    def test_real_evidence_keeps_agent_confidence(self):
        _, _, res = self.run_job()
        en = res.json()["agent_results"]["en"]
        self.assertNotIn("confidence_adjustment", en)
        self.assertEqual(res.json()["data_labels"]["vegetation"], "REAL")

    def test_no_imagery_is_partial_not_failed(self):
        with mock.patch.dict(os.environ, {"FAKE_ENGINE_SCENARIO": "no_imagery"}):
            r, status, res = self.run_job()
        self.assertEqual(r.json()["status"], "PARTIAL")
        geo = next(s for s in status["stages"] if s["stage"] == "GEOSPATIAL_ANALYSIS")
        self.assertEqual(geo["outcome"], "UNAVAILABLE")
        self.assertIn("No usable", geo["reason"])
        self.assertEqual(res.json()["maps"], [])
        self.assertIsNotNone(res.json()["report"])
        self.assertIsNone(res.json()["analysis"]["vegetation"]["vegetation_status"])   # null, not 0

    def test_engine_rejects_input(self):
        with mock.patch.dict(os.environ, {"FAKE_ENGINE_SCENARIO": "reject"}):
            r, status, res = self.run_job()
        self.assertEqual(r.json()["status"], "FAILED")
        err = res.json()["error"]
        self.assertEqual(err["code"], "GEOSPATIAL_INPUT_REJECTED")
        self.assertIn("too small", err["message"])
        self.assertEqual(status["stage"], "FAILED")
        self.assertEqual({s["outcome"] for s in status["stages"] if s["stage"] != "GEOSPATIAL_ANALYSIS"}, {"SKIPPED"})
        self.assertIsNone(res.json()["agent_results"])

    def test_engine_crash_does_not_leak(self):
        with mock.patch.dict(os.environ, {"FAKE_ENGINE_SCENARIO": "crash"}):
            r, _, res = self.run_job()
        self.assertEqual(res.json()["error"]["code"], "GEOSPATIAL_FAILED")
        self.assertNotIn("secret", res.text)

    def test_details_trimmed_for_storage(self):
        _, _, res = self.run_job()
        job = store.get(res.json()["job_id"])
        self.assertNotIn("x" * 10, json.dumps(job))   # per-scene metadata (details.sentinel2.scenes) dropped


class TestFarmMetadata(DynamicBase):
    def test_farm_metadata_echoed(self):
        farm = {"name": "North plot", "district": "Thiruvarur", "sowing_date": "2026-08-20",
                "irrigation": "canal", "declared_area_ha": 2.4}
        _, _, res = self.run_job(farm=farm)
        self.assertEqual(res.json()["field"]["farm"], farm)
        self.assertNotIn("North plot", json.dumps(self.engine_calls()[-1]))   # metadata never reaches the engine

    def test_invalid_farm_metadata_is_422(self):
        for farm, expected in [({"irrigation": "sprinkler"}, "irrigation"),
                               ({"sowing_date": "2026-12-25"}, "in the future"),
                               ({"sowing_date": "20/08/2026"}, "YYYY-MM-DD"),
                               ({"declared_area_ha": -1}, "declared_area_ha"),
                               ({"owner_phone": "999"}, "owner_phone")]:
            with self.subTest(farm=farm):
                r = self.client.post("/api/analyze", json=self.body(farm=farm))
                self.assertEqual(r.status_code, 422, r.text)
                self.assertTrue(any(expected in d for d in r.json()["error"]["details"]), r.json())


class TestAsyncJobs(DynamicBase):
    def setUp(self):
        super().setUp()
        self.disp = RecordingDispatcher()
        dispatcher.set(self.disp)
        self.addCleanup(dispatcher.set, None)
        env = mock.patch.dict(os.environ, {"JOB_MODE": "async"})
        env.start()
        self.addCleanup(env.stop)

    def test_post_returns_202_and_job_runs_later(self):
        r = self.client.post("/api/analyze", json=self.body())
        self.assertEqual(r.status_code, 202)
        body = r.json()
        jid = body["job_id"]
        self.assertEqual((body["status"], body["status_url"], body["results_url"]),
                         ("QUEUED", f"/api/analyze/{jid}", f"/api/results/{jid}"))
        self.assertEqual(self.disp.queued, [jid])
        st = self.client.get(f"/api/analyze/{jid}").json()
        self.assertEqual((st["status"], st["stage"]), ("QUEUED", "QUEUED"))
        self.assertEqual({s["outcome"] for s in st["stages"]}, {"PENDING"})
        self.assertEqual(self.client.get(f"/api/results/{jid}").status_code, 409)

        done = job_service.process_job(jid, owner="worker-a")
        self.assertEqual(done["status"], "COMPLETED")
        self.assertEqual(self.client.get(f"/api/results/{jid}").json()["status"], "COMPLETED")

    def test_duplicate_delivery_does_no_work(self):
        jid = self.client.post("/api/analyze", json=self.body()).json()["job_id"]
        job_service.process_job(jid, owner="worker-a")
        calls = len(self.engine_calls())
        self.assertIsNone(job_service.process_job(jid, owner="worker-b"))
        self.assertEqual(len(self.engine_calls()), calls)

    def test_live_lease_blocks_second_worker_expired_lease_reclaims(self):
        jid = self.client.post("/api/analyze", json=self.body()).json()["job_id"]
        claimed = store.claim(jid, "worker-a", lease_s=600)          # worker-a is running it
        self.assertEqual(claimed["attempt"], 1)
        self.assertIsNone(job_service.process_job(jid, owner="worker-b"))
        expired = store.get(jid)
        expired["lease_expires_at"] = 0                                # worker-a crashed, lease expired
        store.save(expired)
        done = job_service.process_job(jid, owner="worker-b")
        self.assertEqual((done["status"], done["attempt"]), ("COMPLETED", 2))
        self.assertIn("attempt-2", self.engine_calls()[-1]["output_dir"])

    def test_progress_is_saved_per_stage(self):
        jid = self.client.post("/api/analyze", json=self.body()).json()["job_id"]
        snapshots = []
        real_save = store.save
        with mock.patch.object(store, "save", side_effect=lambda j: (snapshots.append(j["stage"]), real_save(j))):
            job_service.process_job(jid, owner="w")
        self.assertIn("GEOSPATIAL_ANALYSIS", snapshots)
        self.assertIn("REPORT", snapshots)
        self.assertEqual(snapshots[-1], "DONE")

    def test_post_says_queued_even_if_worker_is_instant(self):
        class InstantDispatcher:   # worst case: the job finishes before the HTTP response is built
            def enqueue(self, job_id):
                job_service.process_job(job_id, owner="instant")
        dispatcher.set(InstantDispatcher())
        r = self.client.post("/api/analyze", json=self.body())
        self.assertEqual((r.status_code, r.json()["status"]), (202, "QUEUED"))
        self.assertEqual(self.client.get(f"/api/analyze/{r.json()['job_id']}").json()["status"], "COMPLETED")

    def test_unimplemented_sqs_dispatcher_is_503(self):
        dispatcher.set(None)
        with mock.patch.dict(os.environ, {"JOB_DISPATCHER": "sqs"}):
            r = self.client.post("/api/analyze", json=self.body())
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"]["code"], "QUEUE_UNAVAILABLE")


class TestWorkerHandler(DynamicBase):
    def setUp(self):
        super().setUp()
        dispatcher.set(RecordingDispatcher())
        self.addCleanup(dispatcher.set, None)
        env = mock.patch.dict(os.environ, {"JOB_MODE": "async"})
        env.start()
        self.addCleanup(env.stop)

    def sqs(self, *bodies):
        return {"Records": [{"messageId": f"m{i}", "body": b} for i, b in enumerate(bodies)]}

    def test_processes_records_and_ignores_duplicates_and_garbage(self):
        from handler import worker_handler
        jid = self.client.post("/api/analyze", json=self.body()).json()["job_id"]
        msg = json.dumps({"job_id": jid})
        out = worker_handler(self.sqs(msg, msg, "not json"), None)
        self.assertEqual(out, {"batchItemFailures": []})
        self.assertEqual(store.get(jid)["status"], "COMPLETED")
        self.assertEqual(len([c for c in self.engine_calls() if c["job_id"] == jid]), 1)

    def test_storage_failure_is_retried(self):
        from handler import worker_handler
        jid = self.client.post("/api/analyze", json=self.body()).json()["job_id"]
        with mock.patch.object(store, "claim", side_effect=RuntimeError("dynamodb down")):
            out = worker_handler(self.sqs(json.dumps({"job_id": jid})), None)
        self.assertEqual(out, {"batchItemFailures": [{"itemIdentifier": "m0"}]})


class ConditionalCheckFailedException(Exception):
    pass


class ConditionalFakeTable:
    """Evaluates exactly the two conditions DynamoDBJobStore uses."""

    def __init__(self):
        self.items = {}

    def put_item(self, Item, ConditionExpression=None, ExpressionAttributeNames=None, ExpressionAttributeValues=None):
        current = self.items.get(Item["job_id"])
        if ConditionExpression == "attribute_not_exists(job_id)":
            if current is not None:
                raise ConditionalCheckFailedException()
        elif ConditionExpression is not None:
            self.assertion = ConditionExpression
            assert ConditionExpression == "#s = :prev_status AND lease_expires_at = :prev_lease"
            assert ExpressionAttributeNames == {"#s": "status"}
            if (current is None or current["status"] != ExpressionAttributeValues[":prev_status"]
                    or current["lease_expires_at"] != ExpressionAttributeValues[":prev_lease"]):
                raise ConditionalCheckFailedException()
        for k, v in Item.items():
            assert not isinstance(v, float), k
        self.items[Item["job_id"]] = dict(Item)

    def get_item(self, Key):
        item = self.items.get(Key["job_id"])
        return {"Item": dict(item)} if item else {}


class TestStores(unittest.TestCase):
    def job(self):
        return {"job_id": "job-x", "status": "QUEUED", "created_at": "2026-11-30T00:00:00Z", "evidence": {"v": 0.5}}

    def test_both_stores_create_once_and_claim_once(self):
        for s in (InMemoryJobStore(), DynamoDBJobStore(table=ConditionalFakeTable())):
            with self.subTest(store=type(s).__name__):
                self.assertTrue(s.create(self.job()))
                self.assertFalse(s.create(self.job()))
                first = s.claim("job-x", "a", 600)
                self.assertEqual((first["status"], first["lease_owner"], first["attempt"]), ("PROCESSING", "a", 1))
                self.assertIsNone(s.claim("job-x", "b", 600))          # lease still valid
                self.assertIsNone(s.claim("missing", "b", 600))

    def test_dynamodb_claim_race_loses_cleanly(self):
        table = ConditionalFakeTable()
        s = DynamoDBJobStore(table=table)
        s.create(self.job())
        stale_read = s.get("job-x")
        s.claim("job-x", "a", 600)                                     # someone else won meanwhile
        with mock.patch.object(s, "get", return_value=stale_read):
            self.assertIsNone(s.claim("job-x", "b", 600))
        self.assertEqual(s.get("job-x")["lease_owner"], "a")

    def test_dynamodb_rejects_oversized_items(self):
        s = DynamoDBJobStore(table=ConditionalFakeTable())
        big = self.job()
        big["evidence"] = {"blob": "x" * 400_000}
        with self.assertRaises(ValueError):
            s.save(big)


if __name__ == "__main__":
    unittest.main()
