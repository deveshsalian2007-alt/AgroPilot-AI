"""API tests for request aliases, failed agent results and error/missing cases.

No internet: weather is always replaced by a fake fetcher.
"""
import copy
import os
import sys
import types
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import main
from database import job_store
from database.job_store import store
from services import evidence_service
from backend_tests.test_api import VALID, fake_ok


class _Base(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        evidence_service.weather_fetcher = fake_ok

    def analyze(self, body):
        return self.client.post("/api/analyze", json=body)

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        body = response.json()
        self.assertEqual(set(body), {"error"})
        self.assertEqual(set(body["error"]), {"code", "message", "details"})
        self.assertEqual(body["error"]["code"], code)
        return body["error"]


class TestRequestAliases(_Base):
    def test_contract_style_field_and_date_range(self):
        body = copy.deepcopy(VALID)
        body["field"] = body.pop("geometry")
        body["date_range"] = {"start": "2026-10-01", "end": "2026-11-01"}
        r = self.analyze(body)
        self.assertEqual(r.status_code, 200, r.text)
        job = store.get(r.json()["job_id"])
        # stored under the canonical names, exactly as for blueprint-style requests
        self.assertEqual(job["geometry"], VALID["geometry"])
        self.assertEqual(job["analysis_period"], {"start": "2026-10-01", "end": "2026-11-01"})

    def test_blueprint_style_still_works(self):
        body = copy.deepcopy(VALID)
        body["analysis_period"] = {"start": "2026-10-01", "end": "2026-11-01"}
        r = self.analyze(body)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(store.get(r.json()["job_id"])["analysis_period"]["end"], "2026-11-01")

    def test_both_geometry_and_field_rejected(self):
        body = copy.deepcopy(VALID)
        body["field"] = copy.deepcopy(body["geometry"])
        err = self.assert_error(self.analyze(body), 422, "INVALID_REQUEST")
        self.assertTrue(any("either 'geometry' or 'field'" in d for d in err["details"]))

    def test_both_period_names_rejected(self):
        body = copy.deepcopy(VALID)
        body["analysis_period"] = body["date_range"] = {"start": "2026-10-01", "end": "2026-11-01"}
        self.assert_error(self.analyze(body), 422, "INVALID_REQUEST")

    def test_bad_date_rejected_under_alias(self):
        body = copy.deepcopy(VALID)
        body["date_range"] = {"start": "2026-11-20", "end": "2026-06-01"}
        self.assert_error(self.analyze(body), 422, "INVALID_REQUEST")

    def test_alias_geometry_still_runs_polygon_checks(self):
        body = copy.deepcopy(VALID)
        body["field"] = body.pop("geometry")
        body["field"]["coordinates"][0][-1] = [79.50, 12.50]
        self.assert_error(self.analyze(body), 422, "INVALID_POLYGON")


class TestRequestValidation(_Base):
    def test_missing_geometry(self):
        body = copy.deepcopy(VALID); del body["geometry"]
        err = self.assert_error(self.analyze(body), 422, "INVALID_REQUEST")
        self.assertTrue(any("geometry" in d for d in err["details"]))

    def test_missing_field_id(self):
        body = copy.deepcopy(VALID); del body["field_id"]
        self.assert_error(self.analyze(body), 422, "INVALID_REQUEST")

    def test_unsafe_field_id(self):
        body = copy.deepcopy(VALID); body["field_id"] = "../etc/passwd"
        self.assert_error(self.analyze(body), 422, "INVALID_REQUEST")

    def test_unsupported_language(self):
        body = copy.deepcopy(VALID); body["language"] = "hi"
        self.assert_error(self.analyze(body), 422, "INVALID_REQUEST")

    def test_language_defaults_to_en(self):
        body = copy.deepcopy(VALID); del body["language"]
        job_id = self.analyze(body).json()["job_id"]
        self.assertEqual(self.client.get(f"/api/results/{job_id}").json()["language"], "en")

    def test_non_polygon_geometry(self):
        body = copy.deepcopy(VALID)
        body["geometry"] = {"type": "Point", "coordinates": [79.13, 12.91]}
        self.assert_error(self.analyze(body), 422, "INVALID_REQUEST")

    def test_body_not_json(self):
        r = self.client.post("/api/analyze", content=b"not json", headers={"Content-Type": "application/json"})
        self.assert_error(r, 422, "INVALID_REQUEST")

    def test_tiny_field_rejected_before_job_created(self):
        body = copy.deepcopy(VALID)
        body["geometry"]["coordinates"] = [[[79.42, 10.78], [79.4201, 10.78], [79.4201, 10.7801],
                                            [79.42, 10.7801], [79.42, 10.78]]]
        with mock.patch.object(store, "save") as save:
            err = self.assert_error(self.analyze(body), 422, "INVALID_POLYGON")
        save.assert_not_called()
        self.assertIn("too small", err["details"][0])

    def test_self_intersecting_field_rejected(self):
        body = copy.deepcopy(VALID)
        body["geometry"]["coordinates"] = [[[79.13, 12.91], [79.14, 12.92], [79.14, 12.91],
                                            [79.13, 12.92], [79.13, 12.91]]]
        err = self.assert_error(self.analyze(body), 422, "INVALID_POLYGON")
        self.assertIn("crosses or touches itself", err["details"][0])


class TestFailedAndMissingJobs(_Base):
    def test_agent_rejects_invalid_evidence(self):
        bad = evidence_service._geospatial_part("x", "paddy")
        bad["ndvi"]["observations"][0]["mean"] = 1.7   # out of NDVI range [-1, 1]
        with mock.patch.object(evidence_service, "_geospatial_part", return_value=bad):
            r = self.analyze(VALID)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "FAILED")
        res = self.client.get(f"/api/results/{r.json()['job_id']}").json()
        self.assertEqual(res["job_status"], "FAILED")
        self.assertEqual(res["error"]["code"], "INVALID_EVIDENCE_PAYLOAD")
        self.assertTrue(any("mean" in d for d in res["error"]["details"]))
        self.assertEqual(res["agent_results"]["ta"]["status"], "FAILED")
        self.assertIsNone(res["agent_results"]["ta"]["report"])
        self.assertIsNotNone(res["completed_at"])

    def test_production_mode_refuses_synthetic_fixture(self):
        with mock.patch.dict(os.environ, {"AGROPILOT_PRODUCTION_MODE": "true"}):
            job_id = self.analyze(VALID).json()["job_id"]
        res = self.client.get(f"/api/results/{job_id}").json()
        self.assertEqual(res["job_status"], "FAILED")
        self.assertEqual(res["error"]["code"], "INVALID_EVIDENCE_PAYLOAD")
        self.assertTrue(any("Synthetic" in d for d in res["error"]["details"]))

    def test_live_mode_without_engine_fails_safely(self):
        # agropilot_geo is not installed in the API test environment: the job must FAIL with a
        # specific code, and must NOT fall back to synthetic fixture data.
        from services import geospatial_service
        geospatial_service._engine_cache.clear()
        with mock.patch.dict(os.environ, {"GEOSPATIAL_MODE": "live", "GEOSPATIAL_ENGINE_PATH": ""}):
            job_id = self.analyze(VALID).json()["job_id"]
        res = self.client.get(f"/api/results/{job_id}").json()
        self.assertEqual(res["job_status"], "FAILED")
        self.assertEqual(res["error"]["code"], "GEOSPATIAL_ENGINE_UNAVAILABLE")
        self.assertIsNone(res["evidence"])
        self.assertIsNone(res["agent_results"])

    def test_crash_does_not_leak_internals(self):
        boom = RuntimeError("C:/secret/path token=abc123")
        with mock.patch.object(evidence_service, "build_evidence", side_effect=boom):
            job_id = self.analyze(VALID).json()["job_id"]
        r = self.client.get(f"/api/results/{job_id}")
        self.assertNotIn("abc123", r.text)
        self.assertNotIn("secret", r.text)
        self.assertEqual(r.json()["error"]["code"], "INTERNAL_ERROR")

    def test_status_unknown_job_404(self):
        self.assert_error(self.client.get("/api/analyze/job-00000000-deadbeef"), 404, "JOB_NOT_FOUND")

    def test_results_of_processing_job_409(self):
        store.save({"job_id": "job-test-processing", "status": "PROCESSING"})
        s = self.client.get("/api/analyze/job-test-processing").json()
        self.assertEqual({k: s[k] for k in ("job_id", "status")},
                         {"job_id": "job-test-processing", "status": "PROCESSING"})
        self.assert_error(self.client.get("/api/results/job-test-processing"), 409, "JOB_NOT_READY")

    def test_unexpected_server_error_uses_contract_shape(self):
        client = TestClient(main.app, raise_server_exceptions=False)
        with mock.patch.object(store, "save", side_effect=RuntimeError("db down")):
            r = client.post("/api/analyze", json=VALID)
        err = self.assert_error(r, 500, "INTERNAL_ERROR")
        self.assertNotIn("db down", r.text)
        self.assertEqual(err["details"], [])

    def test_unknown_route_404(self):
        self.assertEqual(self.client.get("/api/nope").status_code, 404)


class TestCreateStore(unittest.TestCase):
    def test_memory_is_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STORAGE_BACKEND", None)
            self.assertIsInstance(job_store.create_store(), job_store.InMemoryJobStore)

    def test_dynamodb_selected_by_env(self):
        tables = []
        fake_boto3 = types.SimpleNamespace(
            resource=lambda name: types.SimpleNamespace(Table=lambda t: tables.append((name, t)) or object()))
        with mock.patch.dict(sys.modules, {"boto3": fake_boto3}), \
                mock.patch.dict(os.environ, {"STORAGE_BACKEND": "DynamoDB", "JOBS_TABLE": "jobs-test"}):
            self.assertIsInstance(job_store.create_store(), job_store.DynamoDBJobStore)
        self.assertEqual(tables, [("dynamodb", "jobs-test")])


if __name__ == "__main__":
    unittest.main()
