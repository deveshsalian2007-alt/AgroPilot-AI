"""API tests. They never use the internet: weather is replaced by a fake."""
import copy
import unittest
from urllib.error import URLError

from fastapi.testclient import TestClient

import main
from services import evidence_service

FAKE_WEATHER = {"daily": {
    "time": ["2026-11-20", "2026-11-21"],
    "precipitation_sum": [10.0, 5.0],
    "temperature_2m_mean": [28.0, 30.0],
    "relative_humidity_2m_mean": [80.0, 82.0]}}


def fake_ok(url, timeout):
    return FAKE_WEATHER


def fake_down(url, timeout):
    raise URLError("network down")


VALID = {
    "field_id": "field_001", "crop": "paddy", "language": "ta",
    "geometry": {"type": "Polygon", "coordinates": [[
        [79.13, 12.91], [79.14, 12.91], [79.14, 12.92], [79.13, 12.92], [79.13, 12.91]]]},
}


class TestApi(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        evidence_service.weather_fetcher = fake_ok

    def _analyze(self, body=None):
        return self.client.post("/api/analyze", json=body or VALID)

    def test_health(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_full_flow(self):
        r = self._analyze()
        self.assertEqual(r.status_code, 200)
        job_id = r.json()["job_id"]
        self.assertEqual(r.json()["status"], "COMPLETED")

        s = self.client.get(f"/api/analyze/{job_id}")
        self.assertEqual({k: s.json()[k] for k in ("job_id", "status")}, {"job_id": job_id, "status": "COMPLETED"})
        self.assertEqual(s.json()["stage"], "DONE")   # additive fields for the frontend progress list
        self.assertIn("updated_at", s.json())

        res = self.client.get(f"/api/results/{job_id}").json()
        self.assertEqual(res["job_status"], "COMPLETED")
        self.assertEqual(res["language"], "ta")
        self.assertEqual(res["agent_results"]["en"]["report"]["language"], "en")
        self.assertEqual(res["agent_results"]["ta"]["report"]["language"], "ta")
        self.assertEqual(res["evidence"]["weather"]["status"], "AVAILABLE")
        self.assertEqual(res["evidence"]["weather"]["rainfall_mm"], 15.0)
        self.assertIn("open-meteo", res["agent_results"]["en"]["sources"])
        self.assertNotIn("synthetic-open-meteo", res["agent_results"]["en"]["sources"])
        # synthetic data must be labelled, never silently presented as real
        self.assertIn("Synthetic/test data detected — not real field observations.",
                      res["agent_results"]["en"]["report"]["limitations"])

    def test_weather_down_still_completes_honestly(self):
        evidence_service.weather_fetcher = fake_down
        job_id = self._analyze().json()["job_id"]
        res = self.client.get(f"/api/results/{job_id}").json()
        self.assertEqual(res["job_status"], "COMPLETED")
        self.assertEqual(res["evidence"]["weather"]["status"], "UNAVAILABLE")
        self.assertIsNone(res["evidence"]["weather"]["rainfall_mm"])

    def test_unknown_job_is_404_in_contract_format(self):
        r = self.client.get("/api/results/job-00000000-deadbeef")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"]["code"], "JOB_NOT_FOUND")

    def test_unsupported_crop_rejected(self):
        body = copy.deepcopy(VALID); body["crop"] = "wheat"
        r = self._analyze(body)
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "INVALID_REQUEST")

    def test_unclosed_polygon_rejected(self):
        body = copy.deepcopy(VALID)
        body["geometry"]["coordinates"][0][-1] = [79.50, 12.50]
        r = self._analyze(body)
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "INVALID_POLYGON")

    def test_huge_polygon_rejected(self):
        body = copy.deepcopy(VALID)
        body["geometry"]["coordinates"] = [[[79.0, 12.0], [80.0, 12.0], [80.0, 13.0], [79.0, 13.0], [79.0, 12.0]]]
        r = self._analyze(body)
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "INVALID_POLYGON")

    def test_bad_date_rejected(self):
        body = copy.deepcopy(VALID); body["analysis_period"] = {"start": "2026-11-20", "end": "2026-06-01"}
        self.assertEqual(self._analyze(body).status_code, 422)


if __name__ == "__main__":
    unittest.main()
