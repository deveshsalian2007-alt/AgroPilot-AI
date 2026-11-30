"""Weather must be fetched exactly once per job and reused for both reports.

Covers the evidence shape the geospatial engine emits (it adds 'field_location'
and 'date_range'), which used to trigger the agent's own Open-Meteo fallback once
per language when the backend's fetch returned UNAVAILABLE.
"""
import copy
import unittest
from unittest import mock
from urllib.error import URLError

from models.requests import AnalyzeRequest
from services import evidence_service, job_service   # must come first: puts agents-devesh on sys.path
from backend_tests.test_api import VALID, fake_ok

import orchestrator.pipeline as pipeline  # noqa: E402  (agents-devesh)


def fake_down(url, timeout):
    raise URLError("network down")


class TestWeatherFetchedOnce(unittest.TestCase):
    def setUp(self):
        self.calls = []
        real_backend = evidence_service.fetch_open_meteo_weather
        real_agent = pipeline.fetch_open_meteo_weather

        def backend_counter(**kw):
            self.calls.append("backend")
            return real_backend(**kw)

        def agent_counter(**kw):
            self.calls.append("agent")
            return real_agent(**{**kw, "fetcher": fake_down})   # never touch the internet

        fixture = evidence_service._geospatial_part

        def engine_like(job_id, crop):
            ev = fixture(job_id, crop)
            ev["field_location"] = {"latitude": 12.915, "longitude": 79.135}
            ev["date_range"] = {"start": "2026-09-01", "end": "2026-11-01"}
            return ev

        self.engine_like = engine_like
        self._patches = [mock.patch.object(evidence_service, "fetch_open_meteo_weather", backend_counter),
                         mock.patch.object(pipeline, "fetch_open_meteo_weather", agent_counter)]
        for p in self._patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self._patches])

    def _run(self, fetcher, geospatial=None):
        evidence_service.weather_fetcher = fetcher
        req = AnalyzeRequest(**copy.deepcopy(VALID))
        if geospatial is None:
            return job_service.run_analysis(req)
        with mock.patch.object(evidence_service, "_geospatial_part", geospatial):
            return job_service.run_analysis(req)

    def test_fixture_evidence_weather_ok(self):
        job = self._run(fake_ok)
        self.assertEqual(self.calls, ["backend"])
        self.assertEqual(job["evidence"]["weather"]["status"], "AVAILABLE")

    def test_engine_evidence_weather_ok(self):
        self._run(fake_ok, self.engine_like)
        self.assertEqual(self.calls, ["backend"])

    def test_engine_evidence_weather_down_is_not_refetched(self):
        job = self._run(fake_down, self.engine_like)
        self.assertEqual(self.calls, ["backend"])          # was: backend + agent(en) + agent(ta)
        self.assertEqual(job["status"], "COMPLETED")
        self.assertEqual(job["evidence"]["weather"]["status"], "UNAVAILABLE")
        self.assertIsNone(job["evidence"]["weather"]["rainfall_mm"])
        for lang in ("en", "ta"):   # both reports reuse the same (unavailable) weather
            self.assertEqual(job["agent_results"][lang]["status"], "COMPLETED")
            self.assertNotIn("open-meteo", job["agent_results"][lang]["sources"])

    def test_stored_evidence_keeps_field_location(self):
        job = self._run(fake_ok, self.engine_like)
        self.assertEqual(job["evidence"]["field_location"], {"latitude": 12.915, "longitude": 79.135})


if __name__ == "__main__":
    unittest.main()
