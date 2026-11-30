"""Analysis-period validation (P1): mirrors the geospatial engine's _validate_period.

'Today' is pinned with mock so boundary cases do not change as the calendar moves.
"""
import copy
import unittest
from datetime import date
from unittest import mock

from fastapi.testclient import TestClient
from pydantic import ValidationError

import main
from models import requests as req_models
from models.requests import MAX_PERIOD_DAYS, MIN_START_DATE, AnalysisPeriod
from services import evidence_service
from backend_tests.test_api import VALID, fake_ok

TODAY = date(2026, 11, 30)


def pinned_today():
    return mock.patch.object(req_models, "utc_today", return_value=TODAY)


class TestAnalysisPeriodModel(unittest.TestCase):
    def setUp(self):
        p = pinned_today()
        p.start()
        self.addCleanup(p.stop)

    def ok(self, start, end):
        period = AnalysisPeriod(start=start, end=end)
        return period

    def bad(self, start, end):
        with self.assertRaises(ValidationError) as ctx:
            AnalysisPeriod(start=start, end=end)
        return " ".join(str(e["ctx"]["error"]) if "ctx" in e else e["msg"] for e in ctx.exception.errors())

    # --- valid ---------------------------------------------------------------
    def test_typical_period(self):
        p = self.ok("2026-09-01", "2026-11-01")
        self.assertEqual((p.start, p.end), (date(2026, 9, 1), date(2026, 11, 1)))

    def test_single_day_period(self):
        self.ok("2026-10-01", "2026-10-01")

    def test_end_today_is_allowed(self):
        self.ok("2026-11-01", "2026-11-30")

    def test_start_on_first_sentinel2_l2a_day(self):
        self.ok("2017-03-28", "2017-04-30")

    def test_exactly_max_days(self):
        self.ok("2025-10-26", "2026-11-30")   # 400 days
        self.assertEqual((date(2026, 11, 30) - date(2025, 10, 26)).days, MAX_PERIOD_DAYS)

    def test_leap_day(self):
        self.ok("2024-02-29", "2024-03-15")

    # --- invalid -------------------------------------------------------------
    def test_start_after_end(self):
        msg = self.bad("2026-11-20", "2026-06-01")
        self.assertIn("must be on or before the end date", msg)

    def test_start_one_day_before_coverage(self):
        msg = self.bad("2017-03-27", "2017-04-30")
        self.assertIn(str(MIN_START_DATE), msg)
        self.assertIn("Sentinel-2", msg)

    def test_end_tomorrow(self):
        msg = self.bad("2026-11-01", "2026-12-01")
        self.assertIn("in the future", msg)
        self.assertIn("2026-11-30", msg)

    def test_one_day_over_max(self):
        msg = self.bad("2025-10-25", "2026-11-30")   # 401 days
        self.assertIn("401 days", msg)
        self.assertIn(f"maximum is {MAX_PERIOD_DAYS} days", msg)

    def test_several_problems_reported_together(self):
        msg = self.bad("2016-01-01", "2027-01-01")
        self.assertIn("Sentinel-2", msg)
        self.assertIn("in the future", msg)
        self.assertIn("maximum", msg)

    def test_invalid_formats(self):
        for value in ["2026/10/01", "01-10-2026", "20261001", "2026-10-1", " 2026-10-01", "2026-10-01T00:00:00",
                      "", "yesterday"]:
            with self.subTest(value=value):
                self.assertIn("YYYY-MM-DD", self.bad(value, "2026-11-01"))

    def test_non_string_values(self):
        for value in [0, 1700000000, 2026.5, True, None, ["2026-10-01"], {"y": 2026}]:
            with self.subTest(value=value):
                self.assertIn("YYYY-MM-DD", self.bad(value, "2026-11-01"))

    def test_impossible_calendar_dates(self):
        for value in ["2026-02-30", "2025-02-29", "2026-13-01", "2026-00-10"]:
            with self.subTest(value=value):
                self.assertIn("not a real calendar date", self.bad(value, "2026-11-01"))

    def test_missing_start_or_end(self):
        with self.assertRaises(ValidationError):
            AnalysisPeriod(end="2026-11-01")
        with self.assertRaises(ValidationError):
            AnalysisPeriod(start="2026-11-01")

    def test_uses_utc_today_not_a_fixed_date(self):
        with mock.patch.object(req_models, "utc_today", return_value=date(2030, 1, 1)):
            self.ok("2029-06-01", "2029-12-31")


class TestAnalysisPeriodApi(unittest.TestCase):
    """Bad periods are 422 INVALID_REQUEST before any job exists, under either field name."""

    def setUp(self):
        self.client = TestClient(main.app)
        evidence_service.weather_fetcher = fake_ok
        p = pinned_today()
        p.start()
        self.addCleanup(p.stop)

    def post(self, key, start, end):
        body = copy.deepcopy(VALID)
        body[key] = {"start": start, "end": end}
        return self.client.post("/api/analyze", json=body)

    def test_valid_period_both_names(self):
        for key in ("analysis_period", "date_range"):
            with self.subTest(key=key):
                r = self.post(key, "2026-09-01", "2026-11-30")
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["status"], "COMPLETED")

    def test_invalid_periods_are_422_with_clear_detail(self):
        cases = [("2026-11-20", "2026-06-01", "must be on or before"),
                 ("2017-03-27", "2017-05-01", "Sentinel-2"),
                 ("2026-11-01", "2026-12-01", "in the future"),
                 ("2025-10-25", "2026-11-30", "maximum is 400 days"),
                 ("2026/10/01", "2026-11-01", "YYYY-MM-DD"),
                 ("2026-02-30", "2026-11-01", "not a real calendar date")]
        for key in ("analysis_period", "date_range"):
            for start, end, expected in cases:
                with self.subTest(key=key, start=start, end=end):
                    with mock.patch("services.job_service.store.save") as save:
                        r = self.post(key, start, end)
                    self.assertEqual(r.status_code, 422, r.text)
                    err = r.json()["error"]
                    self.assertEqual(err["code"], "INVALID_REQUEST")
                    self.assertTrue(any(expected in d for d in err["details"]), err["details"])
                    self.assertFalse(any("Value error," in d for d in err["details"]), err["details"])
                    save.assert_not_called()   # no job is created for a bad period

    def test_detail_names_the_field(self):
        r = self.post("analysis_period", "2026-11-01", "2026-12-01")
        self.assertTrue(r.json()["error"]["details"][0].startswith("body.analysis_period"),
                        r.json()["error"]["details"])

    def test_period_is_still_optional(self):
        body = copy.deepcopy(VALID)
        body.pop("analysis_period", None)
        self.assertEqual(self.client.post("/api/analyze", json=body).status_code, 200)


if __name__ == "__main__":
    unittest.main()
