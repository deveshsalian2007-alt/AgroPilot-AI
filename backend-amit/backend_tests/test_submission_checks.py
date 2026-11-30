"""Submission guarantees: exact S1 run, honest confidence, ML kept out of the report."""
import copy
import hashlib
import os
import unittest
from unittest import mock

from services import agent_service, evidence_service
from backend_tests.test_s1_results import RING, S1Base, s1_doc, write_run


def _without_job_ids(agent_results):
    out = copy.deepcopy(agent_results)
    for r in out.values():
        r.pop("job_id", None)
    return out


class TestExactS1Run(S1Base):
    def test_result_names_run_and_checksum(self):
        run = write_run(self.root, "field_demo", s1_doc())
        _, _, res = self.analyze()
        src = res["analysis"]["water"]["sigma0_threshold"]["source"]
        self.assertEqual(src["run"], f"{self.root.name}/field_demo")
        self.assertEqual(src["result_sha256"], hashlib.sha256((run / "result.json").read_bytes()).hexdigest())
        self.assertEqual(res["analysis"]["water"]["ml_surface_water"]["source"], src)
        self.assertFalse(any("runs match this field" in w for w in res["warnings"]))

    def test_pointing_at_one_run_folder_ignores_siblings(self):
        write_run(self.root / "demo_final", "field_demo", s1_doc())
        newer = s1_doc()
        newer["generated_at"] = "2026-12-01T00:00:00Z"            # newer, but outside the chosen folder
        newer["water_analysis"]["threshold_sigma0_vv"]["threshold_db"] = -99.0
        write_run(self.root / "scratch_run", "field_demo", newer)
        with mock.patch.dict(os.environ, {"S1_RESULTS_DIR": str(self.root / "demo_final")}):
            _, _, res = self.analyze()
        sec = res["analysis"]["water"]["sigma0_threshold"]
        self.assertEqual(sec["threshold_db"], -18.0)
        self.assertEqual(sec["source"]["run"], "demo_final/field_demo")

    def test_several_matching_runs_are_never_silent(self):
        write_run(self.root, "run_a", s1_doc())
        newer = s1_doc()
        newer["generated_at"] = "2026-12-01T00:00:00Z"
        write_run(self.root, "run_b", newer)
        _, _, res = self.analyze()
        warning = next(w for w in res["warnings"] if "runs match this field" in w)
        self.assertIn("run_b", warning)       # used
        self.assertIn("run_a", warning)       # named as not used


class TestMlDoesNotReachReport(S1Base):
    def test_agent_output_identical_with_and_without_s1(self):
        write_run(self.root, "run_a", s1_doc())
        _, _, with_s1 = self.analyze()
        with mock.patch.dict(os.environ, {"S1_RESULTS_DIR": ""}):
            _, _, without = self.analyze()
        self.assertTrue(with_s1["analysis"]["water"]["ml_surface_water"]["available"])
        self.assertEqual(_without_job_ids(with_s1["agent_results"]), _without_job_ids(without["agent_results"]))
        self.assertEqual(with_s1["evidence"]["flood_analysis"], without["evidence"]["flood_analysis"])


class TestConfidenceGuard(S1Base):
    def test_synthetic_evidence_never_reports_high_or_medium(self):
        _, _, res = self.analyze()
        for lang in ("en", "ta"):
            r = res["agent_results"][lang]
            with self.subTest(lang=lang):
                self.assertEqual(r["report"]["confidence"], "LOW")
                self.assertNotIn("HIGH", r["report"]["summary"])
                self.assertIn(r["confidence_adjustment"]["agent_confidence"], {"HIGH", "MEDIUM"})
                self.assertEqual(r["confidence_adjustment"]["reported_confidence"], "LOW")
                self.assertIn(agent_service.SYNTHETIC_DATA_NOTICE, r["report"]["limitations"])
        self.assertIn("synthetic", res["agent_results"]["en"]["report"]["summary"])
        self.assertEqual(res["report"]["confidence"], "LOW")       # the convenience copy too
        self.assertEqual(res["status"], "COMPLETED")

    def test_real_looking_evidence_is_left_alone(self):
        fixture = evidence_service._geospatial_part

        def unmarked(job_id, crop):   # same numbers, synthetic markers removed (simulates real evidence)
            ev = fixture(job_id, crop)
            ev["provenance"] = {"generated_at": "2026-11-30T00:00:00Z", "processing_version": "0.1.0",
                                "sources": ["S2A_MSIL2A_20261001", "S2B_MSIL2A_20261015"]}
            for obs in ev["ndvi"]["observations"]:
                obs["source_id"] = obs["source_id"].replace("SYNTHETIC-", "S2_")
            ev["flood_analysis"]["method"] = "s1_vv_threshold"
            ev["flood_analysis"]["limitations"] = []
            return ev

        with mock.patch.object(evidence_service, "_geospatial_part", unmarked):
            _, _, res = self.analyze(ring=RING)
        en = res["agent_results"]["en"]
        self.assertNotIn("confidence_adjustment", en)
        self.assertEqual(en["report"]["confidence"], "HIGH")       # untouched agent output
        self.assertEqual(res["data_labels"]["vegetation"], "REAL")

    def test_low_and_insufficient_are_unchanged(self):
        out = agent_service._cap_synthetic_confidence(
            {"report": {"confidence": "INSUFFICIENT", "summary": "s", "limitations": []},
             "validation_warnings": [agent_service.SYNTHETIC_DATA_NOTICE]}, {"crop": "paddy"}, "en")
        self.assertEqual(out["report"], {"confidence": "INSUFFICIENT", "summary": "s", "limitations": []})
        self.assertNotIn("confidence_adjustment", out)


if __name__ == "__main__":
    unittest.main()
