"""Submission guarantees: exact S1 run, honest confidence, ML kept out of the report."""
import copy
import json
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


class TestMlReliability(S1Base):
    def test_insufficient_reliability_hides_ml_numbers_and_map(self):
        doc = s1_doc()
        doc["water_analysis"]["ml_segmentation"]["reliability"] = {
            "level": "EXPERIMENTAL", "max_report_confidence": "INSUFFICIENT", "flags": ["FIELD_PARTLY_UNOBSERVED"]}
        write_run(self.root, "run_a", doc)
        _, status, res = self.analyze()
        ml = res["analysis"]["water"]["ml_surface_water"]
        self.assertEqual((ml["status"], ml["available"], ml["statistics"]), ("INSUFFICIENT_RELIABILITY", False, None))
        self.assertIn("INSUFFICIENT", ml["reason"])
        self.assertEqual(ml["reliability"]["flags"], ["FIELD_PARTLY_UNOBSERVED"])
        self.assertNotIn("ml_surface_water", [m["id"] for m in res["maps"]])
        self.assertTrue(res["analysis"]["water"]["sigma0_threshold"]["available"])   # sigma0 unaffected
        self.assertEqual(res["status"], "COMPLETED")

    def test_missing_reliability_defaults_to_experimental_low(self):
        write_run(self.root, "run_a", s1_doc())
        _, _, res = self.analyze()
        rel = res["analysis"]["water"]["ml_surface_water"]["reliability"]
        self.assertEqual((rel["level"], rel["max_report_confidence"], rel["source"]),
                         ("EXPERIMENTAL", "LOW", "backend_default"))

    def test_low_reliability_still_shown_as_experimental(self):
        doc = s1_doc()
        doc["water_analysis"]["ml_segmentation"]["reliability"] = {"max_report_confidence": "LOW", "flags": []}
        write_run(self.root, "run_a", doc)
        _, _, res = self.analyze()
        ml = res["analysis"]["water"]["ml_surface_water"]
        self.assertTrue(ml["available"])
        self.assertTrue(ml["experimental"])
        self.assertEqual(ml["reliability"]["max_report_confidence"], "LOW")


def _field_result(status="COMPLETED", confidence="LOW"):
    return {"status": status, "error": None, "experimental_label": "EXPERIMENTAL field ML (test)",
            "field_statistics": {"water_percent_of_observed_area": 12.5, "predicted_water_area_ha": 0.28},
            "reliability": {"max_report_confidence": confidence, "flags": []},
            "data_provenance": {"class": "SYNTHETIC"}, "model": {"name": "test_model", "checkpoint_id": "t@sha256:0"},
            "threshold": 0.5}


class TestMlFieldResultContract(S1Base):
    """Planned result.json additions (Snehendu + AI/ML agent, 2026-11-30); all optional."""

    def analyze_with(self, **ml_extra):
        doc = s1_doc()
        doc["water_analysis"]["ml_segmentation"].update(ml_extra)
        write_run(self.root, "run_a", doc)
        return self.analyze()

    def test_field_result_preferred_and_cross_check_never_shown(self):
        _, _, res = self.analyze_with(ml_field_result=_field_result(),
                                      cross_check={"centre_pixel_delta": 7, "qa_marker": "XCHK"})
        ml = res["analysis"]["water"]["ml_surface_water"]
        self.assertEqual((ml["result_source"], ml["status"], ml["available"]), ("ml_field_result", "COMPLETED", True))
        self.assertEqual(ml["statistics"]["water_percent_of_observed_area"], 12.5)
        self.assertEqual(ml["model"]["name"], "test_model")
        self.assertTrue(ml["model"]["within_validated_domain"])   # falls back to the chip run's provenance

    def test_field_level_validated_domain_preferred(self):
        fr = _field_result()
        fr["input_validation"] = {"within_validated_domain": False}   # field says no, chip provenance says yes
        _, _, res = self.analyze_with(ml_field_result=fr)
        self.assertIs(res["analysis"]["water"]["ml_surface_water"]["model"]["within_validated_domain"], False)
        self.assertNotIn("XCHK", json.dumps(res))
        self.assertIn("ml_surface_water", [m["id"] for m in res["maps"]])

    def test_field_result_insufficient_is_hidden(self):
        _, _, res = self.analyze_with(ml_field_result=_field_result(confidence="INSUFFICIENT"))
        ml = res["analysis"]["water"]["ml_surface_water"]
        self.assertEqual((ml["status"], ml["statistics"]), ("INSUFFICIENT_RELIABILITY", None))
        self.assertNotIn("ml_surface_water", [m["id"] for m in res["maps"]])

    def test_field_not_covered_has_reason(self):
        _, _, res = self.analyze_with(ml_field_result=_field_result(status="FIELD_NOT_COVERED"))
        ml = res["analysis"]["water"]["ml_surface_water"]
        self.assertEqual((ml["status"], ml["available"]), ("FIELD_NOT_COVERED", False))
        self.assertIn("FIELD_NOT_COVERED", ml["reason"])

    def test_rejected_field_result_never_displayed(self):
        _, _, res = self.analyze_with(ml_field_result_rejected={"reasons": ["grid mismatch"], "secret_marker": "qq_rejected_payload_qq"})
        ml = res["analysis"]["water"]["ml_surface_water"]
        self.assertEqual((ml["status"], ml["statistics"]), ("FIELD_RESULT_REJECTED", None))
        self.assertNotIn("qq_rejected_payload_qq", json.dumps(res))
        self.assertNotIn("ml_surface_water", [m["id"] for m in res["maps"]])

    def test_insufficient_comparison_hidden(self):
        doc = s1_doc()
        doc["temporal_comparison"]["ml_segmentation"]["comparison_max_report_confidence"] = "INSUFFICIENT"
        write_run(self.root, "run_a", doc)
        _, _, res = self.analyze()
        self.assertIsNone(res["analysis"]["water"]["ml_surface_water"]["change_since_previous"])


class TestDemoBoundaryLabel(S1Base):
    def run_with(self, **acq):
        doc = s1_doc()
        doc["acquisition"].update(acq)
        write_run(self.root, "run_a", doc)
        _, _, res = self.analyze()
        return res

    def test_old_results_count_as_unverified_manual_export(self):
        res = self.run_with()                                   # no field_boundary_source (like the real demo)
        for name in ("sigma0_threshold", "ml_surface_water"):
            b = res["analysis"]["water"][name]["boundary"]
            self.assertEqual((b["source"], b["source_recorded"], b["verified"]), ("manual_export", False, False))
            self.assertIn("DEMO", b["label"])
        self.assertTrue(any("UNVERIFIED FIELD BOUNDARY" in w for w in res["warnings"]))

    def test_verified_manual_export_has_no_label(self):
        res = self.run_with(field_boundary_source="manual_export", field_boundary_verified=True)
        self.assertIsNone(res["analysis"]["water"]["sigma0_threshold"]["boundary"]["label"])

    def test_request_polygon_has_no_label(self):
        res = self.run_with(field_boundary_source="request_polygon", retrieval_method="AUTOMATED_API")
        self.assertIsNone(res["analysis"]["water"]["ml_surface_water"]["boundary"]["label"])
        self.assertEqual(res["analysis"]["water"]["sigma0_threshold"]["acquisition"]["retrieval_method"],
                         "AUTOMATED_API")
        self.assertFalse(any("UNVERIFIED FIELD BOUNDARY" in w for w in res["warnings"]))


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
