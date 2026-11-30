"""Packaging tests: the Lambda zip must contain only runtime code (no pip, no network)."""
import shutil
import tempfile
import unittest
from pathlib import Path

import build_lambda


def _touch(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class TestBuildLambda(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.backend = self.tmp / "repo" / "backend-amit"
        self.agents = self.tmp / "repo" / "agents-devesh"
        for f in ("main.py", "handler.py", "models/requests.py", "services/job_service.py",
                  "routes/api.py", "database/job_store.py"):
            _touch(self.backend / f)
        for f in ("__init__.py", "orchestrator/pipeline.py", "reporter/deterministic_reporter.py",
                  "schemas/evidence.py", "tools/weather_tool.py", "tests/__init__.py",
                  "tests/synthetic_fixtures.py"):
            _touch(self.agents / f)
        # Things that exist in real working copies and must never ship:
        for f in ("backend_tests/test_api.py", ".venv/Lib/site.py", "services/.env",
                  "services/__pycache__/job_service.cpython-313.pyc", "dist/old.zip"):
            _touch(self.backend / f)
        for f in (".env", "ml/.venv/Lib/torch.dll", "ml/data/S1Hand/India_1_S1Hand.tif",
                  "ml/checkpoints/exp2_seed7/unet_best.pt", "ml/wheelhouse/torch.whl", "ml/train.py",
                  "ml/outputs/x.png", "tests/test_agent_pipeline.py", "tools/cache.npy",
                  "tools/__pycache__/w.pyc", "orchestrator/debug.log"):
            _touch(self.agents / f)
        self.build = self.tmp / "build"
        self.build.mkdir()

    def _files(self):
        return sorted(p.relative_to(self.build).as_posix() for p in self.build.rglob("*") if p.is_file())

    def test_only_runtime_code_is_copied(self):
        build_lambda.copy_sources(self.build, backend=self.backend, repo=self.backend.parent)
        self.assertEqual(self._files(), [
            "agents-devesh/__init__.py",
            "agents-devesh/orchestrator/pipeline.py",
            "agents-devesh/reporter/deterministic_reporter.py",
            "agents-devesh/schemas/evidence.py",
            "agents-devesh/tests/__init__.py",
            "agents-devesh/tests/synthetic_fixtures.py",
            "agents-devesh/tools/weather_tool.py",
            "database/job_store.py",
            "handler.py",
            "main.py",
            "models/requests.py",
            "routes/api.py",
            "services/job_service.py",
        ])
        self.assertEqual(build_lambda.check_package(self.build), [])

    def test_check_package_catches_leaks(self):
        build_lambda.copy_sources(self.build, backend=self.backend, repo=self.backend.parent)
        _touch(self.build / "agents-devesh" / "ml" / "checkpoints" / "unet_best.pt")
        _touch(self.build / "services" / ".env")
        _touch(self.build / "somepkg" / ".env")          # inside a pip package
        problems = build_lambda.check_package(self.build)
        self.assertTrue(any("agents-devesh/ml" in p for p in problems))
        self.assertTrue(any("unet_best.pt" in p for p in problems))
        self.assertTrue(any("services/.env" in p for p in problems))
        self.assertTrue(any("somepkg/.env" in p for p in problems))

    def test_pip_packages_may_contain_tests_or_data_dirs(self):
        _touch(self.build / "pydantic" / "data" / "x.py")
        _touch(self.build / "anyio" / "tests" / "t.py")
        self.assertEqual(build_lambda.check_package(self.build), [])

    def test_s1_bundle_copies_only_display_files(self):
        src = self.tmp / "outputs" / "demo_final"
        run = src / "field_x"
        for f in ("result.json", "field/field_boundary.geojson", "field/raster_footprint.geojson",
                  "maps/water_overlay_ml.png", "maps/water_overlay_ml.tif", "sentinel1/VV.tif",
                  "water/ml_water_mask.tif", "water/ml_result.json", "sentinel1/metadata.json"):
            _touch(run / f)
        self.assertEqual(build_lambda.copy_s1_results(src, self.build), 1)
        self.assertEqual(self._files(), [
            "s1_results/demo_final/field_x/field/field_boundary.geojson",
            "s1_results/demo_final/field_x/maps/water_overlay_ml.png",
            "s1_results/demo_final/field_x/result.json",
        ])
        self.assertEqual(build_lambda.check_package(self.build), [])
        _touch(self.build / "s1_results" / "x" / "VV.tif")   # a raster slipped in -> caught
        self.assertTrue(any("VV.tif" in p for p in build_lambda.check_package(self.build)))

    def test_missing_required_source_fails_loudly(self):
        (self.agents / "tools" / "weather_tool.py").unlink()
        shutil.rmtree(self.agents / "tools")
        with self.assertRaises(FileNotFoundError):
            build_lambda.copy_sources(self.build, backend=self.backend, repo=self.backend.parent)


if __name__ == "__main__":
    unittest.main()
