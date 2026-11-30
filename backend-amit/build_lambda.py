"""Builds dist/agropilot-backend.zip, ready to upload to AWS Lambda.

Run from the backend-amit folder:   python build_lambda.py
Optionally bundle precomputed Sentinel-1 results (only result.json, the field boundary
and map PNGs; never rasters):   python build_lambda.py --s1-results <run folder, e.g. outputs/demo_final>
then set S1_RESULTS_DIR=s1_results on the Lambda function.

Lambda runs Linux (Python 3.13, x86_64), but you build on Windows. The pip
flags below make pip download LINUX versions of the packages.
boto3 is NOT included because Lambda already provides it.

What goes in (allowlist, nothing else):
  * backend code: CODE below
  * agents-devesh runtime only: AGENT_CODE below (no ml/, no tests except the
    synthetic fixture module that fixture mode imports)
Never included, wherever they appear: virtual environments, .env files, datasets,
model checkpoints, rasters, wheels, logs, caches (DENY_DIRS / DENY_FILES).
After copying, check_package() scans the build folder again and stops the build
if anything forbidden slipped in or the size exceeds Lambda's zip limits.
"""
import fnmatch
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BUILD = HERE / "build"
DIST = HERE / "dist"
CODE = ["main.py", "handler.py", "models", "services", "routes", "database"]

# agents-devesh pieces the backend imports at runtime (services/agent_service.py,
# services/evidence_service.py). tests/synthetic_fixtures.py is needed while
# GEOSPATIAL_MODE=fixture exists; drop it once live geospatial mode replaces fixtures.
AGENT_CODE = ["__init__.py", "orchestrator", "reporter", "schemas", "tools",
              "tests/__init__.py", "tests/synthetic_fixtures.py"]

DENY_DIRS = {"__pycache__", ".venv", "venv", "env", ".git", ".pytest_cache", ".mypy_cache",
             "node_modules", "data", "datasets", "checkpoints", "wheelhouse", "outputs",
             "ml", "build", "dist", "backend_tests"}
DENY_FILES = ["*.pyc", "*.pyo", ".env", ".env.*", "*.pt", "*.pth", "*.ckpt", "*.onnx", "*.safetensors",
              "*.tif", "*.tiff", "*.nc", "*.npy", "*.npz", "*.h5", "*.zip", "*.whl", "*.log",
              "*.pem", "*.key", "credentials*", "*.ipynb"]
# .env.example holds placeholders only, but nothing in the package needs it.

LAMBDA_ZIP_LIMIT_MB = 50       # direct upload limit (zipped)
LAMBDA_UNZIPPED_LIMIT_MB = 250  # function + layers, unzipped


def _denied(name: str, is_dir: bool) -> bool:
    if is_dir:
        return name in DENY_DIRS or name.endswith(".egg-info")
    return any(fnmatch.fnmatch(name, pattern) for pattern in DENY_FILES)


def _ignore(directory: str, names: List[str]) -> List[str]:
    return [n for n in names if _denied(n, (Path(directory) / n).is_dir())]


def _copy(src: Path, dest: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Required source missing: {src}")
    if src.is_dir():
        shutil.copytree(src, dest, ignore=_ignore)
    elif not _denied(src.name, False):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)


def copy_sources(build: Path, backend: Path = HERE, repo: Path = REPO) -> None:
    """Copy only allowlisted backend and agent files into the build folder."""
    for item in CODE:
        _copy(backend / item, build / item)
    # Teammate's module goes in unchanged; agent_service.py finds it next to the code.
    for item in AGENT_CODE:
        _copy(repo / "agents-devesh" / item, build / "agents-devesh" / item)


S1_BUNDLE_DIR = "s1_results"
S1_BUNDLE_FILES = ["result.json", "field/field_boundary.geojson", "maps/*.png"]


def copy_s1_results(source: Path, build: Path) -> int:
    """Copy only the small, display-ready files of each S1 run (no GeoTIFFs, no SAR rasters).
    Returns the number of runs copied."""
    runs = 0
    for result in sorted(source.rglob("result.json")):
        run = result.parent
        rel = run.relative_to(source)
        if any(part in DENY_DIRS for part in rel.parts):
            continue
        for pattern in S1_BUNDLE_FILES:
            for f in run.glob(pattern):
                dest = build / S1_BUNDLE_DIR / source.name / rel / f.relative_to(run)   # keeps e.g. demo_final/
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
        runs += 1
    return runs


def _app_paths(build: Path) -> Iterable[Path]:
    """Our code (not pip packages, which legitimately contain e.g. 'tests' or 'data')."""
    for top in CODE + ["agents-devesh", S1_BUNDLE_DIR]:
        p = build / top
        if p.is_dir():
            yield from p.rglob("*")
        elif p.exists():
            yield p


def check_package(build: Path) -> List[str]:
    """Return problems found in the build folder (empty list = safe to zip)."""
    problems = []
    for p in _app_paths(build):
        if _denied(p.name, p.is_dir()):
            problems.append(f"forbidden item in package: {p.relative_to(build).as_posix()}")
    for p in build.rglob("*"):   # secrets/credentials are forbidden everywhere, pip packages included
        if p.is_file() and any(fnmatch.fnmatch(p.name, pat) for pat in (".env", ".env.*", "*.pem", "*.key")):
            problems.append(f"secret-like file in package: {p.relative_to(build).as_posix()}")
    size_mb = sum(p.stat().st_size for p in build.rglob("*") if p.is_file()) / 1_000_000
    if size_mb > LAMBDA_UNZIPPED_LIMIT_MB:
        problems.append(f"unzipped size {size_mb:.0f} MB exceeds Lambda's {LAMBDA_UNZIPPED_LIMIT_MB} MB limit")
    return sorted(set(problems))


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--s1-results", type=Path, help="folder of S1 runs to bundle (see module docstring)")
    args = parser.parse_args()

    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir()
    DIST.mkdir(exist_ok=True)

    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-r", str(HERE / "requirements-lambda.txt"),
        "-t", str(BUILD), "--platform", "manylinux2014_x86_64", "--python-version", "3.13",
        "--implementation", "cp", "--only-binary=:all:", "--quiet",
    ])
    for cache in BUILD.rglob("__pycache__"):   # pip may compile bytecode; Lambda does not need it
        shutil.rmtree(cache, ignore_errors=True)

    copy_sources(BUILD)
    if args.s1_results:
        print(f"Bundled {copy_s1_results(args.s1_results, BUILD)} Sentinel-1 result run(s) into {S1_BUNDLE_DIR}/")
    problems = check_package(BUILD)
    if problems:
        raise SystemExit("Package check failed:\n  " + "\n  ".join(problems))

    zip_path = Path(shutil.make_archive(str(DIST / "agropilot-backend"), "zip", BUILD))
    zip_mb = zip_path.stat().st_size / 1_000_000
    if zip_mb > LAMBDA_ZIP_LIMIT_MB:
        raise SystemExit(f"{zip_path.name} is {zip_mb:.1f} MB; Lambda direct upload limit is "
                         f"{LAMBDA_ZIP_LIMIT_MB} MB (use S3 upload or a container image).")
    print(f"Built {zip_path}  ({zip_mb:.1f} MB)")


if __name__ == "__main__":
    main()
