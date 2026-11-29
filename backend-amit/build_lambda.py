"""Builds dist/agropilot-backend.zip, ready to upload to AWS Lambda.

Run from the backend-amit folder:   python build_lambda.py

Lambda runs Linux (Python 3.13, x86_64), but you build on Windows. The pip
flags below make pip download LINUX versions of the packages.
boto3 is NOT included because Lambda already provides it.
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BUILD = HERE / "build"
DIST = HERE / "dist"
CODE = ["main.py", "handler.py", "models", "services", "routes", "database"]


def main() -> None:
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir()
    DIST.mkdir(exist_ok=True)

    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-r", str(HERE / "requirements-lambda.txt"),
        "-t", str(BUILD), "--platform", "manylinux2014_x86_64", "--python-version", "3.13",
        "--implementation", "cp", "--only-binary=:all:", "--quiet",
    ])

    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    for item in CODE:
        src = HERE / item
        if src.is_dir():
            shutil.copytree(src, BUILD / item, ignore=skip)
        else:
            shutil.copy2(src, BUILD / item)
    # Teammate's module goes in unchanged; agent_service.py finds it next to the code.
    shutil.copytree(REPO / "agents-devesh", BUILD / "agents-devesh", ignore=skip)

    zip_path = shutil.make_archive(str(DIST / "agropilot-backend"), "zip", BUILD)
    print(f"Built {zip_path}  ({Path(zip_path).stat().st_size / 1_000_000:.1f} MB)")


if __name__ == "__main__":
    main()
