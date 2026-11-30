"""Where per-job output files (map PNGs, engine outputs) live, and how map ids resolve to files.

Today: a local folder, ARTIFACTS_DIR (default: <system temp>/agropilot-artifacts).
AWS target: S3 jobs/{job_id}/...; the map endpoint will redirect to a presigned URL instead
of streaming a file. Map URLs given to clients stay /api/results/{job_id}/maps/{map_id}.

A job stores map_files = {map_id: ref}. A ref is either
  "run_dir/maps/x.png"                       (v1: relative to S1_RESULTS_DIR), or
  {"store": "s1", "path": "..."}             (same, explicit), or
  {"store": "artifacts", "path": "{job_id}/geo/ndvi_latest.png"}.
Only PNG files inside the configured root are ever served.
"""
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from services import s1_result_service


def artifacts_root() -> Path:
    raw = os.getenv("ARTIFACTS_DIR", "").strip()
    return Path(raw).resolve() if raw else Path(tempfile.gettempdir(), "agropilot-artifacts").resolve()


def job_dir(job_id: str, *parts: str) -> Path:
    path = artifacts_root().joinpath(job_id, *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def relative_ref(path: Path) -> dict:
    return {"store": "artifacts", "path": path.resolve().relative_to(artifacts_root()).as_posix()}


def _inside_png(root: Path, relative: str) -> Optional[Path]:
    path = (root / relative).resolve()
    if path.suffix.lower() != ".png" or not path.is_file():
        return None
    try:
        path.relative_to(root)
    except ValueError:
        return None
    return path


def resolve_map(ref: Any) -> Optional[Path]:
    if isinstance(ref, str):
        return s1_result_service.resolve_map_file(ref)
    if not isinstance(ref, dict) or not isinstance(ref.get("path"), str):
        return None
    if ref.get("store") == "s1":
        return s1_result_service.resolve_map_file(ref["path"])
    if ref.get("store") == "artifacts":
        return _inside_png(artifacts_root(), ref["path"])
    return None
