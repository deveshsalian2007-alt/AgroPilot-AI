"""Regenerate the SYNTHETIC demo data in frontend-mehul/public/mock/.

Runs Member 2's analyse_field() on synthetic rasters (the same fake sources as
geospatial-snehendu/tests/conftest.py) and Member 3's run_agent_pipeline() on the
resulting evidence, in English and Tamil. Nothing here is a real satellite measurement;
scene IDs carry the SYNTHETIC marker, so agents-devesh labels every report as test data.

Needs feature/geospatial merged (geospatial-snehendu/) and its requirements installed.
Usage, from the repo root:
    python frontend-mehul/scripts/generate_demo_fixtures.py . frontend-mehul/public/mock
"""
import json, sys, shutil
from datetime import date, timedelta
from pathlib import Path
import numpy as np

REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path[:0] = [str(REPO / "geospatial-snehendu"), str(REPO / "geospatial-snehendu/tests"), str(REPO / "agents-devesh")]
from conftest import FIELD, FakeS2Source, FakeS1Source
from agropilot_geo import analyse_field
from agropilot_geo.config import GeoConfig
from agropilot_geo.geometry import parse_field_geometry, build_grid
from orchestrator.pipeline import run_agent_pipeline

cfg = GeoConfig(max_workers=2)
grid = build_grid(parse_field_geometry(FIELD, cfg), cfg)
H, W = grid.shape
yy, xx = np.mgrid[0:H, 0:W]
u, v = xx / max(W - 1, 1), yy / max(H - 1, 1)
rng = np.random.default_rng(7)
texture = (0.035 * np.sin(u * 7 + 1.3) + 0.03 * np.cos(v * 9 + 0.4) + rng.normal(0, 0.012, (H, W)))

START, END = "2026-08-01", "2026-11-27"
s2_dates = [date(2026, 8, 3) + timedelta(days=5 * i) for i in range(24)]
s1_dates = [date(2026, 5, 5) + timedelta(days=12 * i) for i in range(18)]  # descending orbit 92, every 12 days
s1_dates = [d for d in s1_dates if d <= date(2026, 11, 27)]
# NE-monsoon style cloud pattern: (date index -> "cloud" | "partial")
CLOUD = {2: "cloud", 6: "cloud", 9: "partial", 12: "cloud", 13: "cloud", 16: "cloud", 18: "cloud", 19: "partial", 21: "cloud", 23: "cloud"}

def paddy(d):  # synthetic samba-paddy greenness curve
    f = (d - date(2026, 8, 1)).days / 118
    return 0.16 + 0.6 / (1 + np.exp(-11 * (f - 0.38)))

def scl_for(kind):
    if kind == "cloud": return 9
    if kind == "partial":
        s = np.full((H, W), 4, np.uint8); s[: max(2, H // 4), :] = 8; return s
    return 4

def add_s2(s2, decline=False, all_cloud_from=None):
    for i, d in enumerate(s2_dates):
        base = paddy(d) + texture
        if decline and d >= date(2026, 11, 20):
            patch = np.clip(0.62 - np.hypot(u - 0.28, v - 0.66), 0, None)
            base = base - 0.03 - patch * 0.95
        kind = CLOUD.get(i)
        if all_cloud_from and d >= all_cloud_from: kind = "cloud"
        s2.add(d.isoformat(), grid, np.clip(base, 0.03, 0.92), scl=scl_for(kind))

def add_s1(s1, wet_last=False):
    for d in s1_dates:
        vv = np.full((H, W), -9.5, np.float32) + rng.normal(0, 0.6, (H, W)).astype(np.float32)
        if d < date(2026, 8, 20):  # puddled paddy early season: standing water
            vv[:] = -20.5
        if wet_last and d == s1_dates[-1]:
            vv[(v + 0.15 * np.sin(u * 6)) > 0.6] = -21.5
        s1.add(d.isoformat(), grid, vv)

WEATHER = {
  "normal":  dict(rain=21.6, t=27.1, h=79.0, frain=34.2, ft=26.8, fh=81.0),
  "decline": dict(rain=4.2,  t=28.9, h=68.0, frain=6.1,  ft=29.3, fh=66.0),
  "flood":   dict(rain=146.8, t=25.4, h=91.0, frain=58.4, ft=25.9, fh=88.0),
  "cloudy":  dict(rain=63.5, t=25.9, h=88.0, frain=41.0, ft=26.1, fh=86.0),
  "missing": dict(rain=18.0, t=27.4, h=80.0, frain=12.3, ft=27.6, fh=79.0),
}
def weather(sc):
    w = WEATHER[sc]
    return {"status": "AVAILABLE", "provider": "synthetic-open-meteo", "rainfall_mm": w["rain"], "retrieved_at": END,
            "limitations": [], "temperature_c_mean": w["t"], "humidity_percent_mean": w["h"],
            "period_start": "2026-11-20", "period_end": END, "forecast_days": 7,
            "forecast_rainfall_mm": w["frain"], "forecast_temperature_c_mean": w["ft"], "forecast_humidity_percent_mean": w["fh"]}

def offline(url, timeout): raise OSError("offline")

index = []
for sc in ["normal", "decline", "flood", "cloudy", "missing"]:
    s2, s1 = FakeS2Source(), FakeS1Source()
    if sc != "missing":
        add_s2(s2, decline=(sc == "decline"), all_cloud_from=date(2026, 8, 1) if sc == "cloudy" else None)
        add_s1(s1, wet_last=(sc == "flood"))
    tmp = Path(f"/tmp/geo_{sc}"); shutil.rmtree(tmp, ignore_errors=True)
    res = analyse_field(FIELD, START, END, job_id=f"demo-{sc}", crop="paddy", language="en",
                        s2_source=s2, s1_source=s1, config=cfg, output_dir=tmp)
    ev = res.evidence; ev["weather"] = weather(sc)
    agents = {}
    for lang in ("en", "ta"):
        agents[lang] = run_agent_pipeline({**ev, "language": lang}, weather_fetcher=offline).to_dict()
    d = res.details
    # keep only what the frontend needs; map PNGs as relative names (backend would give S3 URLs)
    for layer in d["maps"].values(): layer.pop("geotiff", None)
    dest = OUT / sc; dest.mkdir(parents=True, exist_ok=True)
    for layer in d["maps"].values(): shutil.copy(tmp / layer["png"], dest / layer["png"])
    primary = agents["en"]
    fixture = {"job_id": f"demo-{sc}", "status": primary["status"], "stage": "COMPLETED",
               "updated_at": "2026-11-27T10:00:00Z", "maps_base_url": f"mock/{sc}/",
               "evidence": ev, "details": d, "weather": ev["weather"],
               "report": primary["report"], "reports": {k: a["report"] for k, a in agents.items()},
               "sources": primary["sources"], "validation_warnings": primary["validation_warnings"]}
    json.dump(fixture, open(dest / "result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    index.append((sc, ev["imagery_quality"]["status"], d["vegetation"]["vegetation_status"], ev["flood_analysis"]["status"],
                  ev["flood_analysis"]["indicator"], primary["status"], primary["report"]["confidence"], list(d["maps"]),
                  len(d["sentinel2"]["timeline"]), [x for x in primary["validation_warnings"]][:1]))
for row in index: print(row)
