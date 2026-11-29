# geospatial-snehendu — AgroPilot AI Geospatial Engine (Snehendu)

Deterministic Python engine that turns a farmer's field polygon into satellite evidence:

- **Sentinel-2 L2A** scene discovery, cloud/shadow masking (SCL), reflectance scaling and **NDVI** statistics
- **Historical comparison** with change values and vegetation-change flags (`UNUSUAL_DECLINE`, `STABLE`, `INCREASE`)
- **Sentinel-1 RTC** screening for **possible surface water / inundation**, compared with same-orbit references
- **Map layers**: Leaflet-ready PNG overlays with bounds, plus GeoTIFFs for storage and QA
- **Evidence JSON** in the exact format `agents-devesh` validates (`docs/integration/GEOSPATIAL_INTEGRATION.md`)

No LLM touches any number. Missing, cloudy or stale data is reported as such and never estimated.

**No credentials are required.** Sentinel-2 comes from the AWS Open Data registry (Earth Search STAC → `s3://sentinel-cogs`, read anonymously over HTTPS). Sentinel-1 RTC comes from Microsoft Planetary Computer, which issues anonymous read tokens at run time. Those tokens stay in memory and are stripped from every saved URL.

---

## Quick start

```bash
pip install -r geospatial-snehendu/requirements.txt

python geospatial-snehendu/run_analysis.py \
    --request geospatial-snehendu/examples/sample_request.json \
    --job-id demo-001 --out geospatial-snehendu/outputs/demo-001 -v

# feed the evidence into Devesh's AI pipeline (agents-devesh)
python agents-devesh/tests/smoke_test.py geospatial-snehendu/outputs/demo-001/evidence.json
```

The output folder (git-ignored) contains:

| File | What it is |
|---|---|
| `evidence.json` | Contract payload for `run_agent_pipeline()` |
| `result.json` | `evidence` + `details` (timeline, scene IDs, thresholds, map manifest, API summary) |
| `ndvi_latest.png/.tif` | NDVI of the latest clear observation; grey = cloud/shadow masked |
| `ndvi_change.png/.tif` | Per-pixel NDVI change between the two most recent clear observations |
| `surface_water.png/.tif` | Dark blue = possible new surface water; light blue = standing water not flagged as new |

## Python API (for backend and agents)

```python
import sys; sys.path.insert(0, "geospatial-snehendu")   # or: pip install -e geospatial-snehendu
from agropilot_geo import analyse_field, RequestError

result = analyse_field(
    geometry=request["geometry"],              # GeoJSON Polygon/Feature, [lon, lat]
    start="2026-08-01", end="2026-11-27",
    job_id=job_id, crop="paddy", language="ta",
    output_dir=f"/tmp/{job_id}",               # optional: writes maps + JSON for S3 upload
)
result.evidence   # -> agents-devesh run_agent_pipeline(result.evidence)
result.details["api_summary"]   # -> shape used in blueprint GET /api/results/{job_id}
result.details["maps"]          # -> {layer: {png, geotiff, bounds [[S,W],[N,E]], date, legend}}
```

- `RequestError` / `GeometryError` (subclasses of `ValueError`) → return HTTP 400 to the browser.
- Catalogue or network outages **do not raise**. The evidence comes back `UNAVAILABLE` / `NOT_ANALYSED` with a limitation explaining why.
- The evidence includes `field_location` and `date_range`. This lets `run_agent_pipeline` fetch Open-Meteo weather for the field automatically.

### Blueprint EO-tool mapping

| Blueprint tool | Where it lives |
|---|---|
| `get_sentinel2_observations()` | `sentinel2.StacS2Source.find_scenes` → `details.sentinel2.scenes` |
| `calculate_ndvi()` | `ndvi.analyse_scene` → `evidence.ndvi.observations` |
| `compare_historical_ndvi()` | `anomaly.compare_observations` → `evidence.ndvi.change` |
| `detect_vegetation_anomaly()` | `details.vegetation.vegetation_status` (+ `pixel_decline_fraction`) |
| `analyse_sentinel1_flood()` | `sentinel1.run_flood_screening` → `evidence.flood_analysis` |
| `check_imagery_quality()` | `evidence.imagery_quality` |

`analyse_field()` runs all six in one pass, so rasters are read only once.

## Method (scientific notes)

**Sentinel-2 NDVI**
1. STAC search on `sentinel-2-l2a`. One scene per date, preferring the MGRS tile that fully contains the field. Tiles with more than 80% tile cloud are skipped, and at most 24 dates are kept (spread across the period).
2. Every band is warped onto one 10 m UTM grid snapped to the Sentinel lattice, with a 30 m buffer. All dates therefore compare pixel-for-pixel, and the 20 m SCL is aligned exactly with the 10 m bands.
3. Reflectance = DN × scale + offset, taken from the item's `raster:bands`. Earth Search gives 0.0001 and −0.1, which accounts for the BOA offset introduced in processing baseline 04.00. Ignoring that offset biases NDVI low, and a test guards against it.
4. Valid pixels: SCL ∈ {4 vegetation, 5 bare soil, 6 water}, not within 20 m (2 px) of SCL cloud/shadow/cirrus {3, 8, 9, 10}, and Red and NIR > 0.
5. A scene is **usable** if ≥ 60% of field pixels are valid. NDVI = (B08 − B04)/(B08 + B04). The engine reports mean, median, p10, p90 and std.
6. Quality: `UNAVAILABLE` (no scenes or catalogue down), `CLOUDY` (none usable), `STALE` (latest usable > 20 days before period end), otherwise `USABLE`.

**Change and flags** (`method = "median_diff"`)
- `evidence.ndvi.change`: latest − earliest usable field-median NDVI. Percent is `null` when the earliest NDVI is near zero (|NDVI| < 0.05, e.g. a flooded or bare paddy), because the ratio is meaningless there.
- `vegetation_status = UNUSUAL_DECLINE` if the last two clear dates differ by ≤ −0.10, or ≥ 25% of jointly clear pixels dropped by ≥ 0.15. In paddy this can equally mean harvest, flooding or residual haze. It is an inspection prompt, not a diagnosis.

**Sentinel-1 surface-water screen** (`method = "s1_rtc_vv_threshold_change"`)
- Uses RTC gamma0 VV (terrain-corrected, so dates from the same orbit are comparable), converted to dB, with a 3×3 median speckle filter.
- Standing water: VV < −18 dB. **Possible new inundation** requires all of: water now, at least 3 dB darker than the median of up to 3 earlier same-orbit/same-pass acquisitions (≥ 11 days before), and not water in that reference. A single raw image difference is never treated as flooding.
- `indicator` = fraction (0–1) of valid field pixels flagged. Status: < 0.10 `LOW`, < 0.30 `MODERATE`, ≥ 0.30 `HIGH`. Under 50% valid pixels gives `INCONCLUSIVE`.
- Limitations are always attached. Puddled or transplanted paddy is *supposed* to hold water, and flooded tall canopy can appear brighter rather than darker.

All thresholds live in `agropilot_geo/config.py` (`GeoConfig`).

## Data availability check (demo area)

The live catalogues were queried on 2026-11-28 for the Cauvery delta near Needamangalam (bbox 79.40–79.45 E, 10.75–10.80 N):

- **Sentinel-2 L2A (Earth Search):** 60 items from 1 Aug to 27 Nov 2026, from two overlapping tiles (44PLS, 44PLT), so about 30 dates. Many dates are heavily clouded during the northeast monsoon. 20 Nov 2026 was clear (8.7% and 21.1% tile cloud); 15 and 25 Nov were overcast.
- **Sentinel-1 RTC (Planetary Computer):** 10 acquisitions in the same period, every 12 days, all descending relative orbit 92 (Sentinel-1D). The latest was 21 Nov 2026. A consistent orbit is exactly what the change test needs.

That combination of frequent clouds and reliable radar is the project's story: optical NDVI alone would leave farmers blind during the monsoon. `examples/sample_request.json` is a **candidate** field in that area. Confirm on imagery that it is a paddy plot, or draw your own, before the demo.

## Tests

```bash
python -m pytest geospatial-snehendu/tests -q
```

- 22 tests, all synthetic data with `SYNTHETIC` markers.
- Unit tests cover masking, NDVI maths, the BOA offset, geometry validation, STAC parsing and radar screening.
- Scenario tests cover the blueprint's five end-to-end cases (normal, decline, flooding, cloudy, missing) plus catalogue outage, partial cloud, stale imagery, read errors, Tamil output and unsupported crops. Each scenario's evidence goes through the **real** `agents-devesh` validator and pipeline.
- One test runs the full rasterio/GDAL read path on local GeoTIFFs laid out like real Earth Search and Planetary Computer assets.

## Integration notes for Amit (backend / AWS)

- **Runtime:** rasterio wheels bundle GDAL. A Lambda **container image** (or the job worker) is the simplest fit; a zip Lambda is tight on size. A small field touches only one or two internal COG blocks per band per scene, never the whole 110 km tile, so runtime is dominated by HTTP round-trips. Scenes are read 6 at a time. Live runtime has **not been measured yet**, because the build sandbox could not reach the catalogues. Time the first real run and use the job/polling flow, not a synchronous request.
- **Region:** `sentinel-cogs` is in `us-west-2`. Reads from `ap-south-1` work over HTTPS at no cost (Open Data); only latency differs.
- **Suggested S3 layout:** `s3://<bucket>/results/<job_id>/{evidence.json,result.json,*.png,*.tif}`. Map bounds in `result.json` are relative-path-safe.
- **IAM:** the engine itself needs no AWS permissions. Only the S3 upload step does.
