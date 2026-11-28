# Known Issues and Risks

These are items to verify, not necessarily confirmed software bugs.

| Item | Type | Status | Next action |
|---|---|---|---|
| Actual code maturity in each module not inspected | Verification | OPEN | Inspect source and tests |
| API contract needs agreement | Integration | OPEN | Team review |
| Satellite data may be cloudy/stale/unavailable | Data risk | MITIGATED | Engine reports CLOUDY/STALE/UNAVAILABLE explicitly; NE-monsoon clouds confirmed for Nov 2026, so S1 matters |
| Sentinel-1 inundation interpretation needs validation | Technical risk | OPEN | Method + caveats implemented (README); inspect output for a known flooded date |
| Geospatial engine not yet run on live data | Verification | OPEN | Run `run_analysis.py` on a networked machine; record runtime and visually check maps |
| Bedrock access/model/quota/cost not verified | Dependency | OPEN | Test access and fallback |
| Heavy raster processing may not suit one synchronous request/Lambda | Architecture | OPEN | Select suitable worker design |
| AWS permissions and costs need controls | Cloud risk | OPEN | Least privilege, budget and monitoring |
