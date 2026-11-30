"""Builds the 'evidence' payload the agent needs: geospatial data + weather.

TODAY the geospatial part is the agent's labelled SYNTHETIC fixture, because the
geospatial module (Member 2) is not ready. The agent adds a visible 'synthetic
data' notice to every report, so this is never presented as real. When real
data exists, replace _geospatial_part() only; nothing else changes.
"""
import copy
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from services import agent_service  # noqa: F401  (makes agents-devesh importable)
from tools.weather_tool import fetch_open_meteo_weather  # from agents-devesh
from tests.synthetic_fixtures import make_synthetic_evidence  # from agents-devesh

# Tests replace this with a fake so they never touch the internet.
weather_fetcher: Optional[Any] = None


def _geospatial_part(job_id: str, crop: str) -> Dict[str, Any]:
    mode = os.getenv("GEOSPATIAL_MODE", "fixture")
    if mode != "fixture":
        raise NotImplementedError(f"GEOSPATIAL_MODE '{mode}' is not implemented yet.")
    evidence = make_synthetic_evidence(job_id=job_id, crop=crop)
    evidence.pop("language", None)   # language is added per run by agent_service
    return evidence


def build_evidence(job_id: str, crop: str, latitude: float, longitude: float,
                   geo_evidence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """geo_evidence: the live engine's evidence (GEOSPATIAL_MODE=live). None = synthetic fixture."""
    evidence = copy.deepcopy(geo_evidence) if geo_evidence is not None else _geospatial_part(job_id, crop)
    evidence.pop("language", None)   # language is added per run by agent_service
    evidence.setdefault("provenance", {}).setdefault("sources", [])

    if os.getenv("WEATHER_ENABLED", "true").lower() == "true":
        # No dates given -> last 7 days + 5-day forecast (matches 'rainfall in 7 days').
        # This function never raises; on failure it returns status UNAVAILABLE.
        weather = fetch_open_meteo_weather(
            latitude=latitude, longitude=longitude,
            forecast_days=5, timeout_seconds=5.0, fetcher=weather_fetcher,
        )
        evidence["weather"] = weather.to_dict()
        # The fixture's fake weather source is replaced by real weather, so drop it.
        sources = [s for s in evidence["provenance"].get("sources", [])
                   if s != "synthetic-open-meteo"]
        if weather.status.value != "UNAVAILABLE" and "open-meteo" not in sources:
            sources.append("open-meteo")
        evidence["provenance"]["sources"] = sources
        evidence["provenance"]["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return evidence
