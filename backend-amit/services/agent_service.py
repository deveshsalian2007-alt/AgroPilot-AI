"""Bridge to Devesh's agent module (agents-devesh/). We only CALL it, never edit it.

agents-devesh has a hyphen, so Python cannot 'import agents-devesh'. Instead we
add its folder to sys.path so its inner modules (orchestrator, tools, ...) import.
Do not create backend modules named tools/schemas/reporter/orchestrator/tests.
"""
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

_HERE = Path(__file__).resolve()
# Two possible places: next to backend-amit/ in the repo (development), or copied
# inside the backend folder (when we package for AWS Lambda later).
_CANDIDATES = [_HERE.parents[2] / "agents-devesh", _HERE.parents[1] / "agents-devesh"]
for _dir in _CANDIDATES:
    if _dir.is_dir():
        if str(_dir) not in sys.path:
            sys.path.insert(0, str(_dir))
        break
else:
    raise ImportError("agents-devesh folder not found; checked: " + ", ".join(map(str, _CANDIDATES)))

from orchestrator.pipeline import run_agent_pipeline  # noqa: E402
from tools.input_validator import SYNTHETIC_DATA_NOTICE, detect_synthetic_markers  # noqa: E402

# Confidence guard (backend side, deterministic, no LLM).
# The agent's compute_confidence() rates HIGH/MEDIUM from imagery quality, NDVI count and
# weather, but does not consider that the evidence itself is SYNTHETIC test data. A report
# built on synthetic NDVI / gamma0 must not read as a confident satellite assessment, so the
# backend caps it at LOW and rewords the headline. The agent's own value is kept in
# 'confidence_adjustment'. Remove this once agents-devesh applies the same rule itself.
_CAPPED = {"HIGH", "MEDIUM"}
_SYNTHETIC_SUMMARY = {
    "en": ("Low-confidence DEMO report for {crop}: the vegetation (NDVI) and flood-screening inputs are synthetic "
           "test data, not real satellite observations of this field. Do not use it for management decisions; "
           "check the field directly."),
    "ta": ("{crop} பற்றிய குறைந்த நம்பகத்தன்மை கொண்ட மாதிரி அறிக்கை: இது சோதனைத் தரவை அடிப்படையாகக் கொண்டது, "
           "இந்த வயலின் உண்மையான செயற்கைக்கோள் அவதானிப்புகள் அல்ல. வயலை நேரில் ஆய்வு செய்யவும்."),
}


# The backend owns the weather step: evidence_service fetches Open-Meteo ONCE per job.
# run_agent_pipeline re-fetches weather itself when weather is UNAVAILABLE and
# 'field_location' is present (the geospatial engine adds it). Called once per language,
# that would mean up to 3 fetches per job when Open-Meteo is down. 'field_location' is
# used by the agent only for that fallback, so it is left out of the agent's copy.
# The stored job evidence keeps it.
_BACKEND_OWNED_KEYS = ("field_location",)
# The agent scans the WHOLE payload for "synthetic"/"mock"/"fixture" markers (agents-devesh
# reply, 2026-11-30), so the live engine's extra keys (date_range, field_location, ...) are
# not forwarded: the agent receives exactly its contract keys.
AGENT_KEYS = ("job_id", "crop", "imagery_quality", "ndvi", "flood_analysis", "weather", "provenance")


def run_for_languages(evidence: Dict[str, Any], languages: Iterable[str] = ("en", "ta"),
                      production_mode: bool = False) -> Dict[str, Dict[str, Any]]:
    """Run the agent once per language; each report is single-language.

    Returns {"en": AgentResult.to_dict(), "ta": AgentResult.to_dict()} untouched.
    """
    agent_evidence = {k: v for k, v in evidence.items() if k in AGENT_KEYS and k not in _BACKEND_OWNED_KEYS}
    results: Dict[str, Dict[str, Any]] = {}
    for lang in languages:
        payload = {**agent_evidence, "language": lang}   # copy; do not change the original
        results[lang] = _cap_synthetic_confidence(
            run_agent_pipeline(payload, production_mode=production_mode).to_dict(), agent_evidence, lang)
    return results


def _cap_synthetic_confidence(result: Dict[str, Any], evidence: Dict[str, Any], lang: str) -> Dict[str, Any]:
    report = result.get("report")
    synthetic = (SYNTHETIC_DATA_NOTICE in (result.get("validation_warnings") or [])
                 or bool(detect_synthetic_markers(evidence)))
    if not report or not synthetic or report.get("confidence") not in _CAPPED:
        return result
    original = report["confidence"]
    report["confidence"] = "LOW"
    report["summary"] = _SYNTHETIC_SUMMARY.get(lang, _SYNTHETIC_SUMMARY["en"]).format(crop=evidence.get("crop") or "the crop")
    if SYNTHETIC_DATA_NOTICE not in report.get("limitations", []):
        report.setdefault("limitations", []).append(SYNTHETIC_DATA_NOTICE)
    result["confidence_adjustment"] = {
        "agent_confidence": original, "reported_confidence": "LOW",
        "reason": "Evidence contains synthetic test data (NDVI / gamma0 flood screening are not real observations).",
        "applied_by": "backend",
    }
    return result
