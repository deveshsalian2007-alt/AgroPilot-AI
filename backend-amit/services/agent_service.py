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


def run_for_languages(evidence: Dict[str, Any], languages: Iterable[str] = ("en", "ta"),
                      production_mode: bool = False) -> Dict[str, Dict[str, Any]]:
    """Run the agent once per language; each report is single-language.

    Returns {"en": AgentResult.to_dict(), "ta": AgentResult.to_dict()} untouched.
    """
    results: Dict[str, Dict[str, Any]] = {}
    for lang in languages:
        payload = {**evidence, "language": lang}   # copy; do not change the original
        results[lang] = run_agent_pipeline(payload, production_mode=production_mode).to_dict()
    return results
