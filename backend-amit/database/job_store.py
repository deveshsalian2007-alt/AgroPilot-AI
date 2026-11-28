"""Where jobs are saved.

NOW: a Python dict in memory (lost when the server restarts; fine for local work).
LATER: a DynamoDB version with the SAME two methods, so no other file changes.
"""
import threading
from typing import Any, Dict, Optional


class InMemoryJobStore:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()   # protects the dict if requests overlap

    def save(self, job: Dict[str, Any]) -> None:
        with self._lock:
            self._jobs[job["job_id"]] = job

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._jobs.get(job_id)


store = InMemoryJobStore()
