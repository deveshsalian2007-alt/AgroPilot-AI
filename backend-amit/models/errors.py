"""One error type used everywhere in the backend.

Why: SHARED_DATA_CONTRACT.md defines ONE error shape for all HTTP errors:
    {"error": {"code": "...", "message": "...", "details": [...]}}
Raising ApiError anywhere lets main.py turn it into exactly that JSON.
"""
from typing import List, Optional


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str,
                 details: Optional[List[str]] = None) -> None:
        super().__init__(message)
        self.status_code = status_code   # HTTP status, e.g. 404 or 422
        self.code = code                 # machine-readable, e.g. "JOB_NOT_FOUND"
        self.message = message           # human-readable sentence
        self.details = details or []     # optional list of extra messages
