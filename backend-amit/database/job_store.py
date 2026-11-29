"""Where jobs are saved. Chosen by the STORAGE_BACKEND environment variable.

  memory   (default) : a Python dict. Lost on restart. Used for local work/tests.
  dynamodb           : AWS DynamoDB table (name from JOBS_TABLE). Used on Lambda.

Both classes have the same two methods (save, get), so no other file cares which.
"""
import json
import os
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


class DynamoDBJobStore:
    """Stores each job as one DynamoDB item.

    DynamoDB's Python library rejects normal decimal numbers (floats), and our
    evidence is full of them (NDVI 0.62 ...). So we keep the whole job as ONE
    JSON text attribute ('data'), plus a few plain fields for easy browsing.
    """

    def __init__(self, table_name: Optional[str] = None, table: Any = None) -> None:
        if table is None:
            import boto3   # already installed inside AWS Lambda
            table = boto3.resource("dynamodb").Table(table_name)
        self._table = table

    def save(self, job: Dict[str, Any]) -> None:
        self._table.put_item(Item={
            "job_id": job["job_id"],                 # partition key
            "status": job["status"],
            "created_at": job["created_at"],
            "data": json.dumps(job, ensure_ascii=False),   # keeps Tamil readable
        })

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        item = self._table.get_item(Key={"job_id": job_id}).get("Item")
        return json.loads(item["data"]) if item else None


def create_store():
    if os.getenv("STORAGE_BACKEND", "memory").lower() == "dynamodb":
        return DynamoDBJobStore(table_name=os.getenv("JOBS_TABLE", "agropilot-jobs"))
    return InMemoryJobStore()


store = create_store()
