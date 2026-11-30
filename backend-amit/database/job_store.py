"""Where jobs are saved. Chosen by the STORAGE_BACKEND environment variable.

  memory   (default) : a Python dict. Lost on restart. Used for local work/tests.
  dynamodb           : AWS DynamoDB table (name from JOBS_TABLE). Used on Lambda.

Both classes have the same methods, so no other file cares which:
  save(job)                       unconditional write (v1; used by the sync path and tests)
  get(job_id)
  create(job) -> bool             write only if the job_id does not exist yet
  claim(job_id, owner, lease_s)   take a job for processing: succeeds only if it is QUEUED,
                                  or PROCESSING with an expired lease (crashed worker).
                                  A duplicate queue delivery therefore exits without work.
"""
import copy
import json
import os
import threading
import time
from typing import Any, Dict, Optional

_CLAIMABLE = "QUEUED"
_RUNNING = "PROCESSING"


def _now_epoch() -> int:
    return int(time.time())


class InMemoryJobStore:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()   # protects the dict if requests overlap

    # Copies in and out, like a real database: a worker thread and an API request never
    # share (and mutate) the same dict.
    def save(self, job: Dict[str, Any]) -> None:
        with self._lock:
            self._jobs[job["job_id"]] = copy.deepcopy(job)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job is not None else None

    def create(self, job: Dict[str, Any]) -> bool:
        with self._lock:
            if job["job_id"] in self._jobs:
                return False
            self._jobs[job["job_id"]] = copy.deepcopy(job)
            return True

    def claim(self, job_id: str, owner: str, lease_s: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or not _claimable(job):
                return None
            job.update(status=_RUNNING, lease_owner=owner, lease_expires_at=_now_epoch() + lease_s,
                       attempt=int(job.get("attempt") or 0) + 1)
            return copy.deepcopy(job)


def _claimable(job: Dict[str, Any]) -> bool:
    if job.get("status") == _CLAIMABLE:
        return True
    return job.get("status") == _RUNNING and int(job.get("lease_expires_at") or 0) < _now_epoch()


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

    MAX_ITEM_BYTES = 380_000   # DynamoDB limit is 400 KB per item; keep headroom

    def _item(self, job: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(job, ensure_ascii=False)   # keeps Tamil readable
        if len(data.encode("utf-8")) > self.MAX_ITEM_BYTES:
            raise ValueError(f"job {job['job_id']} is {len(data.encode('utf-8'))} bytes; DynamoDB items must stay "
                             f"under {self.MAX_ITEM_BYTES}. Large outputs belong in the artifact store.")
        return {
            "job_id": job["job_id"],                 # partition key
            "status": job["status"],                 # plain attributes used by conditions and browsing
            "created_at": job["created_at"],
            "lease_expires_at": int(job.get("lease_expires_at") or 0),
            "data": data,
        }

    def save(self, job: Dict[str, Any]) -> None:
        self._table.put_item(Item=self._item(job))

    def create(self, job: Dict[str, Any]) -> bool:
        try:
            self._table.put_item(Item=self._item(job), ConditionExpression="attribute_not_exists(job_id)")
            return True
        except Exception as exc:   # noqa: BLE001
            if _is_condition_failure(exc):
                return False
            raise

    def claim(self, job_id: str, owner: str, lease_s: int) -> Optional[Dict[str, Any]]:
        job = self.get(job_id)
        if job is None or not _claimable(job):
            return None
        previous_status, previous_lease = job["status"], int(job.get("lease_expires_at") or 0)
        job.update(status=_RUNNING, lease_owner=owner, lease_expires_at=_now_epoch() + lease_s,
                   attempt=int(job.get("attempt") or 0) + 1)
        try:   # compare-and-set on what we read: a concurrent claimer makes this fail
            self._table.put_item(
                Item=self._item(job),
                ConditionExpression="#s = :prev_status AND lease_expires_at = :prev_lease",
                ExpressionAttributeNames={"#s": "status"},   # 'status' is a DynamoDB reserved word
                ExpressionAttributeValues={":prev_status": previous_status, ":prev_lease": previous_lease})
            return job
        except Exception as exc:   # noqa: BLE001
            if _is_condition_failure(exc):
                return None
            raise

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        item = self._table.get_item(Key={"job_id": job_id}).get("Item")
        return json.loads(item["data"]) if item else None


def _is_condition_failure(exc: Exception) -> bool:
    code = getattr(exc, "response", {}).get("Error", {}).get("Code") if hasattr(exc, "response") else None
    return code == "ConditionalCheckFailedException" or type(exc).__name__ == "ConditionalCheckFailedException"


def create_store():
    if os.getenv("STORAGE_BACKEND", "memory").lower() == "dynamodb":
        return DynamoDBJobStore(table_name=os.getenv("JOBS_TABLE", "agropilot-jobs"))
    return InMemoryJobStore()


store = create_store()
