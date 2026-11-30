"""AWS Lambda entry points.

handler.handler         API: Mangum translates the Function URL / API Gateway event into a
                        request for the FastAPI app. In the Lambda console: Handler = handler.handler
handler.worker_handler  Worker (future, JOB_MODE=async + JOB_DISPATCHER=sqs): an SQS event whose
                        records carry {"job_id": "..."}. Each record runs job_service.process_job,
                        which claims the job first, so a duplicate delivery exits without work.
                        Returns SQS partial-batch failures so only failed records are retried.
                        Not deployed yet; the worker image also needs agropilot_geo (rasterio).
"""
import json
import logging
import uuid

from mangum import Mangum

from main import app

handler = Mangum(app, lifespan="off")

log = logging.getLogger("agropilot.worker")


def worker_handler(event, context):
    from services import job_service
    failures = []
    owner = f"worker-{getattr(context, 'aws_request_id', None) or uuid.uuid4().hex[:8]}"
    for record in (event or {}).get("Records", []):
        message_id = record.get("messageId")
        try:
            job_id = json.loads(record.get("body") or "{}")["job_id"]
        except (ValueError, KeyError, TypeError):
            log.error("dropping malformed queue message %s", message_id)   # retrying cannot fix it
            continue
        try:
            job_service.process_job(job_id, owner=owner)   # None = duplicate/finished: nothing to do
        except Exception:  # noqa: BLE001 - storage failure etc.: let SQS retry this record, then DLQ
            log.exception("job %s: worker error", job_id)
            failures.append({"itemIdentifier": message_id})
    return {"batchItemFailures": failures}
