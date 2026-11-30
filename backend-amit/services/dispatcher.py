"""Hands a QUEUED job to whoever will run process_job (JOB_MODE=async only).

JOB_DISPATCHER
  local (default)  background thread in this process. Local development ONLY: on AWS Lambda
                   the thread can be frozen as soon as the HTTP response is sent.
  sqs              SQS queue -> worker (handler.worker_handler). NOT implemented yet: it needs
                   AWS infrastructure and explicit approval. Selecting it fails loudly (503)
                   instead of silently dropping jobs.
Tests install their own dispatcher with set().
"""
import os
import threading
import uuid
from typing import Optional, Protocol


class DispatchError(Exception):
    pass


class Dispatcher(Protocol):
    def enqueue(self, job_id: str) -> None: ...


class LocalThreadDispatcher:
    def enqueue(self, job_id: str) -> None:
        from services import job_service   # avoid an import cycle
        threading.Thread(target=job_service.process_job, args=(job_id, f"local-{uuid.uuid4().hex[:6]}"),
                         name=f"job-{job_id}", daemon=True).start()


class SqsDispatcher:
    def enqueue(self, job_id: str) -> None:
        raise DispatchError("JOB_DISPATCHER=sqs is not implemented yet (needs the queue + worker deployment).")


_override: Optional[Dispatcher] = None


def set(dispatcher: Optional[Dispatcher]) -> None:   # noqa: A001 - used by tests
    global _override
    _override = dispatcher


def get() -> Dispatcher:
    if _override is not None:
        return _override
    kind = os.getenv("JOB_DISPATCHER", "local").strip().lower()
    if kind == "sqs":
        return SqsDispatcher()
    if kind == "local":
        return LocalThreadDispatcher()
    raise DispatchError(f"Unknown JOB_DISPATCHER '{kind}'.")
