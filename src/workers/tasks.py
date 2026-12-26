# Celery tasks. Thin wrappers: the work is in src/services/ingestion.py (shared with the
# inline mode), so both modes behave identically and the logic is tested without a broker.

from __future__ import annotations

import uuid

import config.settings as cfg
from src.services.ingestion import TransientIngestError, run_ingest
from src.workers.celery_app import app

_platform = None


def platform():
    # One per worker process: vector database client, object store, cache
    global _platform
    if _platform is None:
        from src.services.container import build_platform

        # The worker never dispatches jobs itself
        _platform = build_platform(dispatcher="inline")
    return _platform


def backoff(retries: int) -> int:
    """Seconds before retry number retries+1: 10, 20, 40, ... capped at 5 minutes."""
    return min(300, 10 * 2**retries)


@app.task(bind=True, name="researchlens.process_document", max_retries=cfg.CELERY_MAX_RETRIES, acks_late=True)
def process_document(self, job_id: str) -> dict:
    attempt = self.request.retries + 1
    try:
        return run_ingest(
            platform(), uuid.UUID(job_id), attempt, final_attempt=self.request.retries >= self.max_retries
        )
    except TransientIngestError as e:
        raise self.retry(exc=e, countdown=backoff(self.request.retries))
