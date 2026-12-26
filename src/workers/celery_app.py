# Celery application: background workers for document processing, Redis as the broker.
#
#   celery -A src.workers.celery_app worker --loglevel=INFO --concurrency=1 --pool=solo   (Windows)
#   celery -A src.workers.celery_app worker --loglevel=INFO --concurrency=1               (Linux / Docker)
#
# Reliability settings (why each is set):
#   task_acks_late + task_reject_on_worker_lost  a task is acknowledged only after it finished,
#       so a worker that crashes mid-task gives it back to the queue (at-least-once delivery;
#       the task is idempotent, so running it twice is safe)
#   worker_prefetch_multiplier=1  a worker takes one task at a time (tasks are long and heavy)
#   time limits                   a stuck PDF cannot hold a worker forever
#   visibility_timeout            longer than the longest task, so Redis does not hand a running
#                                 task to a second worker

from __future__ import annotations

from celery import Celery
from celery.signals import worker_process_init

import config.settings as cfg

broker = cfg.CELERY_BROKER_URL or cfg.REDIS_URL or "memory://"
app = Celery("researchlens", broker=broker, backend=cfg.REDIS_URL or None, include=["src.workers.tasks"])
app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_time_limit=cfg.CELERY_TASK_TIME_LIMIT,
    task_soft_time_limit=max(60, cfg.CELERY_TASK_TIME_LIMIT - 60),
    broker_transport_options={"visibility_timeout": cfg.CELERY_TASK_TIME_LIMIT + 600},
    broker_connection_retry_on_startup=True,
    task_default_queue="ingest",
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=86400,
    worker_send_task_events=True,
    task_send_sent_event=True,
    task_track_started=True,
)


@worker_process_init.connect
def _init_worker(**_):
    """Once per worker process: models load here, not per task."""
    from src.db.session import configure
    from src.observability import metrics
    from src.services.resources import configure_torch, warmup

    configure()  # a fresh engine (connection pool) for this process
    configure_torch()
    if cfg.WARMUP_MODELS:
        warmup()
    if cfg.METRICS_ENABLED and cfg.WORKER_METRICS_PORT:
        from prometheus_client import start_http_server

        try:
            metrics.register_once("process", metrics.ProcessCollector())
            start_http_server(cfg.WORKER_METRICS_PORT, registry=metrics.REGISTRY)
        except OSError:
            pass  # another worker process on this host already serves it
