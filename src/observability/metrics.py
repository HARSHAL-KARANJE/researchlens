# Prometheus metrics. The API serves them at /metrics; a Celery worker serves its own on
# WORKER_METRICS_PORT. deploy/grafana/dashboards/researchlens.json charts them.
#
# Labels are low-cardinality on purpose: the route TEMPLATE (/api/v1/documents/{id}),
# never the raw path, and never user ids or question text.

from __future__ import annotations

import os
import time

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily

REGISTRY = CollectorRegistry(auto_describe=True)

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 80, 160)

HTTP_REQUESTS = Counter(
    "researchlens_http_requests_total", "HTTP requests", ["method", "route", "status"], registry=REGISTRY
)
HTTP_LATENCY = Histogram(
    "researchlens_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
HTTP_IN_PROGRESS = Gauge(
    "researchlens_http_requests_in_progress", "Requests being handled", ["method"], registry=REGISTRY
)
HTTP_ERRORS = Counter(
    "researchlens_http_errors_total", "Responses with status >= 500, or unhandled", ["route"], registry=REGISTRY
)

RETRIEVAL_LATENCY = Histogram(
    "researchlens_retrieval_duration_seconds",
    "Retrieval (memory, search, rerank) per question",
    ["backend"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
RERANK_LATENCY = Histogram(
    "researchlens_rerank_duration_seconds",
    "Cross-encoder time per question",
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
GENERATION_LATENCY = Histogram(
    "researchlens_generation_duration_seconds",
    "LLM generation per answer",
    ["model"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
TIME_TO_FIRST_TOKEN = Histogram(
    "researchlens_llm_first_token_seconds",
    "Time to the first streamed token",
    ["model"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
LLM_TOKENS = Counter("researchlens_llm_tokens_total", "Tokens reported by Ollama", ["model", "kind"], registry=REGISTRY)
ANSWERS = Counter(
    "researchlens_answers_total", "Answers by outcome", ["outcome"], registry=REGISTRY
)  # cited, uncited, refused, cached, cancelled, failed
CACHE_REQUESTS = Counter("researchlens_cache_requests_total", "Cache lookups", ["cache", "result"], registry=REGISTRY)
RATE_LIMITED = Counter("researchlens_rate_limited_total", "Requests refused with 429", ["limit"], registry=REGISTRY)
SLOT_WAIT = Histogram(
    "researchlens_slot_wait_seconds", "Wait for a model slot", ["resource"], buckets=LATENCY_BUCKETS, registry=REGISTRY
)
SLOTS_BUSY = Gauge("researchlens_slots_busy", "Model slots in use", ["resource"], registry=REGISTRY)

TASKS = Counter("researchlens_tasks_total", "Background tasks by result", ["task", "status"], registry=REGISTRY)
TASK_LATENCY = Histogram(
    "researchlens_task_duration_seconds",
    "Background task duration",
    ["task"],
    buckets=LATENCY_BUCKETS + (320, 640, 1280),
    registry=REGISTRY,
)
INGEST_STAGE = Histogram(
    "researchlens_ingest_stage_seconds",
    "Time per ingestion stage",
    ["stage"],
    buckets=LATENCY_BUCKETS + (320, 640),
    registry=REGISTRY,
)


class ProcessCollector:
    """Memory and CPU of this process (psutil; works on Windows too, unlike the default)."""

    def __init__(self):
        import psutil

        self.process = psutil.Process(os.getpid())
        self.process.cpu_percent(None)

    def collect(self):
        rss = GaugeMetricFamily("researchlens_process_resident_memory_bytes", "Resident memory", labels=["pid"])
        rss.add_metric([str(self.process.pid)], self.process.memory_info().rss)
        yield rss
        cpu = GaugeMetricFamily("researchlens_process_cpu_percent", "CPU use since the last scrape", labels=["pid"])
        cpu.add_metric([str(self.process.pid)], self.process.cpu_percent(None))
        yield cpu
        threads = GaugeMetricFamily("researchlens_process_threads", "Threads", labels=["pid"])
        threads.add_metric([str(self.process.pid)], self.process.num_threads())
        yield threads


class StateCollector:
    """Rows by status, read from the database at scrape time (documents and jobs)."""

    def __init__(self, read_counts):
        self.read_counts = read_counts  # () -> {"documents": {...}, "jobs": {...}}

    def collect(self):
        try:
            counts = self.read_counts()
        except Exception:
            return
        for name, by_status in counts.items():
            family = GaugeMetricFamily(f"researchlens_{name}", f"{name} by status", labels=["status"])
            for status, n in sorted(by_status.items()):
                family.add_metric([status], n)
            yield family


_registered: set[str] = set()


def register_once(name: str, collector) -> None:
    if name not in _registered:
        REGISTRY.register(collector)
        _registered.add(name)


def render() -> bytes:
    return generate_latest(REGISTRY)


class Timer:
    def __init__(self):
        self.started = time.perf_counter()

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.started
