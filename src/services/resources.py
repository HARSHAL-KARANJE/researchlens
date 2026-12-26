# Concurrency limits for the models (one process).
#
#   Models are loaded ONCE per process (module-level singletons: embedding model, reranker;
#   Ollama runs as its own service). Requests share them; these gates stop too many from
#   using them at once, which on a CPU only makes every request slower and can exhaust RAM.
#
#   retrieval: an anyio CapacityLimiter. Embedding, BM25, reranking and citation checks are
#              blocking CPU work, so they run in worker threads (never on the event loop),
#              at most RETRIEVAL_CONCURRENCY at a time.
#   llm:       an asyncio semaphore, LLM_CONCURRENCY generations at a time (Ollama on a
#              laptop generates one answer at a time anyway). A request waits at most
#              LLM_QUEUE_TIMEOUT_S for a slot, then gets 503 "busy" instead of hanging.

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

import anyio

import config.settings as cfg
from src.core.errors import Unavailable
from src.observability import metrics


class Slots:
    def __init__(
        self,
        retrieval: int = cfg.RETRIEVAL_CONCURRENCY,
        llm: int = cfg.LLM_CONCURRENCY,
        llm_timeout: float = cfg.LLM_QUEUE_TIMEOUT_S,
    ):
        self.retrieval = anyio.CapacityLimiter(max(1, retrieval))
        self._llm_size = max(1, llm)
        self._llm: asyncio.Semaphore | None = None
        self.llm_timeout = llm_timeout
        self.llm_busy = 0

    async def run_cpu(self, fn, *args, **kwargs):
        """Run blocking model work in a thread, at most `retrieval` at once."""
        started = time.perf_counter()

        def timed():
            metrics.SLOT_WAIT.labels(resource="retrieval").observe(time.perf_counter() - started)
            metrics.SLOTS_BUSY.labels(resource="retrieval").inc()
            try:
                return fn(*args, **kwargs)
            finally:
                metrics.SLOTS_BUSY.labels(resource="retrieval").dec()

        return await anyio.to_thread.run_sync(timed, limiter=self.retrieval)

    @asynccontextmanager
    async def llm_slot(self):
        if self._llm is None:  # created inside the running event loop
            self._llm = asyncio.Semaphore(self._llm_size)
        started = time.perf_counter()
        try:
            await asyncio.wait_for(self._llm.acquire(), timeout=self.llm_timeout)
        except asyncio.TimeoutError as e:
            raise Unavailable("All answer slots are busy; try again shortly.") from e
        metrics.SLOT_WAIT.labels(resource="llm").observe(time.perf_counter() - started)
        metrics.SLOTS_BUSY.labels(resource="llm").inc()
        self.llm_busy += 1
        try:
            yield
        finally:
            self.llm_busy -= 1
            metrics.SLOTS_BUSY.labels(resource="llm").dec()
            self._llm.release()


def configure_torch() -> None:
    if cfg.TORCH_THREADS:
        import torch

        torch.set_num_threads(cfg.TORCH_THREADS)


def warmup() -> dict:
    """Load the embedding model and the reranker now (instead of on the first question)."""
    from src.embeddings.embedding_model import get_model
    from src.retrieval.reranker import Reranker

    started = time.perf_counter()
    get_model().encode(["warm up"], normalize_embeddings=True)
    Reranker().score("warm up", ["warm up"])
    return {"seconds": round(time.perf_counter() - started, 2)}
