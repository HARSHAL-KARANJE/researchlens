# The composition root: builds every shared service once per process and hands them to the
# API (app.state.platform) and the workers. Swapping an implementation (FAISS <-> Qdrant,
# local <-> S3, memory <-> Redis, inline <-> Celery) is configuration, not code.

from __future__ import annotations

from dataclasses import dataclass, field

import config.settings as cfg
from src.cache.cache import Cache, RedisBackend, open_cache, redis_client
from src.cache.ratelimit import RateLimiter, open_rate_limiter
from src.observability.tracing import Tracer, open_tracer
from src.services.resources import Slots
from src.storage.objects import ObjectStore, open_object_store
from src.vectors.base import VectorIndex
from src.vectors.corpus import CorpusCache, open_vector_index


@dataclass
class Platform:
    vectors: VectorIndex
    objects: ObjectStore
    cache: Cache
    limiter: RateLimiter
    tracer: Tracer
    slots: Slots
    corpora: CorpusCache = field(default_factory=CorpusCache)
    dispatcher: object | None = None

    def invalidate_owner(self, owner_id: str) -> None:
        """A user's documents changed: drop their cached answers and in-memory views."""
        from src.services import research

        self.cache.purge_owner(str(owner_id))
        self.corpora.drop_owner(str(owner_id))
        research.drop(str(owner_id))

    def health(self) -> dict:
        checks = {}
        for name, probe in (("vectors", self.vectors.ping), ("objects", self.objects.ping), ("cache", self.cache.ping)):
            try:
                checks[name] = bool(probe())
            except Exception:
                checks[name] = False
        return checks


def build_platform(dispatcher: str | None = None, **overrides) -> Platform:
    cache = overrides.pop("cache", None) or open_cache()
    redis = cache.backend.r if isinstance(cache.backend, RedisBackend) else None
    if redis is None and cfg.REDIS_URL and "limiter" not in overrides:
        redis = redis_client()
    platform = Platform(
        vectors=overrides.pop("vectors", None) or open_vector_index(),
        objects=overrides.pop("objects", None) or open_object_store(),
        cache=cache,
        limiter=overrides.pop("limiter", None) or open_rate_limiter(redis),
        tracer=overrides.pop("tracer", None) or open_tracer(),
        slots=overrides.pop("slots", None) or Slots(),
    )
    mode = dispatcher or cfg.INGEST_MODE
    if mode == "celery":
        from src.services.ingestion import CeleryDispatcher

        platform.dispatcher = CeleryDispatcher()
    elif mode == "inline":
        from src.services.ingestion import InlineDispatcher

        platform.dispatcher = InlineDispatcher(platform)
    else:
        raise ValueError(f"unknown INGEST_MODE {mode!r} (inline or celery)")
    return platform
