# Caching (Redis, or in-process memory when REDIS_URL is empty).
#
# What is cached, and why it is safe:
#   query vectors   key = model + SHA-256(question text). A vector of a question reveals no
#                   document data, and it costs a model call (10-40 ms on CPU) to make.
#   answers         key = SHA-256 over: owner id, every selected document's id + content
#                   version + index time, the standalone question, the conversation turns
#                   the memory step reads, k, every retrieval flag, the embedding /
#                   reranker / LLM model names and LLM settings. Any difference = a
#                   different key, so a user can only ever get an answer computed from their
#                   own documents, in their current version.
#
# Invalidation: versioned keys (a changed document changes the key) + TTL, plus an explicit
# per-user purge on delete / reindex (SCAN over the user's key prefix).
# Hits and misses are counted per cache (Prometheus: researchlens_cache_requests_total).

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any

import numpy as np

import config.settings as cfg
from src.observability import metrics
from src.utils.logger import get_logger

log = get_logger("cache")

PREFIX = "rl:"


def digest(*parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class MemoryBackend:
    """Process-local stand-in for Redis (TTL + LRU bound). One process only."""

    def __init__(self, max_items: int = 5000):
        self._data: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_items = max_items

    def get(self, key: str) -> bytes | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires, value = item
            if expires < time.time():
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: str, value: bytes, ex: int) -> None:
        with self._lock:
            self._data[key] = (time.time() + ex, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def delete_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._data if k.startswith(prefix)]
            for k in keys:
                del self._data[k]
            return len(keys)

    def ping(self) -> bool:
        return True


class RedisBackend:
    def __init__(self, client):
        self.r = client

    def get(self, key: str) -> bytes | None:
        return self.r.get(key)

    def set(self, key: str, value: bytes, ex: int) -> None:
        self.r.set(key, value, ex=ex)

    def delete_prefix(self, prefix: str) -> int:
        count = 0
        for key in self.r.scan_iter(match=prefix + "*", count=500):
            count += self.r.delete(key)
        return count

    def ping(self) -> bool:
        try:
            return bool(self.r.ping())
        except Exception:
            return False


class Cache:
    def __init__(self, backend, enabled: bool = True):
        self.backend = backend
        self.enabled = enabled
        self.stats: dict[str, dict[str, int]] = {}

    def _count(self, name: str, result: str) -> None:
        self.stats.setdefault(name, {"hit": 0, "miss": 0, "error": 0})[result] += 1
        metrics.CACHE_REQUESTS.labels(cache=name, result=result).inc()

    def _get(self, name: str, key: str) -> bytes | None:
        if not self.enabled:
            return None
        try:
            value = self.backend.get(key)
        except Exception as e:
            # A cache outage must never break a request: count it, answer without the cache
            self._count(name, "error")
            log.warning("cache get failed", extra={"fields": {"cache": name, "error": str(e)}})
            return None
        self._count(name, "hit" if value is not None else "miss")
        return value

    def _set(self, name: str, key: str, value: bytes, ttl: int) -> None:
        if not self.enabled:
            return
        try:
            self.backend.set(key, value, ex=ttl)
        except Exception as e:
            log.warning("cache set failed", extra={"fields": {"cache": name, "error": str(e)}})

    # --- query vectors (used through src.embeddings.embedding_model.set_query_cache) ---

    def get_vector(self, model: str, text: str):
        raw = self._get("embedding", f"{PREFIX}emb:{digest(model, text)}")
        return None if raw is None else np.frombuffer(raw, dtype="float32").copy()

    def set_vector(self, model: str, text: str, vector) -> None:
        self._set(
            "embedding",
            f"{PREFIX}emb:{digest(model, text)}",
            np.asarray(vector, dtype="float32").tobytes(),
            cfg.EMBED_CACHE_TTL_S,
        )

    # --- answers (scoped to one owner) ---

    @staticmethod
    def answer_key(owner_id: str, scope: dict) -> str:
        return f"{PREFIX}u:{owner_id}:ans:{digest(scope)}"

    def get_json(self, name: str, key: str) -> Any | None:
        raw = self._get(name, key)
        return None if raw is None else json.loads(raw)

    def set_json(self, name: str, key: str, value: Any, ttl: int | None = None) -> None:
        self._set(name, key, json.dumps(value, default=str).encode("utf-8"), ttl or cfg.CACHE_TTL_S)

    def purge_owner(self, owner_id: str) -> int:
        try:
            return self.backend.delete_prefix(f"{PREFIX}u:{owner_id}:")
        except Exception as e:
            log.warning("cache purge failed", extra={"fields": {"error": str(e)}})
            return 0

    def ping(self) -> bool:
        return self.backend.ping()


def redis_client(url: str | None = None):
    import redis

    return redis.Redis.from_url(
        url or cfg.REDIS_URL, socket_timeout=2, socket_connect_timeout=2, health_check_interval=30
    )


def open_cache() -> Cache:
    backend = RedisBackend(redis_client()) if cfg.REDIS_URL else MemoryBackend()
    return Cache(backend, enabled=cfg.CACHE_ENABLED)
