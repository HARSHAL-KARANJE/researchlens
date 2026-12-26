# Redis-backed cache and rate limiter (fakeredis speaks the Redis protocol in-process),
# the in-memory fallbacks, key scoping and failure behaviour.

import time

import fakeredis
import numpy as np
import pytest

from src.cache.cache import Cache, MemoryBackend, RedisBackend
from src.cache.ratelimit import MemoryCounter, RateLimiter, RedisCounter, parse_limits


@pytest.fixture(params=["memory", "redis"])
def cache(request):
    if request.param == "memory":
        return Cache(MemoryBackend())
    return Cache(RedisBackend(fakeredis.FakeRedis()))


def test_query_vectors_round_trip_and_count_hits(cache):
    v = np.arange(384, dtype="float32")
    assert cache.get_vector("m", "q") is None
    cache.set_vector("m", "q", v)
    assert np.array_equal(cache.get_vector("m", "q"), v)
    assert cache.get_vector("other-model", "q") is None
    assert cache.stats["embedding"] == {"hit": 1, "miss": 2, "error": 0}


def test_answer_keys_change_with_every_scope_part():
    base = {"owner": "a", "docs": [("d", "v1", "t1")], "question": "q", "history": [], "k": 3}
    keys = {Cache.answer_key("a", base)}
    for change in (
        {"owner": "b"},
        {"docs": [("d", "v2", "t1")]},
        {"docs": [("d", "v1", "t2")]},
        {"question": "q2"},
        {"history": [["q0", "a0"]]},
        {"k": 4},
    ):
        keys.add(Cache.answer_key("a", {**base, **change}))
    assert len(keys) == 7
    assert Cache.answer_key("a", base).startswith("rl:u:a:ans:")


def test_purge_owner_removes_only_that_owners_answers(cache):
    cache.set_json("answer", Cache.answer_key("a", {"x": 1}), {"v": 1})
    cache.set_json("answer", Cache.answer_key("b", {"x": 1}), {"v": 2})
    cache.set_vector("m", "q", np.zeros(4, dtype="float32"))
    assert cache.purge_owner("a") == 1
    assert cache.get_json("answer", Cache.answer_key("a", {"x": 1})) is None
    assert cache.get_json("answer", Cache.answer_key("b", {"x": 1})) == {"v": 2}
    assert cache.get_vector("m", "q") is not None


def test_ttl_expires_entries():
    backend = MemoryBackend()
    backend.set("k", b"v", ex=1)
    assert backend.get("k") == b"v"
    backend._data["k"] = (time.time() - 1, b"v")
    assert backend.get("k") is None
    r = fakeredis.FakeRedis()
    Cache(RedisBackend(r)).set_json("answer", "rl:u:a:ans:x", {"a": 1}, ttl=30)
    assert 0 < r.ttl("rl:u:a:ans:x") <= 30


def test_a_broken_cache_never_breaks_a_request():
    class Down:
        def get(self, key):
            raise ConnectionError("redis down")

        def set(self, key, value, ex):
            raise ConnectionError("redis down")

        def delete_prefix(self, prefix):
            raise ConnectionError("redis down")

        def ping(self):
            return False

    cache = Cache(Down())
    assert cache.get_json("answer", "k") is None
    cache.set_json("answer", "k", {"a": 1})  # no exception
    assert cache.purge_owner("a") == 0
    assert cache.stats["answer"]["error"] == 1


def test_disabled_cache_stores_nothing():
    cache = Cache(MemoryBackend(), enabled=False)
    cache.set_json("answer", "k", {"a": 1})
    assert cache.get_json("answer", "k") is None


def test_parse_limits():
    assert parse_limits("auth:10/60, ask:30/120") == {
        "auth": parse_limits("auth:10/60")["auth"],
        "ask": parse_limits("ask:30/120")["ask"],
    }
    assert parse_limits("ask:30/120")["ask"].seconds == 120


@pytest.mark.parametrize("counter", ["memory", "redis"])
def test_fixed_window_limit(counter):
    c = MemoryCounter() if counter == "memory" else RedisCounter(fakeredis.FakeRedis())
    limiter = RateLimiter(c, parse_limits("ask:3/60"))
    decisions = [limiter.check("ask", "u:1") for _ in range(5)]
    assert [d.allowed for d in decisions] == [True, True, True, False, False]
    assert decisions[2].remaining == 0 and decisions[3].retry_after > 0
    assert limiter.check("ask", "u:2").allowed  # other subject, own budget
    assert limiter.check("unknown", "u:1").allowed  # no rule = no limit


def test_redis_counters_are_shared_between_processes():
    r = fakeredis.FakeRedis()
    first, second = (
        RateLimiter(RedisCounter(r), parse_limits("ask:2/60")),
        RateLimiter(RedisCounter(r), parse_limits("ask:2/60")),
    )
    assert first.check("ask", "u:1").allowed and second.check("ask", "u:1").allowed
    assert not first.check("ask", "u:1").allowed
    assert all(0 < r.ttl(k) <= 60 for k in r.keys("rl:rate:*"))


def test_limiter_fails_open_when_redis_is_down():
    class Down:
        def hit(self, key, seconds):
            raise ConnectionError("down")

    assert RateLimiter(Down(), parse_limits("ask:1/60")).check("ask", "u:1").allowed


def test_x_forwarded_for_is_only_trusted_from_the_proxy(monkeypatch):
    import config.settings as cfg
    from api.v1.deps import client_ip

    class Req:
        def __init__(self, peer, xff):
            self.client = type("C", (), {"host": peer})()
            self.headers = {"x-forwarded-for": xff} if xff else {}

    monkeypatch.setattr(cfg, "TRUSTED_PROXIES", "10.0.0.0/8,127.0.0.1")
    assert client_ip(Req("10.0.0.5", "203.0.113.7")) == "203.0.113.7"
    assert client_ip(Req("10.0.0.5", "198.51.100.1, 203.0.113.7, 10.0.0.9")) == "203.0.113.7"
    # From an untrusted peer the header is ignored (it could be forged)
    assert client_ip(Req("198.51.100.9", "1.2.3.4")) == "198.51.100.9"


def test_query_embedding_cache_is_used_by_the_retriever(monkeypatch):
    from src.embeddings import embedding_model

    cache = Cache(MemoryBackend())
    embedding_model.set_query_cache(cache)
    try:
        calls = {"n": 0}
        real = embedding_model.get_model()

        class Counting:
            def encode(self, *a, **k):
                calls["n"] += 1
                return real.encode(*a, **k)

        monkeypatch.setattr(embedding_model, "get_model", lambda: Counting())
        first = embedding_model.embed_query("What is BERT?")
        second = embedding_model.embed_query("What is BERT?")
        assert calls["n"] == 1 and np.array_equal(first, second)
    finally:
        embedding_model.set_query_cache(None)
