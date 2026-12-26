# Rate limiting: a fixed window counter per (limit name, subject).
#
#   key = rl:rate:<name>:<subject>:<window number>    INCR, and EXPIRE on the first hit
#
# Redis does INCR + EXPIRE atomically in one MULTI/EXEC, so every API process shares the
# same counters. Subject = "u:<user id>" when logged in, else "ip:<client ip>".
# Limits come from RATE_LIMITS, e.g. "ask:30/60" = 30 questions per 60 s.
# If Redis is down the request is allowed (fail open) and the error is logged: an outage of
# the limiter should not take the whole API down.

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import config.settings as cfg
from src.observability import metrics
from src.utils.logger import get_logger

log = get_logger("ratelimit")


@dataclass(frozen=True)
class Limit:
    requests: int
    seconds: int


def parse_limits(text: str) -> dict[str, Limit]:
    limits = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, _, rule = part.partition(":")
        count, _, seconds = rule.partition("/")
        limits[name.strip()] = Limit(int(count), int(seconds))
    return limits


@dataclass
class Decision:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int


class MemoryCounter:
    def __init__(self):
        self._counts: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, seconds: int) -> int:
        now = time.time()
        with self._lock:
            count, expires = self._counts.get(key, (0, now + seconds))
            if expires < now:
                count, expires = 0, now + seconds
            self._counts[key] = (count + 1, expires)
            if len(self._counts) > 50000:  # drop expired entries now and then
                self._counts = {k: v for k, v in self._counts.items() if v[1] >= now}
            return count + 1


class RedisCounter:
    def __init__(self, client):
        self.r = client

    def hit(self, key: str, seconds: int) -> int:
        pipe = self.r.pipeline(transaction=True)
        pipe.incr(key)
        pipe.expire(key, seconds, nx=True)
        count, _ = pipe.execute()
        return int(count)


class RateLimiter:
    def __init__(self, counter, limits: dict[str, Limit], enabled: bool = True):
        self.counter = counter
        self.limits = limits
        self.enabled = enabled

    def check(self, name: str, subject: str) -> Decision:
        limit = self.limits.get(name)
        if not self.enabled or limit is None:
            return Decision(True, 0, 0, 0)
        window = int(time.time() // limit.seconds)
        key = f"rl:rate:{name}:{subject}:{window}"
        try:
            count = self.counter.hit(key, limit.seconds)
        except Exception as e:
            log.warning("rate limiter unavailable, allowing", extra={"fields": {"error": str(e)}})
            return Decision(True, limit.requests, limit.requests, 0)
        retry = int(limit.seconds - (time.time() % limit.seconds)) + 1
        allowed = count <= limit.requests
        if not allowed:
            metrics.RATE_LIMITED.labels(limit=name).inc()
        return Decision(allowed, limit.requests, max(0, limit.requests - count), retry)


def open_rate_limiter(redis_client=None) -> RateLimiter:
    counter = RedisCounter(redis_client) if redis_client is not None else MemoryCounter()
    return RateLimiter(counter, parse_limits(cfg.RATE_LIMITS), enabled=cfg.RATE_LIMIT_ENABLED)
