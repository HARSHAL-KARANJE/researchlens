# LLM tracing: one trace per question with a span per pipeline stage (memory rewrite,
# retrieval, reranking, routing / decomposition decisions, generation, verification).
#
# Backends:
#   Langfuse (self-hosted by default: LANGFUSE_HOST=http://localhost:3000), on only when
#   both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set
#   otherwise a no-op tracer (the structured logs still record every stage)
#
# Privacy: by default NO prompt, question, answer or document text leaves the process. A
# span gets only sizes, timings, counts, model names, chunk ids and a hashed user id. Set
# TRACE_CONTENT=true only for a Langfuse you host yourself.

from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager
from typing import Any, Iterator

import config.settings as cfg
from src.utils.logger import get_logger

log = get_logger("tracing")


def hash_user(user_id: str) -> str:
    return hashlib.sha256(f"researchlens:{user_id}".encode()).hexdigest()[:16]


def redact(value: Any) -> Any:
    """What a span may carry: text becomes its length; structures are redacted inside."""
    if cfg.TRACE_CONTENT:
        return value
    if isinstance(value, str):
        return {"chars": len(value)}
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value[:50]]
    return value


class Span:
    def __init__(self, handle=None, name: str = ""):
        self.handle = handle
        self.name = name
        self.started = time.perf_counter()
        self.data: dict[str, Any] = {}

    def update(self, **fields) -> None:
        self.data.update(fields)
        if self.handle is not None:
            try:
                kwargs: dict[str, Any] = {}
                for key in ("input", "output"):
                    if key in fields:
                        kwargs[key] = redact(fields.pop(key))
                for key in ("model", "usage_details", "level", "status_message"):
                    if key in fields:
                        kwargs[key] = fields.pop(key)
                if fields:
                    kwargs["metadata"] = redact(fields)
                self.handle.update(**kwargs)
            except Exception as e:  # tracing must never break a request
                log.warning("trace update failed", extra={"fields": {"error": str(e)}})

    @property
    def ms(self) -> float:
        return round(1000 * (time.perf_counter() - self.started), 1)


class Tracer:
    def __init__(self, client=None):
        self.client = client

    @property
    def enabled(self) -> bool:
        return self.client is not None

    @contextmanager
    def span(self, name: str, parent: Span | None = None, as_type: str = "span", **fields) -> Iterator[Span]:
        handle = None
        if self.client is not None:
            try:
                owner = parent.handle if parent is not None and parent.handle is not None else self.client
                kwargs = {"name": name, "as_type": as_type}
                if "model" in fields:
                    kwargs["model"] = fields.pop("model")
                if "input" in fields:
                    kwargs["input"] = redact(fields.pop("input"))
                if fields:
                    kwargs["metadata"] = redact(fields)
                handle = owner.start_observation(**kwargs)
            except Exception as e:
                log.warning("trace start failed", extra={"fields": {"error": str(e)}})
                handle = None
        span = Span(handle, name)
        try:
            yield span
        except BaseException as e:
            span.update(level="ERROR", status_message=type(e).__name__)
            raise
        finally:
            if handle is not None:
                try:
                    handle.update(metadata={"ms": span.ms})
                    handle.end()
                except Exception:
                    pass

    def flush(self) -> None:
        if self.client is not None:
            try:
                self.client.flush()
            except Exception:
                pass


def open_tracer() -> Tracer:
    if not (cfg.LANGFUSE_PUBLIC_KEY and cfg.LANGFUSE_SECRET_KEY):
        return Tracer(None)
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=cfg.LANGFUSE_PUBLIC_KEY,
            secret_key=cfg.LANGFUSE_SECRET_KEY,
            host=cfg.LANGFUSE_HOST,
            environment=cfg.ENVIRONMENT,
            # Second safety net: the SDK masks anything that still looks like content
            mask=None if cfg.TRACE_CONTENT else (lambda data, **_: redact(data)),
        )
        log.info("langfuse tracing on", extra={"fields": {"host": cfg.LANGFUSE_HOST, "content": cfg.TRACE_CONTENT}})
        return Tracer(client)
    except Exception as e:
        log.warning("langfuse unavailable, tracing off", extra={"fields": {"error": str(e)}})
        return Tracer(None)
