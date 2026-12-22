# Structured logging: one JSON object per line, so logs can be searched and measured.
#
#   from src.utils.logger import get_logger, request_id
#   log = get_logger(__name__)
#   log.info("ask", extra={"fields": {"total_ms": 812, "llm_calls": 1}})
#   -> {"time": "...", "level": "INFO", "logger": "src.pipeline", "event": "ask",
#       "request_id": "3f2a...", "total_ms": 812, "llm_calls": 1}
#
# Privacy: by default no question text, answers or document text are logged, only
# sizes, timings and decisions. Set RESEARCHLENS_LOG_CONTENT=true to include text
# while debugging.

import json
import logging
import sys
import time
import uuid
from contextvars import ContextVar

from config.settings import LOG_CONTENT, LOG_LEVEL

# The id of the request being handled (set by the API for each request)
request_id: ContextVar[str] = ContextVar("request_id", default="-")


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "request_id": request_id.get(),
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured
    if not _configured:
        root = logging.getLogger("researchlens")
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
        root.setLevel(LOG_LEVEL)
        # Don't pass records to the root logger too (uvicorn would print them twice)
        root.propagate = False
        _configured = True
    return logging.getLogger(f"researchlens.{name}")


# Text is logged only when allowed; otherwise just its length
def content(text: str) -> str | int:
    return text if LOG_CONTENT else len(text)
