# Health checks and metrics.
#   /api/v1/health/live   the process is up (Docker / load balancer liveness)
#   /api/v1/health/ready  the database, vector store, object store and cache answer, and
#                         Ollama is reachable (readiness: send traffic here or not)
#   /metrics              Prometheus

from __future__ import annotations

import time

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from sqlalchemy import text

import config.settings as cfg
from src.db.session import engine
from src.observability import metrics

router = APIRouter(tags=["system"])
metrics_router = APIRouter()


@router.get("/health/live")
def live():
    return {"status": "ok"}


async def _ollama() -> bool:
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(cfg.OLLAMA_URL.replace("/api/generate", "/api/tags"))
            names = [m["name"] for m in response.json().get("models", [])]
            return cfg.LLM_MODEL in names
    except Exception:
        return False


@router.get("/health/ready")
async def ready(request: Request):
    import anyio

    started = time.perf_counter()

    def db_ok() -> bool:
        try:
            with engine().connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    checks = {"database": await anyio.to_thread.run_sync(db_ok)}
    checks.update(await anyio.to_thread.run_sync(request.app.state.platform.health))
    checks["llm"] = await _ollama()
    # The LLM is not required for readiness: search, uploads and history still work without it
    required = ("database", "vectors", "objects")
    ok = all(checks[name] for name in required)
    body = {
        "status": "ready" if ok else "not_ready",
        "checks": checks,
        "degraded": [k for k, v in checks.items() if not v],
        "ms": round(1000 * (time.perf_counter() - started), 1),
    }
    return JSONResponse(body, status_code=200 if ok else 503)


@metrics_router.get("/metrics", include_in_schema=False)
def prometheus():
    return Response(metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")
