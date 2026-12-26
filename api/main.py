# The ResearchLens API.
#
#   /api/v1/...   the multi-user platform (Phase 6): accounts, document library, chat with
#                 streaming, conversations, research mode per user, admin, health
#   /metrics      Prometheus
#   /ask, /upload, /health, /session, /research/*
#                 the single-user Phase 1-5 API, kept for local use and the existing tests;
#                 RESEARCHLENS_LEGACY_API=false (as in docker-compose) removes it
#
# Run:  uvicorn api.main:app --port 8000

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import config.settings as cfg
from api.v1 import admin, auth, chat, documents, projects, research, system
from src.core.errors import AppError
from src.observability import metrics
from src.utils.logger import get_logger, new_request_id, request_id

log = get_logger("api")


def route_template(scope: dict) -> str:
    """The matched route's path TEMPLATE with its router prefix (/api/v1/documents/{document_id}),
    a low-cardinality metrics label. "unmatched" for 404s, so random URLs add no label values."""
    context = (scope.get("fastapi") or {}).get("effective_route_context")
    if context is not None and getattr(context, "path", None):
        return context.path
    route = scope.get("route")
    return getattr(route, "path", None) or "unmatched"


def check_production_settings() -> None:
    if cfg.ENVIRONMENT != "production":
        return
    problems = []
    if len(cfg.JWT_SECRET) < 32:
        problems.append("RESEARCHLENS_JWT_SECRET must be set (32+ characters)")
    if cfg.DATABASE_URL.startswith("sqlite"):
        problems.append("use PostgreSQL (RESEARCHLENS_DATABASE_URL) in production")
    if cfg.LEGACY_API:
        problems.append("RESEARCHLENS_LEGACY_API must be false in production (it has no login)")
    if problems:
        raise RuntimeError("Refusing to start: " + "; ".join(problems))


def run_migrations() -> None:
    from alembic import command
    from alembic.config import Config
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root / "migrations"))
    config.set_main_option("sqlalchemy.url", cfg.DATABASE_URL.replace("%", "%%"))
    config.attributes["configure_logger"] = False   # keep the app's JSON logging as it is
    command.upgrade(config, "head")


def start_platform(app: FastAPI, platform=None):
    """Everything /api/v1 needs. Tests call it with their own platform."""
    from src.db import repositories
    from src.db.session import session_scope
    from src.embeddings import embedding_model
    from src.services.container import build_platform
    from src.services.resources import configure_torch

    platform = platform or build_platform()
    app.state.platform = platform
    embedding_model.set_query_cache(platform.cache)
    configure_torch()

    def counts():
        with session_scope() as s:
            return {"documents": repositories.DocumentRepository(s).counts_by_status(),
                    "jobs": repositories.JobRepository(s).counts_by_status()}

    metrics.register_once("process", metrics.ProcessCollector())
    metrics.register_once("state", metrics.StateCollector(counts))
    return platform


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_production_settings()
    from src.db.session import configure

    configure()
    if cfg.DB_MIGRATE_ON_START:
        run_migrations()
    platform = start_platform(app)
    if cfg.WARMUP_MODELS:
        from src.services.resources import warmup

        log.info("models warmed up", extra={"fields": warmup()})
    if cfg.INGEST_MODE == "inline":
        from src.services.ingestion import recover_unfinished

        recovered = recover_unfinished(platform)
        if recovered:
            log.info("requeued unfinished jobs", extra={"fields": {"jobs": recovered}})

    if cfg.LEGACY_API:
        from api.routes import RAW_DIR
        from src.agent.memory import Sessions
        from src.pipeline.rag_pipeline import INDEX_DIR, RAGPipeline

        pipeline = RAGPipeline()
        loaded, added = pipeline.sync_folder(str(RAW_DIR), INDEX_DIR)
        print(f"Index {'loaded from ' + INDEX_DIR if loaded else 'built'}; "
              f"newly indexed: {added or 'none'}; {len(pipeline.store.chunks)} chunks")
        app.state.pipeline = pipeline
        app.state.sessions = Sessions()
        app.state.research = None
    yield
    if platform.dispatcher is not None:
        platform.dispatcher.shutdown()
    platform.tracer.flush()


def create_app() -> FastAPI:
    app = FastAPI(title="ResearchLens", version="6.0.0", lifespan=lifespan,
                  description="Research assistant over your own PDFs, with verified citations.")

    v1 = "/api/v1"
    for module in (auth, documents, chat, projects, research, admin, system):
        app.include_router(module.router, prefix=v1)
    app.include_router(system.metrics_router)

    if cfg.LEGACY_API:
        from api.research_routes import router as research_router
        from api.routes import router as legacy_router

        app.include_router(legacy_router)
        app.include_router(research_router)

    origins = [o.strip() for o in cfg.CORS_ORIGINS.split(",") if o.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True,
                           allow_methods=["GET", "POST", "PATCH", "DELETE"],
                           allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
                           expose_headers=["X-Request-ID", "Retry-After", "X-Report-ID"])

    from src.security import oidc

    if oidc.enabled():
        # Authlib keeps the OAuth state and nonce in a signed session cookie
        from starlette.middleware.sessions import SessionMiddleware

        from src.security.tokens import secret

        app.add_middleware(SessionMiddleware, secret_key=secret(), same_site="lax", https_only=cfg.COOKIE_SECURE)

    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError):
        headers = {}
        if exc.status == 429 and exc.details.get("retry_after"):
            headers["Retry-After"] = str(exc.details["retry_after"])
        if exc.status == 401:
            headers["WWW-Authenticate"] = "Bearer"
        return JSONResponse({"detail": exc.message, "code": exc.code, **exc.details}, status_code=exc.status,
                            headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return JSONResponse({"detail": errors, "code": "validation_error"}, status_code=422)

    # Every request: an id (in every log line and the X-Request-ID header), metrics, security headers
    @app.middleware("http")
    async def observe(request: Request, call_next):
        token = request_id.set(request.headers.get("x-request-id", new_request_id())[:64])
        started = time.perf_counter()
        metrics.HTTP_IN_PROGRESS.labels(method=request.method).inc()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:
            log.exception("request failed", extra={"fields": {"path": request.url.path}})
            raise
        finally:
            template = route_template(request.scope)
            elapsed = time.perf_counter() - started
            metrics.HTTP_IN_PROGRESS.labels(method=request.method).dec()
            metrics.HTTP_REQUESTS.labels(method=request.method, route=template, status=str(status)).inc()
            metrics.HTTP_LATENCY.labels(method=request.method, route=template).observe(elapsed)
            if status >= 500:
                metrics.HTTP_ERRORS.labels(route=template).inc()
            rid = request_id.get()
            request_id.reset(token)
        response.headers["X-Request-ID"] = rid
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        if template != "/metrics":
            log.info("request", extra={"fields": {
                "method": request.method, "path": template, "status": status,
                "ms": round(1000 * elapsed, 1), "request_id": rid}})
        return response

    return app


app = create_app()
