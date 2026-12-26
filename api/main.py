# For running code at startup
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from api.research_routes import router as research_router
from api.routes import RAW_DIR, router
from src.agent.memory import Sessions
from src.pipeline.rag_pipeline import INDEX_DIR, RAGPipeline
from src.utils.logger import get_logger, new_request_id, request_id

log = get_logger("api")


# Runs once when the server starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    # One pipeline for the whole server, so the models load only once
    pipeline = RAGPipeline()

    # Load the saved index, and index only PDFs in data/raw that are new or changed
    loaded, added = pipeline.sync_folder(str(RAW_DIR), INDEX_DIR)
    print(f"Index {'loaded from ' + INDEX_DIR if loaded else 'built'}; "
          f"newly indexed: {added or 'none'}; {len(pipeline.store.chunks)} chunks")

    app.state.pipeline = pipeline
    # Chat history of each session (for follow-up questions)
    app.state.sessions = Sessions()
    # Research mode is created on first use (api/research_routes.py)
    app.state.research = None
    yield


app = FastAPI(title="ResearchLens", lifespan=lifespan)
app.include_router(router)
# Research mode (Phase 5): opt-in, only runs when /research/* is called
app.include_router(research_router)


# Every request gets an id: it appears in every log line and in the X-Request-ID header
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    token = request_id.set(request.headers.get("x-request-id", new_request_id())[:64])
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("request failed", extra={"fields": {"path": request.url.path}})
        raise
    finally:
        rid = request_id.get()
        request_id.reset(token)
    response.headers["X-Request-ID"] = rid
    log.info("request", extra={"fields": {
        "method": request.method, "path": request.url.path, "status": response.status_code,
        "ms": round(1000 * (time.perf_counter() - started), 1), "request_id": rid,
    }})
    return response
