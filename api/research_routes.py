# Research mode over HTTP (Phase 5). Opt-in: nothing here runs unless /research/* is called.
# The service is created on first use and reused (it shares the server's pipeline and its
# models); every request builds its own scope, resolution and findings.

import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse

from api.routes import RAW_DIR, lock as pipeline_lock
from api.schemas import BackfillRequest, ResearchRequest, ResearchResponse
from config import settings
from src.research.graph_retrieval import GraphRequired
from src.research.service import ResearchService, ScopeError

router = APIRouter(prefix="/research")
_init = threading.Lock()


def service(request: Request) -> ResearchService:
    state = request.app.state
    with _init:
        if getattr(state, "research", None) is None:
            state.research = ResearchService(state.pipeline, RAW_DIR, settings.RESEARCH_DIR)
    return state.research


@router.get("/status")
def status(request: Request):
    svc = service(request)
    with pipeline_lock:
        return svc.status()


@router.post("/backfill")
def backfill(request: Request, body: BackfillRequest):
    svc = service(request)
    with pipeline_lock:
        try:
            return svc.backfill(body.sources, body.max_units, progress=None)
        except RuntimeError as e:
            raise HTTPException(503, str(e))


def _ask(svc, body: ResearchRequest, **kw):
    try:
        with pipeline_lock:
            return svc.ask(body.question, body.sources, body.graph, body.multihop, body.require_graph,
                           body.generate, **kw)
    except ScopeError as e:
        raise HTTPException(404, str(e))
    except GraphRequired as e:
        raise HTTPException(503, str(e))


@router.post("/ask", response_model=ResearchResponse)
def ask(request: Request, body: ResearchRequest):
    return _ask(service(request), body)


@router.post("/report")
def report(request: Request, body: ResearchRequest, background: BackgroundTasks):
    svc = service(request)
    # A fresh file per request, deleted once it has been sent
    path = Path(settings.RESEARCH_DIR) / "reports" / f"{uuid.uuid4().hex}.pdf"
    try:
        with pipeline_lock:
            svc.report(body.question, path, body.sources, body.graph, body.generate)
    except ScopeError as e:
        raise HTTPException(404, str(e))
    background.add_task(path.unlink, missing_ok=True)
    return FileResponse(path, media_type="application/pdf", filename="research_report.pdf")
