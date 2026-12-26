# /api/v1/research: Phase 5 research mode for the logged-in user's documents only.

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import BaseModel, Field

from api.v1.deps import CurrentUser, current_user, get_platform, rate_limit
from src.core.errors import NotFound, Unavailable
from src.services import research
from src.storage.objects import report_key

router = APIRouter(prefix="/research", tags=["research"])


class ResearchIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=100)
    graph: bool = True
    multihop: bool = True
    generate: bool = False


@router.get("/status")
async def status(user: CurrentUser = Depends(current_user), platform=Depends(get_platform)):
    def run():
        svc, _ = research.service_for(platform, user.id)
        return svc.status()

    return await platform.slots.run_cpu(run)


@router.post("/backfill", dependencies=[rate_limit("upload")])
async def backfill(user: CurrentUser = Depends(current_user), platform=Depends(get_platform)):
    def run():
        svc, _ = research.service_for(platform, user.id)
        return svc.backfill(None, 0, progress=None)

    try:
        return await platform.slots.run_cpu(run)
    except RuntimeError as e:
        raise Unavailable(str(e)) from e


@router.post("/ask", dependencies=[rate_limit("ask")])
async def ask(body: ResearchIn, user: CurrentUser = Depends(current_user), platform=Depends(get_platform)):
    from src.research.graph_retrieval import GraphRequired
    from src.research.service import ScopeError

    def run():
        svc, refs = research.service_for(platform, user.id)
        return svc.ask(
            body.question, research.names_for(refs, body.document_ids), body.graph, body.multihop, False, body.generate
        )

    try:
        return await platform.slots.run_cpu(run)
    except ScopeError as e:
        raise NotFound(str(e)) from e
    except GraphRequired as e:
        raise Unavailable(str(e)) from e


@router.post("/report", dependencies=[rate_limit("ask")])
async def report(body: ResearchIn, user: CurrentUser = Depends(current_user), platform=Depends(get_platform)):
    import tempfile
    from pathlib import Path

    from src.research.service import ScopeError

    def run() -> tuple[str, bytes]:
        svc, refs = research.service_for(platform, user.id)
        with tempfile.TemporaryDirectory(prefix="rl-report-") as tmp:
            path = Path(tmp) / "report.pdf"
            svc.report(body.question, path, research.names_for(refs, body.document_ids), body.graph, body.generate)
            data = path.read_bytes()
        report_id = uuid.uuid4().hex
        # Kept in the user's own space in object storage
        platform.objects.put(report_key(user.id, report_id), data)
        return report_id, data

    try:
        report_id, data = await platform.slots.run_cpu(run)
    except ScopeError as e:
        raise NotFound(str(e)) from e
    return Response(
        data,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="research_report.pdf"',
            "X-Report-ID": report_id,
            "Cache-Control": "private, no-store",
        },
    )
