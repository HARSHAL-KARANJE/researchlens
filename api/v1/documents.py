# /api/v1/documents: the user's PDF library. Every route is scoped to the logged-in user.

from __future__ import annotations

import uuid
from urllib.parse import quote

import anyio
from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import Response

import config.settings as cfg
from api.v1.deps import CurrentUser, current_user, get_platform, rate_limit
from api.v1.schemas import DocumentOut, JobOut, UploadOut
from src.core.errors import PayloadTooLarge
from src.db.repositories import DocumentRepository, JobRepository
from src.db.session import session_scope
from src.services import documents as service

router = APIRouter(tags=["documents"])


@router.post("/documents", response_model=UploadOut, status_code=202, dependencies=[rate_limit("upload")])
async def upload(
    file: UploadFile = File(...), user: CurrentUser = Depends(current_user), platform=Depends(get_platform)
):
    # Read at most the limit + 1 byte (async: the event loop keeps serving others meanwhile)
    limit = int(cfg.MAX_UPLOAD_MB * 1024 * 1024)
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLarge(f"File is larger than {cfg.MAX_UPLOAD_MB} MB.")
    # Validation, hashing, storage and the database are blocking: a worker thread
    result = await anyio.to_thread.run_sync(service.upload, platform, user.id, file.filename or "", data)
    return UploadOut(
        document=DocumentOut.model_validate(result.document),
        job=JobOut.model_validate(result.job) if result.job else None,
        duplicate=result.duplicate,
    )


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(status: str | None = None, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        return [DocumentOut.model_validate(d) for d in DocumentRepository(s).list_owned(user.id, status)]


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: uuid.UUID, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        return DocumentOut.model_validate(DocumentRepository(s).get_owned(document_id, user.id))


@router.get("/documents/{document_id}/job", response_model=JobOut | None)
def latest_job(document_id: uuid.UUID, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        DocumentRepository(s).get_owned(document_id, user.id)
        job = JobRepository(s).latest_for(document_id)
        return JobOut.model_validate(job) if job else None


@router.get("/documents/{document_id}/file")
def download(document_id: uuid.UUID, user: CurrentUser = Depends(current_user), platform=Depends(get_platform)):
    name, data = service.read_original(platform, user.id, document_id)
    return Response(
        data,
        media_type="application/pdf",
        headers={
            # inline: the browser's PDF viewer opens it (the frontend jumps to #page=N)
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(name)}",
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete("/documents/{document_id}")
def delete_document(document_id: uuid.UUID, user: CurrentUser = Depends(current_user), platform=Depends(get_platform)):
    return service.delete(platform, user.id, document_id)


@router.post("/documents/{document_id}/reindex", response_model=JobOut, status_code=202)
def reindex(document_id: uuid.UUID, user: CurrentUser = Depends(current_user), platform=Depends(get_platform)):
    return JobOut.model_validate(service.reindex(platform, user.id, document_id))


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: uuid.UUID, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        return JobOut.model_validate(JobRepository(s).get_owned(job_id, user.id))
