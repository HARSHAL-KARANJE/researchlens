# Document library: upload, list, download, delete, reindex. Ownership is enforced in every
# function through the repositories (owner id in every query).

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

import pymupdf

import config.settings as cfg
from src.core.errors import Conflict, InvalidInput, PayloadTooLarge, Unavailable
from src.db.models import Document, ProcessingJob
from src.db.repositories import DocumentRepository, JobRepository
from src.db.session import session_scope
from src.storage.objects import document_key
from src.utils.logger import get_logger

log = get_logger("documents")


@dataclass
class UploadResult:
    document: Document
    job: ProcessingJob | None
    duplicate: bool


def clean_filename(name: str) -> str:
    # Keep only the last path part and safe characters; it is shown in citations
    name = Path((name or "").replace("\\", "/")).name.strip()
    safe = "".join(ch for ch in name if ch.isalnum() or ch in " ._-()+[]").strip(" .")
    if not safe.lower().endswith(".pdf"):
        raise InvalidInput("Only .pdf files are accepted.")
    # At most 200 characters, keeping the extension (a cut-off ".pdf" would break citations)
    return safe if len(safe) <= 200 else safe[:196].rstrip(" .") + ".pdf"


def validate_pdf(data: bytes) -> int:
    limit = int(cfg.MAX_UPLOAD_MB * 1024 * 1024)
    if len(data) > limit:
        raise PayloadTooLarge(f"File is larger than {cfg.MAX_UPLOAD_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise InvalidInput("This file is not a valid PDF.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise InvalidInput("Password-protected PDFs are not supported.")
            return doc.page_count
    except InvalidInput:
        raise
    except Exception as e:
        raise InvalidInput(f"Could not read this PDF: {e}") from e


def upload(platform, owner_id: uuid.UUID, filename: str, data: bytes) -> UploadResult:
    name = clean_filename(filename)
    pages = validate_pdf(data)
    sha = hashlib.sha256(data).hexdigest()

    with session_scope() as s:
        docs, jobs = DocumentRepository(s), JobRepository(s)
        existing = docs.by_hash(owner_id, sha)
        if existing is not None:
            # The same content again: no second copy, no second job
            return UploadResult(existing, jobs.latest_for(existing.id), duplicate=True)
        doc_id = uuid.uuid4()
        key = document_key(owner_id, doc_id)
        doc = Document(
            id=doc_id,
            owner_id=owner_id,
            filename=docs.unique_name(owner_id, name),
            sha256=sha,
            size_bytes=len(data),
            page_count=pages,
            object_key=key,
            status="queued",
        )
        try:
            platform.objects.put(key, data)
        except Exception as e:
            raise Unavailable(f"Object storage unavailable: {e}") from e
        try:
            docs.add(doc)
            job = jobs.create(doc, "ingest")
        except Exception:
            platform.objects.delete(key)  # do not leave an orphan file behind
            raise
        job_id = job.id
    # Dispatched only after the commit, so the worker finds the rows
    _dispatch(platform, job_id)
    with session_scope() as s:
        return UploadResult(DocumentRepository(s).get_owned(doc_id, owner_id), JobRepository(s).get(job_id), False)


def _dispatch(platform, job_id: uuid.UUID) -> None:
    try:
        task_id = platform.dispatcher.submit(job_id)
    except Exception as e:
        with session_scope() as s:
            job = JobRepository(s).get(job_id)
            if job is not None:
                job.status, job.error = "failed", f"Could not queue the job: {e}"
                doc = DocumentRepository(s).get_any(job.document_id)
                if doc is not None:
                    doc.status, doc.error = "failed", "Could not queue processing; try reindexing."
        raise Unavailable(f"The task queue is unavailable: {e}") from e
    with session_scope() as s:
        job = JobRepository(s).get(job_id)
        if job is not None and job.task_id is None:
            job.task_id = task_id[:64]


def reindex(platform, owner_id: uuid.UUID, document_id: uuid.UUID) -> ProcessingJob:
    with session_scope() as s:
        docs, jobs = DocumentRepository(s), JobRepository(s)
        doc = docs.get_owned(document_id, owner_id)
        if doc.status == "deleting":
            raise Conflict("The document is being deleted.")
        if jobs.active_for(doc.id):
            raise Conflict("The document is already being processed.")
        doc.status = "queued"
        job_id = jobs.create(doc, "reindex").id
    _dispatch(platform, job_id)
    with session_scope() as s:
        return JobRepository(s).get_owned(job_id, owner_id)


def delete(platform, owner_id: uuid.UUID, document_id: uuid.UUID) -> dict:
    """Vectors first (so nothing can be retrieved any more), then the file, then the rows.
    If the vector database is down, nothing is deleted and the caller gets 503."""
    with session_scope() as s:
        doc = DocumentRepository(s).get_owned(document_id, owner_id)
        previous = doc.status
        doc.status = "deleting"
        key = doc.object_key
    try:
        removed = platform.vectors.delete_document(str(owner_id), str(document_id))
    except Exception as e:
        with session_scope() as s:
            doc = DocumentRepository(s).get_owned(document_id, owner_id)
            doc.status = previous
        raise Unavailable(f"Vector database unavailable: {e}") from e
    try:
        platform.objects.delete(key)
    except Exception as e:
        log.warning("object delete failed (will be orphaned)", extra={"fields": {"error": str(e)}})
    with session_scope() as s:
        doc = DocumentRepository(s).get_owned(document_id, owner_id)
        DocumentRepository(s).delete(doc)
    platform.invalidate_owner(str(owner_id))
    return {"deleted": str(document_id), "vectors_removed": removed}


def read_original(platform, owner_id: uuid.UUID, document_id: uuid.UUID) -> tuple[str, bytes]:
    with session_scope() as s:
        doc = DocumentRepository(s).get_owned(document_id, owner_id)
        name, key = doc.filename, doc.object_key
    try:
        return name, platform.objects.get(key)
    except FileNotFoundError as e:
        raise Conflict("The original file is missing from storage.") from e
