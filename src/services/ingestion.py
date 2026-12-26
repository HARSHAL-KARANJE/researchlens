# Document ingestion: PDF in object storage -> chunks -> vectors -> vector database.
#
# Runs in a background worker (a Celery worker, or a thread in the API process when
# INGEST_MODE=inline), never in the request that uploaded the file.
#
#   1. parsing + chunking  RAGPipeline.extract: the SAME code as Phases 1-5 (sections,
#                          parent-child chunks, OCR of scanned pages, tables / figures if on)
#   2. embedding           bge-small, in batches, progress reported to the job row
#   3. indexing            old vectors of the document removed, new ones upserted
#
# Idempotent: chunk ids are derived from document id + content version + position + text,
# and a document is fully replaced in one step, so running the same job twice (a retry, a
# duplicate delivery) leaves exactly one copy. A job for a document that is already ready
# with the current settings and the full chunk count does nothing.
#
# Errors: a file without text or a broken PDF is permanent (no retry, status "failed"); a
# storage or vector-database outage is transient (raised again, Celery retries with backoff).

from __future__ import annotations

import tempfile
import time
import uuid
from concurrent.futures import Future
from pathlib import Path

import config.settings as cfg
from src.cache.cache import digest
from src.core.errors import AppError
from src.db.repositories import DocumentRepository, JobRepository, utcnow
from src.db.session import session_scope
from src.observability import metrics
from src.services import workflow
from src.utils.logger import get_logger
from src.vectors.base import ChunkRecord, chunk_id

log = get_logger("ingestion")

EMBED_BATCH = 32

_extractor = None


class PermanentIngestError(AppError):
    status, code = 422, "unprocessable_document"


class TransientIngestError(AppError):
    status, code = 503, "ingestion_retry"


def extractor():
    """One RAGPipeline per process, used only for its extract() step (no index of its own)."""
    global _extractor
    if _extractor is None:
        from src.pipeline.rag_pipeline import RAGPipeline

        _extractor = RAGPipeline()
    return _extractor


def index_settings() -> str:
    """Hash of everything that changes what is indexed (model, chunking, multimodal flags)."""
    return digest(extractor().settings())[:32]


def build_records(
    owner_id: str, document_id: str, version: str, parents: list[dict], chunks: list[dict], vectors
) -> list[ChunkRecord]:
    records = []
    for position, (chunk, vector) in enumerate(zip(chunks, vectors)):
        payload = {k: v for k, v in chunk.items() if k != "parent_id"}
        payload["position"] = position
        payload["version"] = version
        if "parent_id" in chunk:
            payload["parent_key"] = f"{document_id}:{chunk['parent_id']}"
            payload["parent_text"] = parents[chunk["parent_id"]]["text"]
        records.append(
            ChunkRecord(
                chunk_id(str(owner_id), document_id, version, position, chunk["text"]),
                str(owner_id),
                str(document_id),
                payload,
                vector,
            )
        )
    return records


def _update(job_id: uuid.UUID, **fields) -> None:
    with session_scope() as s:
        job = JobRepository(s).get(job_id)
        if job is not None:
            for key, value in fields.items():
                setattr(job, key, value)


def run_ingest(platform, job_id: uuid.UUID, attempt: int = 1, final_attempt: bool = True) -> dict:
    """Process one job. Returns a summary; raises TransientIngestError to ask for a retry."""
    from src.embeddings.embedding_model import embed_chunks
    from src.ingestion.chunking import search_text

    started = time.perf_counter()
    with session_scope() as s:
        jobs, docs = JobRepository(s), DocumentRepository(s)
        job = jobs.get(job_id)
        if job is None:
            return {"status": "missing"}
        doc = docs.get_any(job.document_id)
        if doc is None or doc.status == "deleting":
            job.status, job.finished_at = "cancelled", utcnow()
            return {"status": "cancelled"}
        if job.status in ("succeeded", "cancelled"):
            return {"status": job.status, "skipped": True}
        settings_now = index_settings()
        owner_id, document_id, version = str(doc.owner_id), str(doc.id), doc.version
        if (
            job.kind == "ingest"
            and doc.status == "ready"
            and doc.index_settings == settings_now
            and platform.vectors.count(owner_id, document_id) == doc.chunk_count > 0
        ):
            job.status, job.progress, job.finished_at = "succeeded", 100, utcnow()
            return {"status": "succeeded", "skipped": True}
        job.status, job.attempts, job.stage, job.progress = "running", attempt, "parsing", 5
        job.started_at = job.started_at or utcnow()
        job.error = None
        job.trace = []
        doc.status, doc.error = "processing", None
        filename, object_key, size_bytes = doc.filename, doc.object_key, doc.size_bytes

    # The workflow trace, written to the job row after every step so the UI can show it live
    trace: list[dict] = []

    def publish(new_step: dict | None = None, **fields) -> None:
        if new_step is not None:
            if trace and trace[-1]["id"] == new_step["id"]:
                trace[-1] = new_step
            else:
                trace.append(new_step)
        _update(job_id, trace=[dict(t) for t in trace], **fields)

    def mark_failed(error: str) -> None:
        for t in trace:
            if t["status"] == "running":
                t["status"] = "failed"
                t["details"] = {**t["details"], "error": error[:300]}
        try:
            publish()
        except Exception:  # noqa: BLE001 - the database may be the thing that failed
            pass

    try:
        # 1. Parse + chunk (from a temporary copy: the loader names chunks after the file)
        stage = time.perf_counter()
        try:
            data = platform.objects.get(object_key)
        except FileNotFoundError as e:
            raise PermanentIngestError("The original file is missing from storage.") from e
        except Exception as e:
            raise TransientIngestError(f"Object storage unavailable: {e}") from e
        publish(workflow.ingest_stored(platform, filename, size_bytes, None))
        steps: list[dict] = []
        with tempfile.TemporaryDirectory(prefix="rl-ingest-") as tmp:
            path = Path(tmp) / filename
            path.write_bytes(data)
            try:
                parents, chunks = extractor().extract(str(path), report=steps)
            except ValueError as e:
                raise PermanentIngestError(str(e).replace(str(path), filename)) from e
            except Exception as e:
                raise PermanentIngestError(f"Could not read this PDF: {e}") from e
        metrics.INGEST_STAGE.labels(stage="parse_chunk").observe(time.perf_counter() - stage)
        builders = {
            "parse": workflow.ingest_parse,
            "sections": workflow.ingest_sections,
            "chunk": workflow.ingest_chunk,
        }
        for info in steps:
            if info["step"] in builders:
                trace.append(builders[info["step"]](info))
        publish(workflow.ingest_embed(len(chunks), 0, None, True, EMBED_BATCH), stage="embedding", progress=20)

        # 2. Embed in batches, reporting progress (20% .. 85%)
        stage = time.perf_counter()
        texts = [search_text(c) for c in chunks]
        vectors = []
        for start in range(0, len(texts), EMBED_BATCH):
            vectors.extend(embed_chunks(texts[start : start + EMBED_BATCH]))
            done = min(len(texts), start + EMBED_BATCH)
            running = done < len(texts)
            elapsed = 1000 * (time.perf_counter() - stage)
            publish(
                workflow.ingest_embed(len(chunks), done, elapsed, running, EMBED_BATCH),
                progress=20 + int(65 * done / len(texts)),
            )
        metrics.INGEST_STAGE.labels(stage="embed").observe(time.perf_counter() - stage)

        # 3. Replace the document's vectors
        stage = time.perf_counter()
        publish(workflow.ingest_index(platform, len(chunks), None, True), stage="indexing", progress=90)
        records = build_records(owner_id, document_id, version, parents, chunks, vectors)
        try:
            platform.vectors.delete_document(owner_id, document_id)
            platform.vectors.upsert(records)
        except Exception as e:
            raise TransientIngestError(f"Vector database unavailable: {e}") from e
        metrics.INGEST_STAGE.labels(stage="index").observe(time.perf_counter() - stage)
        trace[-1] = workflow.ingest_index(platform, len(records), 1000 * (time.perf_counter() - stage), False)
        trace.append(workflow.ingest_bm25_note())

        pages = {c["page"] for c in chunks}
        with session_scope() as s:
            doc = DocumentRepository(s).get_any(uuid.UUID(document_id))
            job = JobRepository(s).get(job_id)
            if doc is None or doc.status == "deleting":
                # Deleted while we worked: remove what we just wrote
                platform.vectors.delete_document(owner_id, document_id)
                if job is not None:
                    job.status, job.finished_at = "cancelled", utcnow()
                return {"status": "cancelled"}
            doc.status, doc.chunk_count, doc.indexed_at = "ready", len(records), utcnow()
            doc.index_settings = settings_now
            doc.page_count = doc.page_count or (max(pages) if pages else None)
            if job is not None:
                job.status, job.stage, job.progress, job.finished_at = "succeeded", "done", 100, utcnow()
                trace.append(workflow.ingest_ready(len(records), time.perf_counter() - started))
                job.trace = [dict(t) for t in trace]
        platform.invalidate_owner(owner_id)
        seconds = time.perf_counter() - started
        metrics.TASKS.labels(task="ingest", status="succeeded").inc()
        metrics.TASK_LATENCY.labels(task="ingest").observe(seconds)
        log.info(
            "ingested",
            extra={
                "fields": {
                    "document_id": document_id,
                    "chunks": len(records),
                    "seconds": round(seconds, 2),
                    "attempt": attempt,
                }
            },
        )
        return {"status": "succeeded", "chunks": len(records), "seconds": round(seconds, 2)}

    except TransientIngestError as e:
        status = "failed" if final_attempt else "retrying"
        mark_failed(str(e))
        _fail(job_id, document_id, str(e), status, doc_failed=final_attempt)
        metrics.TASKS.labels(task="ingest", status=status).inc()
        raise
    except PermanentIngestError as e:
        mark_failed(e.message)
        _fail(job_id, document_id, e.message, "failed", doc_failed=True)
        metrics.TASKS.labels(task="ingest", status="failed").inc()
        return {"status": "failed", "error": e.message}
    except Exception as e:
        # Unknown error: treat as transient (retry), and as failed on the last attempt
        status = "failed" if final_attempt else "retrying"
        mark_failed(f"{type(e).__name__}: {e}")
        _fail(job_id, document_id, f"{type(e).__name__}: {e}", status, doc_failed=final_attempt)
        metrics.TASKS.labels(task="ingest", status=status).inc()
        raise TransientIngestError(str(e)) from e


def _fail(job_id: uuid.UUID, document_id: str, error: str, status: str, doc_failed: bool) -> None:
    with session_scope() as s:
        job = JobRepository(s).get(job_id)
        if job is not None:
            job.status, job.error = status, error[:2000]
            if status == "failed":
                job.finished_at = utcnow()
        doc = DocumentRepository(s).get_any(uuid.UUID(document_id))
        if doc is not None and doc.status != "deleting":
            doc.status = "failed" if doc_failed else "processing"
            doc.error = error[:2000] if doc_failed else None
    log.warning("ingest failed", extra={"fields": {"document_id": document_id, "status": status, "error": error[:300]}})


class InlineDispatcher:
    """INGEST_MODE=inline: one background thread in the API process, with the same retry
    policy as the Celery task. For a laptop without Redis; jobs queued here are lost if the
    process stops (they are picked up again by `recover()` at the next start)."""

    def __init__(self, platform, workers: int = 1, retries: int = cfg.CELERY_MAX_RETRIES, backoff: float = 2.0):
        from concurrent.futures import ThreadPoolExecutor

        self.platform = platform
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ingest")
        self.retries = retries
        self.backoff = backoff
        self.futures: dict[str, Future] = {}

    def submit(self, job_id: uuid.UUID) -> str:
        future = self.pool.submit(self._run, job_id)
        self.futures[str(job_id)] = future
        return f"inline-{job_id}"

    def _run(self, job_id: uuid.UUID) -> dict:
        for attempt in range(1, self.retries + 2):
            try:
                return run_ingest(self.platform, job_id, attempt, final_attempt=attempt > self.retries)
            except TransientIngestError:
                if attempt > self.retries:
                    return {"status": "failed"}
                time.sleep(self.backoff * 2 ** (attempt - 1))
        return {"status": "failed"}

    def wait(self, timeout: float = 120) -> None:
        for future in list(self.futures.values()):
            future.result(timeout=timeout)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


class CeleryDispatcher:
    def submit(self, job_id: uuid.UUID) -> str:
        from src.workers.tasks import process_document

        # task_id = job id: the broker deduplicates nothing, but logs and results line up
        result = process_document.apply_async(args=[str(job_id)], task_id=str(job_id))
        return result.id

    def shutdown(self) -> None:
        pass


def recover_unfinished(platform) -> int:
    """At startup (inline mode): queue again the jobs a stopped process left unfinished."""
    from sqlalchemy import select

    from src.db.models import ProcessingJob

    with session_scope() as s:
        ids = list(
            s.scalars(select(ProcessingJob.id).where(ProcessingJob.status.in_(("queued", "running", "retrying")))).all()
        )
    for job_id in ids:
        platform.dispatcher.submit(job_id)
    return len(ids)
