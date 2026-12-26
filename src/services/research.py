# Phase 5 research mode (extraction, entity resolution, graph, multi-hop, comparisons,
# contradictions, PDF reports) for one user of the multi-user platform.
#
# The Phase 5 ResearchService is reused unchanged. Each user gets their own:
#   - pipeline: a ScopedCorpus over their ready documents (only their chunks)
#   - knowledge base and LOCAL graph: RESEARCH_DIR/users/<owner_id>/   (Neo4j is one shared
#     database, so it is not used here: per-user folders keep the isolation physical)
#   - copies of their PDFs (from object storage) in that folder's raw/, which Phase 5 hashes
#     to detect stale facts
# Extraction uses RESEARCH_WEB_EXTRACTOR ("rules" by default: fast and deterministic; the
# local LLM extractor takes about a minute per passage on a laptop CPU).

from __future__ import annotations

import threading
import uuid
from pathlib import Path

import config.settings as cfg
from src.db.repositories import DocumentRepository
from src.db.session import session_scope
from src.pipeline.rag_pipeline import fingerprint
from src.vectors.corpus import CorpusCache, DocRef

_services: dict[str, tuple[tuple, object]] = {}
_lock = threading.Lock()


def _user_folder(owner_id: str) -> Path:
    return Path(cfg.RESEARCH_DIR) / "users" / str(uuid.UUID(str(owner_id)))


def service_for(platform, owner_id: uuid.UUID):
    from src.research.service import ResearchService
    from src.services.qa import load_scope, scoped_pipeline

    owner = str(owner_id)
    with session_scope() as s:
        docs = DocumentRepository(s).owned_ready(owner_id, None)
        refs = [
            DocRef(str(d.id), d.version, d.filename, d.indexed_at.isoformat() if d.indexed_at else "") for d in docs
        ]
        keys = {d.filename: (d.object_key, d.size_bytes) for d in docs}
    key = CorpusCache.key(owner, refs, ("research",))
    with _lock:
        cached = _services.get(owner)
        if cached and cached[0] == key:
            return cached[1], refs

        folder = _user_folder(owner)
        raw = folder / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        for name, (object_key, size) in keys.items():
            path = raw / name
            if not path.exists() or path.stat().st_size != size:
                path.write_bytes(platform.objects.get(object_key))
        for path in raw.glob("*.pdf"):
            if path.name not in keys:
                path.unlink()

        corpus, bm25 = load_scope(platform, owner, refs)
        pipeline = scoped_pipeline(corpus, bm25)
        pipeline.files = {name: fingerprint(raw / name) for name in keys}
        service = ResearchService(pipeline, raw, folder, backend="local", extractor=cfg.RESEARCH_WEB_EXTRACTOR)
        _services[owner] = (key, service)
        return service, refs


def names_for(refs: list[DocRef], document_ids: list[uuid.UUID] | None) -> list[str] | None:
    if not document_ids:
        return None
    by_id = {d.id: d.filename for d in refs}
    from src.core.errors import NotFound

    missing = [str(i) for i in document_ids if str(i) not in by_id]
    if missing:
        raise NotFound("Document not found or not ready.", ids=missing)
    return [by_id[str(i)] for i in document_ids]


def drop(owner_id: str) -> None:
    with _lock:
        _services.pop(str(owner_id), None)
