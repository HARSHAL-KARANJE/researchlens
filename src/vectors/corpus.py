# A user's view of the vector database, shaped like the Phase 1-5 VectorStore, so the
# existing Retriever (hybrid BM25 + vectors, RRF, cross-encoder, parent-child) and the
# RAGPipeline steps (memory, routing, decomposition, corrective retrieval) run on it
# unchanged. Retrieval quality is therefore the same code path as before Phase 6.
#
#   ScopedCorpus(index, owner, documents)
#     .chunks   the child chunks of exactly these documents, in document order
#     .parents  their parents (what the LLM reads)
#     .rank(v)  vector search in the database, FILTERED to this owner and these documents
#
# Ownership is checked twice: the database query filters by owner_id, and every record
# that comes back is checked again here.

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Sequence

import config.settings as cfg
from src.vectors.base import VectorIndex


@dataclass(frozen=True)
class DocRef:
    id: str
    version: str  # content hash prefix: changes when the file changes
    filename: str
    indexed_at: str = ""  # changes on every reindex


class ScopedCorpus:
    def __init__(self, index: VectorIndex, owner_id: str, documents: Sequence[DocRef]):
        self.index = index
        self.owner_id = str(owner_id)
        self.documents = list(documents)
        self.document_ids = [d.id for d in self.documents]
        order = {d.id: n for n, d in enumerate(self.documents)}
        records = index.fetch(self.owner_id, self.document_ids)
        records.sort(key=lambda r: (order.get(r.document_id, 0), r.payload.get("position", 0)))

        self.chunks: list[dict] = []
        self.parents: list[dict] = []
        self._position: dict[str, int] = {}
        parent_index: dict[str, int] = {}
        for record in records:
            if record.owner_id != self.owner_id or record.document_id not in order:
                raise RuntimeError("vector store returned a chunk outside the requested scope")
            p = record.payload
            chunk = {k: v for k, v in p.items() if k not in ("parent_text", "parent_key", "position", "version")}
            chunk["chunk_id"] = record.chunk_id
            chunk["document_id"] = record.document_id
            key = p.get("parent_key")
            if key is not None:
                if key not in parent_index:
                    parent_index[key] = len(self.parents)
                    self.parents.append(
                        {
                            "text": p.get("parent_text", p["text"]),
                            "source": p["source"],
                            "page": p["page"],
                            "section": p.get("section", ""),
                        }
                    )
                chunk["parent_id"] = parent_index[key]
            self._position[record.chunk_id] = len(self.chunks)
            self.chunks.append(chunk)

    # Same contract as VectorStore.rank: (position, similarity), best first; k=None: all
    def rank(self, query_vector, k: int | None = None) -> list[tuple[int, float]]:
        total = len(self.chunks)
        k = total if k is None else min(k, total)
        if k <= 0:
            return []
        hits = self.index.search(query_vector, self.owner_id, self.document_ids, k)
        return [(self._position[cid], score) for cid, score in hits if cid in self._position]

    @property
    def has_parents(self) -> bool:
        return bool(self.parents)


class CorpusCache:
    """Recently used scopes (their chunk lists and BM25 index) kept in memory. The key holds
    every document's version and index time, so any upload, reindex or delete of one of
    them makes a new key; stale entries just fall out of the LRU."""

    def __init__(self, size: int = cfg.SCOPED_CORPUS_CACHE):
        self.size = size
        self._items: OrderedDict[tuple, object] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(owner_id: str, documents: Sequence[DocRef], flags: tuple) -> tuple:
        return (str(owner_id), tuple((d.id, d.version, d.indexed_at, d.filename) for d in documents), flags)

    def get(self, key: tuple):
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self.hits += 1
                return self._items[key]
            self.misses += 1
            return None

    def put(self, key: tuple, value) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)

    def drop_owner(self, owner_id: str) -> None:
        with self._lock:
            for key in [k for k in self._items if k[0] == str(owner_id)]:
                del self._items[key]


def open_vector_index() -> VectorIndex:
    if cfg.VECTOR_BACKEND == "qdrant":
        from src.vectors.qdrant_index import QdrantVectorIndex

        return QdrantVectorIndex(url=cfg.QDRANT_URL or None, api_key=cfg.QDRANT_API_KEY or None)
    if cfg.VECTOR_BACKEND == "faiss":
        from src.vectors.faiss_index import FaissVectorIndex

        return FaissVectorIndex()
    raise ValueError(f"unknown VECTOR_BACKEND {cfg.VECTOR_BACKEND!r} (faiss or qdrant)")
