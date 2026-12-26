# The vector store interface used by the multi-user platform.
#
# Two implementations, the same behaviour (tests/phase6/test_vectors.py runs one test suite
# against both):
#   FaissVectorIndex  - local files, one folder per user, exact inner-product search
#   QdrantVectorIndex - Qdrant (a server, or embedded), one collection, payload filters
#
# Isolation is part of the interface: search, fetch and delete REQUIRE an owner id, and
# every implementation filters by it inside the database query. Nothing returns a chunk
# without its owner_id, and src/vectors/corpus.py checks it again.

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

# Chunk ids are UUIDs derived from owner, document, content version, position and text: the
# same document version indexed twice gives the same ids, so a retried job overwrites instead
# of duplicating. The owner is part of the id, so two users' points can never share an id in
# Qdrant's one shared collection (one user's upsert can never overwrite another's point)
NAMESPACE = uuid.UUID("7d6f2a8e-2b8f-4f4b-9a51-6a9c3b1e0d42")


def chunk_id(owner_id: str, document_id: str, version: str, position: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return str(uuid.uuid5(NAMESPACE, f"{owner_id}:{document_id}:{version}:{position}:{digest}"))


@dataclass
class ChunkRecord:
    chunk_id: str
    owner_id: str
    document_id: str
    # source, page, section, kind, label, text (the child), parent_key, parent_text,
    # position (order in the document), version
    payload: dict
    vector: np.ndarray | None = field(default=None, repr=False)


class VectorIndex(Protocol):
    name: str

    def upsert(self, records: Sequence[ChunkRecord]) -> None: ...

    def delete_document(self, owner_id: str, document_id: str) -> int: ...

    def delete_owner(self, owner_id: str) -> int: ...

    def search(self, vector, owner_id: str, document_ids: Sequence[str], limit: int) -> list[tuple[str, float]]:
        """(chunk_id, cosine similarity) of the owner's chunks in these documents, best first."""
        ...

    def fetch(self, owner_id: str, document_ids: Sequence[str]) -> list[ChunkRecord]:
        """Every chunk of these documents (payloads, no vectors), in document order."""
        ...

    def count(self, owner_id: str, document_id: str | None = None) -> int: ...

    def ping(self) -> bool: ...


def as_vector(vector) -> np.ndarray:
    return np.asarray(vector, dtype="float32").reshape(-1)
