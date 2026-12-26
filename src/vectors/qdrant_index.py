# Qdrant backend: the production vector database.
#
# One collection for all users. Every point carries owner_id and document_id in its payload,
# both with a keyword payload index, and EVERY search, scroll and delete has a filter that
# includes owner_id. (One collection + filters is Qdrant's recommended multi-tenant layout:
# a collection per user does not scale to many users.)
#
# QDRANT_URL set: a Qdrant server (Docker). Empty: embedded Qdrant in VECTOR_DIR/qdrant
# (same engine and API, one process only), so the tests and a laptop need no server.

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import config.settings as cfg
from src.vectors.base import ChunkRecord, as_vector

BATCH = 256


class QdrantVectorIndex:
    name = "qdrant"

    def __init__(
        self,
        url: str | None = None,
        path: str | Path | None = None,
        collection: str | None = None,
        dim: int = cfg.EMBEDDING_DIM,
        api_key: str | None = None,
        exact: bool | None = None,
        client=None,
    ):
        from qdrant_client import QdrantClient

        self.collection = collection or cfg.QDRANT_COLLECTION
        self.dim = dim
        self.exact = cfg.QDRANT_EXACT if exact is None else exact
        # Embedded Qdrant always searches exactly and has no payload indexes
        self.embedded = client is None and not url
        if client is not None:
            self.client = client
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key or None, timeout=30)
        else:
            folder = Path(path or Path(cfg.VECTOR_DIR) / "qdrant")
            folder.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(folder))
        self._ensure()

    def _ensure(self) -> None:
        from qdrant_client import models as m

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection, vectors_config=m.VectorParams(size=self.dim, distance=m.Distance.COSINE)
            )
        if self.embedded:
            return
        for name in ("owner_id", "document_id"):
            try:
                # is_tenant: Qdrant stores each owner's points together (faster filtered search)
                schema = m.KeywordIndexParams(type=m.KeywordIndexType.KEYWORD, is_tenant=name == "owner_id")
                self.client.create_payload_index(self.collection, name, field_schema=schema)
            except Exception:
                pass  # exists already

    @staticmethod
    def _filter(owner_id: str, document_ids: Sequence[str] | None = None):
        from qdrant_client import models as m

        must: list = [m.FieldCondition(key="owner_id", match=m.MatchValue(value=str(owner_id)))]
        if document_ids is not None:
            must.append(m.FieldCondition(key="document_id", match=m.MatchAny(any=[str(d) for d in document_ids])))
        return m.Filter(must=must)

    def upsert(self, records: Sequence[ChunkRecord]) -> None:
        from qdrant_client import models as m

        points = []
        for r in records:
            if r.vector is None:
                raise ValueError("upsert needs a vector for every record")
            points.append(
                m.PointStruct(
                    id=r.chunk_id,
                    vector=as_vector(r.vector).tolist(),
                    payload={**r.payload, "owner_id": str(r.owner_id), "document_id": str(r.document_id)},
                )
            )
        for start in range(0, len(points), BATCH):
            self.client.upsert(self.collection, points=points[start : start + BATCH], wait=True)

    def _delete(self, selector) -> int:
        from qdrant_client import models as m

        before = self.client.count(self.collection, count_filter=selector, exact=True).count
        if before:
            self.client.delete(self.collection, points_selector=m.FilterSelector(filter=selector), wait=True)
        return before

    def delete_document(self, owner_id: str, document_id: str) -> int:
        return self._delete(self._filter(owner_id, [document_id]))

    def delete_owner(self, owner_id: str) -> int:
        return self._delete(self._filter(owner_id))

    def search(self, vector, owner_id: str, document_ids: Sequence[str], limit: int) -> list[tuple[str, float]]:
        from qdrant_client import models as m

        if not document_ids or limit <= 0:
            return []
        response = self.client.query_points(
            self.collection,
            query=as_vector(vector).tolist(),
            query_filter=self._filter(owner_id, document_ids),
            limit=limit,
            with_payload=["owner_id"],
            search_params=None if self.embedded else m.SearchParams(exact=self.exact),
        )
        hits = []
        for point in response.points:
            # Defence in depth: the filter already did this
            if (point.payload or {}).get("owner_id") != str(owner_id):
                raise RuntimeError("vector store returned another user's chunk")
            hits.append((str(point.id), float(point.score)))
        return hits

    def fetch(self, owner_id: str, document_ids: Sequence[str]) -> list[ChunkRecord]:
        if not document_ids:
            return []
        rows, offset = [], None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                scroll_filter=self._filter(owner_id, document_ids),
                limit=BATCH,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                payload = dict(p.payload or {})
                owner, document = payload.pop("owner_id"), payload.pop("document_id")
                if owner != str(owner_id):
                    raise RuntimeError("vector store returned another user's chunk")
                rows.append(ChunkRecord(str(p.id), owner, document, payload))
            if offset is None:
                break
        return sorted(rows, key=lambda r: r.payload.get("position", 0))

    def count(self, owner_id: str, document_id: str | None = None) -> int:
        selector = self._filter(owner_id, [document_id] if document_id else None)
        return self.client.count(self.collection, count_filter=selector, exact=True).count

    def ping(self) -> bool:
        try:
            self.client.get_collection(self.collection)
            return True
        except Exception:
            return False
