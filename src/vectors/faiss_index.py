# FAISS backend: the lightweight local option (no server).
#
# One folder per user: VECTOR_DIR/faiss/<owner_id>/{index.faiss, records.json}. Physical
# separation: a search only ever opens the asking user's index. Inside it, an ID selector
# restricts the search to the selected documents. IndexFlatIP = exact inner product =
# cosine similarity for the normalised bge vectors (the same index type as Phases 1-5).
#
# Limits: files are written by one process at a time (a lock per user in this process; other
# processes notice a newer file by its modification time and reload). For several API
# processes or separate workers, use Qdrant.

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

import config.settings as cfg
from src.vectors.base import ChunkRecord, as_vector


def _int_id(chunk_id: str) -> int:
    # FAISS ids are int64: the top 63 bits of the UUID
    import uuid

    return uuid.UUID(chunk_id).int >> 65


class _OwnerIndex:
    def __init__(self, folder: Path, dim: int):
        self.folder = folder
        self.dim = dim
        self.lock = threading.RLock()
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self.records: dict[int, dict] = {}  # int id -> {"chunk_id", "document_id", "payload"}
        self.mtime = 0.0
        self.load()

    @property
    def _files(self):
        return self.folder / "index.faiss", self.folder / "records.json"

    def load(self) -> None:
        index_file, records_file = self._files
        if not records_file.exists():
            return
        mtime = records_file.stat().st_mtime
        if mtime == self.mtime:
            return
        data = np.frombuffer(index_file.read_bytes(), dtype="uint8")
        self.index = faiss.deserialize_index(data.copy())
        self.records = {int(k): v for k, v in json.loads(records_file.read_text(encoding="utf-8")).items()}
        self.mtime = mtime

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        index_file, records_file = self._files
        for path, data in (
            (index_file, faiss.serialize_index(self.index).tobytes()),
            (
                records_file,
                json.dumps({str(k): v for k, v in self.records.items()}, ensure_ascii=False).encode("utf-8"),
            ),
        ):
            fd, tmp = tempfile.mkstemp(dir=self.folder, prefix=".tmp-")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        self.mtime = records_file.stat().st_mtime

    def ids_of(self, document_ids: set[str]) -> np.ndarray:
        return np.array([i for i, r in self.records.items() if r["document_id"] in document_ids], dtype="int64")


class FaissVectorIndex:
    name = "faiss"

    def __init__(self, folder: str | Path | None = None, dim: int = cfg.EMBEDDING_DIM):
        self.root = Path(folder or Path(cfg.VECTOR_DIR) / "faiss")
        self.dim = dim
        self._owners: dict[str, _OwnerIndex] = {}
        self._lock = threading.Lock()

    def _owner(self, owner_id: str) -> _OwnerIndex:
        owner_id = str(owner_id)
        if not owner_id or "/" in owner_id or "\\" in owner_id or ".." in owner_id:
            raise ValueError("invalid owner id")
        with self._lock:
            if owner_id not in self._owners:
                self._owners[owner_id] = _OwnerIndex(self.root / owner_id, self.dim)
            owner = self._owners[owner_id]
        with owner.lock:
            owner.load()  # another process may have written a newer version
        return owner

    def upsert(self, records: Sequence[ChunkRecord]) -> None:
        by_owner: dict[str, list[ChunkRecord]] = {}
        for record in records:
            if record.vector is None:
                raise ValueError("upsert needs a vector for every record")
            by_owner.setdefault(str(record.owner_id), []).append(record)
        for owner_id, rows in by_owner.items():
            owner = self._owner(owner_id)
            with owner.lock:
                ids = np.array([_int_id(r.chunk_id) for r in rows], dtype="int64")
                # Upsert = remove the ids that exist, then add (FAISS has no update)
                owner.index.remove_ids(faiss.IDSelectorBatch(ids))
                owner.index.add_with_ids(np.vstack([as_vector(r.vector) for r in rows]), ids)
                for i, r in zip(ids.tolist(), rows):
                    owner.records[i] = {"chunk_id": r.chunk_id, "document_id": str(r.document_id), "payload": r.payload}
                owner.save()

    def delete_document(self, owner_id: str, document_id: str) -> int:
        owner = self._owner(owner_id)
        with owner.lock:
            ids = owner.ids_of({str(document_id)})
            if not len(ids):
                return 0
            owner.index.remove_ids(faiss.IDSelectorBatch(ids))
            for i in ids.tolist():
                owner.records.pop(i, None)
            owner.save()
            return len(ids)

    def delete_owner(self, owner_id: str) -> int:
        owner = self._owner(owner_id)
        with owner.lock:
            count = len(owner.records)
            owner.index.reset()
            owner.records.clear()
            owner.save()
            return count

    def search(self, vector, owner_id: str, document_ids: Sequence[str], limit: int) -> list[tuple[str, float]]:
        if not document_ids or limit <= 0:
            return []
        owner = self._owner(owner_id)
        with owner.lock:
            ids = owner.ids_of({str(d) for d in document_ids})
            if not len(ids):
                return []
            k = min(limit, len(ids))
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(ids))
            scores, found = owner.index.search(as_vector(vector).reshape(1, -1), k, params=params)
            return [(owner.records[int(i)]["chunk_id"], float(s)) for s, i in zip(scores[0], found[0]) if i != -1]

    def fetch(self, owner_id: str, document_ids: Sequence[str]) -> list[ChunkRecord]:
        owner = self._owner(owner_id)
        wanted = {str(d) for d in document_ids}
        with owner.lock:
            rows = [
                ChunkRecord(r["chunk_id"], str(owner_id), r["document_id"], r["payload"])
                for r in owner.records.values()
                if r["document_id"] in wanted
            ]
        return sorted(rows, key=lambda r: r.payload.get("position", 0))

    def count(self, owner_id: str, document_id: str | None = None) -> int:
        owner = self._owner(owner_id)
        with owner.lock:
            if document_id is None:
                return len(owner.records)
            return sum(1 for r in owner.records.values() if r["document_id"] == str(document_id))

    def ping(self) -> bool:
        return True
