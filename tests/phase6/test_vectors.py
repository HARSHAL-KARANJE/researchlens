# One behaviour suite for both vector backends (FAISS files, embedded Qdrant), plus the
# FAISS vs Qdrant equivalence on the same data.

import numpy as np
import pytest

from src.vectors.base import ChunkRecord, chunk_id

OWNER_A = "11111111-1111-1111-1111-111111111111"
OWNER_B = "22222222-2222-2222-2222-222222222222"
DOC_1 = "aaaaaaaa-0000-0000-0000-000000000001"
DOC_2 = "aaaaaaaa-0000-0000-0000-000000000002"


def vec(*hot: int, dim: int = 384) -> np.ndarray:
    v = np.zeros(dim, dtype="float32")
    for i in hot:
        v[i] = 1.0
    return v / np.linalg.norm(v)


def records(owner, doc, n, offset=0):
    return [
        ChunkRecord(
            chunk_id(owner, doc, "v1", i, f"text {i}"),
            owner,
            doc,
            {
                "text": f"text {i}",
                "source": f"{doc[-1]}.pdf",
                "page": 1 + i // 2,
                "position": i,
                "parent_key": f"{doc}:{i // 2}",
                "parent_text": f"parent {i // 2}",
            },
            vec(i + offset, 300),
        )
        for i in range(n)
    ]


@pytest.fixture(params=["faiss", "qdrant"])
def index(request, tmp_path):
    if request.param == "faiss":
        from src.vectors.faiss_index import FaissVectorIndex

        yield FaissVectorIndex(tmp_path / "faiss")
        return
    from src.vectors.qdrant_index import QdrantVectorIndex

    idx = QdrantVectorIndex(path=tmp_path / "qdrant", collection="test")
    yield idx
    idx.client.close()


def test_upsert_search_and_scores(index):
    index.upsert(records(OWNER_A, DOC_1, 4))
    hits = index.search(vec(2, 300), OWNER_A, [DOC_1], 4)
    assert hits[0][0] == chunk_id(OWNER_A, DOC_1, "v1", 2, "text 2")
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert [s for _, s in hits] == sorted([s for _, s in hits], reverse=True)


def test_filters_by_owner_and_document(index):
    index.upsert(records(OWNER_A, DOC_1, 3) + records(OWNER_A, DOC_2, 3, offset=10) + records(OWNER_B, DOC_1, 3))
    only_doc2 = index.search(vec(10, 300), OWNER_A, [DOC_2], 10)
    assert len(only_doc2) == 3 and all(cid.startswith("") for cid, _ in only_doc2)
    assert {r.document_id for r in index.fetch(OWNER_A, [DOC_2])} == {DOC_2}
    assert index.count(OWNER_A) == 6 and index.count(OWNER_B) == 3
    assert index.search(vec(0), OWNER_B, [DOC_2], 10) == []
    assert index.search(vec(0), OWNER_A, [], 10) == []


def test_fetch_returns_payloads_in_document_order(index):
    index.upsert(list(reversed(records(OWNER_A, DOC_1, 5))))
    rows = index.fetch(OWNER_A, [DOC_1])
    assert [r.payload["position"] for r in rows] == [0, 1, 2, 3, 4]
    assert rows[0].payload["parent_text"] == "parent 0" and rows[0].owner_id == OWNER_A


def test_upsert_is_idempotent(index):
    index.upsert(records(OWNER_A, DOC_1, 4))
    index.upsert(records(OWNER_A, DOC_1, 4))
    assert index.count(OWNER_A, DOC_1) == 4


def test_delete_document_and_owner(index):
    index.upsert(records(OWNER_A, DOC_1, 3) + records(OWNER_A, DOC_2, 2, offset=10) + records(OWNER_B, DOC_1, 2))
    assert index.delete_document(OWNER_A, DOC_1) == 3
    assert index.count(OWNER_A) == 2 and index.count(OWNER_B, DOC_1) == 2
    assert index.delete_owner(OWNER_A) == 2
    assert index.count(OWNER_A) == 0 and index.count(OWNER_B) == 2


def test_data_persists_across_reopen(tmp_path):
    from src.vectors.faiss_index import FaissVectorIndex
    from src.vectors.qdrant_index import QdrantVectorIndex

    FaissVectorIndex(tmp_path / "f").upsert(records(OWNER_A, DOC_1, 3))
    assert FaissVectorIndex(tmp_path / "f").count(OWNER_A) == 3
    q = QdrantVectorIndex(path=tmp_path / "q", collection="c")
    q.upsert(records(OWNER_A, DOC_1, 3))
    q.client.close()
    q2 = QdrantVectorIndex(path=tmp_path / "q", collection="c")
    assert q2.count(OWNER_A) == 3
    q2.client.close()


def test_faiss_notices_a_file_written_by_another_process(tmp_path):
    from src.vectors.faiss_index import FaissVectorIndex

    api, worker = FaissVectorIndex(tmp_path / "f"), FaissVectorIndex(tmp_path / "f")
    assert api.count(OWNER_A) == 0
    worker.upsert(records(OWNER_A, DOC_1, 3))
    assert api.count(OWNER_A) == 3


def test_faiss_and_qdrant_rank_identically(tmp_path):
    from src.vectors.faiss_index import FaissVectorIndex
    from src.vectors.qdrant_index import QdrantVectorIndex

    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        v = rng.normal(size=384).astype("float32")
        rows.append(
            ChunkRecord(
                chunk_id(OWNER_A, DOC_1, "v", i, str(i)),
                OWNER_A,
                DOC_1,
                {"text": str(i), "source": "x.pdf", "page": 1, "position": i},
                v / np.linalg.norm(v),
            )
        )
    f = FaissVectorIndex(tmp_path / "f")
    q = QdrantVectorIndex(path=tmp_path / "q", collection="c")
    f.upsert(rows)
    q.upsert(rows)
    for _ in range(5):
        query = rng.normal(size=384).astype("float32")
        query /= np.linalg.norm(query)
        hf, hq = f.search(query, OWNER_A, [DOC_1], 60), q.search(query, OWNER_A, [DOC_1], 60)
        assert [c for c, _ in hf] == [c for c, _ in hq]
        assert np.allclose([s for _, s in hf], [s for _, s in hq], atol=1e-5)
    q.client.close()


def test_invalid_owner_ids_cannot_escape_the_faiss_folder(tmp_path):
    from src.vectors.faiss_index import FaissVectorIndex

    for bad in ("../x", "a/b", "..", ""):
        with pytest.raises(ValueError):
            FaissVectorIndex(tmp_path).count(bad)


def test_chunk_ids_are_deterministic_and_change_with_owner_and_content():
    assert chunk_id(OWNER_A, DOC_1, "v1", 0, "a") == chunk_id(OWNER_A, DOC_1, "v1", 0, "a")
    assert (
        len(
            {
                chunk_id(OWNER_A, DOC_1, "v1", 0, "a"),
                chunk_id(OWNER_B, DOC_1, "v1", 0, "a"),
                chunk_id(OWNER_A, DOC_1, "v2", 0, "a"),
                chunk_id(OWNER_A, DOC_1, "v1", 1, "a"),
                chunk_id(OWNER_A, DOC_1, "v1", 0, "b"),
                chunk_id(OWNER_A, DOC_2, "v1", 0, "a"),
            }
        )
        == 6
    )


def test_same_document_id_under_two_owners_never_collides(index):
    # Defence in depth: even a reused document id cannot let one owner overwrite another
    index.upsert(records(OWNER_A, DOC_1, 3))
    index.upsert(records(OWNER_B, DOC_1, 3))
    assert index.count(OWNER_A, DOC_1) == 3 and index.count(OWNER_B, DOC_1) == 3
    assert {r.owner_id for r in index.fetch(OWNER_A, [DOC_1])} == {OWNER_A}
