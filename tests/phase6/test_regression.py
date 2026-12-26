# RAG regression: the multi-user path (vector database + ScopedCorpus + the unchanged
# Retriever) must retrieve exactly what the Phase 1-5 single-user pipeline retrieves for the
# same PDFs: same chunks, same order, same scores, same parents. Both backends.

import uuid

import pytest

from tests.conftest import PAPERS, make_pdf

QUESTIONS = [
    "How large is the BERT WordPiece vocabulary?",
    "How long does building the FAISS index take?",
    "What dropout rate does the Transformer base model use?",
    "Which optimizer trained the Transformer?",
    "How many questions per second does DPR process?",
    "How do I cook biryani?",
]


@pytest.fixture(params=["faiss", "qdrant"])
def both(request, tmp_path, db, make_platform):
    from src.db.repositories import UserRepository
    from src.db.session import session_scope
    from src.pipeline.rag_pipeline import RAGPipeline
    from src.services import documents

    if request.param == "qdrant":
        from src.vectors.qdrant_index import QdrantVectorIndex

        platform = make_platform(vectors=QdrantVectorIndex(path=tmp_path / "q", collection="reg"))
    else:
        platform = make_platform()
    with session_scope() as s:
        owner = UserRepository(s).create("reg@example.com", "x").id
    legacy = RAGPipeline()
    for name, pages in PAPERS.items():
        path = make_pdf(tmp_path / name, pages)
        legacy.add_pdf(str(path))
        documents.upload(platform, owner, name, path.read_bytes())
    yield legacy, platform, owner
    if request.param == "qdrant":
        platform.vectors.client.close()


def scoped(platform, owner):
    from src.db.repositories import DocumentRepository
    from src.db.session import session_scope
    from src.services.qa import load_scope, scoped_pipeline
    from src.vectors.corpus import DocRef

    with session_scope() as s:
        refs = [
            DocRef(str(d.id), d.version, d.filename, str(d.indexed_at))
            for d in DocumentRepository(s).owned_ready(owner, None)
        ]
    return scoped_pipeline(*load_scope(platform, str(owner), refs))


@pytest.mark.parametrize("question", QUESTIONS)
def test_same_chunks_order_scores_and_parents(both, question):
    legacy, platform, owner = both
    new = scoped(platform, owner)
    old_chunks = legacy.retrieve_context(question)["chunks"]
    new_chunks = new.retrieve_context(question)["chunks"]
    key = lambda c: (c["source"], c["page"], c["text"], c.get("child_text"), c.get("section"))  # noqa: E731
    assert [key(c) for c in new_chunks] == [key(c) for c in old_chunks]
    assert [round(c["score"], 5) for c in new_chunks] == [round(c["score"], 5) for c in old_chunks]
    assert [round(c.get("rerank", 0), 5) for c in new_chunks] == [round(c.get("rerank", 0), 5) for c in old_chunks]


def test_whole_corpus_is_identical(both):
    legacy, platform, owner = both
    new = scoped(platform, owner)
    strip = lambda c: {k: v for k, v in c.items() if k not in ("parent_id", "chunk_id", "document_id")}  # noqa: E731
    assert [strip(c) for c in new.store.chunks] == [strip(c) for c in legacy.store.chunks]
    assert [p["text"] for p in new.parents] == [p["text"] for p in legacy.parents]


def test_answers_match_the_legacy_pipeline(both, ollama):
    import asyncio

    from src.services import qa
    from tests.test_pipeline import scripted

    ollama.handler = scripted
    legacy, platform, owner = both

    import httpx, json  # noqa: E401
    from src.generation import streaming

    def handle(request):
        reply = ollama.handler(json.loads(request.content)["prompt"])
        return httpx.Response(
            200, content=(json.dumps({"response": reply}) + "\n" + json.dumps({"done": True})).encode()
        )

    streaming.transport = httpx.MockTransport(handle)
    try:
        for question in QUESTIONS:
            old = legacy.ask(question)
            new = asyncio.run(qa.answer(platform, owner, qa.AskInput(question, use_cache=False)))
            assert new["answer"] == old["answer"]
            assert [(s["source"], s["page"], s["quote"]) for s in new["sources"]] == [
                (s["source"], s["page"], s["quote"]) for s in old["sources"]
            ]
            assert new["cited"] == old["cited"]
    finally:
        streaming.transport = None
    assert uuid.UUID(str(owner))


def test_empty_saved_index_loads_after_a_restart(tmp_path):
    # Found in the Phase 6 restart test: an empty raw folder saves an empty index, and
    # loading it crashed BM25 (division by zero), so the API could not start a second time
    from src.pipeline.rag_pipeline import RAGPipeline
    from src.retrieval.bm25_store import BM25Store

    store = BM25Store()
    store.add([])
    assert store.search("anything") == []
    raw, index = tmp_path / "raw", tmp_path / "index"
    raw.mkdir()
    RAGPipeline().sync_folder(str(raw), str(index))
    loaded, added = RAGPipeline().sync_folder(str(raw), str(index))
    assert not added
