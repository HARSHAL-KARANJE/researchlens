# Phase 7: the workflow trace. What a document goes through when it is indexed (stored on
# the job, live) and what a question goes through when it is answered (streamed as
# "workflow" events, kept with the message). The trace only describes; these tests also
# check that it changes nothing that is retrieved or answered.

import pytest

import config.settings as cfg
from tests.phase6.conftest import auth, register, sse_events, upload

Q_BERT = "How large is the BERT WordPiece vocabulary?"


@pytest.fixture
def ready_user(client, pdf_bytes):
    user = register(client, "ana@example.com")
    ids = {}
    for name in ("alpha.pdf", "beta.pdf", "gamma.pdf"):
        ids[name] = upload(client, user, pdf_bytes(name), name=name).json()["document"]["id"]
    return user, ids


def stream(client, user, **body):
    response = client.post("/api/v1/chat/stream", headers=auth(user), json=body)
    assert response.status_code == 200, response.text
    return sse_events(response.text)


def ids(steps):
    return [s["id"] for s in steps]


# ---------------------------------------------------------------- ingestion


def test_ingest_job_records_every_step_with_its_technology(client, platform, pdf_bytes):
    user = register(client, "ana@example.com")
    body = upload(client, user, pdf_bytes("alpha.pdf")).json()
    job = client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth(user)).json()
    doc = client.get(f"/api/v1/documents/{body['document']['id']}", headers=auth(user)).json()
    trace = job["trace"]
    assert ids(trace) == ["stored", "parse", "sections", "chunk", "embed", "index", "bm25", "ready"]
    by = {s["id"]: s for s in trace}
    assert all(s["status"] in ("done", "skipped") for s in trace)
    assert all(s["title"] and s["tech"] and s["what"] for s in trace)
    assert by["parse"]["details"]["pages"] == 2 and "PyMuPDF" in by["parse"]["tech"]
    assert by["chunk"]["details"]["children_searched"] == doc["chunk_count"]
    assert by["chunk"]["details"]["parents"] > 0 and by["chunk"]["details"]["child_words"] == cfg.CHILD_SIZE
    assert by["embed"]["details"]["embedded"] == doc["chunk_count"] and cfg.EMBEDDING_MODEL in by["embed"]["tech"]
    assert by["index"]["details"]["records"] == doc["chunk_count"]
    assert by["index"]["tech"].startswith("FAISS" if platform.vectors.name == "faiss" else "Qdrant")
    assert by["stored"]["details"]["file"] == "alpha.pdf"
    assert by["bm25"]["status"] == "skipped"  # built at question time, not at upload


def test_failed_ingest_marks_the_step_that_failed(client, platform, pdf_bytes):
    def down(key):
        raise ConnectionError("storage down")

    platform.objects.get = down
    user = register(client, "ana@example.com")
    body = upload(client, user, pdf_bytes("alpha.pdf")).json()
    job = client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth(user)).json()
    assert job["status"] == "failed"
    assert job["trace"] == []  # nothing ran: the file could not even be read


def test_failed_vector_write_marks_the_index_step_failed(client, platform, pdf_bytes):
    def down(records):
        raise ConnectionError("vector db down")

    platform.vectors.upsert = down
    user = register(client, "ana@example.com")
    body = upload(client, user, pdf_bytes("alpha.pdf")).json()
    job = client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth(user)).json()
    by = {s["id"]: s for s in job["trace"]}
    assert job["status"] == "failed" and by["index"]["status"] == "failed"
    assert "vector db down" in by["index"]["details"]["error"]
    assert by["embed"]["status"] == "done"


def test_extract_report_does_not_change_the_chunks(tmp_path):
    from src.pipeline.rag_pipeline import RAGPipeline
    from tests.conftest import PAPERS, make_pdf

    path = make_pdf(tmp_path / "alpha.pdf", PAPERS["alpha.pdf"])
    pipeline = RAGPipeline()
    report: list = []
    assert pipeline.extract(str(path), report=report) == pipeline.extract(str(path))
    assert [r["step"] for r in report] == ["parse", "sections", "chunk"]
    assert all(r["ms"] >= 0 for r in report)


# ---------------------------------------------------------------- answering


def test_answer_streams_the_workflow_and_ends_with_the_full_trace(client, ready_user):
    user, _ = ready_user
    events = stream(client, user, question=Q_BERT)
    names = [n for n, _ in events]
    assert "workflow" in names and names.index("workflow") < names.index("final")
    final = dict(events)["final"]
    flow = final["workflow"]
    assert ids(flow) == [
        "cache",
        "scope",
        "vector_search",
        "bm25",
        "rrf",
        "rerank",
        "context",
        "prompt",
        "llm",
        "verify",
    ]
    by = {s["id"]: s for s in flow}
    assert by["cache"]["status"] == "miss"
    assert by["rerank"]["details"]["threshold"] == cfg.RERANK_MIN
    assert all("passed" in c and "score" in c for c in by["rerank"]["items"])
    assert by["vector_search"]["items"] and by["bm25"]["items"] and by["rrf"]["items"]
    assert by["context"]["items"] and by["context"]["details"]["kept"] == len(by["context"]["items"])
    assert by["llm"]["status"] == "done" and cfg.LLM_MODEL in by["llm"]["tech"]
    assert by["verify"]["details"]["citations_removed"] == final["verification"]["removed_citations"]
    # The last workflow event before final is the trace up to verification
    last = [d for n, d in events if n == "workflow"][-1]["steps"]
    assert ids(last) == ids(flow)[:-1]


def test_context_step_lists_exactly_the_passages_the_model_read(client, ready_user):
    user, _ = ready_user
    events = dict(stream(client, user, question=Q_BERT))
    passages = [(p["source"], p["page"]) for p in events["evidence"]["passages"]]
    context = next(s for s in events["final"]["workflow"] if s["id"] == "context")
    assert [(c["source"], c["page"]) for c in context["items"]] == passages


def test_confidence_and_benchmark_are_labelled(client, ready_user):
    user, _ = ready_user
    final = dict(stream(client, user, question=Q_BERT))["final"]
    signal = final["confidence"]
    assert signal["level"] in ("high", "medium", "low")
    assert signal["threshold"] == cfg.RERANK_MIN and signal["top_rerank"] >= cfg.RERANK_MIN
    assert "not a measured accuracy" in signal["rule"]
    bench = final["benchmark"]
    assert "not this answer" in bench["label"]
    assert bench["retrieval"]["recall_at_3"] == 0.83 and bench["retrieval"]["mrr"] == 0.678


def test_refusal_trace_says_why(client, ready_user):
    user, _ = ready_user
    final = dict(stream(client, user, question="How do I cook biryani?"))["final"]
    flow = final["workflow"]
    assert final["refused"] is True
    assert "llm" not in ids(flow) and ids(flow)[-1] == "refused"
    rerank = next(s for s in flow if s["id"] == "rerank")
    assert not any(c["passed"] for c in rerank["items"])
    assert final["confidence"]["level"] == "unknown"


def test_follow_up_shows_the_memory_rewrite(client, ready_user, ollama):
    from tests.test_pipeline import scripted

    def handler(prompt):
        if "Standalone question:" in prompt:
            return "How many parameters does BERT-Large have?"
        return scripted(prompt)

    ollama.handler = handler
    user, _ = ready_user
    first = dict(stream(client, user, question=Q_BERT))
    conv = first["meta"]["conversation_id"]
    follow = dict(stream(client, user, question="And its parameters?", conversation_id=conv))
    memory = next(s for s in follow["final"]["workflow"] if s["id"] == "memory")
    assert memory["details"]["rewritten"] is True
    assert memory["details"]["searched_question"] == "How many parameters does BERT-Large have?"


def test_cached_answer_keeps_its_trace_and_says_cache_hit(client, ready_user):
    user, _ = ready_user
    first = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).json()
    second = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).json()
    assert second["cached"] is True
    assert second["workflow"][0] == {**second["workflow"][0], "id": "cache", "status": "hit"}
    assert ids(second["workflow"])[1:] == ids(first["workflow"])[1:]


def test_trace_is_saved_with_the_message(client, ready_user):
    user, _ = ready_user
    events = dict(stream(client, user, question=Q_BERT))
    conv = events["meta"]["conversation_id"]
    messages = client.get(f"/api/v1/conversations/{conv}", headers=auth(user)).json()["messages"]
    stats = messages[-1]["stats"]
    assert ids(stats["workflow"]) == ids(events["final"]["workflow"])
    assert stats["confidence"] == events["final"]["confidence"]


def test_llm_failure_marks_the_llm_step_failed(client, ready_user, stream_ollama):
    user, _ = ready_user
    stream_ollama["fail"] = True
    events = stream(client, user, question=Q_BERT)
    last = [d for n, d in events if n == "workflow"][-1]["steps"]
    assert last[-1]["id"] == "llm" and last[-1]["status"] == "failed"


def test_trace_never_changes_what_is_retrieved(platform, pdf_bytes, tmp_path):
    """Same chunks with and without the reports (they are written after the ranking)."""
    from src.pipeline.rag_pipeline import RAGPipeline
    from tests.conftest import PAPERS, make_pdf

    pipeline = RAGPipeline()
    for name in ("alpha.pdf", "beta.pdf", "gamma.pdf"):
        pipeline.add_pdf(str(make_pdf(tmp_path / name, PAPERS[name])))
    found = pipeline.retrieve_context(Q_BERT, 3)
    plain = pipeline.retriever.retrieve(Q_BERT, 3, cfg.MIN_SCORE, cfg.RERANK_MIN)
    assert found["chunks"] == plain
    report = found["searches"][0]
    assert report["kept"] == len(found["chunks"]) and report["fused"] is True
    assert report["reranked"] <= cfg.POOL and len(report["rerank_top"]) <= 5
    # Reports name pages, never text
    assert all(set(c) <= {"source", "page", "section", "score", "passed"} for c in report["rerank_top"])


def test_search_endpoint_returns_the_retrieval_workflow(client, ready_user):
    user, _ = ready_user
    body = client.post("/api/v1/search", headers=auth(user), json={"question": Q_BERT}).json()
    assert ids(body["workflow"])[:3] == ["scope", "vector_search", "bm25"] and ids(body["workflow"])[-1] == "context"
