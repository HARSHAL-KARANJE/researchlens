# Question answering through /api/v1: streaming (SSE), verification, conversations,
# follow-ups, cancellation, failures, caching and its invalidation.

import re

import pytest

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
    assert response.headers["content-type"].startswith("text/event-stream")
    return sse_events(response.text)


def test_stream_sends_draft_tokens_then_the_verified_answer(client, ready_user):
    user, _ = ready_user
    events = stream(client, user, question=Q_BERT)
    names = [n for n, _ in events]
    assert names[0] == "meta" and names[-1] == "done" and names[-2] == "final"
    assert names.index("evidence") < names.index("token") < names.index("final")
    assert all(d["draft"] is True for n, d in events if n == "token")
    final = dict(events)["final"]
    assert final["cited"] is True and final["sources"][0]["source"] == "beta.pdf"
    assert final["verification"]["citations_checked"] is True
    assert final["sources"][0]["document_id"] == ready_user[1]["beta.pdf"]
    stages = [d["stage"] for n, d in events if n == "progress"]
    assert stages == ["retrieving", "generating", "verifying"]


def test_invented_citation_is_streamed_as_draft_but_removed_from_the_final_answer(client, ready_user, ollama):
    user, _ = ready_user
    ollama.handler = lambda prompt: "Made up [nowhere.pdf, page 99] and real." if "Answer:" in prompt else ""
    events = stream(client, user, question=Q_BERT)
    draft = "".join(d["text"] for n, d in events if n == "token")
    final = dict(events)["final"]
    assert "[nowhere.pdf, page 99]" in draft
    assert "nowhere.pdf" not in final["answer"] and final["verification"]["removed_citations"] == 1
    assert final["cited"] is False  # nothing valid cited: the given pages are attached instead


def test_conversation_is_persisted_and_listed(client, ready_user):
    user, _ = ready_user
    meta = dict(stream(client, user, question=Q_BERT))["meta"]
    convs = client.get("/api/v1/conversations", headers=auth(user)).json()
    assert [c["id"] for c in convs] == [meta["conversation_id"]]
    detail = client.get(f"/api/v1/conversations/{meta['conversation_id']}", headers=auth(user)).json()
    roles = [m["role"] for m in detail["messages"]]
    assert roles == ["user", "assistant"] and detail["messages"][1]["sources"]


def test_follow_up_uses_the_stored_history(client, ready_user, ollama):
    user, _ = ready_user

    def model(prompt):
        if "Standalone question:" in prompt:
            assert "BERT" in prompt  # the earlier turn, from the database
            return "How many parameters does BERT-Large have?"
        label = re.search(r"\[([^\[\]]+\.pdf), page (\d+)\]", prompt)
        return f"Answer [{label.group(1)}, page {label.group(2)}]." if label else ""

    ollama.handler = model
    first = dict(stream(client, user, question=Q_BERT))
    conv = first["meta"]["conversation_id"]
    follow = dict(stream(client, user, question="And its parameters?", conversation_id=conv))
    assert follow["final"]["standalone_question"] == "How many parameters does BERT-Large have?"
    assert follow["meta"]["conversation_id"] == conv


def test_selected_sources_limit_the_search(client, ready_user):
    user, ids = ready_user
    final = dict(stream(client, user, question=Q_BERT, document_ids=[ids["alpha.pdf"]]))["final"]
    assert {s["source"] for s in final["sources"] + final["retrieved"]} <= {"alpha.pdf"}


def test_refusal_when_nothing_relevant(client, ready_user):
    user, _ = ready_user
    final = dict(stream(client, user, question="How do I cook biryani?"))["final"]
    assert final["answer"].startswith("I don't know") and final["refused"] is True


def test_no_documents_gives_a_clear_refusal(client):
    user = register(client, "ana@example.com")
    final = dict(stream(client, user, question=Q_BERT))["final"]
    assert final["refused"] is True and "Upload a PDF" in final["answer"]


def test_selecting_a_document_that_is_not_ready_is_409(client, platform, pdf_bytes):
    from src.db.models import Document
    from src.db.session import session_scope

    user = register(client, "ana@example.com")
    doc_id = upload(client, user, pdf_bytes("alpha.pdf")).json()["document"]["id"]
    import uuid

    with session_scope() as s:
        s.get(Document, uuid.UUID(doc_id)).status = "processing"
    response = client.post(
        "/api/v1/chat/stream", headers=auth(user), json={"question": Q_BERT, "document_ids": [doc_id]}
    )
    assert response.status_code == 409


def test_llm_down_sends_an_error_event_and_saves_a_failed_message(client, ready_user, stream_ollama):
    user, _ = ready_user
    stream_ollama["fail"] = True
    events = stream(client, user, question=Q_BERT)
    errors = [d for n, d in events if n == "error"]
    assert errors and errors[0]["code"] == "llm_unavailable" and events[-1][0] == "done"
    conv = dict(events)["meta"]["conversation_id"]
    messages = client.get(f"/api/v1/conversations/{conv}", headers=auth(user)).json()["messages"]
    assert messages[-1]["status"] == "failed"
    # The non-streaming form answers 503
    assert client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).status_code == 503


@pytest.mark.anyio
async def test_client_disconnect_cancels_generation_and_marks_the_message(
    platform, db, stream_ollama, ollama, pdf_bytes
):
    import uuid

    from src.db.repositories import ConversationRepository, UserRepository
    from src.db.session import session_scope
    from src.services import documents, qa

    ollama.handler = lambda p: "one two three four five six seven eight [beta.pdf, page 2]." if "Answer:" in p else ""
    with session_scope() as s:
        owner = UserRepository(s).create("a@example.com", "x").id
    documents.upload(platform, owner, "beta.pdf", pdf_bytes("beta.pdf"))
    tokens = 0

    async def disconnected():
        return tokens >= 2

    names = []
    async for e in qa.answer_events(platform, owner, qa.AskInput(Q_BERT), disconnected):
        names.append(e["event"])
        if e["event"] == "token":
            tokens += 1
        if e["event"] == "meta":
            conv_id = uuid.UUID(e["data"]["conversation_id"])
    assert "final" not in names and names.count("token") == 2
    with session_scope() as s:
        convs = ConversationRepository(s)
        last = list(convs.messages(convs.get_owned(conv_id, owner)))[-1]
        assert last.status == "cancelled" and last.grounded is False


def test_second_identical_question_is_served_from_cache(client, ready_user, stream_ollama):
    user, _ = ready_user
    first = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).json()
    calls = stream_ollama["n"]
    second = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).json()
    assert first["cached"] is False and second["cached"] is True
    assert stream_ollama["n"] == calls  # no LLM call
    assert second["answer"] == first["answer"] and second["sources"] == first["sources"]


def test_cache_can_be_bypassed(client, ready_user, stream_ollama):
    user, _ = ready_user
    client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT})
    again = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT, "use_cache": False}).json()
    assert again["cached"] is False


def test_uploading_or_deleting_a_document_invalidates_cached_answers(client, ready_user, pdf_bytes):
    user, ids = ready_user
    client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT})
    upload(client, user, pdf_bytes("alpha.pdf", ["Extra BERT vocabulary notes page."]), name="extra.pdf")
    after_upload = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).json()
    assert after_upload["cached"] is False
    client.delete(f"/api/v1/documents/{ids['beta.pdf']}", headers=auth(user))
    after_delete = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).json()
    assert after_delete["cached"] is False
    assert "beta.pdf" not in {s["source"] for s in after_delete["sources"] + after_delete["retrieved"]}


def test_reindex_invalidates_cached_answers(client, ready_user):
    user, ids = ready_user
    client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT})
    client.post(f"/api/v1/documents/{ids['beta.pdf']}/reindex", headers=auth(user))
    assert client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).json()["cached"] is False


def test_follow_up_with_different_history_is_not_a_cache_hit(client, ready_user):
    user, _ = ready_user
    one = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": "And its size?"}).json()
    client.post(
        "/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT, "conversation_id": one["conversation_id"]}
    )
    two = client.post(
        "/api/v1/chat/ask",
        headers=auth(user),
        json={"question": "And its size?", "conversation_id": one["conversation_id"]},
    ).json()
    assert two["cached"] is False


def test_search_returns_evidence_without_calling_the_llm(client, ready_user, stream_ollama):
    user, _ = ready_user
    calls = stream_ollama["n"]
    body = client.post("/api/v1/search", headers=auth(user), json={"question": Q_BERT, "k": 3}).json()
    assert body["passages"][0]["source"] == "beta.pdf" and "WordPiece" in body["passages"][0]["text"]
    assert stream_ollama["n"] == calls


def test_feedback_is_stored_once_per_user_and_message(client, ready_user):
    from sqlalchemy import func, select

    from src.db.models import Feedback
    from src.db.session import session_scope

    user, _ = ready_user
    answer = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).json()
    for rating in (1, -1):
        r = client.post(
            f"/api/v1/messages/{answer['message_id']}/feedback", headers=auth(user), json={"rating": rating}
        )
        assert r.status_code == 204
    with session_scope() as s:
        assert s.scalar(select(func.count()).select_from(Feedback)) == 1
        assert s.scalar(select(Feedback.rating)) == -1
    assert (
        client.post(
            f"/api/v1/messages/{answer['message_id']}/feedback", headers=auth(user), json={"rating": 0}
        ).status_code
        == 422
    )


def test_delete_conversation(client, ready_user):
    user, _ = ready_user
    conv = client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q_BERT}).json()["conversation_id"]
    assert client.delete(f"/api/v1/conversations/{conv}", headers=auth(user)).status_code == 204
    assert client.get(f"/api/v1/conversations/{conv}", headers=auth(user)).status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 1001},
        {"question": "q", "k": 0},
        {"question": "q", "document_ids": ["not-a-uuid"]},
    ],
)
def test_invalid_questions_are_422(client, body):
    user = register(client, "ana@example.com")
    assert client.post("/api/v1/chat/stream", headers=auth(user), json=body).status_code == 422


def test_ask_is_rate_limited_per_user(make_platform, stream_ollama, research_dir, pdf_bytes):
    import api.main
    from fastapi.testclient import TestClient

    app = api.main.create_app()
    api.main.start_platform(app, make_platform(limits="auth:100/60,ask:2/60,upload:100/60"))
    c = TestClient(app)
    a, b = register(c, "a@example.com"), register(c, "b@example.com")
    codes = [c.post("/api/v1/chat/ask", headers=auth(a), json={"question": Q_BERT}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    # Another user has their own budget
    assert c.post("/api/v1/chat/ask", headers=auth(b), json={"question": Q_BERT}).status_code == 200
