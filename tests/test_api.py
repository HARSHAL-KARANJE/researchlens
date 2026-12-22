# REST API: status codes, upload limits, the metadata filter, sessions and request ids.
# Uses the real app (with its middleware); the startup step is skipped and a pipeline
# with the fake models from conftest is put in its place.

import pytest
from fastapi.testclient import TestClient

import api.main
import api.routes as routes
from src.agent.memory import Sessions
from tests.test_pipeline import scripted


@pytest.fixture
def client(make_pipeline, ollama, tmp_path, monkeypatch):
    ollama.handler = scripted
    monkeypatch.setattr(routes, "RAW_DIR", tmp_path / "uploads")
    monkeypatch.setattr(routes, "INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setattr(routes, "check_ollama", lambda: (True, True))
    app = api.main.app
    app.state.pipeline = make_pipeline()
    app.state.sessions = Sessions()
    # Not used as a context manager: the startup step (which indexes data/raw) doesn't run
    return TestClient(app)


def ask(client, **body):
    return client.post("/ask", json={"question": "How large is the BERT WordPiece vocabulary?", **body})


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["documents"] == ["alpha.pdf", "beta.pdf", "gamma.pdf"]


def test_ask_returns_answer_sources_trace_and_stats(client):
    response = ask(client)
    assert response.status_code == 200
    body = response.json()
    assert body["sources"][0]["source"] == "beta.pdf"
    assert body["trace"][0]["step"] == "retrieve" and body["stats"]["llm_calls"] == 1
    assert "context" not in body                    # chunk texts are not sent
    assert response.headers["X-Request-ID"]


def test_request_id_is_echoed_or_generated(client):
    assert ask(client).headers["X-Request-ID"] != ask(client).headers["X-Request-ID"]
    assert client.get("/health", headers={"X-Request-ID": "abc123"}).headers["X-Request-ID"] == "abc123"


def test_unanswerable_question_returns_200_with_refusal(client):
    response = client.post("/ask", json={"question": "How do I cook biryani?"})
    assert response.status_code == 200 and response.json()["answer"].startswith("I don't know")


@pytest.mark.parametrize("body", [
    {"question": ""}, {"question": "   "}, {"question": "x" * 1001},
    {"question": "q", "k": 0}, {"question": "q", "k": 11},
    {"question": "q", "session_id": "has space"}, {"question": "q", "session_id": "x" * 65},
    {"question": "q", "session_id": ""},
])
def test_invalid_requests_are_422(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_unknown_source_is_404(client):
    assert ask(client, sources=["missing.pdf"]).status_code == 404


def test_source_filter(client):
    body = ask(client, sources=["gamma.pdf"]).json()
    assert all(s["source"] == "gamma.pdf" for s in body["sources"] + body["retrieved"])


def test_ollama_down_is_503(client, ollama):
    ollama.down = True
    assert ask(client).status_code == 503


# --- upload ---

def test_upload_rejects_non_pdf_names_and_fake_pdfs(client):
    assert client.post("/upload", files={"file": ("notes.txt", b"%PDF-1.4", "text/plain")}).status_code == 400
    assert client.post("/upload", files={"file": ("fake.pdf", b"hello", "application/pdf")}).status_code == 400


def test_upload_too_large_is_413(client, monkeypatch):
    monkeypatch.setattr(routes, "MAX_UPLOAD_MB", 0.0001)          # about 100 bytes
    response = client.post("/upload", files={"file": ("big.pdf", b"%PDF" + b"0" * 500, "application/pdf")})
    assert response.status_code == 413


def test_upload_unreadable_pdf_is_422_and_not_kept(client, tmp_path):
    response = client.post("/upload", files={"file": ("broken.pdf", b"%PDF-1.4 broken", "application/pdf")})
    assert response.status_code == 422
    assert not (tmp_path / "uploads" / "broken.pdf").exists()


def test_upload_then_duplicate(client, papers, tmp_path):
    data = papers["alpha.pdf"].read_bytes()
    client.app.state.pipeline = type(client.app.state.pipeline)()      # empty store
    first = client.post("/upload", files={"file": ("alpha.pdf", data, "application/pdf")})
    assert first.status_code == 200 and first.json()["chunks_added"] > 0
    assert (tmp_path / "index" / "manifest.json").exists()             # index saved
    assert client.post("/upload", files={"file": ("alpha.pdf", data, "application/pdf")}).status_code == 409


def test_upload_path_traversal_is_neutralised(client, papers, tmp_path):
    client.app.state.pipeline = type(client.app.state.pipeline)()
    data = papers["gamma.pdf"].read_bytes()
    response = client.post("/upload", files={"file": ("../../evil.pdf", data, "application/pdf")})
    assert response.status_code == 200 and response.json()["filename"] == "evil.pdf"
    assert (tmp_path / "uploads" / "evil.pdf").exists()


# --- sessions ---

def test_follow_up_uses_the_session_history(client, ollama):
    first = ask(client, session_id="alice").json()
    assert first["standalone_question"] == "How large is the BERT WordPiece vocabulary?"
    ollama.handler = lambda p: ("How long does building the DPR FAISS index take?"
                                if "Standalone question:" in p else scripted(p))
    second = client.post("/ask", json={"question": "And how long does its index take?", "session_id": "alice"}).json()
    assert second["standalone_question"] == "How long does building the DPR FAISS index take?"
    assert second["trace"][0] == {"step": "memory", "rewritten": True, "llm_calls": 1}


def test_sessions_are_isolated(client, ollama):
    ask(client, session_id="alice")
    # bob has no history: his follow-up is not rewritten, and no rewrite call is made
    bob = client.post("/ask", json={"question": "And its index?", "session_id": "bob"}).json()
    assert bob["standalone_question"] == "And its index?"
    assert not any("Standalone question:" in p for p in ollama.prompts)
    alice, bob = (client.app.state.sessions.history(s) for s in ("alice", "bob"))
    assert [q for q, _ in alice] == ["How large is the BERT WordPiece vocabulary?"]
    assert [q for q, _ in bob] == ["And its index?"]                # each sees only its own turns


def test_the_resolved_question_is_stored_for_chained_follow_ups(client, ollama):
    ask(client, session_id="dan")
    ollama.handler = lambda p: ("How long does building the DPR FAISS index take?"
                                if "Standalone question:" in p else scripted(p))
    client.post("/ask", json={"question": "And its index time?", "session_id": "dan"})
    assert [q for q, _ in client.app.state.sessions.history("dan")][-1] == \
        "How long does building the DPR FAISS index take?"


def test_refusals_are_not_stored(client):
    client.post("/ask", json={"question": "How do I cook biryani?", "session_id": "carol"})
    assert client.app.state.sessions.history("carol") == []


def test_scanned_pdf_upload_is_422_and_not_kept(client, tmp_path):
    import pymupdf
    doc = pymupdf.open()
    doc.new_page().draw_rect(pymupdf.Rect(50, 50, 100, 100), fill=(0, 0, 0))
    data = doc.tobytes()
    response = client.post("/upload", files={"file": ("scan.pdf", data, "application/pdf")})
    assert response.status_code == 422 and "scanned" in response.json()["detail"]
    assert not (tmp_path / "uploads" / "scan.pdf").exists()


def test_delete_session(client):
    ask(client, session_id="alice")
    assert client.delete("/session/alice").status_code == 200
    assert client.delete("/session/alice").status_code == 404
    assert client.app.state.sessions.history("alice") == []


def test_no_session_id_stores_nothing(client):
    ask(client)
    assert len(client.app.state.sessions) == 0
