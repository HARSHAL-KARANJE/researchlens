# Cross-user isolation: user B must never see, search, download, change or receive cached
# results derived from user A's documents, through any route or any layer.

import pytest

from tests.phase6.conftest import auth, register, upload

Q_DPR = "How long does building the FAISS index take?"  # answerable only from gamma.pdf


@pytest.fixture
def two_users(client, pdf_bytes):
    a = register(client, "a@example.com")
    b = register(client, "b@example.com")
    a_doc = upload(client, a, pdf_bytes("gamma.pdf"), name="gamma.pdf").json()
    b_doc = upload(client, b, pdf_bytes("alpha.pdf"), name="alpha.pdf").json()
    return a, b, a_doc, b_doc


def test_document_routes_hide_other_users_documents(client, two_users):
    a, b, a_doc, _ = two_users
    doc_id, job_id = a_doc["document"]["id"], a_doc["job"]["id"]
    assert [d["filename"] for d in client.get("/api/v1/documents", headers=auth(b)).json()] == ["alpha.pdf"]
    for method, path in (
        ("get", f"/api/v1/documents/{doc_id}"),
        ("get", f"/api/v1/documents/{doc_id}/file"),
        ("get", f"/api/v1/documents/{doc_id}/job"),
        ("delete", f"/api/v1/documents/{doc_id}"),
        ("post", f"/api/v1/documents/{doc_id}/reindex"),
        ("get", f"/api/v1/jobs/{job_id}"),
    ):
        # 404, not 403: B cannot even learn that the document exists
        assert getattr(client, method)(path, headers=auth(b)).status_code == 404, path
    assert client.get(f"/api/v1/documents/{doc_id}", headers=auth(a)).json()["status"] == "ready"


def test_questions_never_use_another_users_documents(client, two_users):
    a, b, _, _ = two_users
    answer_b = client.post("/api/v1/chat/ask", headers=auth(b), json={"question": Q_DPR}).json()
    assert "gamma.pdf" not in str(answer_b) and "8.5 hours" not in str(answer_b)
    answer_a = client.post("/api/v1/chat/ask", headers=auth(a), json={"question": Q_DPR}).json()
    assert answer_a["sources"][0]["source"] == "gamma.pdf"


def test_selecting_another_users_document_id_is_404(client, two_users):
    a, b, a_doc, _ = two_users
    body = {"question": Q_DPR, "document_ids": [a_doc["document"]["id"]]}
    assert client.post("/api/v1/chat/stream", headers=auth(b), json=body).status_code == 404
    assert client.post("/api/v1/chat/ask", headers=auth(b), json=body).status_code == 404
    assert client.post("/api/v1/search", headers=auth(b), json=body).status_code == 404


def test_search_returns_only_own_passages(client, two_users):
    _, b, _, _ = two_users
    passages = client.post("/api/v1/search", headers=auth(b), json={"question": Q_DPR, "k": 20}).json()["passages"]
    assert all(p["source"] == "alpha.pdf" for p in passages)


def test_cached_answers_are_per_user(client, two_users, stream_ollama):
    a, b, _, _ = two_users
    first_a = client.post("/api/v1/chat/ask", headers=auth(a), json={"question": Q_DPR}).json()
    assert first_a["cached"] is False
    # The same question from B is NOT served A's cached answer
    first_b = client.post("/api/v1/chat/ask", headers=auth(b), json={"question": Q_DPR}).json()
    assert first_b["cached"] is False and "gamma.pdf" not in str(first_b)


def test_conversations_and_feedback_are_private(client, two_users):
    a, b, _, _ = two_users
    answer = client.post("/api/v1/chat/ask", headers=auth(a), json={"question": Q_DPR}).json()
    conv, message = answer["conversation_id"], answer["message_id"]
    assert client.get("/api/v1/conversations", headers=auth(b)).json() == []
    assert client.get(f"/api/v1/conversations/{conv}", headers=auth(b)).status_code == 404
    assert client.delete(f"/api/v1/conversations/{conv}", headers=auth(b)).status_code == 404
    assert client.post(f"/api/v1/messages/{message}/feedback", headers=auth(b), json={"rating": 1}).status_code == 404
    # B cannot continue A's conversation either
    assert (
        client.post(
            "/api/v1/chat/ask", headers=auth(b), json={"question": "And its speed?", "conversation_id": conv}
        ).status_code
        == 404
    )


def test_projects_accept_only_own_documents(client, two_users):
    a, b, a_doc, b_doc = two_users
    bad = client.post(
        "/api/v1/projects", headers=auth(b), json={"name": "x", "document_ids": [a_doc["document"]["id"]]}
    )
    assert bad.status_code == 404
    ok = client.post("/api/v1/projects", headers=auth(b), json={"name": "x", "document_ids": [b_doc["document"]["id"]]})
    assert ok.status_code == 201
    assert client.get("/api/v1/projects", headers=auth(a)).json() == []


def test_vector_layer_filters_by_owner_even_with_the_right_document_id(platform, two_users):
    import numpy as np

    a, b, a_doc, _ = two_users
    a_id, b_id = a["_body"]["user"]["id"], b["_body"]["user"]["id"]
    doc = a_doc["document"]["id"]
    vector = np.ones(384, dtype="float32") / np.sqrt(384)
    assert platform.vectors.search(vector, a_id, [doc], 10)
    assert platform.vectors.search(vector, b_id, [doc], 10) == []
    assert platform.vectors.fetch(b_id, [doc]) == []
    assert platform.vectors.delete_document(b_id, doc) == 0
    assert platform.vectors.count(a_id, doc) > 0


def test_scoped_corpus_rejects_a_record_from_another_owner(platform, two_users):
    from src.vectors.base import ChunkRecord
    from src.vectors.corpus import DocRef, ScopedCorpus

    a, b, a_doc, _ = two_users

    class Leaky:
        name = "leaky"

        def fetch(self, owner_id, document_ids):
            return [
                ChunkRecord(
                    "x",
                    a["_body"]["user"]["id"],
                    a_doc["document"]["id"],
                    {"text": "t", "source": "gamma.pdf", "page": 1, "position": 0},
                )
            ]

    with pytest.raises(RuntimeError, match="outside the requested scope"):
        ScopedCorpus(Leaky(), b["_body"]["user"]["id"], [DocRef(a_doc["document"]["id"], "v", "gamma.pdf")])


def test_object_keys_live_under_the_owners_prefix(platform, two_users):
    a, b, a_doc, b_doc = two_users
    keys = sorted(
        str(p.relative_to(platform.objects.root)).replace("\\", "/") for p in platform.objects.root.rglob("*.pdf")
    )
    assert keys == sorted(
        [
            f"users/{a['_body']['user']['id']}/documents/{a_doc['document']['id']}/original.pdf",
            f"users/{b['_body']['user']['id']}/documents/{b_doc['document']['id']}/original.pdf",
        ]
    )


@pytest.mark.parametrize("key", ["../etc/passwd", "users/../../x", "users/not-a-uuid/x.pdf", "/abs/path.pdf"])
def test_object_store_rejects_keys_outside_user_space(platform, key):
    with pytest.raises(ValueError):
        platform.objects.put(key, b"x")


def test_research_mode_sees_only_own_documents(client, two_users):
    a, b, a_doc, _ = two_users
    client.post("/api/v1/research/backfill", headers=auth(b))
    status = client.get("/api/v1/research/status", headers=auth(b)).json()
    assert status["indexed"] == ["alpha.pdf"]
    answer = client.post("/api/v1/research/ask", headers=auth(b), json={"question": Q_DPR}).json()
    assert "gamma.pdf" not in str(answer)
    bad = client.post(
        "/api/v1/research/ask", headers=auth(b), json={"question": Q_DPR, "document_ids": [a_doc["document"]["id"]]}
    )
    assert bad.status_code == 404


def test_admin_has_no_route_into_user_documents(client, two_users):
    a, b, a_doc, _ = two_users  # a is the first account: the admin
    assert a["_body"]["user"]["role"] == "admin"
    # Admin endpoints expose counts, not other users' content; document routes stay owner-only
    b_doc_ids = [d["id"] for d in client.get("/api/v1/documents", headers=auth(b)).json()]
    assert client.get(f"/api/v1/documents/{b_doc_ids[0]}", headers=auth(a)).status_code == 404
