# Document library: upload, background processing, duplicates, download, delete, reindex,
# failures and retries, restart persistence.

import uuid

import pytest

from tests.phase6.conftest import auth, register, upload


def test_upload_is_processed_in_the_background_and_becomes_ready(client, platform, pdf_bytes):
    user = register(client, "ana@example.com")
    response = upload(client, user, pdf_bytes("alpha.pdf"))
    assert response.status_code == 202
    body = response.json()
    assert body["duplicate"] is False and body["job"]["kind"] == "ingest"
    doc = client.get(f"/api/v1/documents/{body['document']['id']}", headers=auth(user)).json()
    job = client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth(user)).json()
    assert doc["status"] == "ready" and doc["chunk_count"] > 0 and doc["page_count"] == 2
    assert job["status"] == "succeeded" and job["progress"] == 100 and job["attempts"] == 1
    owner = user["_body"]["user"]["id"]
    assert platform.vectors.count(owner, doc["id"]) == doc["chunk_count"]


def test_same_content_twice_is_a_duplicate_not_a_second_copy(client, platform, pdf_bytes):
    user = register(client, "ana@example.com")
    data = pdf_bytes("alpha.pdf")
    first = upload(client, user, data).json()
    second = upload(client, user, data, name="renamed.pdf").json()
    assert second["duplicate"] is True and second["document"]["id"] == first["document"]["id"]
    assert len(client.get("/api/v1/documents", headers=auth(user)).json()) == 1
    assert len(platform.dispatcher.submitted) == 1


def test_same_name_different_content_gets_a_unique_name(client, pdf_bytes):
    user = register(client, "ana@example.com")
    upload(client, user, pdf_bytes("alpha.pdf"))
    second = upload(client, user, pdf_bytes("beta.pdf"), name="alpha.pdf").json()
    assert second["document"]["filename"] == "alpha (2).pdf"


def test_two_users_can_upload_the_same_file_separately(client, pdf_bytes):
    data = pdf_bytes("alpha.pdf")
    a, b = register(client, "a@example.com"), register(client, "b@example.com")
    da, db_ = upload(client, a, data).json(), upload(client, b, data).json()
    assert da["duplicate"] is db_["duplicate"] is False
    assert da["document"]["id"] != db_["document"]["id"]


@pytest.mark.parametrize(
    "name,data,status",
    [
        ("notes.txt", b"%PDF-1.4 hello", 422),
        ("fake.pdf", b"hello world", 422),
        ("broken.pdf", b"%PDF-1.4 this is not really a pdf", 422),
    ],
)
def test_invalid_files_are_rejected_and_nothing_is_stored(client, platform, name, data, status):
    user = register(client, "ana@example.com")
    assert upload(client, user, data, name).status_code == status
    assert client.get("/api/v1/documents", headers=auth(user)).json() == []
    assert not list((platform.objects.root).rglob("*.pdf"))


def test_too_large_upload_is_413(client, monkeypatch, pdf_bytes):
    import config.settings as cfg

    monkeypatch.setattr(cfg, "MAX_UPLOAD_MB", 0.001)
    user = register(client, "ana@example.com")
    assert upload(client, user, pdf_bytes("alpha.pdf")).status_code == 413


def test_path_in_filename_is_stripped(client, pdf_bytes):
    user = register(client, "ana@example.com")
    body = upload(client, user, pdf_bytes("alpha.pdf"), name="../../etc/evil.pdf").json()
    assert body["document"]["filename"] == "evil.pdf"


def test_download_returns_the_original_bytes(client, pdf_bytes):
    user = register(client, "ana@example.com")
    data = pdf_bytes("alpha.pdf")
    doc_id = upload(client, user, data).json()["document"]["id"]
    response = client.get(f"/api/v1/documents/{doc_id}/file", headers=auth(user))
    assert response.status_code == 200 and response.content == data
    assert response.headers["content-type"] == "application/pdf"
    assert "no-store" in response.headers["cache-control"]


def test_scanned_pdf_without_text_fails_permanently_with_a_reason(client, platform, tmp_path, monkeypatch):
    import pymupdf

    from src.services import ingestion

    # OCR off for this test: a blank page has no text either way
    monkeypatch.setattr(ingestion, "_extractor", None)
    import config.settings as cfg

    monkeypatch.setattr(cfg, "OCR", False)
    doc = pymupdf.open()
    doc.new_page()
    blank = doc.tobytes()
    user = register(client, "ana@example.com")
    body = upload(client, user, blank, "blank.pdf").json()
    state = client.get(f"/api/v1/documents/{body['document']['id']}", headers=auth(user)).json()
    job = client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth(user)).json()
    assert state["status"] == "failed" and "No text found" in state["error"]
    assert job["status"] == "failed" and job["attempts"] == 1  # permanent: not retried
    assert "rl-ingest" not in state["error"]  # no server paths in messages


def test_transient_storage_error_is_retried_then_succeeds(client, platform, pdf_bytes):
    real_get = platform.objects.get
    failures = {"left": 1}

    def flaky(key):
        if failures["left"]:
            failures["left"] -= 1
            raise ConnectionError("storage blip")
        return real_get(key)

    platform.objects.get = flaky
    user = register(client, "ana@example.com")
    body = upload(client, user, pdf_bytes("alpha.pdf")).json()
    job = client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth(user)).json()
    assert job["status"] == "succeeded" and job["attempts"] == 2


def test_transient_error_on_every_attempt_ends_failed(client, platform, pdf_bytes):
    def down(key):
        raise ConnectionError("storage down")

    user = register(client, "ana@example.com")
    data = pdf_bytes("alpha.pdf")
    platform.objects.get = down
    body = upload(client, user, data).json()
    job = client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth(user)).json()
    doc = client.get(f"/api/v1/documents/{body['document']['id']}", headers=auth(user)).json()
    assert job["status"] == "failed" and job["attempts"] == 3 and doc["status"] == "failed"


def test_running_the_same_job_again_does_not_duplicate_chunks(client, platform, pdf_bytes):
    from src.db.models import ProcessingJob
    from src.db.session import session_scope
    from src.services.ingestion import run_ingest

    user = register(client, "ana@example.com")
    body = upload(client, user, pdf_bytes("alpha.pdf")).json()
    owner, doc_id = user["_body"]["user"]["id"], body["document"]["id"]
    before = platform.vectors.count(owner, doc_id)
    # A duplicate delivery of the finished job: skipped
    assert run_ingest(platform, uuid.UUID(body["job"]["id"]))["skipped"] is True
    # Forced re-run (as after a crash mid-task): same deterministic ids, same count
    with session_scope() as s:
        s.get(ProcessingJob, uuid.UUID(body["job"]["id"])).status = "queued"
    run_ingest(platform, uuid.UUID(body["job"]["id"]))
    assert platform.vectors.count(owner, doc_id) == before


def test_reindex_replaces_vectors_with_the_same_ids(client, platform, pdf_bytes):
    user = register(client, "ana@example.com")
    body = upload(client, user, pdf_bytes("alpha.pdf")).json()
    owner, doc_id = user["_body"]["user"]["id"], body["document"]["id"]
    ids_before = sorted(r.chunk_id for r in platform.vectors.fetch(owner, [doc_id]))
    job = client.post(f"/api/v1/documents/{doc_id}/reindex", headers=auth(user))
    assert job.status_code == 202 and job.json()["kind"] == "reindex"
    assert client.get(f"/api/v1/jobs/{job.json()['id']}", headers=auth(user)).json()["status"] == "succeeded"
    assert sorted(r.chunk_id for r in platform.vectors.fetch(owner, [doc_id])) == ids_before


def test_delete_removes_vectors_file_and_rows(client, platform, pdf_bytes):
    user = register(client, "ana@example.com")
    body = upload(client, user, pdf_bytes("alpha.pdf")).json()
    owner, doc_id = user["_body"]["user"]["id"], body["document"]["id"]
    response = client.delete(f"/api/v1/documents/{doc_id}", headers=auth(user))
    assert response.status_code == 200 and response.json()["vectors_removed"] > 0
    assert platform.vectors.count(owner, doc_id) == 0
    assert not list(platform.objects.root.rglob("*.pdf"))
    assert client.get(f"/api/v1/documents/{doc_id}", headers=auth(user)).status_code == 404
    assert client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth(user)).status_code == 404


def test_delete_with_vector_database_down_deletes_nothing(client, platform, pdf_bytes):
    user = register(client, "ana@example.com")
    doc_id = upload(client, user, pdf_bytes("alpha.pdf")).json()["document"]["id"]

    def down(*a):
        raise ConnectionError("qdrant down")

    platform.vectors.delete_document = down
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=auth(user)).status_code == 503
    doc = client.get(f"/api/v1/documents/{doc_id}", headers=auth(user)).json()
    assert doc["status"] == "ready"  # still usable, nothing half-deleted


def test_restart_keeps_documents_and_answers(client, make_platform, platform, pdf_bytes, stream_ollama, tmp_path):
    import api.main
    from fastapi.testclient import TestClient

    user = register(client, "ana@example.com")
    upload(client, user, pdf_bytes("beta.pdf"), name="beta.pdf")
    # A new process: new platform objects over the same database and folders
    app = api.main.create_app()
    api.main.start_platform(app, make_platform(folder=tmp_path))
    restarted = TestClient(app)
    login = restarted.post("/api/v1/auth/login", json={"email": "ana@example.com", "password": "Correct-Horse-9"})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    docs = restarted.get("/api/v1/documents", headers=headers).json()
    assert [d["status"] for d in docs] == ["ready"]
    answer = restarted.post(
        "/api/v1/chat/ask", headers=headers, json={"question": "How large is the BERT WordPiece vocabulary?"}
    ).json()
    assert answer["sources"][0]["source"] == "beta.pdf"


def test_long_filenames_are_shortened_but_keep_the_extension():
    from src.services.documents import clean_filename

    name = clean_filename("a" * 300 + ".pdf")
    assert len(name) <= 200 and name.endswith(".pdf")
    assert clean_filename("../../etc/x.pdf") == "x.pdf"
