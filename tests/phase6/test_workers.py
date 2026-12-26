# Celery task (eager mode: the real task function, no broker), its retry policy, and the
# inline dispatcher's background thread.

import uuid

import pytest

from tests.phase6.conftest import register, upload


@pytest.fixture
def eager(platform, monkeypatch):
    from src.workers import tasks
    from src.workers.celery_app import app

    app.conf.task_always_eager = True
    app.conf.task_eager_propagates = True
    monkeypatch.setattr(tasks, "_platform", platform)
    yield app
    app.conf.task_always_eager = False


def queued_job(platform, pdf_bytes):
    from src.db.repositories import UserRepository
    from src.db.session import session_scope
    from src.services import documents

    class Hold:
        def submit(self, job_id):
            self.job_id = job_id
            return "held"

        def shutdown(self):
            pass

    hold = Hold()
    platform.dispatcher = hold
    with session_scope() as s:
        owner = UserRepository(s).create(f"{uuid.uuid4().hex}@example.com", "x").id
    result = documents.upload(platform, owner, "beta.pdf", pdf_bytes("beta.pdf"))
    return owner, result.document.id, hold.job_id


def test_celery_task_processes_a_document(eager, platform, pdf_bytes):
    from src.db.repositories import DocumentRepository, JobRepository
    from src.db.session import session_scope
    from src.workers.tasks import process_document

    owner, doc_id, job_id = queued_job(platform, pdf_bytes)
    result = process_document.apply(args=[str(job_id)]).get()
    assert result["status"] == "succeeded" and result["chunks"] > 0
    with session_scope() as s:
        assert DocumentRepository(s).get_owned(doc_id, owner).status == "ready"
        assert JobRepository(s).get(job_id).status == "succeeded"


def test_celery_task_retries_transient_errors_with_backoff(eager, platform, pdf_bytes, monkeypatch):
    from src.db.repositories import JobRepository
    from src.db.session import session_scope
    from src.workers.tasks import process_document

    owner, doc_id, job_id = queued_job(platform, pdf_bytes)
    real = platform.objects.get
    failures = {"left": 2}

    def flaky(key):
        if failures["left"]:
            failures["left"] -= 1
            raise ConnectionError("blip")
        return real(key)

    platform.objects.get = flaky
    from celery.exceptions import Retry

    from src.workers.tasks import backoff

    # Eager mode raises Retry instead of scheduling the retry. Act as the broker: deliver
    # the task again with the retry count a real redelivery would carry
    outcomes = []
    for retries in range(5):
        try:
            outcomes.append(process_document.apply(args=[str(job_id)], retries=retries).get()["status"])
            break
        except Retry:
            outcomes.append("retry")
    assert outcomes == ["retry", "retry", "succeeded"]
    assert [backoff(n) for n in range(6)] == [10, 20, 40, 80, 160, 300]  # exponential, capped
    with session_scope() as s:
        job = JobRepository(s).get(job_id)
        assert job.status == "succeeded" and job.attempts == 3


def test_celery_task_is_idempotent(eager, platform, pdf_bytes):
    from src.workers.tasks import process_document

    owner, doc_id, job_id = queued_job(platform, pdf_bytes)
    process_document.apply(args=[str(job_id)]).get()
    count = platform.vectors.count(str(owner), str(doc_id))
    again = process_document.apply(args=[str(job_id)]).get()  # a duplicate delivery
    assert again.get("skipped") and platform.vectors.count(str(owner), str(doc_id)) == count


def test_job_for_a_deleted_document_is_cancelled(eager, platform, pdf_bytes):
    from src.db.repositories import JobRepository
    from src.db.session import session_scope
    from src.services import documents
    from src.workers.tasks import process_document

    owner, doc_id, job_id = queued_job(platform, pdf_bytes)
    documents.delete(platform, owner, doc_id)
    assert process_document.apply(args=[str(job_id)]).get()["status"] in ("missing", "cancelled")
    with session_scope() as s:
        assert JobRepository(s).get(job_id) is None  # cascade removed the job row too


def test_celery_reliability_settings():
    from src.workers.celery_app import app

    assert app.conf.task_acks_late and app.conf.task_reject_on_worker_lost
    assert app.conf.worker_prefetch_multiplier == 1
    assert app.conf.task_time_limit > app.conf.task_soft_time_limit
    assert app.conf.broker_transport_options["visibility_timeout"] > app.conf.task_time_limit


def test_inline_dispatcher_runs_in_a_background_thread(platform, pdf_bytes):
    from src.db.repositories import JobRepository
    from src.db.session import session_scope
    from src.services.ingestion import InlineDispatcher

    owner, doc_id, job_id = queued_job(platform, pdf_bytes)
    dispatcher = InlineDispatcher(platform, retries=1, backoff=0)
    dispatcher.submit(job_id)
    dispatcher.wait(30)
    with session_scope() as s:
        assert JobRepository(s).get(job_id).status == "succeeded"
    dispatcher.shutdown()


def test_unfinished_jobs_are_requeued_after_a_restart(platform, pdf_bytes):
    from src.services.ingestion import recover_unfinished

    owner, doc_id, job_id = queued_job(platform, pdf_bytes)

    class Record:
        jobs = []

        def submit(self, job_id):
            self.jobs.append(job_id)

    platform.dispatcher = Record()
    assert recover_unfinished(platform) == 1 and platform.dispatcher.jobs == [job_id]


def test_queue_outage_marks_the_upload_failed_with_503(client, platform, pdf_bytes):
    class Down:
        def submit(self, job_id):
            raise ConnectionError("redis down")

        def shutdown(self):
            pass

    platform.dispatcher = Down()
    user = register(client, "ana@example.com")
    response = upload(client, user, pdf_bytes("alpha.pdf"))
    assert response.status_code == 503
    docs = client.get("/api/v1/documents", headers={"Authorization": user["Authorization"]}).json()
    assert docs[0]["status"] == "failed"  # visible and recoverable with reindex
