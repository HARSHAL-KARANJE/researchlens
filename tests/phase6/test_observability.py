# Prometheus metrics, health checks, Langfuse tracing and its privacy rules, concurrency gates.

import asyncio

import pytest

from tests.phase6.conftest import auth, register, upload

Q = "How large is the BERT WordPiece vocabulary?"


def test_metrics_use_route_templates_not_raw_paths(client, pdf_bytes):
    user = register(client, "ana@example.com")
    doc = upload(client, user, pdf_bytes("beta.pdf"), name="beta.pdf").json()["document"]["id"]
    client.get(f"/api/v1/documents/{doc}", headers=auth(user))
    client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q})
    client.get("/no/such/path")
    text = client.get("/metrics").text
    assert 'route="/api/v1/documents/{document_id}"' in text
    assert doc not in text  # no ids as label values
    assert 'route="unmatched"' in text
    for name in (
        "researchlens_http_requests_total",
        "researchlens_http_request_duration_seconds_bucket",
        "researchlens_retrieval_duration_seconds_count",
        "researchlens_generation_duration_seconds_count",
        "researchlens_llm_tokens_total",
        "researchlens_cache_requests_total",
        "researchlens_answers_total",
        "researchlens_documents",
        "researchlens_jobs",
        "researchlens_process_resident_memory_bytes",
        "researchlens_http_requests_in_progress",
    ):
        assert name in text, name
    assert 'researchlens_documents{status="ready"}' in text


def test_health_live_and_ready(client, platform):
    assert client.get("/api/v1/health/live").json() == {"status": "ok"}
    ready = client.get("/api/v1/health/ready")
    assert ready.status_code == 200 and ready.json()["checks"]["database"] is True
    # The LLM is optional for readiness (search and history work without it)
    assert "llm" in ready.json()["checks"]
    platform.vectors.ping = lambda: False
    not_ready = client.get("/api/v1/health/ready")
    assert not_ready.status_code == 503 and "vectors" in not_ready.json()["degraded"]


def test_security_headers_and_request_id(client):
    response = client.get("/api/v1/health/live", headers={"X-Request-ID": "abc"})
    assert response.headers["X-Request-ID"] == "abc"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"


class FakeObservation:
    def __init__(self, store, **kwargs):
        self.store, self.record = store, {"start": kwargs, "updates": []}
        store.append(self.record)

    def start_observation(self, **kwargs):
        return FakeObservation(self.store, **kwargs)

    def update(self, **kwargs):
        self.record["updates"].append(kwargs)

    def end(self):
        self.record["ended"] = True


class FakeLangfuse:
    def __init__(self):
        self.records = []

    def start_observation(self, **kwargs):
        return FakeObservation(self.records, **kwargs)

    def flush(self):
        pass


@pytest.fixture
def traced(make_platform, stream_ollama, research_dir):
    import api.main
    from fastapi.testclient import TestClient

    from src.observability.tracing import Tracer

    fake = FakeLangfuse()
    app = api.main.create_app()
    api.main.start_platform(app, make_platform(tracer=Tracer(fake)))
    return TestClient(app), fake


def test_trace_has_a_span_per_stage_with_usage(traced, pdf_bytes):
    client, fake = traced
    user = register(client, "ana@example.com")
    upload(client, user, pdf_bytes("beta.pdf"), name="beta.pdf")
    client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q})
    names = [r["start"]["name"] for r in fake.records]
    assert names == ["ask", "retrieval", "generation", "verification"]
    generation = next(r for r in fake.records if r["start"]["name"] == "generation")
    assert generation["start"]["as_type"] == "generation" and generation["start"]["model"]
    usage = [u["usage_details"] for u in generation["updates"] if "usage_details" in u]
    assert usage and usage[0]["output"] > 0
    retrieval = next(r for r in fake.records if r["start"]["name"] == "retrieval")
    assert any("steps" in u.get("metadata", {}) for u in retrieval["updates"])  # agent decisions
    assert all(r.get("ended") for r in fake.records)


def test_traces_carry_no_question_prompt_answer_or_document_text(traced, pdf_bytes):
    client, fake = traced
    user = register(client, "ana@example.com")
    upload(client, user, pdf_bytes("beta.pdf"), name="beta.pdf")
    client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q})
    dump = repr(fake.records)
    for private in ("WordPiece", "BERT", "vocabulary", "ana@example.com", user["_body"]["user"]["id"]):
        assert private not in dump, private
    assert "'chars':" in dump  # sizes only


def test_trace_content_switch_includes_text(traced, pdf_bytes, monkeypatch):
    import config.settings as cfg

    monkeypatch.setattr(cfg, "TRACE_CONTENT", True)
    client, fake = traced
    user = register(client, "ana@example.com")
    upload(client, user, pdf_bytes("beta.pdf"), name="beta.pdf")
    client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q})
    assert "WordPiece" in repr(fake.records)


def test_tracing_failures_never_break_a_request(make_platform, stream_ollama, research_dir, pdf_bytes):
    import api.main
    from fastapi.testclient import TestClient

    from src.observability.tracing import Tracer

    class Broken:
        def start_observation(self, **kwargs):
            raise ConnectionError("langfuse down")

        def flush(self):
            raise ConnectionError("langfuse down")

    app = api.main.create_app()
    api.main.start_platform(app, make_platform(tracer=Tracer(Broken())))
    client = TestClient(app)
    user = register(client, "ana@example.com")
    upload(client, user, pdf_bytes("beta.pdf"), name="beta.pdf")
    assert client.post("/api/v1/chat/ask", headers=auth(user), json={"question": Q}).status_code == 200


def test_tracer_is_off_without_keys(monkeypatch):
    import config.settings as cfg
    from src.observability.tracing import open_tracer

    monkeypatch.setattr(cfg, "LANGFUSE_PUBLIC_KEY", "")
    assert open_tracer().enabled is False


@pytest.mark.anyio
async def test_llm_slot_times_out_with_503():
    from src.core.errors import Unavailable
    from src.services.resources import Slots

    slots = Slots(retrieval=1, llm=1, llm_timeout=0.05)
    async with slots.llm_slot():
        with pytest.raises(Unavailable):
            async with slots.llm_slot():
                pass


@pytest.mark.anyio
async def test_cpu_work_is_capped_and_runs_off_the_event_loop():
    import threading
    import time

    from src.services.resources import Slots

    slots = Slots(retrieval=2)
    active, peak, lock = [0], [0], threading.Lock()
    loop_thread = threading.get_ident()

    def work():
        assert threading.get_ident() != loop_thread
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1

    ticks = []

    async def heartbeat():
        for _ in range(5):
            ticks.append(time.perf_counter())
            await asyncio.sleep(0.01)

    await asyncio.gather(heartbeat(), *(slots.run_cpu(work) for _ in range(6)))
    assert peak[0] == 2  # never more than the limit at once
    assert len(ticks) == 5  # the loop kept running while CPU work ran
