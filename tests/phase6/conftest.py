# Phase 6 fixtures. Every test gets its own database (a temporary SQLite file, schema from
# the ORM metadata; tests/phase6/test_migrations.py tests the Alembic migrations), its own
# vector folder, object folder, cache and rate limiter. Nothing touches data/ or real user
# documents. The models are the conftest fakes; Ollama streaming is faked through httpx.

from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.conftest import PAPERS, make_pdf


class SyncDispatcher:
    """Runs a job at once, in the caller's thread (deterministic tests)."""

    def __init__(self, platform, retries: int = 2):
        self.platform = platform
        self.retries = retries
        self.submitted: list[uuid.UUID] = []
        self.results: list[dict] = []

    def submit(self, job_id):
        from src.services.ingestion import TransientIngestError, run_ingest

        self.submitted.append(job_id)
        for attempt in range(1, self.retries + 2):
            try:
                self.results.append(run_ingest(self.platform, job_id, attempt, final_attempt=attempt > self.retries))
                break
            except TransientIngestError:
                if attempt > self.retries:
                    self.results.append({"status": "failed"})
        return f"sync-{job_id}"

    def shutdown(self):
        pass


@pytest.fixture
def db(tmp_path, monkeypatch):
    import config.settings as cfg
    from src.db import session as db_session
    from src.db.models import Base

    url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setattr(cfg, "DATABASE_URL", url)
    engine = db_session.configure(url)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def stream_ollama(ollama):
    """Ollama's streaming endpoint, scripted by the same handler as the non-streaming fake."""
    from src.generation import streaming
    from tests.test_pipeline import scripted

    # The well-behaved scripted model of the Phase 1-5 API tests (it cites the context it
    # was given). The plain default would cite the prompt's example "[file.pdf, page 3]"
    ollama.handler = scripted
    calls = {"n": 0, "fail": False}

    def handle(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if ollama.down or calls["fail"]:
            raise httpx.ConnectError("connection refused")
        prompt = json.loads(request.content)["prompt"]
        ollama.prompts.append(prompt)
        reply = ollama.handler(prompt)
        words = reply.split(" ")
        lines = [
            json.dumps({"response": w + (" " if i < len(words) - 1 else ""), "done": False})
            for i, w in enumerate(words)
        ]
        lines.append(
            json.dumps(
                {
                    "response": "",
                    "done": True,
                    "prompt_eval_count": len(prompt.split()),
                    "eval_count": len(words),
                    "eval_duration": 1_000_000,
                }
            )
        )
        return httpx.Response(200, content="\n".join(lines).encode())

    streaming.transport = httpx.MockTransport(handle)
    yield calls
    streaming.transport = None


@pytest.fixture
def make_platform(tmp_path, db):
    from src.cache.cache import Cache, MemoryBackend
    from src.cache.ratelimit import MemoryCounter, RateLimiter, parse_limits
    from src.observability.tracing import Tracer
    from src.services.container import Platform
    from src.services.resources import Slots
    from src.storage.objects import LocalObjectStore
    from src.vectors.faiss_index import FaissVectorIndex

    def build(
        vectors=None,
        limits: str = "auth:1000/60,ask:1000/60,upload:1000/60,search:1000/60",
        tracer=None,
        objects=None,
        cache=None,
        folder: Path | None = None,
    ):
        root = folder or tmp_path
        platform = Platform(
            vectors=vectors or FaissVectorIndex(root / "vectors"),
            objects=objects or LocalObjectStore(root / "objects"),
            cache=cache or Cache(MemoryBackend()),
            limiter=RateLimiter(MemoryCounter(), parse_limits(limits)),
            tracer=tracer or Tracer(None),
            slots=Slots(retrieval=2, llm=1, llm_timeout=5),
        )
        platform.dispatcher = SyncDispatcher(platform)
        return platform

    return build


@pytest.fixture
def platform(make_platform):
    return make_platform()


# Not a context manager: TestClient(app) without `with` skips the lifespan, which would
# configure the real database; start_platform does what the tests need instead
@pytest.fixture
def client(platform, stream_ollama, research_dir):
    import api.main
    import src.services.research as research

    research._services.clear()
    app = api.main.create_app()
    api.main.start_platform(app, platform)
    return TestClient(app)


@pytest.fixture
def research_dir(tmp_path, monkeypatch):
    import config.settings as cfg

    monkeypatch.setattr(cfg, "RESEARCH_DIR", str(tmp_path / "research"))
    return tmp_path / "research"


@pytest.fixture
def pdf_bytes(tmp_path):
    def build(name: str = "alpha.pdf", pages: list[str] | None = None) -> bytes:
        path = make_pdf(tmp_path / f"src-{uuid.uuid4().hex}-{name}", pages or PAPERS[name])
        return path.read_bytes()

    return build


PASSWORD = "Correct-Horse-9"


def register(client, email: str, password: str = PASSWORD) -> dict:
    response = client.post("/api/v1/auth/register", json={"email": email, "password": password})
    assert response.status_code == 201, response.text
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}", "_body": body}


def auth(headers: dict) -> dict:
    return {k: v for k, v in headers.items() if not k.startswith("_")}


def upload(client, headers, data: bytes, name: str = "alpha.pdf"):
    return client.post("/api/v1/documents", headers=auth(headers), files={"file": (name, data, "application/pdf")})


def sse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if name:
            events.append((name, data))
    return events
