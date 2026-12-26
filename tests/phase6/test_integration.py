# Integration tests against REAL services (PostgreSQL, Redis, Qdrant server, MinIO).
# Skipped unless run with --integration and the service URLs are set, as CI does:
#
#   RL_TEST_POSTGRES_URL  postgresql+psycopg://user:pass@localhost:5432/db   (throwaway database)
#   RL_TEST_REDIS_URL     redis://localhost:6379/15                         (flushed by the tests)
#   RL_TEST_QDRANT_URL    http://localhost:6333
#   RL_TEST_S3_URL        http://localhost:9000   + RL_TEST_S3_ACCESS_KEY / RL_TEST_S3_SECRET_KEY
#
# Point them only at disposable services: the tests drop tables and flush the Redis database.
# The models and Ollama are still the fakes of conftest (this checks the infrastructure).

import os
import uuid

import pytest

from tests.phase6.conftest import SyncDispatcher, auth, register, sse_events, upload
from tests.phase6.test_vectors import DOC_1, DOC_2, OWNER_A, OWNER_B, records, vec

pytestmark = pytest.mark.integration


def need(*names: str) -> list[str]:
    values = [os.environ.get(n) for n in names]
    if not all(values):
        pytest.skip(f"set {', '.join(names)} to run against real services")
    return values  # type: ignore[return-value]


@pytest.fixture
def redis_client():
    import redis

    (url,) = need("RL_TEST_REDIS_URL")
    client = redis.Redis.from_url(url)
    client.flushdb()
    yield client
    client.flushdb()
    client.close()


@pytest.fixture
def qdrant():
    from src.vectors.qdrant_index import QdrantVectorIndex

    (url,) = need("RL_TEST_QDRANT_URL")
    name = f"it_{uuid.uuid4().hex[:8]}"
    index = QdrantVectorIndex(url=url, collection=name)
    yield index
    index.client.delete_collection(name)
    index.client.close()


@pytest.fixture
def s3():
    from src.storage.objects import S3ObjectStore

    url, key, secret = need("RL_TEST_S3_URL", "RL_TEST_S3_ACCESS_KEY", "RL_TEST_S3_SECRET_KEY")
    store = S3ObjectStore(f"it-{uuid.uuid4().hex[:8]}", url, "us-east-1", key, secret)
    store.ensure_bucket()
    yield store
    store.delete_prefix("users/")
    store.client.delete_bucket(Bucket=store.bucket)


@pytest.fixture
def postgres(monkeypatch):
    import config.settings as cfg
    from src.db import session as db_session
    from src.db.models import Base

    (url,) = need("RL_TEST_POSTGRES_URL")
    monkeypatch.setattr(cfg, "DATABASE_URL", url)
    engine = db_session.configure(url)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()


# --- Redis ---


def test_redis_cache_is_shared_between_replicas_and_scoped_per_user(redis_client):
    from src.cache.cache import Cache, RedisBackend

    replica_1, replica_2 = Cache(RedisBackend(redis_client)), Cache(RedisBackend(redis_client))
    key_a = Cache.answer_key("owner-a", {"q": "same question"})
    key_b = Cache.answer_key("owner-b", {"q": "same question"})
    replica_1.set_json("answer", key_a, {"answer": "for A"}, ttl=60)
    assert replica_2.get_json("answer", key_a) == {"answer": "for A"}  # another replica hits
    assert replica_2.get_json("answer", key_b) is None  # same question, other user: miss
    assert 0 < redis_client.ttl(key_a) <= 60
    replica_2.purge_owner("owner-a")
    assert replica_1.get_json("answer", key_a) is None


def test_redis_rate_limit_counts_across_replicas(redis_client):
    from src.cache.ratelimit import RateLimiter, RedisCounter, parse_limits

    limits = parse_limits("ask:3/60")
    replica_1 = RateLimiter(RedisCounter(redis_client), limits)
    replica_2 = RateLimiter(RedisCounter(redis_client), limits)
    results = [r.check("ask", "user-1").allowed for r in (replica_1, replica_2, replica_1, replica_2)]
    assert results == [True, True, True, False]  # one budget, wherever the request lands
    assert replica_1.check("ask", "user-2").allowed


# --- Qdrant server ---


def test_qdrant_server_filters_by_owner_and_document(qdrant):
    qdrant.upsert(records(OWNER_A, DOC_1, 3) + records(OWNER_A, DOC_2, 3, offset=10) + records(OWNER_B, DOC_1, 3))
    hits = qdrant.search(vec(10, 300), OWNER_A, [DOC_2], 10)
    assert len(hits) == 3 and hits[0][1] == pytest.approx(1.0, abs=1e-4)
    assert qdrant.search(vec(0), OWNER_B, [DOC_2], 10) == []
    assert qdrant.count(OWNER_A) == 6 and qdrant.count(OWNER_B) == 3
    assert qdrant.delete_document(OWNER_A, DOC_1) == 3
    assert qdrant.count(OWNER_A) == 3 and qdrant.count(OWNER_B) == 3
    qdrant.upsert(records(OWNER_A, DOC_2, 3, offset=10))  # same ids: an update, not duplicates
    assert qdrant.count(OWNER_A) == 3


# --- MinIO / S3 ---


def test_minio_round_trip_prefix_delete_and_presigned_url(s3):
    import httpx

    from src.storage.objects import document_key

    owner, doc = uuid.uuid4(), uuid.uuid4()
    key = document_key(owner, doc)
    s3.put(key, b"%PDF-1.7 test")
    assert s3.exists(key) and s3.get(key) == b"%PDF-1.7 test" and s3.ping()
    assert httpx.get(s3.presigned_url(key, 60)).content == b"%PDF-1.7 test"
    assert s3.delete_prefix(f"users/{owner}") == 1
    assert not s3.exists(key)


# --- The whole API on real services ---


def test_full_flow_on_postgres_redis_qdrant_and_minio(
    postgres, redis_client, qdrant, s3, stream_ollama, research_dir, pdf_bytes
):
    from fastapi.testclient import TestClient

    import api.main
    from src.cache.cache import Cache, RedisBackend
    from src.cache.ratelimit import RateLimiter, RedisCounter, parse_limits
    from src.observability.tracing import Tracer
    from src.services.container import Platform
    from src.services.resources import Slots

    platform = Platform(
        vectors=qdrant,
        objects=s3,
        cache=Cache(RedisBackend(redis_client)),
        limiter=RateLimiter(RedisCounter(redis_client), parse_limits("auth:100/60,ask:100/60,upload:100/60")),
        tracer=Tracer(None),
        slots=Slots(retrieval=2, llm=1, llm_timeout=5),
    )
    platform.dispatcher = SyncDispatcher(platform)
    app = api.main.create_app()
    api.main.start_platform(app, platform)
    client = TestClient(app)

    ana, ben = register(client, "ana@example.com"), register(client, "ben@example.com")
    doc_id = upload(client, ana, pdf_bytes("beta.pdf"), name="beta.pdf").json()["document"]["id"]
    assert client.get(f"/api/v1/documents/{doc_id}", headers=auth(ana)).json()["status"] == "ready"
    assert client.get(f"/api/v1/documents/{doc_id}", headers=auth(ben)).status_code == 404

    question = {"question": "How large is the BERT WordPiece vocabulary?", "document_ids": [doc_id]}
    first = dict(sse_events(client.post("/api/v1/chat/stream", headers=auth(ana), json=question).text))["final"]
    assert first["cited"] is True and first["verification"]["citations_checked"] is True
    assert first["cached"] is False
    second = dict(sse_events(client.post("/api/v1/chat/stream", headers=auth(ana), json=question).text))["final"]
    assert second["cached"] is True
    # Ben asks the same question over his (empty) library: no cache hit, no leak
    other = client.post("/api/v1/chat/ask", headers=auth(ben), json={"question": question["question"]})
    assert other.status_code in (200, 409) and "beta.pdf" not in other.text

    response = client.delete(f"/api/v1/documents/{doc_id}", headers=auth(ana))
    assert response.status_code == 200 and response.json()["vectors_removed"] > 0
    assert qdrant.count(ana["_body"]["user"]["id"]) == 0
    assert not s3.client.list_objects_v2(Bucket=s3.bucket).get("Contents")
