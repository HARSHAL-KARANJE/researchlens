# Running, testing and observing ResearchLens (Phase 6)

## Run modes

| Mode | Command | Uses |
|---|---|---|
| Local, simplest | `uvicorn api.main:app` | SQLite, FAISS files, local object folder, inline ingestion (thread pool), in-memory cache and limits |
| Local + frontend | the above plus `cd frontend && npm run dev` | Vite dev server on :5173, `/api` proxied to :8000 |
| Local with Celery | `RESEARCHLENS_REDIS_URL=redis://localhost:6379/0 RESEARCHLENS_INGEST_MODE=celery` for the API, plus `celery -A src.workers.celery_app worker --pool=solo --concurrency=1` (Windows) | Redis broker, separate worker process |
| Docker Compose | `docker compose up -d --build` | PostgreSQL, Redis, Qdrant, Celery worker, nginx (see deployment.md) |

The old single-user routes (`/ask`, `/upload`, `/documents`, `/research/*`) keep working while
`LEGACY_API=true`, which is the default outside production. The new routes are under `/api/v1`.

## Tests

```bash
python -X utf8 -m pytest tests -q                      # unit + API tests with fakes (seconds, no models)
python -X utf8 -m pytest tests -q --integration -m integration   # real PostgreSQL/Redis/Qdrant/MinIO (env vars below)
python -X utf8 -m pytest tests -q --e2e                # real models + Ollama (slow)
ruff format --check src/core src/db ... && ruff check . && mypy   # what CI runs (pyproject.toml)
cd frontend && npm run typecheck && npm run build
```

Integration variables: `RL_TEST_POSTGRES_URL`, `RL_TEST_REDIS_URL`, `RL_TEST_QDRANT_URL`,
`RL_TEST_S3_URL`, `RL_TEST_S3_ACCESS_KEY` and `RL_TEST_S3_SECRET_KEY`. Point them only at
**throwaway** services, because the tests drop tables and flush the Redis database. CI
starts those services as containers (`.github/workflows/ci.yml`).

| Test file | Covers |
|---|---|
| `tests/phase6/test_auth.py` | register/login, Argon2, JWT expiry/signature/audience, refresh rotation and reuse detection, logout(-all), OIDC linking rules, RBAC |
| `test_documents.py` | upload validation, duplicates, unique names, processing, failures, retries, delete, reindex, restart persistence |
| `test_chat.py` | SSE order, draft vs verified, invented citations removed, conversations, follow-ups, cancellation, LLM outage, cache and its invalidation |
| `test_isolation.py` | every route and store with two users |
| `test_vectors.py` | the same behaviour suite on FAISS and Qdrant, and their equivalence |
| `test_regression.py` | the multi-user path gives the Phase 1-5 chunks, scores and answers |
| `test_cache_ratelimit.py` | cache keys, TTLs, per-user purge, rate-limit windows, 429 and Retry-After, fail-open |
| `test_migrations.py` | upgrade / downgrade / upgrade, no drift between models and migrations, offline SQL for PostgreSQL |
| `test_workers.py` | the Celery task, retries with backoff, idempotency, cancelled jobs, the inline dispatcher |
| `test_observability.py` | metrics, route labels, Langfuse spans and redaction, concurrency slots |
| `test_storage.py` | local and S3 object stores (Stubber) |
| `test_integration.py` | the same against real PostgreSQL, Redis, Qdrant and MinIO |

## End-to-end smoke test and load test

Against a running server with the real models and Ollama:

```bash
python -X utf8 loadtest/e2e_smoke.py --base http://localhost:8000 --pdf path/to/paper.pdf
# restart the server, then
python -X utf8 loadtest/e2e_smoke.py --base http://localhost:8000 --pdf path/to/paper.pdf --phase after-restart

pip install locust
RESEARCHLENS_RATE_LIMITS="auth:1000/60,ask:1000/60,upload:1000/3600,search:1000/60" uvicorn api.main:app
LOAD_PROFILE=read  locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 10 -r 2 -t 2m --csv loadtest/results/read
LOAD_PROFILE=mixed locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 3 -r 1 -t 5m --csv loadtest/results/mixed
```

Locust writes p50/p95/p99, throughput and failures per route to the CSV files. The results
measured for Phase 6 are in `docs/PHASE_6_COMPLETION_REPORT.md`.

## Metrics (Prometheus) and dashboards (Grafana)

`GET /metrics` on each API replica, and port 9808 on the worker.

| Metric | Type | Labels |
|---|---|---|
| `researchlens_http_requests_total` | counter | method, route (template, e.g. `/api/v1/documents/{document_id}`), status |
| `researchlens_http_request_duration_seconds` | histogram | method, route |
| `researchlens_http_requests_in_progress` / `_http_errors_total` | gauge / counter | method / route |
| `researchlens_retrieval_duration_seconds`, `_rerank_duration_seconds` | histogram | backend |
| `researchlens_generation_duration_seconds`, `_llm_first_token_seconds` | histogram | model |
| `researchlens_llm_tokens_total` | counter | model, kind (prompt / output) |
| `researchlens_answers_total` | counter | outcome (cited, uncited, refused, cached, cancelled, failed) |
| `researchlens_cache_requests_total` | counter | cache (answer / embedding), result (hit / miss / error) |
| `researchlens_rate_limited_total` | counter | limit |
| `researchlens_slots_busy`, `_slot_wait_seconds` | gauge / histogram | resource (retrieval / llm) |
| `researchlens_tasks_total`, `_task_duration_seconds`, `_ingest_stage_seconds` | counter / histogram | task, status / stage |
| `researchlens_documents`, `researchlens_jobs` | gauge | status (read from the database at scrape time) |
| `researchlens_process_resident_memory_bytes`, `_process_cpu_percent`, `_process_threads` | gauge | pid |

Labels never contain user ids, file names or questions, which keeps cardinality bounded
and keeps content out of the metrics. The Grafana dashboard
(`deploy/grafana/dashboards/researchlens.json`) is provisioned automatically with
`--profile monitoring`. Alert rules are in `deploy/prometheus/alerts.yml`.

## Tracing (Langfuse, optional)

Run Langfuse yourself (its official docker compose, https://langfuse.com/self-hosting), then set
`RESEARCHLENS_LANGFUSE_HOST`, `_PUBLIC_KEY` and `_SECRET_KEY`. Each question becomes a
trace with the spans `retrieval`, `generation` (model, token counts, time to first token)
and `verification` (citations kept and removed). By default a trace has no text, only
lengths and a hashed user id (`TRACE_CONTENT=false`). Without keys the tracer does nothing,
and a Langfuse outage never fails a request.

## Logs

JSON lines on stdout, with `request_id` (also returned as `X-Request-ID`), route, status
and duration. Questions and document text are not logged unless `LOG_CONTENT=true`.

## Common operations

| Task | How |
|---|---|
| Make someone admin | the first registered user is admin; later: `PATCH /api/v1/admin/users/{id}` `{"role": "admin"}` |
| A document is stuck in `queued` | check the worker (`docker compose logs worker`); then **Reindex** in the library |
| Rebuild all vectors after changing the embedding model | reindex each document (each document stores a hash of the settings it was indexed with, `index_settings`) |
| Database migration | `alembic upgrade head` (or automatic at start); `alembic downgrade -1` to undo |
| See the SQL a migration will run | `alembic upgrade head --sql` |
