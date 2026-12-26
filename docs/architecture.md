# ResearchLens architecture (Phase 6)

Phase 6 turns the single-user RAG pipeline of Phases 1-5 into a multi-user web platform
without changing how answers are produced. The retrieval and generation code
(`src/retrieval`, `src/generation`, `src/pipeline`, `src/research`) is reused as it was. The new
code goes around it: accounts, storage, queues and observability.

## Components

```
Browser (React + TypeScript, frontend/)
   |  HTTPS, one origin
Nginx (deploy/nginx): static files, /api proxy, SSE without buffering, least_conn over API replicas
   |
FastAPI API (api/main.py, api/v1/*)  x N replicas, stateless
   |   auth (JWT + refresh cookie, OIDC), RBAC, rate limits, SSE answers
   |   services/ (business logic), db/repositories (data access)
   |
   +-- PostgreSQL     users, documents, jobs, conversations, messages, feedback (SQLAlchemy + Alembic)
   +-- Redis          answer / query-embedding cache, rate-limit counters, Celery broker
   +-- Qdrant | FAISS chunk vectors, one collection, every point tagged owner_id + document_id
   +-- MinIO | S3 | local folder   original PDFs under users/{owner}/documents/{doc}/
   +-- Ollama         local LLM (llama3.2:3b), streamed over HTTP
   |
Celery worker(s) (src/workers): extract -> embed -> index each uploaded PDF, with retries
Prometheus + Grafana (deploy/): metrics from every API replica and the worker
Langfuse (optional, self-hosted): request traces with content redacted by default
```

## Layers in the code

| Layer | Folder | What it does |
|---|---|---|
| HTTP | `api/v1/` | Routes, Pydantic schemas, dependencies (`current_user`, `require_admin`, `rate_limit`) |
| Services | `src/services/` | Upload, ingestion, question answering, research, the `Platform` container |
| Data | `src/db/` | SQLAlchemy models, repositories (every user query filters by owner), sessions |
| Infrastructure | `src/vectors`, `src/storage`, `src/cache`, `src/workers` | One interface per kind of store, two or more implementations |
| Cross-cutting | `src/security`, `src/observability`, `src/core/errors.py` | Tokens, passwords, OIDC, metrics, tracing, error types |
| RAG (unchanged) | `src/retrieval`, `src/generation`, `src/pipeline`, `src/research` | Hybrid search, reranking, prompts, citation checks |

Dependency injection: `build_platform()` makes one `Platform` object holding the vector
index, object store, cache, rate limiter, tracer, concurrency slots and job dispatcher, and
puts it on `app.state`. Tests build the same object with fakes (`tests/phase6/conftest.py`).

## How one user's data stays separate

1. **Database**: every repository method that reads user data takes `owner_id`. A document
   that belongs to someone else returns 404, not 403, so its existence is not revealed.
2. **Vectors**: every point carries `owner_id` and `document_id`. Every search is filtered by
   both, and the results are checked against the owner again. Chunk ids include the owner,
   so two users who upload the same PDF never overwrite each other's vectors.
3. **Retrieval**: `ScopedCorpus` builds an in-memory view of one user's selected documents
   (their chunks and parents, plus BM25 over them). The Phase 1-5 `Retriever` runs on that
   view unchanged. `tests/phase6/test_regression.py` checks that the chunks, scores and
   answers are identical to the old pipeline.
4. **Cache**: answer keys start with `rl:u:{owner}:` and include the document versions.
   Uploading, deleting or reindexing purges that owner's keys.
5. **Objects**: keys are `users/{owner}/...`. Deleting a document removes its vectors first,
   then the file, then the rows.

## Request lifecycle: a streamed question

1. `POST /api/v1/chat/stream` checks the JWT and loads the user, then the `ask` rate limit
   (Redis, per user).
2. The service loads the user's ready documents (or the selected ones) and the conversation
   history.
3. The cache is looked up with a key made from the owner, the document versions, the
   question, the history, k, the flags and the models. A hit is streamed straight back.
4. An SSE `meta` event is sent. Then `progress: retrieving`: the follow-up question is
   rewritten (memory) and hybrid search and reranking run in a thread pool, limited to
   `RETRIEVAL_CONCURRENCY` at once. `evidence` carries the passages.
5. `progress: generating`: the request waits for an LLM slot (`LLM_CONCURRENCY`; after
   `LLM_QUEUE_TIMEOUT_S` it gets a 503). Ollama streams tokens, and each one is sent as a
   `token` event marked `draft: true`.
6. `progress: verifying`: the citation checker removes citations to pages that were not
   retrieved. The `final` event has the verified answer, its sources and quotes, and what
   was removed. Only `final` is ever shown as verified.
7. The message, sources and timings are saved. Metrics and trace spans are recorded. `done`.
8. If the browser disconnects, generation stops, and the message is saved as `cancelled`.

## Upload lifecycle

1. `POST /api/v1/documents` (rate limited) checks the size, the `%PDF` header and that
   PyMuPDF can open the file.
2. The SHA-256 is compared with the user's own files: identical content returns the
   existing document (`duplicate: true`).
3. The file goes to object storage, and a `Document` row (`queued`) and a `ProcessingJob`
   are created in one transaction. The job is sent to Celery after the commit.
4. The worker extracts the text (with OCR where needed), chunks it, embeds it, and upserts
   the vectors (ids are deterministic, so a retry overwrites instead of duplicating), then
   marks the document `ready`. Progress is written to the job row, and the frontend polls it.
5. Transient errors (a store or the network) are retried with exponential backoff
   (10 s, 20 s, 40 s, up to 300 s). Permanent ones (an unreadable PDF) fail at once with a
   message the user can read.

## Database schema

See `migrations/versions/0001_initial_schema.py` (generated from `src/db/models.py` and
reviewed by hand).

| Table | Key columns | Notes |
|---|---|---|
| users | id, email (unique, lower-case), display_name, password_hash (Argon2id; null for OIDC-only), role (user/admin), is_active, last_login_at | the first registered user becomes admin |
| refresh_tokens | user_id, family_id, token_hash (SHA-256), expires_at, revoked_at, user_agent | rotation; reuse of a used token revokes the family |
| oauth_accounts | user_id, provider, subject, email | unique (provider, subject) |
| documents | owner_id, filename, sha256, size_bytes, page_count, object_key, status, chunk_count, index_settings, error, indexed_at | unique (owner, sha256) and (owner, filename); index (owner, status) |
| processing_jobs | document_id, owner_id, kind (ingest/reindex), status, stage, progress, attempts, error, task_id, started_at, finished_at | one row per upload or reindex |
| research_projects, project_documents | owner_id, name, description / project_id, document_id | named groups of documents |
| conversations | owner_id, project_id, title | |
| messages | conversation_id, role, content, standalone_question, sources, retrieved, document_ids, cited, grounded, status, stats | evidence and timings kept with each answer |
| feedback | message_id, user_id, rating, comment | one per user and message |
| evaluation_runs | name, config, metrics | stored evaluation results (admin) |
## Choices and the reasons for them

- **FAISS stays the default, Qdrant is optional.** On one laptop FAISS has no extra service.
  With several API replicas or a lot of data, Qdrant gives filtered search over one shared
  collection. Both implement `VectorIndex` (`src/vectors/base.py`), and the evaluation shows
  identical rankings (`evaluation/vector_backends_results.md`).
- **Inline ingestion mode.** On a laptop without Redis, uploads are processed in a thread
  pool inside the API, with the same retries and job rows. With Redis, `INGEST_MODE=celery`.
- **Fail-safe cache and fail-open rate limiter.** A Redis outage slows answers down, but it
  never refuses them.
- **No content in traces by default.** A trace has timings, ids, a hashed user id and
  lengths. Prompts and answers are added only with `TRACE_CONTENT=true`.
- **Legacy API kept.** `/ask`, `/upload` and the other routes still work for local use
  (`LEGACY_API=true`). Production refuses to start with them enabled.
