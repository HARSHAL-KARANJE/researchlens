# Phase 6 completion report: production engineering

Branch `feat/phase-6-production-engineering` (worktree `D:\hp\researchlens-phase6`), based on
`6226bee` (Phase 4) with the uncommitted Phase 5 work applied. **Nothing is staged, committed,
pushed, merged or deployed.** Date: 2026-12-24.

## 1. Summary

Phase 6 turns ResearchLens from a single-user local tool into a multi-user web platform. The
Phase 1-5 RAG code (retrieval, reranking, prompts, citation checks, research mode) runs
**unchanged** inside a new layer: accounts and roles, a relational database, vector, object and
cache stores behind interfaces, background workers, streaming answers, metrics, tracing,
containers and CI.

The main measured result is that the multi-user path retrieves exactly what Phases 1-5
retrieved. On all 68 evaluation questions, with FAISS and with Qdrant, it gives the same Recall@3
(0.83) and MRR (0.678), and identical top-3 passages for 68/68 questions. A live end-to-end run
with the real models and Ollama passed 26/26 checks, plus 6/6 after a restart. The automated
suite is 395 passed and 13 skipped.

What could **not** be verified on this machine:
- Anything that needs Docker. The engine is stopped, and only about 1 GB of the 7.3 GB of RAM was
  free. That covers PostgreSQL, Redis and Qdrant servers, MinIO, a real Celery worker, nginx,
  the images, Compose, Prometheus and Grafana.
- The frontend production build, mypy and oxlint. Windows Application Control blocks their
  native binaries.
- GitHub Actions, which never run because nothing is pushed.

Each of these is written and ready, and is marked honestly below.

## 2. Feature matrix

| # | Technique | Status | Evidence |
|---|---|---|---|
| 1 | React + TypeScript frontend | **Implemented but not verified** | `tsc -b` strict type-check passes. `vite build` and oxlint are blocked locally (Application Control). The UI has not been opened in a browser. The API it calls is verified live (§9) |
| 2a | JWT authentication | **Implemented and verified** | 29 auth tests; live: register, login, refresh rotation, httpOnly + SameSite=Strict cookie, 401s |
| 2b | OAuth / OIDC | **Implemented but not verified** | the account-linking rules are unit-tested; no real provider was configured, so the redirect flow was never run |
| 3 | RBAC | **Implemented and verified** | tests + live 403 for a non-admin; the first user becomes admin |
| 4 | PostgreSQL | **Implemented but not verified** | the dialect code, `pool_pre_ping`, advisory-lock migrations and offline SQL generation are tested; the PostgreSQL integration tests are written but skipped (no server) |
| 5 | SQLAlchemy | **Implemented and verified** | repositories, constraints and owner filters, on SQLite |
| 6 | Alembic | **Implemented and verified** (SQLite) | upgrade → downgrade → upgrade, and no drift between models and migrations; PostgreSQL SQL generated offline only |
| 7 | Qdrant (+ FAISS option, comparison) | **Implemented and verified** (embedded Qdrant); server mode **implemented but not verified** | one behaviour suite on both backends; the evaluation comparison in §8 |
| 8 | Redis caching | **Implemented and verified** with in-memory and fakeredis backends; a real Redis **not verified** | live cache hit 0.01 s; per-user keys; invalidation on upload, delete and reindex |
| 9 | Celery | **Implemented, verified in eager mode**; a real worker **not verified** | retry and backoff, idempotency, cancelled jobs |
| 10 | Redis as the queue | **Implemented but not verified** | `acks_late`, visibility timeout, time limits configured; no Redis server |
| 11 | asyncio | **Implemented and verified** | live: `/health/live` answered in 356 ms while two LLM requests ran |
| 12 | Concurrency limits | **Implemented and verified** | live: with LLM slot = 1 the second question waited about 14 s; queue timeout → 503 (tested) |
| 13 | SSE streaming | **Implemented and verified** | live: meta → progress → evidence → token (draft) → final (verified) → done; cancellation saved as `cancelled` |
| 14 | MinIO / S3 | **Implemented, verified with botocore Stubber**; MinIO **not verified** | the integration test is written |
| 15 | Rate limiting (429) | **Implemented and verified** | live: the 10th login attempt in a minute got 429 |
| 16 | Nginx reverse proxy | **Implemented but not verified** | config written (SSE without buffering, CSP, upload size); `nginx -t` never run |
| 17 | Nginx load balancing | **Implemented but not verified** | `least_conn` over `--scale api=N`; not run |
| 18 | Docker | **Implemented but not verified** | multi-stage, non-root images with healthchecks; never built |
| 19 | Docker Compose | **Implemented but not verified** | the YAML parses; profiles minio / monitoring / ollama; `docker compose config` never run |
| 20 | GitHub Actions CI/CD | **Implemented but not verified** | ci.yml (lint, typecheck, unit, integration, frontend, docker, audit); deploy.yml disabled behind a variable and an environment. Never run |
| 21 | Prometheus + Grafana | `/metrics` **implemented and verified** live; Prometheus and Grafana **not verified** | dashboard JSON (15 panels) and alert rules written |
| 22 | Langfuse | **Implemented, verified with a fake client** | spans and redaction tested; no Langfuse server was run |
| 23 | Pytest suite | **Implemented and verified** | 395 passed, 13 skipped |
| 24 | Locust load tests | **Implemented and verified** | two profiles run (§10) |
| 25 | Cloud deployment documentation | **Implemented** (documentation only, no provisioning) | `docs/deployment.md` |

Not implemented:
- A CLI to create an admin or import the legacy `data/raw` into a user account.
- A Langfuse compose file (the official one is linked instead).
- E-mail verification and password reset.

## 3. Architecture

Details are in `docs/architecture.md`.
- **Request path:** browser → nginx (static files, `/api` proxy) → FastAPI replicas (stateless).
- **Stores behind the API:** PostgreSQL, Redis (cache, rate-limit counters, broker), Qdrant or
  FAISS, and S3/MinIO or local files. Ollama does the generation.
- **Workers:** Celery runs ingestion.
- **Observability:** Prometheus scrapes every replica and the worker.
- **Layering:** routes (`api/v1`) → services (`src/services`) → repositories (`src/db`) and
  infrastructure interfaces (`src/vectors`, `src/storage`, `src/cache`).
- **Dependency injection:** everything is wired into one `Platform` object, which tests build
  with fakes.

## 4. Folder structure (new in Phase 6)

```
api/v1/            auth, documents, chat (SSE), research, projects, admin, system, deps, schemas
src/core/          errors.py: typed errors → consistent JSON {"detail", "code"}
src/db/            models, repositories, sessions
src/security/      passwords (Argon2id), tokens (JWT + refresh rotation), oidc
src/vectors/       base (interface, chunk ids), faiss_index, qdrant_index, corpus (ScopedCorpus)
src/storage/       objects (local, S3/MinIO)
src/cache/         cache (memory/Redis), ratelimit
src/services/      container, documents, ingestion, qa, research, resources (slots)
src/workers/       celery_app, tasks
src/observability/ metrics, tracing
src/generation/streaming.py   async Ollama streaming
migrations/        Alembic (0001_initial_schema)
frontend/          React + TypeScript (Vite), Dockerfile
deploy/            nginx, prometheus, grafana
.github/workflows/ ci.yml, deploy.yml
loadtest/          locustfile.py, e2e_smoke.py
tests/phase6/      13 test modules
docs/              architecture, deployment, operations, security, this report
```

## 5. Database schema

There are 11 tables: users, refresh_tokens, oauth_accounts, documents, processing_jobs,
research_projects, project_documents, conversations, messages, feedback and evaluation_runs.
The columns are listed in `docs/architecture.md`.
- **Uniqueness:** (owner, sha256) and (owner, filename) on documents; (provider, subject) on
  OAuth accounts.
- **Indexes:** an index on (owner, status).
- **Integrity:** cascading deletes from users to their data, and CHECK constraints on status,
  role and rating.
- **Refresh tokens:** stored only as SHA-256 hashes, with a family id for reuse detection.

## 6. Request lifecycles

- **Upload:**
  1. Validate the size, the `%PDF` header and that PyMuPDF can open the file.
  2. Hash the file and detect a duplicate among the user's own files.
  3. Store the object.
  4. Write the document and job rows in one transaction.
  5. Dispatch the job after commit.
  6. The worker extracts, embeds and upserts with deterministic ids, so it is idempotent, then
     marks the document ready.
  7. Transient errors retry at 10, 20, 40 s and so on, capped at 300 s. Permanent errors fail
     with a readable message.
- **Streamed question:**
  1. JWT and rate limit.
  2. Load the user's ready documents and the conversation history.
  3. Look up the cache (keyed by owner, document versions, question, history and settings).
  4. Rewrite the follow-up question.
  5. Retrieve in a CPU slot.
  6. Wait for an LLM slot (503 after the timeout).
  7. Stream the draft tokens.
  8. Verify the citations.
  9. Send `final`, save the message, record metrics and trace spans, send `done`.

  If the client disconnects, generation stops and the message is saved as `cancelled`.

## 7. Model memory

| Component | Memory |
|---|---|
| bge-small-en-v1.5 embedding model + MiniLM cross-encoder | loaded once per process (the reranker is now cached in a module dict; before, each `Reranker()` reloaded it) |
| API process with both models, measured from `/metrics` | 243-345 MB resident on Windows (the working set was being trimmed: only about 0.7-1.1 GB of RAM was free during the tests, so the real committed size is larger; plan about 1 GB per API or worker process) |
| Ollama llama3.2:3b | about 2.9 GB |
| Per-user scoped corpus (BM25 + chunk views) | LRU of `SCOPED_CORPUS_CACHE=32` scopes in each process |

## 8. Test report

| Suite | Result |
|---|---|
| Baseline before Phase 6 (same worktree) | 232 passed, 7 skipped |
| Full suite now (`pytest tests`) | **395 passed, 13 skipped, 1 warning** (the warning is a deliberately weak test key in a test that checks wrongly signed tokens are rejected) |
| Skipped | 7 existing e2e/benchmark tests (need `--e2e` or `--benchmark`); 6 integration tests (need real PostgreSQL, Redis, Qdrant and MinIO) |
| Integration test logic, run with local stand-ins (SQLite, fakeredis, embedded Qdrant, local store) | 3/3 passed (a scratch harness, not committed) |
| `ruff check .` / `ruff format --check` (Phase 6 packages) | clean |
| `tsc -b` (frontend, strict) | clean |
| mypy, oxlint, `vite build` | **blocked**: "An Application Control policy has blocked this file" (native binaries); they run in CI on Linux |
| pip-audit | 14 advisories, all in packages that predate Phase 6: transformers 4.57.6, sentence-transformers 5.1.2, pillow 13.0.0, pytest 8.4.2. None in the Phase 6 packages |
| npm audit | 0 vulnerabilities |

**FAISS vs Qdrant on the retrieval evaluation** (68 questions, 53 answerable; real models; same
gold pages as Phase 2; `evaluation/vector_backends_results.md`):

| Path | Recall@1 | Recall@3 | Recall@5 | MRR | Search p50 / p95 ms |
|---|---|---|---|---|---|
| Phase 1-5 pipeline (reference) | 0.51 | 0.83 | 0.89 | 0.678 | 663 / 1012 |
| Phase 6 multi-user, FAISS | 0.51 | 0.83 | 0.89 | 0.678 | 682 / 1040 |
| Phase 6 multi-user, Qdrant (embedded, exact) | 0.51 | 0.83 | 0.89 | 0.678 | 700 / 970 |

Both backends give identical top-3 passages (source, page and text) to the reference on 68/68
questions. These numbers match the Phase 2 "Parent-child + sections + reranker" row exactly.

## 9. End-to-end verification (real server, real models, Ollama)

The setup was uvicorn on port 8010 with SQLite, FAISS, local storage and inline ingestion. All
data went into a scratch folder, and the PDF was a copy of the public arXiv paper `sbert.pdf`
from the evaluation corpus.

| Flow | Result |
|---|---|
| Register → admin role; login; wrong password 401; no token 401 | pass |
| Refresh cookie httpOnly + SameSite=Strict; refresh rotates | pass |
| Upload 202 → processing stages parsing / embedding / done → ready (11 pages, 91 chunks, 14.3 s) | pass |
| Duplicate upload detected; non-PDF rejected 422 | pass |
| Streamed answer: SSE order, tokens marked draft, final citation-checked: "The default pooling strategy used by SBERT is MEAN. [sbert.pdf, page 3]" | pass (first token 32.1 s, total 36.8 s; cold model) |
| Follow-up rewritten: "How does MEAN compare to using the CLS token?" | pass (24.1 s) |
| History saved (4 messages) | pass |
| Same question again served from the cache | pass (0.01 s) |
| Original PDF downloadable for the citation viewer | pass |
| Isolation (second user): document, PDF and conversation 404; empty library; search finds nothing | pass |
| RBAC: non-admin 403 on `/admin/stats` | pass |
| Rate limit: the 10th login attempt in a minute → 429 | pass |
| `/health/ready` (all checks true), `/metrics` exposed | pass |
| Cancellation: stream closed after the first token → message status `cancelled` | pass |
| Two questions at once, LLM slot = 1: both 200 (19.3 s, 27.5 s); `/health/live` 356 ms meanwhile | pass |
| **Restart**: login, document still ready, conversation kept, search finds it, then delete removes 91 vectors and the file, and the document is gone | pass (6/6) |

The restart test found a real bug that predated Phase 6, fixed in §13.

## 10. Load tests (Locust)

Hardware: AMD Ryzen 5 5600H (6 cores / 12 threads), 7.35 GB RAM (0.7-1.1 GB free), Windows 11,
CPU only, llama3.2:3b on Ollama. Client and server ran on the same machine, one uvicorn
process, with rate limits raised for the test.

| Profile | Users | Time | Requests | Failures | Throughput | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|
| read (library, history, search, health) | 10 | 2 min | 617 | 0 (0%) | 5.2 req/s | 7 ms | 69 ms | 220 ms |
| — search only | | | 172 | 0 | 1.45 req/s | 44 ms | 100 ms | 450 ms |
| mixed (adds LLM questions) | 3 | 4 min | 202 | 0 (0%) | 0.84 req/s | 10 ms | 11 000 ms | 15 000 ms |
| — chat/ask only | | | 36 | 0 | 0.15 req/s | 8.1 s | 14 s | 15 s |

- **Throughput limit:** throughput is capped by the users' 1-3 s think time, not by the server
  (CPU averaged about 57% during the mixed run).
- **Small test PDFs:** the load test uses small generated two-page PDFs, so search is faster
  here (44 ms) than on the full evaluation corpus (680 ms over 573 chunks with reranking).
- **The LLM is the bottleneck:** the LLM slot wait averaged 3.1 s per question in the mixed run.
- **Back-pressure:** none of the 429 or 503 responses occurred.

## 11. Security review

Details are in `docs/security.md`.
- **Passwords and tokens:** Argon2id with timing equalization; JWT with iss/aud/exp/jti;
  refresh rotation with family revocation on reuse; httpOnly cookie on a narrow path.
- **OIDC:** PKCE, and accounts are linked only when the provider says the e-mail is verified.
- **Ownership:** enforced in the repositories, with 404 for other users' resources.
- **Per-owner stores:** vector filters plus a post-check, owner-prefixed object keys and cache
  keys. Chunk ids include the owner, which fixed a collision found while building this phase.
- **Abuse controls:** upload validation, filename sanitizing, Pydantic limits, rate limits,
  an LLM queue timeout.
- **Startup checks:** production refuses a weak JWT secret, SQLite, or the legacy API.
- **Headers:** CSP and other security headers.
- **Privacy:** no content in traces or logs by default; inference stays local.
- **Secrets:** the scan of all 129 untracked files found no secrets, PDFs, database files,
  weights or indexes. `.env.example` has placeholders only.

## 12. Docker readiness

The images, compose file (core plus minio / monitoring / ollama profiles, volumes,
healthchecks, memory limits), nginx, Prometheus and Grafana configs are written and reviewed.
None of them has been built or run. Docker Desktop is installed, but its engine was stopped,
and starting it with Postgres, Redis and Qdrant would have exhausted the roughly 1 GB of free
RAM.

**Unverified assumptions:**
- The `qdrant/qdrant:v1.15.0` tag next to qdrant-client 1.21 (the client may print a version
  warning).
- `minio/minio` and `ollama/ollama` use `latest`, which should be pinned before production.

**First thing to run:**
```
docker compose config
docker compose up -d --build
python -X utf8 loadtest/e2e_smoke.py --base http://localhost:8080 --pdf <pdf>
```

## 13. Bugs found and fixed during Phase 6

| Bug | Fix | Test |
|---|---|---|
| Chunk ids lacked the owner: the same document id under two owners collided in Qdrant's shared collection | owner added to `chunk_id` | collision test in `test_vectors.py` |
| **Predated Phase 6:** an empty saved index (first start with an empty `data/raw`) crashed BM25 on the next start (ZeroDivisionError), so the API could not restart | `BM25Store.add` builds no index for zero chunks | `test_empty_saved_index_loads_after_a_restart` |
| Long filenames truncated to 200 characters could lose `.pdf` | the extension is kept when shortening | `test_long_filenames_...` |
| Metrics route labels lacked the `/api/v1` prefix | use the effective route path | `test_observability.py` |
| Reranker model reloaded on every `Reranker()` | module-level cache | existing tests |
| Lint findings (unused imports and variables, an import order issue, an unused loop variable) | small fixes; 7 automatic fixes touched 2 committed files (`evaluation/evaluate_multimodal.py` lost an unused import, `src/retrieval/vector_store.py` lost a trailing space) | full suite |

## 14. Technical debt

- The frontend has not been run in a browser yet, and its build is unverified locally.
- mypy has never run on this code, so the first CI run may report type errors to fix.
- The pinned ML stack has 14 known advisories. Upgrading transformers and
  sentence-transformers needs a retrieval re-evaluation. The CI audit job is non-blocking until
  then.
- FAISS on a shared volume is safe for one writer only. Use Qdrant with several replicas.
- Inline ingestion mode is single-process. Use Celery with Redis for more than one API process.
- HS256 uses one shared secret (RS256 and JWKS would be needed for several services). There is
  no e-mail verification or password reset, and no audit log beyond structured log lines.
- The shared venv's python-dateutil was downgraded from 4.0.0 to 2.9.0.post0 (botocore requires
  <3). The suite passes.
- This worktree also contains the uncommitted Phase 5 work.

## 15. Design decisions (why)

- **Wrap, don't rewrite, the RAG core.** `ScopedCorpus` gives the unchanged `Retriever` a
  per-user view, so quality is provably unchanged (§8).
- **FAISS default, Qdrant optional, one interface.** FAISS needs no extra service on a
  laptop, and Qdrant suits several replicas. The evaluation shows they are equivalent.
- **An inline dispatcher next to Celery.** It runs without Redis on a laptop, with the same
  job rows and retries.
- **Fail-safe cache and fail-open rate limiter.** A Redis outage slows the app down but
  never takes it down.
- **Draft vs verified in the stream.** Users see tokens early, but only `final` is ever
  presented as verified.
- **Content-free observability by default.** This suits private PDFs.

## 16. Interview explanations (short)

- **JWT + refresh rotation:** the short access token is checked without a database lookup
  (we load the user anyway, so a ban takes effect at once). The long refresh token lives in an
  httpOnly cookie so JavaScript cannot steal it. It changes on every use, and if an old one
  comes back, someone copied it, so the whole chain is revoked.
- **Multi-tenancy in a vector DB:** one collection, every point tagged with its owner. Every
  search is filtered, and the results are checked again. The ids include the owner, so two
  users never overwrite each other.
- **Cache invalidation:** the key contains the document versions. Any change gives new keys,
  and the old ones are also purged per user.
- **Celery reliability:** `acks_late` means a crashed worker's task goes back to the queue.
  That makes delivery at-least-once, which is safe because the task is idempotent
  (deterministic ids). Backoff spaces out retries.
- **asyncio with blocking ML:** CPU work runs in threads behind a capacity limiter, and the
  LLM behind a semaphore with a timeout. The event loop keeps answering (356 ms during two
  generations).
- **SSE vs WebSocket:** answers flow one way, and SSE is plain HTTP. It works through nginx
  with buffering off, and reconnecting is simple.
- **Fixed-window rate limit:** INCR plus EXPIRE in Redis, shared by all replicas, returning
  429 with Retry-After.

## 17. Run commands

```bash
# tests
python -X utf8 -m pytest tests -q
python -X utf8 -m pytest tests -q --integration -m integration    # needs RL_TEST_* services
ruff check . && ruff format --check src/core src/db src/security src/storage src/vectors src/cache src/observability src/services src/workers api/v1 migrations tests/phase6
cd frontend && npm ci && npm run typecheck && npm run build        # build: Linux / CI
# local app
uvicorn api.main:app --reload ; cd frontend && npm run dev
# evaluation, e2e, load
python -X utf8 evaluation/evaluate_vector_backends.py --corpus data/raw/eval
python -X utf8 loadtest/e2e_smoke.py --base http://localhost:8000 --pdf <pdf>
LOAD_PROFILE=read locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 10 -r 2 -t 2m
# docker
cp .env.example .env && docker compose up -d --build
```

## 18. Files

**Modified (16):**
- `.env.example`, `.gitignore`, `README.md`, `requirements.txt`, `requirements-dev.txt`
- `config/settings.py`
- `api/main.py`, `api/schemas.py` (Phase 5)
- `src/embeddings/embedding_model.py`, `src/generation/llm.py` (Phase 5),
  `src/pipeline/rag_pipeline.py`, `src/retrieval/reranker.py`, `src/retrieval/bm25_store.py`,
  `src/retrieval/vector_store.py`
- `evaluation/evaluate_multimodal.py`, `tests/conftest.py`

**New, Phase 6:**
- Root: `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `pyproject.toml`, `alembic.ini`
- `.github/workflows/{ci,deploy}.yml`
- `api/v1/*` (9 files)
- `src/{core,db,security,storage,vectors,cache,services,workers,observability}/*`,
  `src/generation/streaming.py`
- `migrations/*`
- `frontend/*` (22 files, without node_modules)
- `deploy/nginx/*`, `deploy/prometheus/*`, `deploy/grafana/*`
- `loadtest/{locustfile,e2e_smoke}.py`
- `tests/phase6/*` (13 modules + conftest)
- `evaluation/evaluate_vector_backends.py`, `evaluation/vector_backends_results.md`
- `docs/{architecture,deployment,operations,security}.md`, this report

**New, Phase 5 (carried over, still uncommitted):**
- `api/research_routes.py`, `src/research/*`
- `docs/research_mode.md`
- `evaluation/evaluate_research.py`, `research_details.json`, `research_results.md`
- `requirements-graph.txt`
- `tests/research_fixtures.py`, `tests/test_research.py`
- `data/research/.gitkeep`

## 19. Remaining tasks

1. Start Docker on a machine with at least 8 GB free. Run `docker compose config`, build both
   images, `up`, and run `e2e_smoke.py` through nginx (port 8080) and with `--scale api=2`.
2. Run the integration tests against the compose services (set the `RL_TEST_*` variables).
3. Push the branch so CI runs, then fix whatever mypy and the frontend build report.
4. Open the frontend in a browser and walk through login, upload, chat, citations, research
   and admin.
5. Run a real Celery worker (`--pool=solo` on Windows) and kill it mid-task to see the redelivery.
6. Optionally: self-host Langfuse and check one trace, configure one OIDC provider, add the
   admin/import CLI, and plan the ML-stack upgrade with a re-evaluation.

## 20. Suggested commit breakdown (after your review)

1. **On `feat/evaluation` first**, commit Phase 5 by itself, so Phase 6 can be rebased onto it.
2. Phase 6, in order:
   1. `config + core errors + db models/repositories + alembic`
   2. `security: passwords, tokens, OIDC; auth routes; RBAC`
   3. `vectors (interface, FAISS, Qdrant, ScopedCorpus), storage, cache, rate limits`
   4. `services: documents, ingestion (inline + Celery), qa (SSE), research; v1 routes`
   5. `observability: metrics, tracing, health`
   6. `fix: BM25 on an empty index; reranker model cache`
   7. `tests/phase6`
   8. `frontend`
   9. `docker, compose, nginx, prometheus, grafana`
   10. `CI/CD workflows, pyproject, lint fixes`
   11. `evaluation + load tests + docs + README`

## 21. Readiness

- **Resume or portfolio demo: ready, with caveats.**
  - The backend is real and measured: multi-user auth, isolation, streaming, caching, rate
    limits and restart persistence were verified live with the real models.
  - Retrieval quality is provably unchanged.
  - The test suite is broad, and the load numbers are honest.
  - Caveat: the frontend has not been seen running yet, and the Docker stack has not been
    started.
- **Production: not ready yet.**
  - The container stack, PostgreSQL, Redis, Qdrant server, MinIO, Celery worker, nginx and
    CI have never run.
  - There is no e-mail verification or password reset.
  - The ML dependencies carry known advisories.
  - CPU-only generation (8-37 s per answer) limits it to a handful of users.

  The remaining tasks above are the path there. The design and the code for each of these
  pieces exist.

## 22. Other reminders

- Phase 4 (`feat/multimodal-rag`, commits `9c1dcb8` and `6226bee`) is committed locally and
  not pushed.
- Phase 5 is uncommitted in `D:\hp\researchlens-phase5` (untouched), and it is also present in
  this worktree.
- Scratch data from the tests (SQLite, vectors, logs, Locust CSVs) lives outside the repo, in
  the session scratchpad.

## 23. Final git state

- `git status`: 55 entries, 16 modified and 39 untracked paths (130 untracked files including
  this report). Nothing is staged: `git diff --cached` is empty.
- `git diff --stat`: 16 files, 687 insertions, 83 deletions in tracked files.
- `git diff --check`: clean. Only LF→CRLF notices.
- Ignored: caches and `frontend/node_modules`. No `data/app`, `data/vectors` or `data/objects`
  were created in the repo.

## Update: first CI runs (2026-12-26)

The first GitHub Actions run after the merge failed in 6 of 7 jobs. They were fixed in
`fix/ci` (PR #14), and every job now passes:

| Job | Result | What it now verifies |
|---|---|---|
| unit | 396 passed, 13 skipped | the suite on Linux |
| integration | **6 passed** | real PostgreSQL 17, Redis 8, a Qdrant server and an S3-compatible server (RustFS): cache and rate limits shared across replicas, owner-filtered vector search, object round trip and presigned URLs, and the whole API flow on all four |
| typecheck | mypy clean on the Phase 6 packages | Phase 1-5 modules excluded (`ignore_errors`; typing debt) |
| frontend | oxlint clean, TypeScript strict, **production build succeeds** | |
| docker | **both images build**; `docker compose config` is valid for every profile | |
| audit | passes; blocking | the known pre-Phase-6 ML advisories are listed explicitly in ci.yml; any new one fails |
| lint | ruff clean | |

Bugs these runs found, all fixed with tests:
- The S3 store requested AWS encryption (SSE-S3) based on the global setting instead of its
  own endpoint. A real S3-compatible server rejected the uploads.
- A Phase 5 test depended on the optional `neo4j` package being installed.
- Two React effects set state synchronously.

Changed:
- MinIO's images are no longer pullable anonymously, so the compose profile is now `s3`,
  using RustFS.
- Optional profiles no longer require their passwords for a plain `docker compose up`.

Still not run: the compose stack as a whole (`up`), nginx with live traffic, a Celery worker
against Redis, and the frontend in a browser.
