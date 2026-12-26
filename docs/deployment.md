# Deploying ResearchLens

This is a guide only. Nothing in this repository provisions cloud resources. The deployment
workflow (`.github/workflows/deploy.yml`) is disabled until someone sets it up on purpose.

## 1. Local, without Docker (development)

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; source .venv/bin/activate elsewhere
pip install -r requirements-dev.txt
ollama pull llama3.2:3b
uvicorn api.main:app --reload                          # SQLite, FAISS, local files, inline ingestion
cd frontend && npm ci && npm run dev                   # http://localhost:5173 (proxies /api to :8000)
```

The database is created and migrated at startup (`DB_MIGRATE_ON_START=true`). The first
account you register becomes the admin.

## 2. One machine with Docker Compose

```bash
cp .env.example .env          # set POSTGRES_PASSWORD and RESEARCHLENS_JWT_SECRET
docker compose up -d --build  # http://localhost:8080
docker compose --profile monitoring up -d   # + Prometheus :9090, Grafana :3001
docker compose --profile s3 up -d           # + S3-compatible storage (RustFS; set STORAGE_BACKEND=s3 in .env)
docker compose --profile ollama up -d       # Ollama in Docker instead of on the host
docker compose up -d --scale api=2          # two API replicas behind nginx
```

| Service | Image | Port | Volume | Health |
|---|---|---|---|---|
| web (nginx + React build) | `frontend/Dockerfile` | 8080 (public) | - | `/nginx-health` |
| api | `Dockerfile` | 8000 (internal) | app-data, hf-cache | `/api/v1/health/ready` |
| worker | `Dockerfile` (celery) | 9808 metrics (internal) | app-data, hf-cache | `celery inspect ping` |
| postgres | postgres:17-alpine | internal | pg-data | `pg_isready` |
| redis | redis:8-alpine (AOF on) | internal | redis-data | `redis-cli ping` |
| qdrant | qdrant/qdrant:v1.15.0 | internal | qdrant-data | - |
| s3 (profile) | rustfs/rustfs:1.1.0 (S3 API; MinIO images are no longer publicly pullable) | internal | s3-data | - |
| prometheus / grafana (profile) | prom/prometheus, grafana/grafana | 9090 / 3001 (localhost only) | prometheus-data, grafana-data | - |
| ollama (profile) | ollama/ollama | internal | ollama-models | - |

The model weights (embedding model and reranker, about 200 MB) download into the `hf-cache`
volume on first use. To have them loaded before the first request, set
`RESEARCHLENS_WARMUP_MODELS=true`.

## 3. Cloud architecture (recommended path)

```
            Internet
               |
        DNS + TLS (Let's Encrypt via Caddy/Traefik, or a cloud load balancer)
               |
        Nginx (web container) -----> API replicas (2+, stateless)
                                        |  PostgreSQL (managed: RDS / Cloud SQL / Azure Database)
                                        |  Redis (managed: ElastiCache / Memorystore) or a container
                                        |  Qdrant (container with a disk, or Qdrant Cloud)
                                        |  S3 / GCS (S3 API) / Azure Blob (via MinIO gateway or S3-compatible)
                                        |  Ollama on a GPU VM (or the same VM, CPU only)
                                     Celery workers (1+)
                                     Prometheus + Grafana (private), Langfuse (private, optional)
```

### Server requirements

| Size | Users (roughly) | Machine | Notes |
|---|---|---|---|
| Demo / low cost | 1-5 | 1 VM, 4 vCPU, 16 GB RAM, 40 GB disk | everything with Docker Compose; answers take 20-60 s on CPU |
| Small team | 5-30 | API VM 4 vCPU / 8 GB + GPU VM (e.g. NVIDIA T4 16 GB) for Ollama | answers take 2-5 s on the GPU |
| Larger | 30+ | 2+ API replicas, 2+ workers, managed PostgreSQL and Redis, Qdrant with replicas, a GPU pool | add the HPA/autoscaling of your platform |

Memory per process: an API replica or a worker holds the embedding model and the reranker
(about 1 GB). Ollama with llama3.2:3b needs about 3 GB of RAM, or of VRAM on a GPU.

### CPU vs GPU

The LLM sets the cost. On a CPU (this project's test machine is a Ryzen 5 5600H, 6 cores) one
answer takes tens of seconds, and `LLM_CONCURRENCY=1` makes questions queue. A single T4
or L4 GPU brings this down to a few seconds and allows `LLM_CONCURRENCY=2-4`. Embedding and
reranking are cheap on CPU and can stay there.

### Environment variables

Every setting is in `config/settings.py` and is set as `RESEARCHLENS_<NAME>`. `.env.example`
lists them. Production needs at least:

- `RESEARCHLENS_ENVIRONMENT=production`: startup refuses a short JWT secret, SQLite, or
  the legacy API
- `RESEARCHLENS_JWT_SECRET`: 32+ random characters, from the platform's secret manager
- `RESEARCHLENS_DATABASE_URL`, `RESEARCHLENS_REDIS_URL`, `RESEARCHLENS_QDRANT_URL` (+ `QDRANT_API_KEY`)
- `RESEARCHLENS_STORAGE_BACKEND=s3`, `S3_BUCKET`, and credentials (prefer an instance
  role: leave the keys empty and boto3 uses it)
- `RESEARCHLENS_COOKIE_SECURE=true`, `RESEARCHLENS_PUBLIC_URL=https://your.domain`,
  `RESEARCHLENS_CORS_ORIGINS=https://your.domain`
- `RESEARCHLENS_TRUSTED_PROXIES`: the address range of your load balancer

### HTTPS

Put TLS in front of nginx: a cloud load balancer with a managed certificate, or Caddy or
Traefik with Let's Encrypt on the VM. Then set `COOKIE_SECURE=true`. The refresh cookie is
`HttpOnly`, `SameSite=Strict`, and limited to the path `/api/v1/auth`.

### Database

Use managed PostgreSQL 15+ with automated daily backups and point-in-time recovery.
Migrations run at API startup, with an advisory lock so replicas take turns. For
controlled releases, set `DB_MIGRATE_ON_START=false` and run
`alembic upgrade head` as a release step. `alembic upgrade head --sql` prints the SQL for review.

### Storage

Use one private bucket with no public access. Server-side encryption is requested
(AES256 on AWS). Keys are `users/{owner}/documents/{doc}/original.pdf`, so a user's data can
be listed or removed by prefix. Turn on bucket versioning so files can be recovered.

### Backups

| What | How | Restore check |
|---|---|---|
| PostgreSQL | managed snapshots + PITR, or `pg_dump` nightly to the bucket | restore into a scratch database monthly |
| Object storage | bucket versioning + a lifecycle rule; cross-region copy if needed | - |
| Qdrant | snapshots API (`POST /collections/{name}/snapshots`) nightly; or rebuild: `POST /api/v1/documents/{id}/reindex` re-creates vectors from the stored PDFs | - |
| Redis | AOF on its volume. Cache and counters can be lost safely. Every job is also a row in PostgreSQL: if the queue is lost, a document stuck in `queued` is sent again with its **Reindex** button (in inline mode the API re-queues unfinished jobs by itself at startup) | - |

### Scaling

- **API**: stateless, so add replicas behind the load balancer. Sessions, cache and rate
  limits are shared through PostgreSQL and Redis. Long SSE answers favour least-connections
  balancing.
- **Workers**: add more for upload throughput. Each holds about 1 GB of models and processes
  one PDF at a time (`prefetch=1`).
- **LLM**: the bottleneck. Scale with GPU instances behind their own balancer (Ollama
  serves one model per process), and raise `LLM_CONCURRENCY` to match.
- **Qdrant**: one shared collection with a tenant index on `owner_id`. Move to a cluster
  with replicas when one node is not enough.

### Deploy and rollback

1. CI must be green on the commit.
2. Run **Deploy** by hand (`workflow_dispatch`) with the commit SHA, after setting the
   `DEPLOY_ENABLED` variable, the `production` environment with required reviewers, and the
   SSH secret.
3. The workflow pushes `researchlens-api:<sha>` and `researchlens-web:<sha>` to GHCR, then
   on the server runs `IMAGE_TAG=<sha> docker compose pull && docker compose up -d`.
4. **Rollback**: run Deploy again with the previous SHA. Migrations are additive, so
   rolling back the code without the schema is safe for one release. To undo a schema
   change, use `alembic downgrade -1` (every migration has a tested `downgrade`).

### Low-cost option

A single 4 vCPU / 16 GB VM (about 30-60 USD a month at common providers) runs
`docker compose up -d` with FAISS or Qdrant, PostgreSQL and Redis in containers, and Ollama
on CPU. Backups are `pg_dump` plus a copy of the volumes to cheap object storage. Use Caddy
for free TLS. Expect answers in 20-60 s and one question at a time. That is enough for a
demo or a handful of users.
