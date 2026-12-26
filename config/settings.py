# Central settings for ResearchLens.
#
# Every tunable value lives here, with the value the evaluations support. Any of them
# can be overridden with an environment variable of the same name prefixed with
# RESEARCHLENS_, e.g.  RESEARCHLENS_RERANK_MIN=0.10  or  RESEARCHLENS_LLM_MODEL=llama3.1:8b
#
# Modules keep their old names (e.g. rag_pipeline.RERANK_MIN) as aliases of these, so
# existing scripts and imports keep working.

import os

PREFIX = "RESEARCHLENS_"


def _env(name: str, default, cast=None):
    raw = os.environ.get(PREFIX + name)
    if raw is None:
        return default
    cast = cast or type(default)
    if cast is bool:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return cast(raw)


# --- Models ---
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM = _env("EMBEDDING_DIM", 384)
RERANKER_MODEL = _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
LLM_MODEL = _env("LLM_MODEL", "llama3.2:3b")
OLLAMA_URL = _env("OLLAMA_URL", "http://localhost:11434/api/generate")
LLM_TEMPERATURE = _env("LLM_TEMPERATURE", 0.1)
LLM_NUM_CTX = _env("LLM_NUM_CTX", 4096)     # tokens the model can see
LLM_TIMEOUT = _env("LLM_TIMEOUT", 300)      # seconds; a laptop CPU can be slow
LLM_SCHEMA_MAX_TOKENS = _env("LLM_SCHEMA_MAX_TOKENS", 1200)  # output cap for structured (JSON) calls

# --- Chunking ---
CHUNK_SIZE = _env("CHUNK_SIZE", 200)        # fixed chunks (parent_child=False)
CHUNK_OVERLAP = _env("CHUNK_OVERLAP", 40)
PARENT_SIZE = _env("PARENT_SIZE", 400)      # words sent to the LLM
CHILD_SIZE = _env("CHILD_SIZE", 100)        # words searched
CHILD_OVERLAP = _env("CHILD_OVERLAP", 20)

# --- Retrieval ---
TOP_K = _env("TOP_K", 3)                    # chunks sent to the LLM
POOL = _env("POOL", 20)                     # candidates per search before merging
RRF_K = _env("RRF_K", 60)
MIN_SCORE = _env("MIN_SCORE", 0.55)         # refusal cut-off without the reranker (vector similarity)
RERANK_MIN = _env("RERANK_MIN", 0.12)       # refusal cut-off with the reranker (the default)

# --- Phase 3: feature flags (all off by default; see evaluation/phase3_results.md) ---
CORRECTIVE = _env("CORRECTIVE", False)
DECOMPOSE = _env("DECOMPOSE", False)
ROUTE = _env("ROUTE", False)

# Corrective retrieval: retry while the best reranker score is below this.
# 0.15 was best on the validation half (same quality as 0.30, fewer LLM calls) and held
# on the held-out half: evaluation/phase3_results.md part B
CORRECTIVE_WEAK_BELOW = _env("CORRECTIVE_WEAK_BELOW", 0.15)
CORRECTIVE_MAX_RETRIES = _env("CORRECTIVE_MAX_RETRIES", 2)   # multi-query, then HyDE

# Query decomposition
DECOMPOSE_MAX_PARTS = _env("DECOMPOSE_MAX_PARTS", 3)
DECOMPOSE_PER_PART = _env("DECOMPOSE_PER_PART", 2)          # chunks searched per part
MAX_CONTEXT_CHUNKS = _env("MAX_CONTEXT_CHUNKS", 4)          # chunks sent to the LLM when decomposed

# Routing: one document wins if its similarity is at least MIN and ahead of the runner-up by MARGIN.
# 0.65 / 0.03 was best on the validation half (no wrong routes) and had no wrong routes on the
# held-out half either: evaluation/phase3_results.md part C (0.45 / 0.03 made 2 wrong routes)
ROUTER_MIN_SIMILARITY = _env("ROUTER_MIN_SIMILARITY", 0.65)
ROUTER_MARGIN = _env("ROUTER_MARGIN", 0.03)
ROUTER_PROFILE_WORDS = _env("ROUTER_PROFILE_WORDS", 250)

# Conversation memory (in-process: lost on restart)
MEMORY_MAX_TURNS = _env("MEMORY_MAX_TURNS", 4)          # kept per session
MEMORY_USE_TURNS = _env("MEMORY_USE_TURNS", 2)          # read by the rewriter
MEMORY_MAX_SESSIONS = _env("MEMORY_MAX_SESSIONS", 100)  # least recently used dropped beyond this
MEMORY_ANSWER_CHARS = _env("MEMORY_ANSWER_CHARS", 1000) # stored per answer

# --- Phase 4: multimodal ingestion (see evaluation/multimodal_results.md) ---
# Changing any of these rebuilds the saved index on the next start
TABLES = _env("TABLES", False)          # index each table as Markdown with its caption
FIGURES = _env("FIGURES", False)        # index each figure's caption and the words inside it
OCR = _env("OCR", True)                 # read scanned pages (and figure images) with local OCR
# Defaults from evaluation/multimodal_results.md (run 3): OCR is on because it leaves text PDFs
# exactly as before (no page is OCR'd) and lifts Recall@3 on scans from 0.00 to 0.57. Tables and
# figures stay off: they help table / figure questions but cost some ordinary questions
# Resolution pages are rendered at for OCR. 100, not higher: at 150-200 dpi the OCR model
# drops most spaces between words (word accuracy ~55% vs 79-98% at 100 dpi, characters
# ~99% either way), and it is not faster. Measured in evaluation/multimodal_results.md
OCR_DPI = _env("OCR_DPI", 100)
OCR_MIN_CHARS = _env("OCR_MIN_CHARS", 50)  # a page with less text than this (and an image) is OCR'd

# --- Phase 5: research mode (opt-in: only the /research routes and src.research.cli use it) ---
RESEARCH_DIR = _env("RESEARCH_DIR", "data/research")      # extraction cache, knowledge base, local graph
RESEARCH_EXTRACTOR = _env("RESEARCH_EXTRACTOR", "llm")    # "llm" (local model, JSON schema) or "rules"
EXTRACT_MAX_RETRIES = _env("EXTRACT_MAX_RETRIES", 2)      # extra attempts after malformed JSON
EXTRACT_MAX_UNITS = _env("EXTRACT_MAX_UNITS", 0)          # parents extracted per document (0 = all)
GRAPH_BACKEND = _env("GRAPH_BACKEND", "local")            # "local" (JSON file), "neo4j" or "none"
GRAPH_MAX_DEPTH = _env("GRAPH_MAX_DEPTH", 2)              # relationships followed from a question's entities
NEO4J_URI = _env("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = _env("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = _env("NEO4J_PASSWORD", "")               # never in code: set RESEARCHLENS_NEO4J_PASSWORD
NEO4J_DATABASE = _env("NEO4J_DATABASE", "neo4j")
RESEARCH_MAX_HOPS = _env("RESEARCH_MAX_HOPS", 3)
RESEARCH_MAX_RETRIES = _env("RESEARCH_MAX_RETRIES", 1)    # per hop, with another query (e.g. an alias)
RESEARCH_MAX_CONTEXT = _env("RESEARCH_MAX_CONTEXT", 6)    # passages kept across all hops
RESEARCH_TIME_BUDGET_S = _env("RESEARCH_TIME_BUDGET_S", 180.0)
# The extractor research mode uses in the multi-user web app (Phase 6). "rules" is fast and
# deterministic; "llm" is better on real papers but takes about a minute per passage on a CPU
RESEARCH_WEB_EXTRACTOR = _env("RESEARCH_WEB_EXTRACTOR", "rules")

# --- Storage and API ---
INDEX_DIR = _env("INDEX_DIR", "data/indexes")
RAW_DIR = _env("RAW_DIR", "data/raw")
MAX_UPLOAD_MB = _env("MAX_UPLOAD_MB", 50)

# --- Logging ---
LOG_LEVEL = _env("LOG_LEVEL", "INFO")
# Off by default: questions and document text are not written to logs
LOG_CONTENT = _env("LOG_CONTENT", False)

# --- Phase 6: production platform (multi-user API under /api/v1) ---
# Every value is environment-driven; secrets have NO default that would work in production.
ENVIRONMENT = _env("ENVIRONMENT", "development")          # development | test | production
# The single-user Phase 1-5 routes (/ask, /upload, /research/*) have no login. They stay on for
# local use and the existing tests; docker-compose and production turn them off.
LEGACY_API = _env("LEGACY_API", True)

# Relational database (SQLAlchemy URL). SQLite for a laptop, PostgreSQL in Docker / production
DATABASE_URL = _env("DATABASE_URL", "sqlite:///data/app/researchlens.db")
DB_POOL_SIZE = _env("DB_POOL_SIZE", 5)
DB_ECHO = _env("DB_ECHO", False)
DB_MIGRATE_ON_START = _env("DB_MIGRATE_ON_START", True)   # run Alembic upgrade head at startup

# Authentication (JWT). JWT_SECRET must be set in production (the app refuses to start)
JWT_SECRET = _env("JWT_SECRET", "")
JWT_ALGORITHM = _env("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_MINUTES = _env("ACCESS_TOKEN_MINUTES", 15)
REFRESH_TOKEN_DAYS = _env("REFRESH_TOKEN_DAYS", 7)
COOKIE_SECURE = _env("COOKIE_SECURE", False)               # true behind HTTPS
ALLOW_REGISTRATION = _env("ALLOW_REGISTRATION", True)
PASSWORD_MIN_LENGTH = _env("PASSWORD_MIN_LENGTH", 10)
# Optional OAuth / OpenID Connect login (any provider with a discovery document)
OIDC_ISSUER = _env("OIDC_ISSUER", "")                      # e.g. https://accounts.google.com
OIDC_CLIENT_ID = _env("OIDC_CLIENT_ID", "")
OIDC_CLIENT_SECRET = _env("OIDC_CLIENT_SECRET", "")
OIDC_PROVIDER_NAME = _env("OIDC_PROVIDER_NAME", "oidc")
PUBLIC_URL = _env("PUBLIC_URL", "http://localhost:8080")   # where the frontend is served
CORS_ORIGINS = _env("CORS_ORIGINS", "http://localhost:5173")  # comma-separated, for the Vite dev server

# Vector database: "faiss" (local files, one process) or "qdrant" (server or embedded)
VECTOR_BACKEND = _env("VECTOR_BACKEND", "faiss")
VECTOR_DIR = _env("VECTOR_DIR", "data/vectors")            # FAISS files, or embedded Qdrant
QDRANT_URL = _env("QDRANT_URL", "")                        # empty = embedded Qdrant in VECTOR_DIR/qdrant
QDRANT_API_KEY = _env("QDRANT_API_KEY", "")
QDRANT_COLLECTION = _env("QDRANT_COLLECTION", "researchlens_chunks")
QDRANT_EXACT = _env("QDRANT_EXACT", True)                  # exact search (same results as FAISS flat)

# Object storage: "local" (a folder) or "s3" (MinIO / Amazon S3 / any S3-compatible store)
STORAGE_BACKEND = _env("STORAGE_BACKEND", "local")
STORAGE_DIR = _env("STORAGE_DIR", "data/objects")
S3_ENDPOINT_URL = _env("S3_ENDPOINT_URL", "")              # http://minio:9000 for MinIO; empty for AWS
S3_BUCKET = _env("S3_BUCKET", "researchlens")
S3_REGION = _env("S3_REGION", "us-east-1")
S3_ACCESS_KEY = _env("S3_ACCESS_KEY", "")
S3_SECRET_KEY = _env("S3_SECRET_KEY", "")

# Redis: cache, rate limits and the Celery broker. Empty = in-process fallbacks (one process only)
REDIS_URL = _env("REDIS_URL", "")
CACHE_ENABLED = _env("CACHE_ENABLED", True)
CACHE_TTL_S = _env("CACHE_TTL_S", 3600)
EMBED_CACHE_TTL_S = _env("EMBED_CACHE_TTL_S", 86400)

# Rate limits: "name:requests/seconds", comma-separated. Per user when logged in, else per IP
RATE_LIMITS = _env("RATE_LIMITS", "auth:10/60,ask:30/60,upload:20/3600,search:60/60")
RATE_LIMIT_ENABLED = _env("RATE_LIMIT_ENABLED", True)
TRUSTED_PROXIES = _env("TRUSTED_PROXIES", "127.0.0.1")     # whose X-Forwarded-For is believed

# Background processing: "inline" (a thread in the API process) or "celery" (separate workers)
INGEST_MODE = _env("INGEST_MODE", "inline")
CELERY_BROKER_URL = _env("CELERY_BROKER_URL", "")          # default: REDIS_URL
CELERY_TASK_TIME_LIMIT = _env("CELERY_TASK_TIME_LIMIT", 1800)
CELERY_MAX_RETRIES = _env("CELERY_MAX_RETRIES", 3)

# Concurrency: models are loaded once per process; these cap simultaneous use
RETRIEVAL_CONCURRENCY = _env("RETRIEVAL_CONCURRENCY", 2)   # embedding + reranking at once
LLM_CONCURRENCY = _env("LLM_CONCURRENCY", 1)               # Ollama generations at once
LLM_QUEUE_TIMEOUT_S = _env("LLM_QUEUE_TIMEOUT_S", 120.0)   # wait this long for a slot, then 503
TORCH_THREADS = _env("TORCH_THREADS", 0)                   # 0 = library default
WARMUP_MODELS = _env("WARMUP_MODELS", False)               # load models at startup, not on first use
SCOPED_CORPUS_CACHE = _env("SCOPED_CORPUS_CACHE", 32)      # per-user BM25 views kept in memory

# Observability
METRICS_ENABLED = _env("METRICS_ENABLED", True)
WORKER_METRICS_PORT = _env("WORKER_METRICS_PORT", 9808)
# Langfuse (self-hosted by default). Off unless both keys are set. Prompts, questions and
# document text are NOT sent unless TRACE_CONTENT=true: only timings, counts, ids and hashes
LANGFUSE_HOST = _env("LANGFUSE_HOST", "http://localhost:3000")
LANGFUSE_PUBLIC_KEY = _env("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = _env("LANGFUSE_SECRET_KEY", "")
TRACE_CONTENT = _env("TRACE_CONTENT", False)
