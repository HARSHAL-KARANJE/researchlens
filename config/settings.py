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

# --- Storage and API ---
INDEX_DIR = _env("INDEX_DIR", "data/indexes")
RAW_DIR = _env("RAW_DIR", "data/raw")
MAX_UPLOAD_MB = _env("MAX_UPLOAD_MB", 50)

# --- Logging ---
LOG_LEVEL = _env("LOG_LEVEL", "INFO")
# Off by default: questions and document text are not written to logs
LOG_CONTENT = _env("LOG_CONTENT", False)
