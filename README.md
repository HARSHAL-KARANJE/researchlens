# ResearchLens

A Retrieval-Augmented Generation (RAG) application that answers questions about
your PDF documents, **with citations**, using a locally hosted language model.
Your documents never leave your machine.

Since Phase 6 it is also a multi-user web application: a React frontend, accounts with
roles, PostgreSQL, Redis, Qdrant or FAISS, S3/MinIO storage, Celery workers, streaming
answers, Prometheus/Grafana and Docker Compose. See [Phase 6 platform](#phase-6-platform).

```
You:          Why do chunks overlap?

ResearchLens: Chunks overlap so that an idea sitting on a boundary is not cut in half.

Sources:
  [1] sample.pdf, page 2, section 9 Chunking  (score 0.72)
      "Neighbouring chunks usually share some text, called overlap, so that an
       idea sitting on a boundary is not cut in half."
```

## Contents

1. [Features](#features)
2. [Project status](#project-status)
3. [Phase 7 workflow trace](#phase-7-workflow-trace) · [Phase 6 platform](#phase-6-platform)
4. [Results](#results)
5. [Requirements](#requirements)
6. [Setup](#setup)
7. [Running the project](#running-the-project)
8. [REST API](#rest-api)
9. [How it works](#how-it-works)
10. [Configuration](#configuration)
11. [Testing each module](#testing-each-module)
12. [Project structure](#project-structure)
13. [Directory and file responsibilities](#directory-and-file-responsibilities)
14. [Troubleshooting](#troubleshooting)
15. [Known limitations](#known-limitations)
16. [Roadmap](#roadmap)

## Features

- PDF text extraction with page numbers (PyMuPDF)
- **Section-aware, parent-child chunking**: papers are cut at their headings; small
  100-word children are searched, their 400-word parents are sent to the LLM
- **Hybrid search**: BM25 keywords + `BAAI/bge-small-en-v1.5` vectors (FAISS),
  merged with Reciprocal Rank Fusion
- **Cross-encoder reranking** (`ms-marco-MiniLM-L-6-v2`), which also decides when to
  refuse: it reads the question with each candidate and scores real relevance
- Optional **query rewriting** (multi-query, HyDE) and **context compression**
- **Metadata filtering**: search only the files you choose
- **Saved index**: a restart loads it from disk instead of re-embedding every PDF
- Local answer generation with Llama 3.2 through Ollama
- **Citations that are verified in code**: a page the model cites is kept only if
  it was really retrieved; each source shows the single supporting sentence
- Refuses to answer when nothing relevant is found, instead of guessing
- **Evaluation suite**: 68 questions on 5 arXiv papers; Recall@K, MRR, NDCG,
  abstention AUROC, answer correctness, citation accuracy and invented numbers
- **Conversation memory**: a follow-up like "what about its dropout rate?" is rewritten
  into a standalone question before searching (per session, in memory)
- Optional Phase 3 steps, each measured: **query decomposition**, **document routing**
  and **corrective retrieval** (off by default, see [Phase 3 results](#phase-3-agentic-features))
- A per-request `trace` and `stats` (LLM calls, timings), JSON logs with a request id
- 395 automated tests that run in about a minute without models (plus integration tests for PostgreSQL, Redis, Qdrant and MinIO, and end-to-end tests with the real models)
- Command-line chat and a FastAPI REST API
- **Research mode** (Phase 5, opt-in): facts extracted from every passage with their exact
  quote, entity resolution across papers, a citation graph (local JSON or Neo4j), multi-hop
  questions ("the model that extends X ... on Y"), comparisons computed in code, conflicts
  vs different experiments, gaps, verified findings and a PDF report. See
  [docs/research_mode.md](docs/research_mode.md)

## Project status

| Phase | Scope | Status |
|---|---|---|
| **1. Basic RAG** | Ingestion, embeddings, FAISS, Ollama, citations, FastAPI | **Done** |
| **2. Advanced RAG** | BM25, hybrid search, RRF, reranking, query rewriting, parent-child and section-aware chunking, compression, metadata filtering, saved index, evaluation | **Done** |
| **3. Agentic RAG** | Conversation memory, query decomposition, routing, corrective retrieval, all measured; tests, settings, logging | **Done** (rule-driven; tool-calling agent and LangGraph not built, see [what kind of system](evaluation/phase3_report.md#5-what-kind-of-system-this-is)) |
| **4. Multimodal RAG** | OCR of scanned pages, tables as Markdown, figure captions and words, all measured | **Done** (OCR on by default; tables and figures are switches, see [Phase 4 results](#phase-4-multimodal-ingestion)) |
| **5. Research mode** | Structured extraction, evidence records, entity resolution, graph (local / Neo4j), multi-hop and graph-assisted retrieval, comparisons, contradictions, gaps, verification, PDF reports | **Done** (see [Phase 5 results](#phase-5-research-mode)) |
| **6. Production platform** | React + TypeScript frontend, JWT/OIDC auth, RBAC, PostgreSQL + SQLAlchemy + Alembic, Qdrant/FAISS, Redis cache and rate limits, Celery, SSE streaming, S3/MinIO, nginx, Docker Compose, CI/CD, Prometheus/Grafana, Langfuse, load tests | **Done** (backend verified live, CI green; the full Docker stack and the UI in a browser are not yet run, see [the report](docs/PHASE_6_COMPLETION_REPORT.md#19-remaining-tasks)) |
| **7. Workflow trace** | A collapsible "show the workflow" panel under every answer and every document: each step, its technology, timing and findings (vector / BM25 / RRF / reranker candidates and scores, threshold, citations), a per-answer confidence signal and the labelled offline benchmark | **Built and tested** (backend tests pass; the UI is type-checked, not yet run in a browser; see [the report](docs/PHASE_7_COMPLETION_REPORT.md)) |

## Phase 7 workflow trace

Every answer and every uploaded document gets a panel with a down arrow. Closed, it says what
is happening ("Processing: Re-score with a cross-encoder") or what happened ("Answer
generated: how · 10 steps · <total time>"). Open, it lists each step: what it does, the technology,
the time, and what it found.

- **Document**: stored (local folder or S3) -> read (PyMuPDF, OCR) -> sections -> parent-child
  chunks -> embeddings (bge-small, 384 numbers) -> vector index (FAISS files or Qdrant) ->
  BM25 note (built at question time) -> ready. Written to the job row as it runs, so the
  panel fills in live.
- **Answer**: cache -> memory rewrite (follow-ups) -> document scope -> vector search ->
  BM25 -> RRF -> cross-encoder reranking (top 5 with scores, kept or below the 0.12
  threshold) -> passages for the model (parents) -> prompt -> LLM (time to first token,
  tokens) -> citation check. Streamed as `workflow` events and saved with the message.
- **Accuracy**: a per-answer *confidence signal* (reranker scores against the threshold,
  citations kept or removed, with its rule shown) and the *offline benchmark* (Recall@3
  0.83, MRR 0.678, 70% correct), labelled "not this answer". A single answer has no
  measured accuracy; the panel never pretends it does.

Code: `src/services/workflow.py` (the step descriptions), `Retriever.searches` (what each
stage found), `RAGPipeline.extract(report=...)`, `frontend/src/components/Workflow.tsx`.

## Phase 6 platform

The RAG pipeline of Phases 1-5 is unchanged. Phase 6 puts a multi-user platform around it.

| Area | What | Where |
|---|---|---|
| Frontend | React 19 + TypeScript (strict): login/register, library with drag-and-drop upload and live processing status, chat with streamed draft tokens and a verified final answer, clickable citations that open the PDF at the cited page, evidence panel, source selection, history, feedback, research mode, admin page | `frontend/` |
| Accounts | Argon2id passwords, 15-minute JWT access tokens, a rotating httpOnly refresh cookie with reuse detection, optional OpenID Connect login, roles `user` / `admin` | `src/security`, `api/v1/auth.py` |
| Data | PostgreSQL (SQLite locally) through SQLAlchemy 2 repositories; Alembic migrations | `src/db`, `migrations/` |
| Vectors | One `VectorIndex` interface: FAISS (default) or Qdrant, every point tagged with its owner and document | `src/vectors` |
| Files | Local folder, S3 or MinIO, keys under `users/{owner}/` | `src/storage` |
| Speed and safety | Redis answer and embedding cache (per-user keys, purged on change), Redis rate limits (429 + Retry-After), CPU and LLM concurrency slots | `src/cache`, `src/services/resources.py` |
| Background work | Celery + Redis (retries with backoff, idempotent tasks, time limits), or an in-process thread pool without Redis | `src/workers`, `src/services/ingestion.py` |
| Streaming | Server-Sent Events: `meta`, `progress`, `evidence`, `workflow` (Phase 7), `token` (draft), `final` (citation-checked), `error`, `done`; generation stops when the browser disconnects | `api/v1/chat.py`, `src/services/qa.py` |
| Operations | nginx (reverse proxy and load balancer), Dockerfiles, Docker Compose profiles, GitHub Actions CI, Prometheus metrics, Grafana dashboard, optional self-hosted Langfuse with content redacted | `deploy/`, `.github/`, `src/observability` |

```bash
# Local (no Docker): SQLite, FAISS, inline processing
uvicorn api.main:app --reload
cd frontend && npm ci && npm run dev            # http://localhost:5173

# Docker Compose: nginx + API + worker + PostgreSQL + Redis + Qdrant
cp .env.example .env                            # set POSTGRES_PASSWORD and RESEARCHLENS_JWT_SECRET
docker compose up -d --build                    # http://localhost:8080
```

The old routes (`/ask`, `/upload`, ...) still work locally. The new ones are under `/api/v1`
(OpenAPI at `/docs`). The first account registered becomes the admin.

Details: [architecture](docs/architecture.md) · [deployment and cloud](docs/deployment.md) ·
[operations, tests, metrics](docs/operations.md) · [security](docs/security.md) ·
[Phase 6 report](docs/PHASE_6_COMPLETION_REPORT.md)

Measured: the multi-user path retrieves exactly what Phases 1-5 did on all 68 evaluation
questions, with FAISS and with Qdrant (Recall@3 0.83, MRR 0.678, identical top-3 on 68/68:
[evaluation/vector_backends_results.md](evaluation/vector_backends_results.md)).

## Results

Measured on 5 arXiv papers (Transformer, BERT, RAG, DPR, Sentence-BERT) with
68 questions: 53 answerable, 15 unanswerable. Full retrieval tables:
[evaluation/results.md](evaluation/results.md).

### Retrieval: each step, measured

| Method | Recall@1 | Recall@3 | Recall@5 | MRR | Search time |
|---|---|---|---|---|---|
| Vector only | 0.34 | 0.57 | 0.60 | 0.464 | 23 ms |
| Hybrid (BM25 + vector, RRF) | 0.34 | 0.72 | 0.81 | 0.524 | 20 ms |
| + cross-encoder reranker | 0.45 | 0.70 | 0.75 | 0.594 | 1.2 s |
| + parent-child chunking | 0.43 | 0.77 | 0.85 | 0.614 | 0.6 s |
| **+ section-aware chunking (default)** | **0.51** | **0.83** | **0.89** | **0.678** | **0.6 s** |
| + filter to the right paper | 0.51 | 0.87 | 0.92 | 0.702 | 0.6 s |

- **Hybrid search** finds exact terms (model names, numbers) that vectors miss.
- **The reranker** puts the best result first (Recall@1 0.34 → 0.45) and makes refusing
  reliable: it answers 94% of answerable and refuses 87% of unanswerable questions.
- **Parent-child** searches small chunks (precise) but returns big ones (context), and the
  reranker reads 100 words instead of 200, which halves the time.
- **Sections** keep chunks on one topic and add the heading's words to the search.
- **Query rewriting** (multi-query, HyDE) changed results by at most one question while
  adding about 4 s per question with a 3B model, so it is off by default.

**Two Recall@3 numbers, both true.** The table measures ranking quality *without* the
refusal cut-off (Recall@3 0.83, MRR 0.678, re-measured on 2026-12-22). With the cut-off,
some correct chunks score below 0.12 and are not sent, so what the LLM actually receives
has Recall@3 **0.74** (MRR 0.60). The refusal columns in `results.md` were produced with an
older cut-off of 0.05 (refuses 80%); the current 0.12 refuses 87% and still answers 94%.

### Answers

From [evaluation/answer_results.md](evaluation/answer_results.md), with `llama3.2:3b`:

| Setup | Answered | Correct | Correct when answered | Cites a real page | Cites the evidence page | Invented number | Unanswerable refused | Mean s | P95 s |
|---|---|---|---|---|---|---|---|---|---|
| **Parent-child + sections (default)** | **85%** | **70%** | **82%** | 38% | 23% | 9% | **100%** | 13.1 | 24.7 |
| + compression | 77% | 64% | 83% | 51% | 30% | 8% | 100% | 9.4 | 17.1 |
| Fixed chunks | 77% | 68% | 88% | 30% | 19% | 6% | 100% | 10.7 | 19.4 |

- **Answered is not correct.** 85% of answerable questions got an answer, and 70% got the
  right key fact. The model also refuses by itself: 94% had context, but 85% were answered.
- **Every unanswerable question was refused**, by the cut-off or by the model.
- **Citations are the weak point.** Code removes invented pages, but the 3B model cites a page
  in only 38% of answers. In the rest the retrieved pages are attached as sources by code.
- Compression sends 55% fewer words and is 28% faster, but answers fewer questions.
- Not measured: answer relevance and claim-by-claim support (they need human labels or a
  judge model). Key-fact matching is lenient.

### Phase 3 agentic features

Measured on the same 68 questions, plus 10 two-part and 9 follow-up questions.
Thresholds were tuned on a validation half and checked on a held-out half. Full report:
[evaluation/phase3_report.md](evaluation/phase3_report.md).

| Configuration (retrieval stage) | Recall@3 | MRR | Answerable answered | Unanswerable refused | LLM calls / q | Mean | P95 |
|---|---|---|---|---|---|---|---|
| **Phase 2 baseline (default)** | **0.74** | **0.60** | **94%** | **87%** | **0** | **0.6 s** | **0.8 s** |
| + corrective retrieval | 0.74 | 0.60 | 94% | 87% | 0.56 | 3.4 s | 10.9 s |
| + query decomposition | 0.74 | 0.60 | 96% | 87% | 0.12 | 1.1 s | 4.2 s |
| + routing | 0.74 | 0.60 | 94% | 87% | 0 | 0.6 s | 0.9 s |
| + all three | 0.74 | 0.60 | 96% | 87% | 0.82 | 4.8 s | 20.5 s |

| Feature | Where it helps | Result | Default |
|---|---|---|---|
| **Memory** | 9 follow-ups ("how large is its vocabulary?") | Recall@3 **0.56 → 1.00**; 8/9 resolved; +2.9 s per follow-up | On whenever a session is used |
| **Decomposition** | 10 two-part questions | Both parts' evidence found **20% → 60%**; answers with both facts 60% → 60%; +3.6 s | Off; useful for comparisons |
| **Routing** | 53 single-paper questions | 100% correct when it routes (0.65 / 0.03), recall unchanged | Off |
| **Corrective retrieval** | weak first searches | 19 questions retried, **0 recovered**, 0 harmed; P95 ×13 | Off |

Why corrective retrieval does not help here: the misses are *confident and wrong*. The best chunk
scores high but comes from the wrong page, so a weak-score trigger never fires, while most
questions that do trigger it are unanswerable ones. The features that are off stay in the code and
are tested, so they can be switched on per deployment (`RESEARCHLENS_DECOMPOSE=true`, ...).

### Phase 4 multimodal ingestion

Measured on the same 5 papers with 23 table questions, 6 figure questions, the 68 main
questions as a regression check, and 2 of the papers turned into image-only scans. Full
tables: [evaluation/multimodal_results.md](evaluation/multimodal_results.md). Small samples:
one table question is about 4 points, one figure question about 17.

| Configuration | Table questions correct | Figure questions correct | Changed main questions correct | Main Recall@3 | Index time |
|---|---|---|---|---|---|
| **Text only (+ OCR, the default)** | **35%** | **50%** | **95%** | **0.74** | **43 s** |
| + tables | 57% | 33% | 85% | 0.74 | 64-71 s |
| + tables + figures | 57% | 67% | 80% | 0.74 | 69 s |

| Scanned papers (21 questions) | Recall@3 | Answerable answered |
|---|---|---|
| Text PDFs (upper bound) | 0.62 | 90% |
| Scans, OCR off | 0.00 (files skipped) | 43% |
| **Scans, OCR on (default)** | **0.57** | **90%** |

- **OCR is on** because it costs nothing on text PDFs (checked: the extracted text of all 5
  papers is identical, no page is OCR'd) and turns unreadable scans into searchable ones.
  OCR word accuracy is 83% on average (worst page 31%), at about 10 s per page.
- **Tables are a switch, off.** All 23 table answers are in the extracted tables, and table
  questions go from 35% to 57% correct, but 2 of the 20 main questions whose context changes
  are lost (95% → 85%). For table-heavy questions, turn it on (`RESEARCHLENS_TABLES=true`).
- **Figures are a switch, off.** The figure chunk is retrieved for 4 of 6 figure questions, but
  figure answers are usually in the body text too, and the main questions lose more (80%).
- "Changed main questions": only the 21 main questions whose retrieved context Phase 4 changes
  are asked again; the other 47 get the identical prompt, so the identical answer.

### Phase 5 research mode

Full tables, traces and what was not measured: [evaluation/research_results.md](evaluation/research_results.md).
Design: [docs/research_mode.md](docs/research_mode.md). Two kinds of numbers, kept apart:

**Fixture papers** (five synthetic one-page papers written for the tests; they show the
mechanism works, not how well it does on real papers). Real embeddings, reranker and
llama3.2:3b extraction:

| Extraction by llama3.2:3b | Precision | Recall | F1 |
|---|---|---|---|
| Entities | 0.42 | 1.00 | 0.59 |
| Relations (PROPOSES / EXTENDS / VARIANT_OF) | 1.00 | 1.00 | 1.00 |
| Experiments (model, value, language, attribution) | 1.00 | 1.00 | 1.00 |
| Entity resolution (Leaf+ = Leaf Plus; Leaf, Leaf++ apart) | 4/4 correct | | |

| Configuration | Questions correct (of 5) | Evidence recall | Contradiction F1 | Mean s |
|---|---|---|---|---|
| Plain hybrid | 3 | 0.6 | 1.0 | 0.8 |
| + multi-hop | 5 | 0.8 | 1.0 | 0.1 |
| **+ multi-hop + graph** | **5** | **1.0** | 1.0 | 0.2 |

**Real corpus** (the 5 arXiv papers; llama3.2:3b on the first 6 passages of each paper, 5 of
30 passages failed to give valid JSON in time; 10 two-part and 2 dependent questions):

| Configuration | Two-part: parts' evidence found | Both parts found | Dependent: bridge found | Mean s |
|---|---|---|---|---|
| Plain hybrid | 10/20 | 1/10 | 0/2 | 1.1 |
| + multi-hop | **14/20** | **5/10** | 0/2 | 5.1 |
| + multi-hop + graph | 13/20 | 5/10 | **1/2** | 6.7 |

- **Regression:** research mode's plain hybrid search returns the identical chunks as the
  pipeline on all 68 main questions (Recall@3 0.74), so ordinary retrieval is unchanged.
- **Multi-hop** helps two-part questions (it splits them, with one LLM call) at about 4 s per
  question. **The graph** found the "model that extends BERT" bridge (Sentence-BERT, from an
  extracted EXTENDS fact); the Transformer bridge was missed because BERT's paper says
  "based on", which was not extracted.
- **Small samples**: one real question is 10-50 points. These are not benchmark claims.
- Not measured: faithfulness of free text (no grounding model), and extraction or
  contradiction accuracy on real papers (no labels).

## Requirements

| Needed | Version | Notes |
|---|---|---|
| Python | **3.12** | Newer versions may lack prebuilt wheels for ML libraries |
| [Ollama](https://ollama.com) | 0.40 or newer | Runs the language model |
| RAM | 8 GB | The 3B model needs about 2-3 GB |
| Disk | About 8 GB free | Ollama about 3.5 GB, model 2 GB, Python packages 1-2 GB |
| OS | Windows 11 (developed on), Linux and macOS should work | Commands below are PowerShell |

## Setup

Run everything from the project root.

### 1. Create and activate a virtual environment

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell says *running scripts is disabled*, run this once for the current
terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

You should see `(.venv)` at the start of your prompt. Check the Python version:

```powershell
python --version        # Python 3.12.x
```

### 2. Install the Python packages

```powershell
python -m pip install -r requirements.txt
```

Use `python -m pip`, not plain `pip`: on Windows with Smart App Control, `pip.exe`
can be blocked while `python.exe` is not.

### 3. Install Ollama and download the model

```powershell
winget install Ollama.Ollama
ollama pull llama3.2:3b
ollama list                      # llama3.2:3b should be listed
```

Open a new terminal after installing if `ollama` is not found. Ollama runs in the
background after installation.

The first time the embedding model is used, `BAAI/bge-small-en-v1.5` (about 130 MB)
is downloaded automatically.

### 4. Add a PDF

PDFs are not stored in Git (`data/raw/*` is ignored), so add your own:

```powershell
copy "C:\path\to\your\paper.pdf" data\raw\sample.pdf
```

PDFs with selectable text work as they are. A scanned PDF (pages that are pictures) is read
with local OCR, which is on by default. It is slow on a CPU: about 10 s per page (measured on
this laptop), so a 15-page scan takes a few minutes once. Pages that have text are never OCR'd.

## Running the project

### Command-line chat

```powershell
python -X utf8 main.py                       # uses data/raw/sample.pdf
python -X utf8 main.py data/raw/paper.pdf    # or choose a file
```

Wait for `Ready (N chunks)`, then type a question. Type `exit` to quit.
The command-line chat indexes the one PDF you give it each time; the API keeps a saved index.

```
Reading data/raw/sample.pdf ...
Ready (10 chunks). Ask a question, or type 'exit'.

You: What is cosine similarity?
```

The first answer can take a minute or more while the model loads into memory.

`-X utf8` stops Windows from failing on special characters in PDFs.

### API server

```powershell
python -X utf8 -m uvicorn api.main:app --port 8000
```

- Interactive docs: <http://localhost:8000/docs>
- At startup the server loads the saved index from `data/indexes/` and indexes only
  PDFs in `data/raw/` that are new or changed (the first start indexes everything)
- Stop it with `Ctrl+C`

Run it from the project root, because paths like `data/raw` are relative.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Server, Ollama and model status, and which PDFs are loaded |
| POST | `/upload` | Upload a PDF and add it to the store |
| POST | `/ask` | Ask a question; returns the answer, sources and quotes |
| DELETE | `/session/{session_id}` | Forget a conversation (404 if there is none) |
| GET | `/research/status` | Research mode: documents with facts, stale ones, graph size, missing capabilities |
| POST | `/research/backfill` | Extract facts for new or changed PDFs (`sources`, `max_units`) |
| POST | `/research/ask` | Multi-document question: hops, findings with verification labels, references, uncertainty |
| POST | `/research/report` | The same as a PDF report |

### Examples (PowerShell)

```powershell
# Health
Invoke-RestMethod http://localhost:8000/health

# Upload a PDF
curl.exe -F "file=@C:\path\to\paper.pdf" http://localhost:8000/upload

# Ask a question
Invoke-RestMethod http://localhost:8000/ask -Method Post `
  -ContentType "application/json" `
  -Body '{"question": "What is FAISS?", "k": 3}'

# Ask about one paper only (metadata filter)
Invoke-RestMethod http://localhost:8000/ask -Method Post `
  -ContentType "application/json" `
  -Body '{"question": "How is the model pre-trained?", "sources": ["bert.pdf"]}'
```

`k` (1-10, default 3) is how many chunks to retrieve. `sources` (optional) limits
the search to those files; an unknown file name returns 404.

`session_id` (optional; letters, digits, `_`, `.`, `-`, up to 64 characters) makes
follow-up questions work: send the same id with every question of one conversation.

```powershell
# A conversation: the second question is rewritten to "What is the Transformer's dropout rate?"
Invoke-RestMethod http://localhost:8000/ask -Method Post -ContentType "application/json" `
  -Body '{"question": "Which optimizer trains the Transformer?", "session_id": "demo"}'
Invoke-RestMethod http://localhost:8000/ask -Method Post -ContentType "application/json" `
  -Body '{"question": "What about its dropout rate?", "session_id": "demo"}'
Invoke-RestMethod http://localhost:8000/session/demo -Method Delete
```

Every response carries an `X-Request-ID` header (send your own to trace a request in the logs).

### Response of `/ask`

```json
{
  "answer": "FAISS is a library from Meta for fast vector search. [sample.pdf, page 3]",
  "cited": true,
  "sources": [
    {
      "source": "sample.pdf",
      "page": 3,
      "quote": "FAISS is a library from Meta for fast vector search.",
      "score": 0.63,
      "section": "12 Vector search and FAISS"
    }
  ],
  "retrieved": [],
  "standalone_question": "What is FAISS?",
  "trace": [{"step": "retrieve", "chunks": 1}],
  "stats": {"llm_calls": 1, "retrieval_ms": 612.4, "rerank_ms": 590.1, "generation_ms": 8120.7, "total_ms": 8790.3}
}
```

| Field | Meaning |
|---|---|
| `answer` | The generated answer, with unverifiable citations removed |
| `cited` | `true` if the model cited a real page itself; `false` if the sources were attached by our code |
| `sources` | Pages the answer is based on, each with the supporting sentence and its section |
| `retrieved` | Pages that were found but not cited |
| `standalone_question` | The question that was searched (differs from yours when memory rewrote a follow-up) |
| `trace` | The steps that ran, in order: `memory`, `decompose`, `sub-question`, `route`, `retrieve`, `multi-query`, `hyde`, `route-fallback` |
| `stats` | LLM calls and timings in milliseconds for this question |

### Status codes

| Code | When |
|---|---|
| 200 | Success. An unanswerable question also returns 200 with "I don't know..." |
| 400 | Upload is not a `.pdf` file, or does not contain a real PDF |
| 404 | `sources` names a file that has not been added |
| 409 | A PDF with this name is already added |
| 413 | Upload is larger than 50 MB |
| 422 | Invalid request (empty or blank question, `k` out of range, invalid `session_id`) or an unreadable or scanned PDF |
| 503 | Ollama is not running, or the model is not downloaded |

## How it works

### Indexing (once per PDF, then saved)

```mermaid
flowchart TD
    A[PDF] --> B[pdf_loader.py<br/>text per page]
    B --> S[sections.py<br/>cut at headings like 3.2 Attention]
    S --> C[preprocessing.py<br/>clean text]
    C --> D[chunking.py<br/>400-word parents, 100-word children]
    D --> E[embedding_model.py<br/>section title + child text to 384 numbers]
    E --> F[vector_store.py<br/>FAISS index]
    D --> G[bm25_store.py<br/>keyword index]
    F --> H[data/indexes/<br/>saved to disk]
```

### Answering (every question)

```mermaid
flowchart TD
    Q[Question] --> W[query_rewriter.py<br/>optional: multi-query or HyDE]
    Q --> V[Vector search<br/>top 20 children]
    Q --> K[BM25 search<br/>top 20 children]
    W -.-> V
    W -.-> K
    V --> F[RRF<br/>merge the ranked lists]
    K --> F
    F --> R[reranker.py<br/>cross-encoder reads question + each child]
    R --> T{best score at least<br/>RERANK_MIN 0.12?}
    T -- no --> N["I don't know"]
    T -- yes --> P[Swap each child for its parent<br/>one parent once]
    P --> C[compressor.py<br/>optional: keep the relevant sentences]
    C --> B[prompt_builder.py<br/>rules + labelled context + question]
    B --> L[llm.py<br/>Llama 3.2 via Ollama]
    L --> X[check_citations<br/>remove pages not retrieved]
    X --> A[Answer + sources with quotes]
```

Rewriting only widens the search. The reranker and the cut-off always judge the
user's original question, so an invented HyDE passage cannot make an unanswerable
question look answerable.

### Phase 3: what runs before the search

```mermaid
flowchart TD
    Q[Question + session history] --> M{follow-up with history?}
    M -- yes --> MR[memory.py<br/>LLM: standalone question]
    M -- no --> D
    MR --> D{decompose on and<br/>many-part question?}
    D -- yes --> DS[decompose.py<br/>LLM: split into parts,<br/>reject parts not in the question]
    D -- no --> S
    DS --> S[search each part]
    S --> RT{route on?}
    RT -- yes --> RO[router.py<br/>only the clearly matching paper<br/>among the allowed ones]
    RT -- no --> RET
    RO --> RET[hybrid search + reranker]
    RET --> C{corrective on and<br/>best score below 0.15?}
    C -- yes --> CR[corrective.py<br/>multi-query, then HyDE,<br/>pool all attempts]
    C -- no --> CUT
    CR --> CUT[cut-off 0.12 against<br/>the original question]
    CUT --> F{routed and empty?}
    F -- yes --> RET2[search all allowed papers again]
    F -- no --> MERGE[interleave parts, at most 4 chunks]
    RET2 --> MERGE
    MERGE --> ANS[parents, prompt, LLM,<br/>citation check, as above]
```

The order is fixed in code, and each step runs on a rule: a flag, a pattern or a score. The
LLM only rewrites text, and never chooses what to do next. So this is a conditional
(adaptive) RAG pipeline, not a tool-calling agent. Each response lists the steps that ran
in `trace`.

### Entry points

```mermaid
flowchart TD
    A[Terminal] --> B[main.py]
    C[HTTP request] --> D[api/main.py]
    D --> E[api/routes.py]
    B --> F[rag_pipeline.py]
    E --> F
    F --> G[Ingestion]
    F --> H[Embeddings]
    F --> I[Retrieval]
    F --> J[Generation]
```

The command line and the API both call the same `RAGPipeline`; the core engine
does not depend on either of them.

### The three lines that are RAG

In `RAGPipeline.ask()` in [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py):

```python
chunks = self.retriever.retrieve(question, k, ...)   # Retrieve
prompt = build_prompt(question, chunks)              # Augment
answer = generate(prompt)                            # Generate
```

### How citations are made trustworthy

1. Every chunk carries its `source` file and `page` from the moment the PDF is read.
2. The prompt labels each chunk `[file.pdf, page N]` and asks the model to cite that way.
3. A small model can still invent a page, so `check_citations()` removes any
   `[file, page N]` that was not among the retrieved chunks.
4. For each page, `best_sentence()` embeds the page's sentences and picks the one
   closest in meaning to the answer. That sentence is the quote.
5. If the model cites nothing valid, the code attaches the retrieved pages itself
   and sets `cited` to `false`.

A citation shows where the answer came from. It does **not** prove the answer is
correct. `evaluate_answers.py` measures that separately: key-fact correctness, whether
the cited page holds the evidence, and numbers that appear nowhere in the context.

## Configuration

All settings live in [config/settings.py](config/settings.py). Each one can be
overridden with an environment variable named `RESEARCHLENS_<NAME>`, for example:

```powershell
$env:RESEARCHLENS_RERANK_MIN = "0.10"
$env:RESEARCHLENS_LLM_MODEL = "llama3.1:8b"
$env:RESEARCHLENS_CORRECTIVE = "true"      # turn a Phase 3 feature on for the API
```

### Pipeline switches

`RAGPipeline(...)` in [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py):

| Option | Default | What it does |
|---|---|---|
| `hybrid` | `True` | BM25 + vector search merged with RRF; `False` = vector only |
| `rerank` | `True` | Cross-encoder re-orders the top 20 and decides relevance |
| `parent_child` | `True` | Search 100-word children, return 400-word parents |
| `sections` | `True` | Cut at section headings; search with the section title |
| `compress` | `False` | Send the LLM only the most relevant sentences of each parent |
| `rewrite` | `None` | `"multi"` or `"hyde"`: one extra LLM call on every question to widen the search |
| `corrective` | `False` (`RESEARCHLENS_CORRECTIVE`) | Phase 3: rewrite and search again only when the first search looks weak |
| `decompose` | `False` (`RESEARCHLENS_DECOMPOSE`) | Phase 3: split many-part questions, search each part, combine the evidence |
| `route` | `False` (`RESEARCHLENS_ROUTE`) | Phase 3: search only the paper a question is clearly about |
| `tables` | `False` (`RESEARCHLENS_TABLES`) | Phase 4: also index every table as Markdown with its caption |
| `figures` | `False` (`RESEARCHLENS_FIGURES`) | Phase 4: also index every figure's caption and the words inside it |
| `ocr` | `True` (`RESEARCHLENS_OCR`) | Phase 4: read scanned pages (and, with `figures`, the words in figure images) with local OCR |

Changing a Phase 4 switch changes what is indexed, so the saved index is rebuilt on the
next start (once).

Memory has no switch: it is used whenever a `history` (CLI) or `session_id` (API) is given.
The defaults are what the evaluation supported (see [Phase 3 results](#phase-3-agentic-features)).

### Values

| Setting (`config/settings.py`) | Value | Meaning |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | 384-dimensional vectors |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Relevance score 0-1 |
| `LLM_MODEL`, `OLLAMA_URL` | `llama3.2:3b`, `http://localhost:11434/api/generate` | Local model |
| `LLM_TEMPERATURE` / `LLM_NUM_CTX` / `LLM_TIMEOUT` | `0.1` / `4096` tokens / `300` s | Generation |
| `PARENT_SIZE` / `CHILD_SIZE` / `CHILD_OVERLAP` | `400` / `100` / `20` words | Parent-child chunking |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `200` / `40` words | Fixed chunks (`parent_child=False`) |
| `TOP_K` / `POOL` / `RRF_K` | `3` / `20` / `60` | Chunks to the LLM, candidates per search, RRF constant |
| `RERANK_MIN` | `0.12` | Refusal cut-off with the reranker (the default) |
| `MIN_SCORE` | `0.55` | Refusal cut-off without the reranker (vector similarity) |
| `CORRECTIVE_WEAK_BELOW` / `CORRECTIVE_MAX_RETRIES` | `0.15` / `2` | Retry while the best score is below; multi-query then HyDE (0.15: same quality as 0.30-0.70, fewest calls) |
| `DECOMPOSE_MAX_PARTS` / `DECOMPOSE_PER_PART` / `MAX_CONTEXT_CHUNKS` | `3` / `2` / `4` | Decomposition limits and context budget |
| `ROUTER_MIN_SIMILARITY` / `ROUTER_MARGIN` | `0.65` / `0.03` | A paper is chosen only if this similar and this far ahead (0.45 routed wrongly 2 times in 19) |
| `MEMORY_MAX_TURNS` / `MEMORY_USE_TURNS` / `MEMORY_MAX_SESSIONS` | `4` / `2` / `100` | Turns kept, turns read by the rewriter, sessions kept |
| `INDEX_DIR` / `RAW_DIR` / `MAX_UPLOAD_MB` | `data/indexes` / `data/raw` / `50` | Storage and upload limit |
| `OCR_DPI` / `OCR_MIN_CHARS` | `100` / `50` | Page resolution for OCR; a page with less text than this and an image is OCR'd |
| `LOG_LEVEL` / `LOG_CONTENT` | `INFO` / `false` | Logging; content logging is off by default |

The saved index is rebuilt automatically when a PDF changes or the chunking settings change.

### Logging

Every question writes one JSON line to stderr ([src/utils/logger.py](src/utils/logger.py)):
request id, `llm_calls`, `retrieval_ms`, `rerank_ms`, `generation_ms`, `total_ms`, whether it
was refused, the strategy (which Phase 3 features are on) and the steps that ran. The API adds
one line per request (method, path, status, time). Questions, answers and document text are
**not** logged unless `RESEARCHLENS_LOG_CONTENT=true`.

## Testing each module

Every module has a small self-test at the bottom. Run from the project root:

| Module | Command | Expected |
|---|---|---|
| PDF loader | `python -X utf8 src/ingestion/pdf_loader.py` | Page count and the first page |
| Multimodal | `python -X utf8 -m src.ingestion.multimodal data/raw/eval/attention.pdf` | Every table (Markdown) and figure found in a paper |
| Preprocessing | `python -X utf8 src/ingestion/preprocessing.py` | A cleaned sentence |
| Sections | `python -X utf8 -m src.ingestion.sections` | Segments with their section, a table row ignored |
| Chunking | `python -X utf8 src/ingestion/chunking.py` | Overlapping chunks, then parents with their children |
| Embeddings | `python -X utf8 src/embeddings/embedding_model.py` | Vector shapes and scores |
| Vector store | `python -X utf8 src/retrieval/vector_store.py` | Results ranked by score |
| BM25 store | `python -X utf8 -m src.retrieval.bm25_store` | Keyword matches per question |
| Reranker | `python -X utf8 -m src.retrieval.reranker` | Relevance scores per passage |
| Retriever | `python -X utf8 -m src.retrieval.retriever` | Vector vs hybrid top chunks from `sample.pdf` |
| Query rewriter | `python -X utf8 -m src.retrieval.query_rewriter` | Rephrasings and a HyDE passage (needs Ollama) |
| Compressor | `python -X utf8 -m src.generation.compressor` | A paragraph cut down to its relevant sentences |
| Prompt builder | `python -X utf8 src/generation/prompt_builder.py` | The full prompt |
| LLM | `python -X utf8 src/generation/llm.py` | A one-sentence answer from Llama |

Modules run with `-m` import from other packages, so they must run as a module from
the project root.

### Automated tests

```powershell
python -m pip install -r requirements-dev.txt         # once: pytest
python -X utf8 -m pytest                              # unit + integration: no models, no Ollama, ~10 s
python -X utf8 -m pytest tests/test_e2e.py --e2e      # real models + Ollama on data/raw/eval (~2 min)
python -X utf8 -m pytest tests/test_e2e.py --benchmark -s   # retrieval latency with the real models
```

The fast suite replaces the embedding model, the reranker and Ollama with deterministic
fakes (see [tests/conftest.py](tests/conftest.py)), so it runs anywhere in seconds. It
covers ingestion, chunking, retrieval, reranking, citations, the four Phase 3 features
alone and in all 16 on/off combinations, and every API status code.

### Evaluation

```powershell
python -X utf8 evaluation/download_corpus.py         # once: 5 arXiv papers into data/raw/eval/
python -X utf8 evaluation/evaluate.py --check        # check every question's evidence is found
python -X utf8 evaluation/evaluate.py                # retrieval: about 15 min -> results.md
python -X utf8 evaluation/evaluate_answers.py        # answers with the LLM: about 40 min -> answer_results.md
python -X utf8 evaluation/evaluate_phase3.py         # Phase 3 ablation + threshold tuning -> phase3_results.md
python -X utf8 evaluation/evaluate_corrective.py     # corrective on vs off -> corrective_results.md
python -X utf8 evaluation/evaluate_decompose.py      # two-part questions -> decompose_results.md
python -X utf8 evaluation/evaluate_routing.py        # routing accuracy -> routing_results.md
python -X utf8 evaluation/evaluate_memory.py         # follow-up questions -> memory_results.md
python -X utf8 evaluation/evaluate_multimodal.py     # Phase 4: tables, figures, OCR -> multimodal_results.md
python -X utf8 evaluation/evaluate_research.py --corpus-extractor llm --llm-units 6   # Phase 5 -> research_results.md (~40 min)
```

`evaluate_answers.py` saves every answer and resumes after an interruption. It stores a
fingerprint of everything that affects an answer (model, settings, prompt, questions, PDFs),
and starts a setup again if any of them changed. Answers saved before the fingerprint existed
are reused only with `--adopt-legacy`. LLM replies of the Phase 3 scripts are cached in
`evaluation/llm_cache.json` and `rewrite_cache.json` so that reruns are reproducible.
Delete the caches to ask the model again.

`evaluate.py` caches the LLM rewrites in `evaluation/rewrite_cache.json`, so later
runs reuse exactly the same rewrites.

## Project structure

```text
researchlens/
│
├── src/
│   ├── __init__.py
│   ├── agent/                 # Phase 3
│   │   ├── __init__.py
│   │   ├── corrective.py
│   │   ├── decompose.py
│   │   ├── router.py
│   │   └── memory.py
│   ├── research/              # Phase 5 research mode (docs/research_mode.md)
│   │   ├── schemas.py         # Pydantic records: raw extraction, facts, evidence
│   │   ├── documents.py       # doc / version / chunk ids, quote location
│   │   ├── extract.py         # LLM (JSON schema) and rule extractors, validation
│   │   ├── resolve.py         # entity resolution
│   │   ├── graph.py           # local JSON graph and Neo4j adapter
│   │   ├── knowledge.py       # facts on disk, incremental backfill
│   │   ├── multihop.py        # independent parts, dependent hops, limits, trace
│   │   ├── graph_retrieval.py # hybrid and graph-assisted search
│   │   ├── compare.py         # evidence matrix, changes, conflicts, gaps (pandas)
│   │   ├── verify.py          # source / quote / number / entity checks
│   │   ├── synthesis.py       # findings and the optional checked LLM answer
│   │   ├── report.py          # ReportLab PDF
│   │   ├── service.py         # one service for CLI and API
│   │   └── cli.py             # python -m src.research.cli
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_loader.py
│   │   ├── sections.py
│   │   ├── preprocessing.py
│   │   ├── chunking.py
│   │   └── multimodal.py      # Phase 4: tables, figures, OCR
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedding_model.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── vector_store.py
│   │   ├── bm25_store.py
│   │   ├── query_rewriter.py
│   │   ├── reranker.py
│   │   └── retriever.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── compressor.py
│   │   ├── prompt_builder.py
│   │   └── llm.py
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── rag_pipeline.py
│   └── utils/
│       ├── __init__.py
│       └── logger.py
│
├── api/
│   ├── __init__.py
│   ├── main.py
│   ├── routes.py
│   └── schemas.py
│
├── config/
│   ├── __init__.py
│   └── settings.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── indexes/
│
├── evaluation/
│   ├── download_corpus.py
│   ├── questions.json             # 68 questions
│   ├── questions_multi.json       # 10 two-part questions (decomposition)
│   ├── questions_followup.json    # 9 follow-ups + 3 controls (memory)
│   ├── questions_multimodal.json  # 23 table + 6 figure questions (Phase 4)
│   ├── evaluate_multimodal.py     # Phase 4 ablation + OCR on scans -> multimodal_results.md
│   ├── evaluate_research.py       # Phase 5 research mode -> research_results.md
│   ├── common.py                  # shared corpus, metrics, LLM cache
│   ├── evaluate.py                # Phase 2 retrieval -> results.md
│   ├── evaluate_answers.py        # answers -> answer_results.md
│   ├── evaluate_phase3.py         # Phase 3 ablation + threshold tuning -> phase3_results.md
│   ├── evaluate_corrective.py / evaluate_decompose.py / evaluate_routing.py / evaluate_memory.py
│   ├── phase3_report.md           # the Phase 3 write-up
│   ├── rewrite_cache.json, llm_cache.json
│   └── *_results.md, *_details.json
│
├── notebooks/
├── tests/                         # pytest suite (conftest.py has the fake models)
├── docs/
│
├── main.py
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── .env
├── .env.example
├── .gitignore
└── README.md
```

## Directory and file responsibilities

### src/

The core RAG engine, independent of the API and the user interface.

| File | Purpose |
|---|---|
| ingestion/pdf_loader.py | Reads a PDF and returns text per page with page number and filename |
| ingestion/preprocessing.py | Fixes ligatures (`ﬁ` to `fi`), line breaks and extra whitespace |
| ingestion/sections.py | Finds section headings (`3.2 Attention`) and splits pages there |
| ingestion/chunking.py | Sliding-window chunks; parent-child chunks; `search_text()` = section title (or a table's caption and columns) + text |
| ingestion/multimodal.py | Phase 4: tables rebuilt from word positions into Markdown with their caption; figures as caption + the words inside (OCR for images); OCR of scanned pages (RapidOCR, local) |
| embeddings/embedding_model.py | Loads bge once; `embed_chunks()` for text, `embed_query()` for questions |
| retrieval/vector_store.py | FAISS index plus the chunk list; add, rank, save, load |
| retrieval/bm25_store.py | BM25 keyword index over the same chunks, in the same order |
| retrieval/reranker.py | Cross-encoder: scores how well a passage answers the question (0-1) |
| retrieval/query_rewriter.py | Multi-query rephrasings and HyDE passages from the LLM |
| retrieval/retriever.py | Vector + BM25 search, RRF, reranking, cut-off, parents, metadata filter |
| generation/compressor.py | Keeps only the sentences of each chunk closest to the question |
| generation/prompt_builder.py | Rules, labelled chunks (file, page, section) and question in one prompt |
| generation/llm.py | Sends the prompt to Ollama and returns the answer |
| pipeline/rag_pipeline.py | `add_pdf()`, `ask()`, `retrieve_context()`, `save()`, `load()`, `sync_folder()`; cut-offs, citation checks, Phase 3 orchestration, trace and stats |
| agent/corrective.py | Phase 3: retry with multi-query, then HyDE, while the best reranker score is weak; pools all attempts |
| agent/decompose.py | Phase 3: splits many-part questions, searches each part, interleaves the evidence |
| agent/router.py | Phase 3: compares the question with each paper's first page and narrows the search to a clear winner |
| agent/memory.py | Phase 3: rewrites follow-ups into standalone questions; per-session history (in-process) |
| utils/logger.py | JSON logging with a request id; no document text unless enabled |
| research/*.py | Phase 5 research mode, one module per step; see [docs/research_mode.md](docs/research_mode.md) |

All `__init__.py` files make the folders regular Python packages.

### api/

| File | Purpose |
|---|---|
| main.py | Creates the FastAPI app, one shared pipeline and the session store; request-id middleware |
| routes.py | `/health`, `/upload` (saves the index), `/ask` (optional `sources`, `session_id`), `DELETE /session/{id}` |
| research_routes.py | `/research/status`, `/research/backfill`, `/research/ask`, `/research/report` (Phase 5, created on first use) |
| schemas.py | Pydantic request and response models |

### Other folders

| Path | Purpose |
|---|---|
| config/settings.py | Every tunable value, overridable with `RESEARCHLENS_*` environment variables |
| data/raw/ | Your PDFs (ignored by Git) |
| data/processed/ | Reserved for processed text (not used yet) |
| data/indexes/ | The saved index: FAISS vectors, chunks, parents, manifest (ignored by Git) |
| data/research/ | Research mode: extracted facts, manifest, local graph (ignored by Git) |
| notebooks/ | Experiments |
| evaluation/ | Question set, retrieval and answer benchmarks, and their results |
| tests/ | pytest suite: unit, integration (fake models), end-to-end and benchmark (real models) |
| docs/ | Design notes |

### Root files

| File | Purpose |
|---|---|
| main.py | Command-line chat |
| requirements.txt | Pinned Python dependencies |
| requirements-dev.txt | Adds pytest |
| requirements-graph.txt | Optional: the Neo4j driver for research mode |
| pytest.ini | Test paths and markers |
| .env / .env.example | Local settings (`.env` is ignored by Git) |
| .gitignore | Keeps the virtual environment, documents, indexes and caches out of Git |

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `pip.exe ... blocked by an Application Control policy` | Windows Smart App Control. Use `python -m pip install ...` |
| `DLL load failed ... Application Control policy has blocked this file` | A compiled package file is unsigned. Use the pinned versions in `requirements.txt` (newer ones were blocked here: `scikit-learn` 1.10, `transformers` 5.x, `faiss-cpu` 1.16) |
| `running scripts is disabled` when activating | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `Can't reach Ollama. Is it installed and running?` | Start Ollama (it runs in the system tray), then check `ollama list` |
| `Ollama error 404 ... model not found` | `ollama pull llama3.2:3b` |
| First answer takes more than a minute | The model is loading into memory on the CPU. Later answers are faster |
| `UnicodeEncodeError` in the terminal | Run with `python -X utf8 ...` |
| `No module named 'src'` | Run commands from the project root, and use `-m` for `src.retrieval.retriever` |
| `/upload` returns 400 for a real PDF | The file does not start with `%PDF`, or does not end with `.pdf` |
| `/upload` returns 422 | The PDF can't be opened, or has no extractable text (scanned) and OCR is off; nothing is saved |
| `OCR needs the rapidocr_onnxruntime package` in the log | `python -m pip install -r requirements.txt`. Without it, text PDFs are still indexed and scanned pages are skipped |
| A table's numbers are in the wrong columns | Tables are rebuilt from the positions of their words. Tables without ruling lines, or two tables side by side, can still come out misaligned; check with `python -X utf8 -m src.ingestion.multimodal your.pdf` |
| A follow-up question is answered as if it were new | Send the same `session_id` each time; history is in memory and is lost when the server restarts |
| "I don't know" for a question that should work | The reranker scored every candidate below `RERANK_MIN`, or the PDF has no extractable text (scanned) |
| Old results after changing chunking code | The saved index only rebuilds when a PDF or a setting changes. Delete `data/indexes/*` (keep `.gitkeep`) to force a rebuild |

## Known limitations

- **Tables need a switch** (`tables`), and tables and scans are only as good as their
  extraction: table detection misses some tables (rules-free, side-by-side), and OCR
  sometimes drops spaces ("connectedlayers"). Tables on a scanned page are read as text.
- **Images are not understood.** A figure is found by its caption and the words inside
  it; what a plot *shows* (a curve going up) is not read. A local vision model would be
  needed, and is too slow on a CPU.
- **Section detection uses numbered headings** (`3.2 Title`). Lettered appendix
  headings (`A.1`) and unnumbered papers fall back to page-based chunks.
- **Citations prove origin, not truth.** The model can still state something the
  page does not say.
- **Near-topic questions can slip through**: a question about a related method that
  is not in the papers (e.g. LoRA) can score high enough to be answered.
- **Requests run one at a time**, because a lock protects the store; adding a PDF
  rebuilds the whole BM25 index.
- **English text only**, because the embedding and reranker models are English.
- The evaluation set is small (68 questions, plus 10 two-part and 9 follow-up ones);
  differences of 1-2 questions are noise.
- **Most retrieval misses are confident and wrong**: the top chunk scores high but comes
  from another page. No score-based step (refusal, corrective retrieval) can catch these.
- **Conversation memory is in-process**: lost on restart, not shared between server
  processes, at most 100 sessions. Short standalone questions are sometimes reworded
  needlessly (one extra LLM call).
- **Decomposition can still add a paper name** to a part ("which variant *of BERT*...")
  because its faithfulness check compares words, not meaning.
- With a 3B model on a CPU, every extra LLM step costs 3-5 s.
- **Research mode extraction is slow and partial**: about 60 s per passage with llama3.2:3b on
  this laptop (a full 5-paper backfill is about 2.5 hours), and some passages fail to give
  valid JSON in time (5 of 30 measured); they are retried on the next backfill. Its entity
  types are often wrong (corrected only where the text says a name is a model).
- **Research findings cover structured facts**: results, extensions, aliases, conflicts and
  gaps. A question whose answer is plain text ("which pooling strategy") gets the right
  evidence but no finding unless `--generate` asks the LLM, whose sentences are then only
  checked by source, quote, number and name, not by meaning (no grounding model).
- **Dependent questions** are recognized in a few phrasings ("the model that extends X",
  "the paper that introduced X"); others run as a single search.

## Roadmap

Next steps, in order:

1. A grounding (NLI) model for research-mode verification, and labelled real-paper sets
   for extraction and contradiction metrics (Phase 5 measures these on fixtures only)
2. A fix for confident-wrong retrieval (e.g. a stronger reranker, or a check that the
   chunk answers the question) before revisiting corrective retrieval
3. A tool-calling agent or LangGraph only if a larger local model makes tool choice reliable
4. Qdrant, Docker and a frontend (Phase 6)
