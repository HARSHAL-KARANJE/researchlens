# ResearchLens

A Retrieval-Augmented Generation (RAG) application that answers questions about
your PDF documents, **with citations**, using a locally hosted language model.
Your documents never leave your machine.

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
3. [Results](#results)
4. [Requirements](#requirements)
5. [Setup](#setup)
6. [Running the project](#running-the-project)
7. [REST API](#rest-api)
8. [How it works](#how-it-works)
9. [Configuration](#configuration)
10. [Testing each module](#testing-each-module)
11. [Project structure](#project-structure)
12. [Directory and file responsibilities](#directory-and-file-responsibilities)
13. [Troubleshooting](#troubleshooting)
14. [Known limitations](#known-limitations)
15. [Roadmap](#roadmap)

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
- Command-line chat and a FastAPI REST API

## Project status

| Phase | Scope | Status |
|---|---|---|
| **1. Basic RAG** | Ingestion, embeddings, FAISS, Ollama, citations, FastAPI | **Done** |
| **2. Advanced RAG** | BM25, hybrid search, RRF, reranking, query rewriting, parent-child and section-aware chunking, compression, metadata filtering, saved index, evaluation | **Done** |
| 3. Agentic RAG | Query decomposition, tools, corrective retrieval, LangGraph, memory | Planned |
| 4. Multimodal RAG | OCR, tables, images | Planned (optional) |
| 5. Evaluation | Retrieval and answer metrics are in place; next: LLM-as-judge faithfulness, larger question set | Started |
| 6. Production | React frontend, PostgreSQL, Redis, Qdrant, auth, Docker, CI/CD | Planned |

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

### Answers

The answer evaluation (`evaluation/evaluate_answers.py`) is built but its full run has
not finished yet, so there are no answer scores to report. It takes about 40 minutes
or more on a laptop CPU, saves every answer as it goes and resumes after an
interruption. When it finishes it writes `evaluation/answer_results.md`, and the numbers
will be added here.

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

Use PDFs with selectable text. Scanned PDFs need OCR, which is not built yet.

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
  "retrieved": []
}
```

| Field | Meaning |
|---|---|
| `answer` | The generated answer, with unverifiable citations removed |
| `cited` | `true` if the model cited a real page itself; `false` if the sources were attached by our code |
| `sources` | Pages the answer is based on, each with the supporting sentence and its section |
| `retrieved` | Pages that were found but not cited |

### Status codes

| Code | When |
|---|---|
| 200 | Success. An unanswerable question also returns 200 with "I don't know..." |
| 400 | Upload is not a `.pdf` file, or does not contain a real PDF |
| 404 | `sources` names a file that has not been added |
| 409 | A PDF with this name is already added |
| 413 | Upload is larger than 50 MB |
| 422 | Invalid request (empty question, `k` out of range) or an unreadable PDF |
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

Settings are constants in the code (`config/settings.py` is still empty).

### Pipeline switches

`RAGPipeline(...)` in [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py):

| Option | Default | What it does |
|---|---|---|
| `hybrid` | `True` | BM25 + vector search merged with RRF; `False` = vector only |
| `rerank` | `True` | Cross-encoder re-orders the top 20 and decides relevance |
| `parent_child` | `True` | Search 100-word children, return 400-word parents |
| `sections` | `True` | Cut at section headings; search with the section title |
| `compress` | `False` | Send the LLM only the most relevant sentences of each parent |
| `rewrite` | `None` | `"multi"` or `"hyde"`: one extra LLM call to widen the search |

The defaults are what the evaluation supported (see [Results](#results)).

### Values

| Setting | Value | File |
|---|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` | [src/embeddings/embedding_model.py](src/embeddings/embedding_model.py) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | [src/retrieval/reranker.py](src/retrieval/reranker.py) |
| LLM | `llama3.2:3b` | [src/generation/llm.py](src/generation/llm.py) |
| Ollama address | `http://localhost:11434` | [src/generation/llm.py](src/generation/llm.py) |
| Temperature / context size | `0.1` / `4096` tokens | [src/generation/llm.py](src/generation/llm.py) |
| Parent / child size | `400` / `100` words, children overlap `20` | [src/ingestion/chunking.py](src/ingestion/chunking.py) |
| Candidates per search (`POOL`) / RRF constant | `20` / `60` | [src/retrieval/retriever.py](src/retrieval/retriever.py) |
| Results sent to the LLM (`k`) | `3` | [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py) |
| Refusal cut-off, reranker on (`RERANK_MIN`) | `0.12` | [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py) |
| Refusal cut-off, reranker off (`MIN_SCORE`) | `0.55` vector similarity | [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py) |
| Saved index folder | `data/indexes/` | [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py) |
| Upload size limit | `50 MB` | [api/routes.py](api/routes.py) |

`RERANK_MIN` was tuned with split-half validation on the evaluation questions. The
saved index is rebuilt automatically when a PDF changes or the chunking settings change.

## Testing each module

Every module has a small self-test at the bottom. Run from the project root:

| Module | Command | Expected |
|---|---|---|
| PDF loader | `python -X utf8 src/ingestion/pdf_loader.py` | Page count and the first page |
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
the project root. The `tests/` folder is reserved for automated tests.

### Evaluation

```powershell
python -X utf8 evaluation/download_corpus.py         # once: 5 arXiv papers into data/raw/eval/
python -X utf8 evaluation/evaluate.py --check        # check every question's evidence is found
python -X utf8 evaluation/evaluate.py                # retrieval: about 15 min -> results.md
python -X utf8 evaluation/evaluate_answers.py        # answers with the LLM: about 40 min -> answer_results.md
```

`evaluate.py` caches the LLM rewrites in `evaluation/rewrite_cache.json`, so later
runs reuse exactly the same rewrites.

## Project structure

```text
researchlens/
│
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_loader.py
│   │   ├── sections.py
│   │   ├── preprocessing.py
│   │   └── chunking.py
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
│   ├── questions.json
│   ├── evaluate.py
│   ├── evaluate_answers.py
│   ├── rewrite_cache.json
│   ├── results.md
│   ├── answer_results.md
│   └── answer_details.json
│
├── notebooks/
├── tests/
├── docs/
│
├── main.py
├── requirements.txt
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
| ingestion/chunking.py | Sliding-window chunks; parent-child chunks; `search_text()` = section title + text |
| embeddings/embedding_model.py | Loads bge once; `embed_chunks()` for text, `embed_query()` for questions |
| retrieval/vector_store.py | FAISS index plus the chunk list; add, rank, save, load |
| retrieval/bm25_store.py | BM25 keyword index over the same chunks, in the same order |
| retrieval/reranker.py | Cross-encoder: scores how well a passage answers the question (0-1) |
| retrieval/query_rewriter.py | Multi-query rephrasings and HyDE passages from the LLM |
| retrieval/retriever.py | Vector + BM25 search, RRF, reranking, cut-off, parents, metadata filter |
| generation/compressor.py | Keeps only the sentences of each chunk closest to the question |
| generation/prompt_builder.py | Rules, labelled chunks (file, page, section) and question in one prompt |
| generation/llm.py | Sends the prompt to Ollama and returns the answer |
| pipeline/rag_pipeline.py | `add_pdf()`, `ask()`, `save()`, `load()`, `sync_folder()`; cut-offs and citation checks |
| utils/logger.py | Placeholder for logging (empty) |

All `__init__.py` files make the folders regular Python packages.

### api/

| File | Purpose |
|---|---|
| main.py | Creates the FastAPI app and one shared pipeline; loads or builds the index at startup |
| routes.py | `/health`, `/upload` (saves the index), `/ask` (optional `sources` filter) |
| schemas.py | Pydantic request and response models |

### Other folders

| Path | Purpose |
|---|---|
| config/settings.py | Placeholder for central settings (empty) |
| data/raw/ | Your PDFs (ignored by Git) |
| data/processed/ | Reserved for processed text (not used yet) |
| data/indexes/ | The saved index: FAISS vectors, chunks, parents, manifest (ignored by Git) |
| notebooks/ | Experiments |
| evaluation/ | Question set, retrieval and answer benchmarks, and their results |
| tests/ | Automated tests |
| docs/ | Design notes |

### Root files

| File | Purpose |
|---|---|
| main.py | Command-line chat |
| requirements.txt | Pinned Python dependencies |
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
| "I don't know" for a question that should work | The reranker scored every candidate below `RERANK_MIN`, or the PDF has no extractable text (scanned) |
| Old results after changing chunking code | The saved index only rebuilds when a PDF or a setting changes. Delete `data/indexes/*` (keep `.gitkeep`) to force a rebuild |

## Known limitations

- **Scanned PDFs are not supported** (no OCR), and tables are read as plain text.
- **Section detection uses numbered headings** (`3.2 Title`). Lettered appendix
  headings (`A.1`) and unnumbered papers fall back to page-based chunks.
- **Citations prove origin, not truth.** The model can still state something the
  page does not say.
- **Near-topic questions can slip through**: a question about a related method that
  is not in the papers (e.g. LoRA) can score high enough to be answered.
- **Requests run one at a time**, because a lock protects the store; adding a PDF
  rebuilds the whole BM25 index.
- **English text only**, because the embedding and reranker models are English.
- The evaluation set is small (68 questions); differences of 1-2 questions are noise.

## Roadmap

Next steps, in order:

1. **Phase 3, agentic RAG**: query decomposition for multi-paper questions
   ("compare DPR and BM25"), routing, and corrective retrieval (rewrite and search
   again only when the first search looks weak)
2. Automated tests in `tests/`
3. LLM-as-judge faithfulness checks and a larger question set (Phase 5)
4. Qdrant, Docker and a frontend (Phase 6)
