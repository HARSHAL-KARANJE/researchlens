# ResearchLens

A Retrieval-Augmented Generation (RAG) application that answers questions about
your PDF documents, **with citations**, using a locally hosted language model.
Your documents never leave your machine.

```
You:          Why do chunks overlap?

ResearchLens: Chunks overlap so that an idea sitting on a boundary is not cut in half.

Sources:
  [1] sample.pdf, page 2  (score 0.72)
      "Neighbouring chunks usually share some text, called overlap, so that an
       idea sitting on a boundary is not cut in half."
```

## Contents

1. [Features](#features)
2. [Project status](#project-status)
3. [Requirements](#requirements)
4. [Setup](#setup)
5. [Running the project](#running-the-project)
6. [REST API](#rest-api)
7. [How it works](#how-it-works)
8. [Configuration](#configuration)
9. [Testing each module](#testing-each-module)
10. [Project structure](#project-structure)
11. [Directory and file responsibilities](#directory-and-file-responsibilities)
12. [Troubleshooting](#troubleshooting)
13. [Known limitations](#known-limitations)
14. [Roadmap](#roadmap)

## Features

- PDF text extraction with page numbers (PyMuPDF)
- Text cleaning and sliding-window chunking with overlap
- Semantic embeddings (`BAAI/bge-small-en-v1.5`) and FAISS vector search
- Local answer generation with Llama 3.2 through Ollama
- **Citations that are verified in code**: a page the model cites is kept only if
  it was really retrieved; each source shows the single supporting sentence
- Refuses to answer when nothing relevant is found, instead of guessing
- Command-line chat and a FastAPI REST API

## Project status

| Phase | Scope | Status |
|---|---|---|
| **1. Basic RAG** | Ingestion, embeddings, FAISS, Ollama, citations, FastAPI | **Done** |
| 2. Advanced RAG | BM25, hybrid search, RRF, reranking, query rewriting, Qdrant | Planned |
| 3. Agentic RAG | Query decomposition, tools, corrective retrieval, LangGraph, memory | Planned |
| 4. Multimodal RAG | OCR, tables, images | Planned (optional) |
| 5. Evaluation | Recall@K, MRR, NDCG, faithfulness, citation accuracy, latency | Planned |
| 6. Production | React frontend, PostgreSQL, Redis, auth, Docker, CI/CD | Planned |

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
- At startup the server indexes every PDF already in `data/raw/`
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
```

`k` (1-10, default 3) is how many chunks to retrieve.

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
      "score": 0.63
    }
  ],
  "retrieved": []
}
```

| Field | Meaning |
|---|---|
| `answer` | The generated answer, with unverifiable citations removed |
| `cited` | `true` if the model cited a real page itself; `false` if the sources were attached by our code |
| `sources` | Pages the answer is based on, each with the supporting sentence |
| `retrieved` | Pages that were found but not cited |

### Status codes

| Code | When |
|---|---|
| 200 | Success. An unanswerable question also returns 200 with "I don't know..." |
| 400 | Upload is not a `.pdf` file, or does not contain a real PDF |
| 409 | A PDF with this name is already added |
| 413 | Upload is larger than 50 MB |
| 422 | Invalid request (empty question, `k` out of range) or an unreadable PDF |
| 503 | Ollama is not running, or the model is not downloaded |

## How it works

### Indexing (once per PDF)

```mermaid
flowchart TD
    A[PDF] --> B[pdf_loader.py<br/>text per page]
    B --> C[preprocessing.py<br/>clean text]
    C --> D[chunking.py<br/>200 words, 40 overlap]
    D --> E[embedding_model.py<br/>384-number vectors]
    E --> F[vector_store.py<br/>FAISS index + chunk list]
```

### Answering (every question)

```mermaid
flowchart TD
    Q[Question] --> E[embedding_model.py]
    E --> R[retriever.py<br/>top k chunks]
    R --> S{best score<br/>at least 0.55?}
    S -- no --> N["I don't know"]
    S -- yes --> P[prompt_builder.py<br/>rules + chunks + question]
    P --> L[llm.py<br/>Llama 3.2 via Ollama]
    L --> C[check_citations<br/>remove pages not retrieved]
    C --> B[build_sources<br/>best sentence per page]
    B --> A[Answer + sources]
```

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
chunks = self.retriever.retrieve(question, k)   # Retrieve
prompt = build_prompt(question, chunks)         # Augment
answer = generate(prompt)                       # Generate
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
correct; checking each claim against the text (faithfulness) belongs to Phase 5.

## Configuration

Settings are currently constants in the code (`config/settings.py` is still empty).

| Setting | Value | File |
|---|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` | [src/embeddings/embedding_model.py](src/embeddings/embedding_model.py) |
| LLM | `llama3.2:3b` | [src/generation/llm.py](src/generation/llm.py) |
| Ollama address | `http://localhost:11434` | [src/generation/llm.py](src/generation/llm.py) |
| Temperature / context size | `0.1` / `4096` tokens | [src/generation/llm.py](src/generation/llm.py) |
| Chunk size / overlap | `200` / `40` words | [src/ingestion/chunking.py](src/ingestion/chunking.py) |
| Chunks retrieved (`k`) | `3` | [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py) |
| Minimum relevance score | `0.55` | [src/pipeline/rag_pipeline.py](src/pipeline/rag_pipeline.py) |
| Upload size limit | `50 MB` | [api/routes.py](api/routes.py) |

The `0.55` cut-off was tuned on one small document. Check it again when you add
real papers: too high rejects good questions, too low lets unrelated ones through.

## Testing each module

Every module has a small self-test at the bottom. Run from the project root:

| Module | Command | Expected |
|---|---|---|
| PDF loader | `python -X utf8 src/ingestion/pdf_loader.py` | Page count and the first page |
| Preprocessing | `python -X utf8 src/ingestion/preprocessing.py` | A cleaned sentence |
| Chunking | `python -X utf8 src/ingestion/chunking.py` | Overlapping chunks |
| Embeddings | `python -X utf8 src/embeddings/embedding_model.py` | Vector shapes and scores |
| Vector store | `python -X utf8 src/retrieval/vector_store.py` | Results ranked by score |
| Retriever | `python -X utf8 -m src.retrieval.retriever` | Top 3 chunks from `sample.pdf` |
| Prompt builder | `python -X utf8 src/generation/prompt_builder.py` | The full prompt |
| LLM | `python -X utf8 src/generation/llm.py` | A one-sentence answer from Llama |

The retriever uses `-m` because it imports from other packages, so it must run as
a module from the project root. The `tests/` folder is reserved for automated tests.

## Project structure

```text
researchlens/
│
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_loader.py
│   │   ├── preprocessing.py
│   │   └── chunking.py
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedding_model.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── vector_store.py
│   │   └── retriever.py
│   ├── generation/
│   │   ├── __init__.py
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
├── notebooks/
├── evaluation/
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
| ingestion/chunking.py | Sliding-window chunks with overlap, keeping page and source |
| embeddings/embedding_model.py | Loads bge once; `embed_chunks()` for text, `embed_query()` for questions |
| retrieval/vector_store.py | FAISS index plus the chunk list; add, search, save, load |
| retrieval/retriever.py | Question in, most similar chunks out |
| generation/prompt_builder.py | Rules, labelled chunks and question combined into one prompt |
| generation/llm.py | Sends the prompt to Ollama and returns the answer |
| pipeline/rag_pipeline.py | `add_pdf()` and `ask()`: the whole workflow, threshold and citation checks |
| utils/logger.py | Placeholder for logging (empty) |

All `__init__.py` files make the folders regular Python packages.

### api/

| File | Purpose |
|---|---|
| main.py | Creates the FastAPI app and one shared pipeline; indexes `data/raw` at startup |
| routes.py | `/health`, `/upload`, `/ask`, with upload validation |
| schemas.py | Pydantic request and response models |

### Other folders

| Path | Purpose |
|---|---|
| config/settings.py | Placeholder for central settings (empty) |
| data/raw/ | Your PDFs (ignored by Git) |
| data/processed/ | Reserved for processed text (not used yet) |
| data/indexes/ | Where saved FAISS indexes will go (not used yet) |
| notebooks/ | Experiments |
| evaluation/ | Retrieval and answer-quality benchmarks (Phase 5) |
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
| "I don't know" for a question that should work | The best match scored below 0.55, or the PDF has no extractable text (scanned) |

## Known limitations

- **The store is in memory.** It is rebuilt from `data/raw/` on every start. Saving
  and loading the index (`VectorStore.save()` / `load()`) is written but not wired in.
- **Scanned PDFs are not supported** (no OCR).
- **Citations prove origin, not truth.** The model can still state something the
  page does not say.
- **Requests run one at a time**, because a lock protects the store.
- **English text only**, because the embedding model is English.
- The relevance cut-off was tuned on a single document.

## Roadmap

Next steps, in order:

1. Save and load the index so restarts are instant
2. Try real research papers and retune the cut-off
3. Automated tests in `tests/`
4. Phase 2: BM25 and hybrid search, reranking, Qdrant
5. Phase 5: measure Recall@K, MRR, faithfulness and citation accuracy
