# Phase 7: workflow trace

Branch `feat/phase-7-pipeline-trace`, from `main` at `7c52935`.

## What was asked

A panel on the same page, with a down arrow. It shows what is happening while a document or
question is processed. Afterwards it shows the flow that was followed:
- for a document: parsing, chunking, embeddings, where the vectors are stored;
- for an answer: BM25, vector search, fusion, reranking and generation, with the
  technology of each step.

It also shows how far an answer can be trusted ("accuracy").

## What was built

| Part | What | Where |
|---|---|---|
| Step descriptions | One module describes every step: title, technology, what it does, status, time, details, top candidates. It only describes; it changes nothing. | `src/services/workflow.py` |
| Retrieval report | `Retriever.searches`: for every search, the top 5 of the vector list, the BM25 list, RRF, and the reranker (score, kept or below the threshold), plus how many were kept. Pages only, no text. | `src/retrieval/retriever.py` |
| Ingestion report | `RAGPipeline.extract(path, report=[])`: pages, OCR pages, tables and figures, section titles, parent and child counts and sizes, time per step | `src/pipeline/rag_pipeline.py` |
| Live ingestion trace | `run_ingest` writes the trace to the job after every step. The embedding step updates per batch. A failure marks the step that failed, with the error. | `src/services/ingestion.py`, `processing_jobs.trace` (migration `0002`), `JobOut.trace` |
| Answer trace | A new SSE event, `workflow`, is sent each time a step is added. `final` carries `workflow`, `confidence` and `benchmark`. The trace is saved with the message (`stats.workflow`), so old conversations show it too. A cached answer shows "cache: hit" plus the original steps. `/search` returns the retrieval steps. | `src/services/qa.py` |
| UI | `Workflow` panel: a down arrow and a one-line summary ("Processing: Generate the answer" with a spinner, or "Answer generated: how · 10 steps · <total time>"). Open, it shows a timeline of numbered steps, technology badges, times, details, candidate tables (scores; ✓ kept / ✕ below), and the accuracy box. | `frontend/src/components/Workflow.tsx`, `Chat.tsx`, `Library.tsx`, `index.css` |

### The steps

**Document:**
1. stored (local folder or S3 bucket)
2. read the PDF (PyMuPDF, plus RapidOCR when OCR is on)
3. sections
4. parent-child chunks (400-word parents, 100-word children, 20-word overlap)
5. embeddings (bge-small-en-v1.5, 384 numbers)
6. vector index (FAISS files or a Qdrant collection)
7. BM25. This step shows as "skipped": that index is built at question time, in memory.
8. ready

**Answer:**
1. cache (hit / miss)
2. conversation memory (follow-ups only)
3. document scope
4. vector search
5. BM25
6. RRF (k=60)
7. cross-encoder reranking (threshold 0.12)
8. passages for the model (parents)
9. prompt
10. LLM: llama3.2:3b via Ollama, with time to first token and tokens
11. citation check

A refused answer ends with "no passage relevant enough" and shows which scores were below
the threshold. When routing, decomposition or corrective retrieval runs, it shows up as its
own step.

### Accuracy, stated honestly

A single answer has no measured accuracy, so the panel shows two separate things:

- **This answer: a confidence signal.** It is computed from what was measured for this
  answer: the best and mean reranker score, the threshold, how many passages are above it,
  whether pages are cited, and how many invented citations were removed. The levels are:
  - high: best score ≥ 0.5, the answer cites pages, and nothing was removed
  - medium: best score ≥ 0.24, and the answer cites pages or nothing was removed
  - low: otherwise

  The rule is shown next to it, marked as a heuristic.
- **Offline benchmark, "not this answer".**
  - Retrieval: Recall@1 0.51, Recall@3 0.83, Recall@5 0.89, MRR 0.678
    (`evaluation/vector_backends_results.md`).
  - Answers: 70% correct, 82% correct when answered, 100% of unanswerable questions refused
    (`evaluation/answer_results.md`, run 2026-12-22).

## Tested

- **New tests** (`tests/phase6/test_workflow.py`): 14 pass. They check:
  - the ingestion steps and their numbers, which must match the document's chunk count
  - a failed vector write is marked on the index step
  - `extract(report=)` returns the same chunks as `extract()`
  - the order of the answer steps, the reranker threshold and pass marks
  - the context step equals the evidence the model read
  - confidence and benchmark labels
  - the refusal trace
  - the memory rewrite
  - the cache hit
  - the trace is saved with the message
  - an LLM failure is marked on its step
  - retrieval results are identical with and without the report
  - `/search`
- **Full suite:** 410 passed, 13 skipped (before: 396 passed, 13 skipped). `ruff check`
  and the CI `ruff format --check` paths pass. The Alembic-vs-models test passes with
  migration 0002.
- **Frontend:** `tsc -b` (strict) passes.
- **Live, real models, read-only:** bge-small and the cross-encoder on
  `data/raw/eval/bert.pdf`, nothing saved. Results:
  - The ingestion report: 16 pages, 18 sections, 44 parents, 138 children.
  - The question "How large is the WordPiece vocabulary used by BERT?": the vector top 5,
    the BM25 top 5 and the RRF top 5 were shown. The reranker put page 4 ("3 BERT") first,
    at 0.977, and all of the top 5 were above 0.12. 3 parents were kept, and the
    confidence came out "high".
  - The 5.3 s reranking time includes loading the model on the first question.

## Not tested

- **The UI in a browser.** Vite and oxlint are blocked by Windows Application Control on
  this machine. The CI `frontend` job runs oxlint (`--deny-warnings`) and the build.
- **mypy.** It is blocked locally by Application Control; the CI `typecheck` job runs it.
- **A full answer with the real LLM.** The streamed `workflow` events and the LLM step are
  covered by the tests with the scripted model.
- **Migration 0002 on PostgreSQL.** It is tested on SQLite. The CI integration job runs
  PostgreSQL.
- **The added cost of the trace.** It was not measured separately. It keeps 5 references
  per stage (no text) and writes one more JSON field per job update (embedding batches
  already updated the row).

## Compatibility

- Retrieval, prompts and answers are unchanged. A test asserts the chunks are identical.
- The new fields are additive: `trace` on jobs, `workflow` / `confidence` / `benchmark` on
  `final`, and the new `workflow` event. Older clients ignore them.
- Jobs and messages created before this phase have no trace, and the panel is simply not
  shown for them.
