# Phase 3 report: agentic features, measured

Date: 2026-12-22. Branch `feat/agentic-rag` (based on `main` at 061a937, uncommitted).
Everything below was measured with the real models: `BAAI/bge-small-en-v1.5`,
`cross-encoder/ms-marco-MiniLM-L-6-v2` and `llama3.2:3b` on a laptop CPU.
Raw tables are in the `*_results.md` files next to this one.

## 1. What Phase 3 adds

Four optional steps around the Phase 2 pipeline. Each one is off unless switched on, and memory is
used only when a conversation history is given.

| Feature | File | What it does | LLM calls |
|---|---|---|---|
| Memory | `src/agent/memory.py` | Rewrites a follow-up ("what about its dropout?") into a standalone question | 1, only for a follow-up with history |
| Decomposition | `src/agent/decompose.py` | Splits a many-part question, searches each part, interleaves the evidence | 1, only when the question has `and`, `,`, `compare`... |
| Routing | `src/agent/router.py` | Searches only the paper a question is clearly about | 0 (embeddings) |
| Corrective retrieval | `src/agent/corrective.py` | When the best reranker score is weak, searches again with multi-query, then HyDE | 0-2 per searched question |

### Order of execution (`RAGPipeline.retrieve_context`, then `ask`)

```mermaid
flowchart TD
    Q[User question + optional history] --> M{history and<br/>looks like a follow-up?}
    M -- yes --> MR[memory.py<br/>LLM: standalone question]
    M -- no --> D
    MR --> D{decompose on and<br/>hint words?}
    D -- yes --> DS[decompose.py<br/>LLM: split, faithfulness check]
    D -- no --> P1[one search]
    DS --> PN[one search per part<br/>2 chunks each]
    P1 --> S
    PN --> S
    subgraph S [search for one question]
        R{route on?} -- yes --> RT[router.py<br/>best paper among the allowed ones]
        R -- no --> RET
        RT --> RET[retriever.py<br/>BM25 + vectors, RRF, reranker]
        RET --> C{corrective on and<br/>best score below 0.15?}
        C -- yes --> CR[corrective.py<br/>multi-query, then HyDE<br/>pool all attempts]
        C -- no --> CUT
        CR --> CUT[cut-off: reranker score at least 0.12<br/>against the ORIGINAL question]
        CUT --> FB{routed and<br/>nothing found?}
        FB -- yes --> RET2[search the allowed papers again]
    end
    S --> MERGE[interleave the parts' chunks<br/>dedupe, at most 4]
    MERGE --> E{any chunk?}
    E -- no --> IDK["I don't know" - no LLM call]
    E -- yes --> G[prompt + llama3.2 + citation check]
    G --> OUT[answer, sources, trace, stats]
```

Rules that hold in every combination (each is a test in `tests/test_pipeline.py`):

- Memory runs first, so routing and decomposition see the resolved question.
- Routing only narrows a search. With a user filter (`sources`) it chooses among the user's files,
  and its fallback is the user's files, never more.
- Every corrective attempt is reranked against the original question, and the cut-off is applied
  once to the pooled chunks. A rewrite can widen the search but cannot lower the bar.
- A part of a decomposed question with no evidence adds nothing. If no part has any, the answer is a refusal.
- Every failure of the LLM in memory, decomposition or corrective retrieval falls back to the plain path.
  Only the final answer call reports an error (HTTP 503).
- `trace` records each step that actually ran, and `stats.llm_calls` counts every call exactly.

## 2. Problems found and fixed

| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | Decomposition copied the prompt's example or swapped in another paper ("Which optimizer does **BERT** use?" for a Transformer question) | 7 false splits on 53 single-part questions; their Recall@3 dropped 0.74 → 0.70 | Neutral prompt example, plus a faithfulness check: each part must take at least 75% of its content words from the question. Now 4 false splits and Recall@3 0.74 = 0.74, but 2 of the 4 still add a paper name (see 3.4) |
| 2 | Upload of an unreadable PDF on Windows | HTTP 500 instead of 422, and the broken file stayed in `data/raw` (PyMuPDF keeps it locked, so `unlink` failed) | Validate the bytes in memory before writing anything |
| 3 | Decomposition concatenated the parts' chunks and cut at 4 | A third part could lose all its evidence; `k` ignored | Round-robin interleave; at most `max(k, 4)` chunks |
| 4 | Corrective kept one whole attempt | A retry could replace good first chunks; an empty rewrite repeated the first search | Pool all attempts and keep the best `k` (never worse than the first search); skip empty rewrites; count LLM calls |
| 5 | Routing ignored a multi-file user filter, and the router cache key was only the chunk count | Could not narrow inside the user's files; the cache could go stale | `route(question, among=allowed)`, fallback to the allowed files; cache key includes the file fingerprints |
| 6 | Router profiles were built from overlapping 100-word children | Repeated text in the profile | Built from the non-overlapping parents |
| 7 | Memory took the model's first reply line | "Here is the rewritten question:" could become the query | Parse out chatter, prefer a line ending in `?` |
| 8 | Sessions stored the question as typed and unbounded answers | Chained follow-ups saw an unresolved "its"; memory could grow | Store the resolved question; cap answers at 1000 characters |
| 9 | Resumable answer evaluation reused saved answers blindly | Answers from another model, corpus or setting would be mixed in silently | Fingerprint per setup (model, settings, prompt, questions, corpus hashes); old answers only with `--adopt-legacy`, recorded |
| 10 | Blank questions ("   ") were accepted | Wasted search | Rejected with 422 |
| 11 | Thresholds spread over 8 files; empty `config/settings.py` and `logger.py` | Hard to tune, nothing measured per request | Central settings with `RESEARCHLENS_*` overrides; JSON logs with request id, timings, LLM calls, strategy |

Documentation corrections:

- **Refusal cut-off 0.05 vs 0.12.** The code uses 0.12. `evaluation/results.md` was generated when
  it was 0.05, so its "pipeline cut-off" columns describe 0.05. Measured now on the default setup:
  0.12 answers 94% of answerable and refuses 87% of unanswerable questions; 0.05 refuses only 80%.
  The README's "94% / 87%" is therefore right for the current code. `results.md` is left unchanged
  as the historical record of that run.
- **Recall@3 0.83 vs 0.74.** Both are real. 0.83 (MRR 0.678) is ranking quality *without* the
  refusal cut-off, which is how `evaluate.py` measures. Re-measured now: 0.83 / 0.678, identical.
  0.74 (MRR 0.60) is the context the LLM actually receives, *after* the cut-off. The README now
  states both.
- BM25 note: in a corpus of two documents, a word found in one of them gets an IDF of 0 (BM25Okapi).
  This does not matter for real indexes (hundreds of chunks).

## 3. Results

68 questions (53 answerable, 15 unanswerable), split into a validation half (35) and a held-out half
(33). Thresholds were chosen on validation only. One question is about 2%, so differences of one
or two questions are noise, and nothing here is statistically significant.

### 3.1 Ablation, retrieval stage (all 68; `phase3_results.md` part A)

| Configuration | Recall@3 | MRR | Answerable answered | Unanswerable refused | LLM calls / q | Mean ms | P95 ms |
|---|---|---|---|---|---|---|---|
| Phase 2 baseline, cut-off 0.05 (old) | 0.75 | 0.61 | 94% | 80% | 0.00 | 631 | 850 |
| **Phase 2 baseline (default)** | **0.74** | **0.60** | **94%** | **87%** | **0.00** | **614** | **835** |
| + corrective retrieval | 0.74 | 0.60 | 94% | 87% | 0.56 | 3355 | 10890 |
| + query decomposition | 0.74 | 0.60 | 96% | 87% | 0.12 | 1053 | 4196 |
| + routing | 0.74 | 0.60 | 94% | 87% | 0.00 | 606 | 856 |
| + all three | 0.74 | 0.60 | 96% | 87% | 0.82 | 4765 | 20494 |

Against the baseline, no configuration recovered or lost a question in the top 3, and none answered
an unanswerable question the baseline refused. The held-out half shows the same pattern
(Recall@3 0.81 for every configuration).

Corrective retrieval ran with weak-below 0.30 in this table. It is now 0.15, see 3.2. Routing ran
with 0.45 / 0.03; it is now 0.65 / 0.03, see 3.3.

### 3.2 Corrective retrieval (`corrective_results.md`, `phase3_results.md` part B)

- On (0.30): 19 questions retried (6 answerable, 13 unanswerable). **0 recoveries, 0 lost, 0 wrongly
  answered.** It costs 0.56 LLM calls per question and P95 latency goes from 0.86 s to 11.2 s.
  A retry costs on average 3.9 s (multi-query) or 4.5 s (HyDE).
- Why it cannot help here: the baseline's misses are *confident and wrong*. The top chunk scores high
  but comes from another page, so a "weak score" trigger never fires for them. The low-score questions
  are mostly the unanswerable ones, where retrying cannot help.
- Threshold: 0.15, 0.30, 0.50 and 0.70 give identical quality on both halves. 0.15 makes the fewest
  calls (validation 0.40, held-out 0.55 per question), so it is the new setting.
- Safety confirmed: rewrites never pushed an unanswerable question over the cut-off.

### 3.3 Routing (`routing_results.md`, `phase3_results.md` part C)

| Thresholds | Routed (of 53) | Wrong routes | Accuracy when routed | Recall@3 held-out | Docs searched / q (held-out) |
|---|---|---|---|---|---|
| none | 0 | 0 | - | 0.81 | 5.00 |
| 0.45 / 0.03 (first guess) | 19 | 2 | 89% | 0.81 | 4.06 |
| **0.65 / 0.03 (best on validation)** | 10 | **0** | **100%** | 0.81 | 4.39 |
| 0.45 / 0.00 | 53 | 16 | 70% | 0.77 | 3.18 |

Routing does not improve recall on this corpus. The reranker already sorts the papers apart. Routing
does reduce the documents searched. When the chosen paper had nothing above the cut-off, the search
fell back to all allowed papers (0-1 times per half at the chosen setting), so no routed question was lost.
Routing everything (margin 0) costs recall (held-out 0.81 → 0.77). A margin is essential.

### 3.4 Query decomposition (`decompose_results.md`, 10 two-part questions)

| Decomposition | Part recall | All parts found | Partial | Answer has both facts | LLM calls / q | Mean ms |
|---|---|---|---|---|---|---|
| off | 55% | 20% | 70% | 60% | 0.00 | 597 |
| on | 75% | 60% | 30% | 60% | 1.00 | 4208 |

Retrieval clearly improves: the evidence for both parts is found 3 times as often. The answers
did not improve. Both facts appear in 60% either way, and "one fact" rises from 20% to 30%. The
3B model is the bottleneck. With 10 questions, one question is 10 points, so this is a smoke test.

On the 53 ordinary questions, after the faithfulness fix: Recall@3 0.74 off and 0.74 on, with 4
false splits. One is a reasonable split ("questions" / "passages" in DPR), and one is a repeat in other words.
**Two still add a paper the question does not name:** "Which variant **of BERT** can draw on a different
passage…" (a RAG question) and "…computed **for the Transformer**?". The faithfulness check is lexical, so
a one-word addition passes it. Recall was not hurt on this set, but this is the main known weakness. Before
the fix there were 7 false splits and Recall@3 dropped to 0.70. "On what GPUs was the Transformer trained,
and which optimizer did it use?" (m-5) was not split, so it was searched as one question.

### 3.5 Memory (`memory_results.md`, 9 follow-ups + 3 controls)

| Search with | Recall@3 |
|---|---|
| the follow-up as typed | 0.56 |
| **the memory rewrite** | **1.00** |

- Resolution: 8/9 rewrites name the referent. "How many identical layers are in its encoder?" kept
  its "its", but was found anyway.
- Cost: 1 LLM call and about 2.9 s (P95 3.2 s) per follow-up. Questions without history cost nothing.
- Controls: 1/3 kept their exact wording. "Define self-attention." became "What is self-attention?" and
  "How does DPR work?" became "How does the DPR work?". The meaning is preserved, but these are
  unnecessary calls, because short questions always reach the rewriter.
- State: in-process, per `session_id`, at most 100 sessions × 4 turns. It is lost on restart and not
  shared between server processes. Isolation, deletion, limits and invalid ids are covered by
  `tests/test_agent.py` and `tests/test_api.py`.

### 3.6 Answers, Phase 2 default (`answer_results.md`)

| Setup | Answered | Correct | Correct when answered | Cites a real page | Cites the evidence page | Invented number | Unanswerable refused | Mean s | P95 s |
|---|---|---|---|---|---|---|---|---|---|
| **Parent-child + sections (default)** | 85% | 70% | 82% | 38% | 23% | 9% | 100% | 13.1 | 24.7 |
| + compression | 77% | 64% | 83% | 51% | 30% | 8% | 100% | 9.4 | 17.1 |
| Fixed chunks | 77% | 68% | 88% | 30% | 19% | 6% | 100% | 10.7 | 19.4 |

"Answered" is coverage, not correctness. 85% got an answer and 70% got the right key fact. The model
also refuses by itself: 94% of answerable questions had context, but 85% were answered. Relevance and
claim-level support were not measured, because they need human labels or a judge model. The answers
for the first two setups and 62 of the third were made before the fingerprint check existed. They
were adopted with `--adopt-legacy`, since the model, corpus, questions file and cut-off are the same
as now. The original file is kept as `answer_details.legacy-2026-12-22.json`.

## 4. Recommendation per feature

| Feature | Recommendation | Why |
|---|---|---|
| Memory | **On whenever a session is used** (it is: no flag) | Recall@3 0.56 → 1.00 on follow-ups; costs nothing without history |
| Routing | **Off by default**, available with 0.65 / 0.03 | No recall gain here; useful later for large libraries where searching fewer documents matters |
| Decomposition | **Off by default**, recommended for comparison-style use | Two-part evidence 20% → 60%, no harm on single questions after the fix, but +3.6 s and no answer gain with a 3B model |
| Corrective retrieval | **Off** | 0 recoveries; P95 ×13. Its trigger does not match how this system fails |

Recommended default (the code's defaults): Phase 2 pipeline, memory with sessions, everything else
off. That is the best supported configuration: no measured quality gain from the other three
justifies their latency.

## 5. What kind of system this is

- **Deterministic conditional RAG pipeline: yes.** The order of steps is fixed in code, and each step
  runs on a rule (a flag, a regex, a score threshold).
- **Adaptive RAG: partly yes.** It adapts per question: refusal and corrective retries depend on the
  reranker score, routing on similarity, decomposition on the question's form, and memory on the
  history. This is close to CRAG (corrective RAG) and adaptive-RAG designs, but rule-driven.
- **Tool-calling ReAct agent: no.** The LLM never chooses an action, never sees a tool list, and never
  loops on its own observations. It only rewrites text (questions, splits, passages) and writes the
  final answer. Several LLM calls do not make it an agent.
- **LangGraph workflow: no.** There is no graph runtime, state object or checkpointer.

What a real agent would need later (not built):

1. Tools with schemas: `search(query, sources)`, `list_documents()`, `read_page(file, page)`,
   `compare(a, b)`.
2. A model that can call tools reliably. Llama 3.2 3B is weak at this, so a larger local model is
   likely needed.
3. A loop: think, call a tool, observe, repeat, with a step budget and a stop rule. The current
   retry budget and refusal cut-off would become guards in that loop.
4. Typed state across steps (question, evidence so far, steps used). In LangGraph this is the state
   graph with nodes for route, retrieve, grade, rewrite and answer, and conditional edges. The
   current functions map one-to-one onto such nodes.
5. An evaluation of the trajectories (steps taken, tools misused), not just of the final answers.

## 6. Limitations

- Small evaluation sets: 68 / 10 / 9 + 3 questions; no significance testing.
- Five distinct papers make routing easy and leave little for decomposition or correction to fix.
- Key-fact matching is the only correctness signal. It is lenient and cannot see unsupported claims.
- Decomposition only triggers on hint words, and its faithfulness check is lexical. A faithful
  paraphrase can still be an unnecessary split.
- Memory is in-process (lost on restart, one process only). Its detector over-triggers on short
  questions.
- Requests are serialised by one lock. Corrective and decomposition multiply LLM time on a CPU.
- The latency of cached LLM calls is their recorded time from the first run, not a fresh measurement.

## 7. Reproduce

```powershell
python -X utf8 -m pytest                                  # 149 tests, no models
python -X utf8 -m pytest tests/test_e2e.py --e2e --benchmark -s
python -X utf8 evaluation/evaluate_phase3.py              # ablation + threshold tuning
python -X utf8 evaluation/evaluate_corrective.py
python -X utf8 evaluation/evaluate_routing.py
python -X utf8 evaluation/evaluate_decompose.py           # needs Ollama for uncached prompts
python -X utf8 evaluation/evaluate_memory.py              # needs Ollama for uncached prompts
python -X utf8 evaluation/evaluate_answers.py             # resumes; fingerprinted
```

LLM replies are cached in `evaluation/llm_cache.json` and `evaluation/rewrite_cache.json`. Delete
them to regenerate (the numbers will then move a little, because the model is not fully deterministic).
