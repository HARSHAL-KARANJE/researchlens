# Research mode (Phase 5)

Research mode answers questions *across* papers: which model extends which, what each
reports under which conditions, where reports conflict, and what is missing. It is
opt-in. The ordinary `/ask` and the command-line chat do not change.

Everything runs locally: the PDFs, the extraction (llama3.2:3b through Ollama), the
graph (a JSON file, or an optional local Neo4j) and the report.

## What it does, step by step

```text
PDFs --(RAG index, as before)--> passages (parents)
        |
        | backfill: once per passage, cached
        v
  extract (LLM with a JSON schema, or rules) -> validate -> facts with evidence
        |                                           (doc id, version id, page, chunk id, exact quote)
        v
  knowledge base (data/research/facts) ---> graph (local JSON or Neo4j)
        |
question v
  plan: single | independent parts | dependent hops
  search each hop: hybrid (BM25 + vectors + RRF + reranker) [+ graph traversal]
  resolve entities in scope (normalized names + alias statements)
  compare (pandas): matrix, changes, conflicts, gaps    <- numbers computed in code
  synthesize findings, verify each (source, quote, numbers, entities)
  answer / JSON / PDF report
```

### 1. Extraction (`src/research/extract.py`)

- **Two extractors, one output shape.** `LLMExtractor` asks the local model for JSON that
  matches `RawExtraction` (Ollama `format` = the JSON schema, temperature 0). `RuleExtractor`
  finds plainly written statements with patterns. It is used in tests and as a no-LLM option.
- **Bounded retry.** Invalid JSON is retried with the error appended
  (`RESEARCHLENS_EXTRACT_MAX_RETRIES`, default 2). After that the passage is marked
  `failed`, and it is retried on the next backfill. Failures are never cached.
- **Validation (`build_facts`), per item.** One bad item does not discard the rest:
  - the quote must really be in the passage (`documents.locate`; ignores case,
    whitespace, ligatures and line-end hyphens). The stored quote is the passage's own text
  - an experiment's model, value and metric must be in its quote, and a stated unit too
    ("65 hours" is not an accuracy of 65)
  - a relation's type must be known, its endpoints must be names (not phrases) named in
    the quote, and their types must be allowed (a dataset cannot EXTEND a model)
  - fields the text does not state stay `null`; "", "n/a" and "unknown" become `null`
- **The passage is data.** The prompt says so. The output is constrained to the schema. A
  record that follows an instruction inside a paper fails validation, as the fixture
  paper D shows.

### 2. Facts and identifiers (`schemas.py`, `documents.py`)

| Id | From | Changes when |
|---|---|---|
| `doc_id` | file name | never (the same paper, updated, keeps it) |
| `version_id` | SHA-256 of the PDF bytes | the PDF changes |
| `chunk_id` | version + page + passage text | the passage changes |
| `fact_id` | document + normalized content | the fact changes |

Experiments keep model, model version, dataset, dataset version, language, split,
task, conditions, metric, value, unit, who it is attributed to, and the source. Two
experiments that differ in any of these are separate records.

### 3. Entity resolution (`resolve.py`)

- **Same entity:** equal normalized names ("Leaf+" = "Leaf Plus", because `+` reads as
  "plus"), or an alias statement in a paper in scope ('"Leaf Plus" refers to Leaf+').
- **Different entities:** anything connected by EXTENDS or VARIANT_OF ("Leaf+" extends
  "Leaf"), even if a paper calls one an alias of the other.
- **Unresolved:** similar names with no evidence either way ("Leaf+" and "Leaf++"). They
  are listed, never merged.
- Original spellings and the documents using them are kept.

### 4. Graph (`graph.py`)

Schema (both backends):

```text
(:Paper {id, version_id, source, title})
(:Entity {id, key, type})                       one node per normalized name
(:Experiment {id, doc_id, model_key, metric, value, unit, dataset, dataset_version,
              language, split, task, conditions, attributed_to, chunk_id, page, quote})

(:Paper)-[:PROPOSES]->(:Entity)
(:Entity)-[:EXTENDS|VARIANT_OF|USES|EVALUATED_ON]->(:Entity)
(:Entity)-[:ALIAS_OF]->(:Entity)
(:Entity)-[:HAS_RESULT]->(:Experiment)-[:REPORTED_IN]->(:Paper)
(:Entity)-[:MENTIONED_IN {names}]->(:Paper)
```

Every relationship has `support`, a list of `doc_id|chunk_id|fact_id`, one per source.
- **Removing a paper** removes only its support. A relationship other papers also
  state stays.
- **Writing a paper** first removes its old support, then writes again. Writes are repeatable.
- **Traversal in a scope** follows only relationships with support in scope, and returns
  only that support.

Neo4j: uniqueness constraints on `Paper.id`, `Entity.id` and `Experiment.id`. Every
query is a fixed string with parameters. The only formatted parts are a relationship
type from a fixed list and a depth validated to 1-4. No model output or paper text is
ever put into Cypher.

### 5. Retrieval (`multihop.py`, `graph_retrieval.py`)

- **Independent parts.** "Compare Leaf and Leaf++" gives one search per subject, and each
  search leaves out the other subject's name. Questions like "X, and Y?" use the Phase 3
  splitter. The context is shared out per subject or part.
- **Dependent hops.** "The model that extends Leaf ... Hindi": hop 1 finds the bridge
  (Leaf+). Hop 2 is written from hop 1's result, with its aliases ("Leaf+ (also: Leaf Plus)").
  Bridges are read from stored facts or patterns in the retrieved passages, never guessed.
- **Limits.** Hops, retries per hop, repeated queries (skipped), context size and wall time
  (`RESEARCHLENS_RESEARCH_*`). When one is hit, the partial findings are returned with
  what is missing. Each hop records its query, attempts, evidence ids and stop reason.
- **Graph-assisted search.** It links the entities in the query, traverses the graph
  (depth-limited, in scope), recovers the original passages, then merges and reranks
  them with the hybrid results using the same cross-encoder.
- **No graph** (off, or Neo4j down): hybrid search is used, and `capabilities.missing` says
  so. With `require_graph` it fails instead (HTTP 503), so a graph-only check can never
  pass on the fallback.

### 6. Comparison (`compare.py`)

- **The setting.** Two results are comparable only if they match on all of: task, metric,
  unit, dataset, dataset version, split, language and conditions.
- **Change.** Percentage points (`new - base`) and relative change
  (`(new - base) / |base| * 100`). A baseline of 0 has no relative change, and the result says so.
- **Missing baseline.** If the base model has no result in the setting, the comparison is
  labelled "missing baseline". It is never filled in from another setting.
- **Conflict.** The same model and setting, about the same paper's run, with different
  values. Paper D attributing 89% to B's experiment, which B reports as 91%, is a conflict.
- **Different experiments.** The same model in another setting is not a conflict
  (B's English 91% and C's Hindi 84%). The differing fields are named.
- **Gaps.** Limitations, future work, and missing comparisons, from the selected papers only.

NLI is not available (the repository has no grounding model), so conflicts are numeric.

### 7. Verification (`verify.py`)

`CheckVerifier.verify(claim)` labels each finding and each sentence of the optional LLM answer:

| Label | Meaning |
|---|---|
| supported | the cited document is in scope; the chunk exists on the cited page; the quote is in it; every number in the claim is in the quote (or is a declared computed number); named models are in the quote |
| unsupported | a check failed (named in `checks`) |
| unverified | the checks pass, but there is nothing to check (no number, no name). Meaning is not judged |

A valid page number alone never makes a claim supported.

### 8. Report (`report.py`)

A ReportLab PDF with selectable text and these sections: Abstract, Introduction,
Objectives, Methods, Comparisons (the evidence matrix, header repeated on every page),
Findings, Disagreements, Gaps, Conclusions, References (`[n] file, page: "quote"`).
Every sentence comes from the verified findings, with its label.

## Scope

The selected documents (`sources`) limit every step: the hybrid search, the graph
traversal, entity resolution (aliases from excluded papers are not used), the facts,
the verifier and the report. The answer cache is keyed by the exact scope. With paper C
excluded, nothing shows C's 84% (tested). The answer is a scoped uncertainty statement:
"Insufficient evidence in the selected documents (...)".

## Commands

```powershell
# Facts for every indexed PDF (incremental: unchanged PDFs are skipped)
python -X utf8 -m src.research.cli backfill
python -X utf8 -m src.research.cli backfill --sources bert.pdf --max-units 5   # a sample
python -X utf8 -m src.research.cli status

# Questions
python -X utf8 -m src.research.cli ask "What does the model that extends BERT use for pooling by default?"
python -X utf8 -m src.research.cli ask "Compare BERT and SBERT" --sources bert.pdf sbert.pdf --no-graph
python -X utf8 -m src.research.cli ask "..." --generate      # also a model-written answer, each sentence checked
python -X utf8 -m src.research.cli report "..." --out report.pdf

# Test locations: never touch data/
python -X utf8 -m src.research.cli --raw C:\tmp\raw --index C:\tmp\index --research C:\tmp\research backfill
```

API (`/research/*`, created on first use):

| Method | Endpoint | Body |
|---|---|---|
| GET | `/research/status` | documents, stale ones, graph size, missing capabilities |
| POST | `/research/backfill` | `{"sources": [...], "max_units": 0}` |
| POST | `/research/ask` | `{"question", "sources", "graph", "multihop", "require_graph", "generate"}` |
| POST | `/research/report` | same as ask; returns `application/pdf` |

## Incremental backfill and safety

| Situation | What happens |
|---|---|
| Run twice | Second run: every document `unchanged`, nothing extracted |
| PDF changed | Passages with unchanged text reuse their extraction (moved to the new version / chunk id); new text is extracted |
| PDF changed, index not rebuilt yet | The document is reported `stale` and its facts are ignored, so facts never come from text the index no longer holds |
| PDF deleted | Its facts and graph support are removed; facts other papers support stay |
| Interrupted | Each document is saved when finished; the next run continues |
| Extractor or its version changed | Re-extracted (the cache key includes both) |

## Optional Neo4j

```powershell
python -m pip install -r requirements-graph.txt
docker run -d --name researchlens-neo4j -p 7687:7687 -p 7474:7474 `
  -e NEO4J_AUTH=neo4j/<choose-a-password> -e NEO4J_server_memory_heap_max__size=512m neo4j:5
```

Set the connection as environment variables, never in code. The settings read only the
environment; a `.env` file is not loaded automatically:

```powershell
$env:RESEARCHLENS_GRAPH_BACKEND = "neo4j"
$env:RESEARCHLENS_NEO4J_URI = "bolt://localhost:7687"
$env:RESEARCHLENS_NEO4J_USER = "neo4j"
$env:RESEARCHLENS_NEO4J_PASSWORD = "<the password above>"
```

Then run `python -X utf8 -m src.research.cli rebuild-graph`, which fills Neo4j from the
stored facts. If Neo4j cannot be reached, research mode keeps working with hybrid search,
and `status` says why the graph is missing.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `RESEARCH_DIR` | `data/research` | facts, manifest, local graph, temporary reports |
| `RESEARCH_EXTRACTOR` | `llm` | `llm` or `rules` |
| `EXTRACT_MAX_RETRIES` / `EXTRACT_MAX_UNITS` | `2` / `0` | retries on invalid JSON; passages per paper (0 = all) |
| `GRAPH_BACKEND` / `GRAPH_MAX_DEPTH` | `local` / `2` | `local`, `neo4j` or `off`; traversal depth |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` | `bolt://localhost:7687` / `neo4j` / empty / `neo4j` | the password only from the environment |
| `RESEARCH_MAX_HOPS` / `RESEARCH_MAX_RETRIES` / `RESEARCH_MAX_CONTEXT` / `RESEARCH_TIME_BUDGET_S` | `3` / `1` / `6` / `180` | multi-hop limits |
