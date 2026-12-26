# Phase 5 evaluation: research mode

Run on 2026-12-24. Real local models: bge-small embeddings, ms-marco-MiniLM reranker, llama3.2:3b (Ollama) where the llm extractor is used. Separate test location; data/ and earlier results untouched.

Two kinds of numbers, never to be mixed:

- **Fixture** (Part A): five synthetic one-page papers written for the tests. They show the mechanism works on clearly written text. They are not a claim about real papers.
- **Real corpus** (Part B): the 5 arXiv papers of data/raw/eval with hand-labelled questions. Small samples: 10 two-part and 2 dependent questions.

## A. Fixture papers (real models)

### Extractor: rules

Extraction: 0.1 s for 5 passages; failed passages: 0; items rejected by validation: 0.

| Extraction | Precision | Recall | F1 | Found / gold |
|---|---|---|---|---|
| entities | 1.0 | 1.0 | 1.0 | 11/11 |
| relations | 1.0 | 1.0 | 1.0 | 4/4 |
| experiments | 1.0 | 1.0 | 1.0 | 5/5 |

Entity resolution accuracy: 1.0 (Leaf+ = Leaf Plus: ok; Leaf != Leaf+: ok; Leaf+ != Leaf++: ok; Leaf != Leaf++: ok). Aliases extracted: [['Leaf Plus', 'Leaf+']].

| Configuration | Correct (of 5) | Evidence recall | Contradiction F1 | Citations pass source+quote | Mean s |
|---|---|---|---|---|---|
| plain hybrid | 3 | 0.6 | 1.0 | 13/13 | 0.74 |
| hybrid + multi-hop | 5 | 0.8 | 1.0 | 17/17 | 0.1 |
| hybrid + multi-hop + graph | 5 | 1.0 | 1.0 | 19/19 | 0.16 |

| Question | plain hybrid | hybrid + multi-hop | hybrid + multi-hop + graph |
|---|---|---|---|
| fx-dependent | wrong (partial) | correct (complete) | correct (complete) |
| fx-compare | wrong (complete) | correct (complete) | correct (complete) |
| fx-improve | correct (complete) | correct (complete) | correct (complete) |
| fx-conflict | correct (complete) | correct (complete) | correct (complete) |
| fx-scoped | correct (partial) | correct (partial) | correct (partial) |

### Extractor: llm

Extraction: 0.1 s for 5 passages; failed passages: 0; items rejected by validation: 34.

| Extraction | Precision | Recall | F1 | Found / gold |
|---|---|---|---|---|
| entities | 0.42 | 1.0 | 0.59 | 11/11 |
| relations | 1.0 | 1.0 | 1.0 | 4/4 |
| experiments | 1.0 | 1.0 | 1.0 | 5/5 |

Entity resolution accuracy: 1.0 (Leaf+ = Leaf Plus: ok; Leaf != Leaf+: ok; Leaf+ != Leaf++: ok; Leaf != Leaf++: ok). Aliases extracted: [['Leaf+', 'Leaf Plus']].

| Configuration | Correct (of 5) | Evidence recall | Contradiction F1 | Citations pass source+quote | Mean s |
|---|---|---|---|---|---|
| plain hybrid | 3 | 0.6 | 1.0 | 13/13 | 0.8 |
| hybrid + multi-hop | 5 | 0.8 | 1.0 | 17/17 | 0.11 |
| hybrid + multi-hop + graph | 5 | 1.0 | 1.0 | 19/19 | 0.18 |

| Question | plain hybrid | hybrid + multi-hop | hybrid + multi-hop + graph |
|---|---|---|---|
| fx-dependent | wrong (partial) | correct (complete) | correct (complete) |
| fx-compare | wrong (complete) | correct (partial) | correct (partial) |
| fx-improve | correct (complete) | correct (complete) | correct (complete) |
| fx-conflict | correct (complete) | correct (complete) | correct (complete) |
| fx-scoped | correct (partial) | correct (partial) | correct (partial) |

## B. Real corpus

Extractor: llm (first 6 passages per paper). Index 37.0 s, extraction 557.3 s. Facts: {'relation': 10, 'alias': 6, 'experiment': 2, 'claim': 30, 'entity': 80, 'limitation': 10, 'future_work': 5}. Graph: {'nodes': {'Entity': 90, 'Paper': 5, 'Experiment': 2}, 'relationships': {'ALIAS_OF': 6, 'MENTIONED_IN': 94, 'USES': 3, 'EVALUATED_ON': 3, 'HAS_RESULT': 2, 'REPORTED_IN': 2, 'VARIANT_OF': 2, 'EXTENDS': 1, 'PROPOSES': 1}}.

| Configuration | Two-part: parts' evidence found | Two-part: both parts | Dependent: bridge found | Dependent: final evidence | Findings' citations pass | Mean s | P95 s |
|---|---|---|---|---|---|---|---|
| plain hybrid | 10/20 | 1/10 | 0/2 | 2/2 | no findings | 1.11 | 2.7 |
| hybrid + multi-hop | 14/20 | 5/10 | 0/2 | 1/2 | no findings | 5.05 | 7.03 |
| hybrid + multi-hop + graph | 13/20 | 5/10 | 1/2 | 2/2 | 1/1 | 6.74 | 8.7 |

Regression check (68 main questions): research-mode plain hybrid returned the identical chunks as the pipeline for 68/68 questions; Recall@3 0.74 vs 0.74 (pipeline; README: 0.74).

## Not measured

- Faithfulness of free text: there is no grounding / NLI model in this repository. Findings are checked by source, quote, number and entity checks only; sentences without a number or entity are labelled 'not verified'.
- Entity / relation F1 and comparison / contradiction accuracy on real papers: no labels exist for them; only the fixture labels above.
- Neo4j: the adapter is tested with a fake driver (fixed, parameterized Cypher); no Neo4j server was run here.
