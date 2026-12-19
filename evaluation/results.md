# Retrieval evaluation

Run on 2026-12-19. Corpus: 5 arXiv papers (attention.pdf, bert.pdf, dpr.pdf, rag.pdf, sbert.pdf), 273 chunks.
27 answerable questions (15 exact-term, 12 paraphrased), 10 unanswerable. Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`.

A result counts as correct if it comes from a page containing the question's evidence phrase.

## 1. Ranking quality

| Method | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | ms / query |
|---|---|---|---|---|---|---|
| Vector only | 0.33 | 0.59 | 0.63 | 0.472 | 0.297 | 23 |
| BM25 only | 0.37 | 0.52 | 0.70 | 0.500 | 0.303 | 1 |
| Hybrid (BM25 + vector, RRF) | 0.26 | 0.67 | 0.81 | 0.458 | 0.324 | 21 |
| Hybrid + reranker | 0.37 | 0.63 | 0.67 | 0.533 | 0.353 | 1306 |

## 2. Recall@3 by question type

| Method | exact | semantic |
|---|---|---|
| Vector only | 0.47 | 0.75 |
| BM25 only | 0.60 | 0.42 |
| Hybrid (BM25 + vector, RRF) | 0.60 | 0.75 |
| Hybrid + reranker | 0.53 | 0.75 |

## 3. Telling answerable from unanswerable questions

AUROC: 1.0 = the top score always separates them, 0.5 = no better than chance.

| Signal | AUROC | Best threshold | Balanced accuracy at that threshold |
|---|---|---|---|
| Vector similarity | 0.993 | 0.660 | 0.98 |
| BM25 score | 0.856 | 11.039 | 0.80 |
| Reranker score | 0.956 | 0.058 | 0.95 |

## 4. The pipeline's answer / refuse rules

| Rule | Answerable questions answered | Unanswerable questions refused |
|---|---|---|
| Vector, cut-off 0.55 | 100% | 60% |
| Hybrid, cut-off 0.55 | 100% | 60% |
| Hybrid + reranker, cut-off 0.05 | 100% | 90% |

Caveat: one small question set, and the reranker threshold was chosen by looking at it,
so these numbers are optimistic. Add questions before trusting small differences.
