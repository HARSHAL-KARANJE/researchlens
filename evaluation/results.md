# Retrieval evaluation

Run on 2026-12-21. Corpus: 5 arXiv papers (attention.pdf, bert.pdf, dpr.pdf, rag.pdf, sbert.pdf).
Fixed index: 273 chunks of 200 words. Parent-child index: 543 children of 100 words searched, 140 parents of 400 words returned.
68 questions: 53 answerable (30 exact-term, 23 paraphrased), 15 unanswerable. Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`.

A result counts as correct if it comes from a page containing the question's evidence phrase.

## 1. Ranking quality

Search ms = retrieval only. Rewrite ms = the extra LLM call (local llama3.2:3b).
Words to LLM = text in the top 3 results, what the model would read.

| Method | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | Search ms | Rewrite ms | Words to LLM |
|---|---|---|---|---|---|---|---|---|
| Vector only | 0.34 | 0.57 | 0.60 | 0.464 | 0.287 | 22 | 0 | 541 |
| BM25 only | 0.45 | 0.60 | 0.75 | 0.567 | 0.341 | 1 | 0 | 568 |
| Hybrid (BM25 + vector, RRF) | 0.34 | 0.72 | 0.81 | 0.524 | 0.345 | 20 | 0 | 565 |
| Hybrid + reranker | 0.45 | 0.70 | 0.75 | 0.594 | 0.377 | 1411 | 0 | 558 |
| Hybrid + reranker + multi-query | 0.45 | 0.70 | 0.77 | 0.602 | 0.383 | 1327 | 3871 | 562 |
| Hybrid + reranker + HyDE | 0.47 | 0.72 | 0.77 | 0.613 | 0.384 | 1155 | 4492 | 557 |
| Parent-child + hybrid + reranker | 0.43 | 0.77 | 0.85 | 0.614 | 0.476 | 606 | 0 | 1054 |
| Parent-child + reranker + multi-query | 0.42 | 0.77 | 0.85 | 0.605 | 0.474 | 624 | 3871 | 1055 |
| Parent-child + reranker + HyDE | 0.45 | 0.77 | 0.85 | 0.626 | 0.473 | 712 | 4492 | 1044 |

## 2. Recall@3 by question type

| Method | exact | semantic |
|---|---|---|
| Vector only | 0.43 | 0.74 |
| BM25 only | 0.70 | 0.48 |
| Hybrid (BM25 + vector, RRF) | 0.70 | 0.74 |
| Hybrid + reranker | 0.67 | 0.74 |
| Hybrid + reranker + multi-query | 0.67 | 0.74 |
| Hybrid + reranker + HyDE | 0.70 | 0.74 |
| Parent-child + hybrid + reranker | 0.80 | 0.74 |
| Parent-child + reranker + multi-query | 0.73 | 0.83 |
| Parent-child + reranker + HyDE | 0.77 | 0.78 |

## 3. Telling answerable from unanswerable questions

AUROC: 1.0 = the top score always separates them, 0.5 = no better than chance.
The last columns apply the pipeline's own cut-off (MIN_SCORE = 0.55 without reranker, RERANK_MIN = 0.05 with it).

| Signal | AUROC | Best threshold | Balanced accuracy | Pipeline cut-off | Answerable answered | Unanswerable refused |
|---|---|---|---|---|---|---|
| Vector similarity (cut-off rule: MIN_SCORE) | 0.955 | 0.663 | 0.93 | 0.55 | 100% | 53% |
| BM25 score | 0.913 | 7.984 | 0.85 | - | - | - |
| Reranker: Hybrid + reranker | 0.957 | 0.013 | 0.92 | 0.05 | 94% | 87% |
| Reranker: Hybrid + reranker + multi-query | 0.957 | 0.013 | 0.92 | 0.05 | 92% | 87% |
| Reranker: Hybrid + reranker + HyDE | 0.957 | 0.013 | 0.92 | 0.05 | 94% | 87% |
| Reranker: Parent-child + hybrid + reranker | 0.966 | 0.144 | 0.91 | 0.05 | 94% | 80% |
| Reranker: Parent-child + reranker + multi-query | 0.966 | 0.144 | 0.91 | 0.05 | 94% | 80% |
| Reranker: Parent-child + reranker + HyDE | 0.966 | 0.144 | 0.91 | 0.05 | 94% | 80% |

Caveats: one small question set; the reranker threshold was chosen on an earlier version of
it; rewrites come from a small local model and are cached from one run. Parent-child returns
bigger results, so compare 'Words to LLM' as well as recall. Differences of 1-2 questions
(about 2% each) are noise.
