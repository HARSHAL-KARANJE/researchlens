# Corrective retrieval evaluation

Run on 2026-12-22. 53 answerable + 15 unanswerable questions, default pipeline, k = 3, cut-off 0.12, retry when the best reranker score is below 0.3 (at most 2 retries: multi-query, then HyDE).

| Corrective | Recall@3 | MRR | Answered | Refused | Retried questions | LLM calls / q | Mean ms | P95 ms |
|---|---|---|---|---|---|---|---|---|
| off | 0.74 | 0.60 | 94% | 87% | 0 | 0.00 | 635 | 863 |
| on | 0.74 | 0.60 | 94% | 87% | 19 | 0.56 | 3423 | 11208 |

- Retried: 19 questions (6 answerable, 13 unanswerable)
- Successful recoveries (answerable, evidence now in the top 3, not before): 0 []
- Recovery rate among retried answerable questions: 0%
- Lost (evidence in the top 3 before, not after): 0 []
- Incorrect recoveries (unanswerable that now gets context): 0 []

The final evidence is always judged against the original question (every attempt is reranked
against it), so a rewrite can widen the search but cannot lower the bar.
