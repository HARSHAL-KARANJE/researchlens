# Phase 3 evaluation: retrieval stage

Run on 2026-12-22. Corpus: 5 arXiv papers (data/raw/eval). 68 questions (53 answerable, 15 unanswerable). Default pipeline (hybrid + reranker + parent-child + sections), k = 3.
Validation half: 35 questions; held-out half: 33 (alternating within each type).

Recall@3 / MRR: rank of the first chunk from an evidence page in the final context.
Evidence in context: the evidence page is anywhere in the context (decomposition may send up to 4 chunks).
Answered / refused: the context is non-empty / empty after the refusal cut-off (the LLM is not run here;
evaluate_answers.py measures the final answers). Latency: retrieval stage including rewrite/split LLM calls.
LLM time of cached calls is the time recorded when they were first made.

## A. Ablation (all 68 questions)

| Configuration | Recall@3 | MRR | Evidence in context | Answerable answered | Unanswerable refused | Refusal accuracy | LLM calls / q | Retries | Mean ms | P95 ms | Chunks / q |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Phase 2 baseline (cut-off 0.05, as in old results.md) | 0.75 | 0.61 | 0.75 | 94% | 80% | 91% | 0.00 | 0 | 631 | 850 | 2.22 |
| Phase 2 baseline (all Phase 3 off) | 0.74 | 0.60 | 0.74 | 94% | 87% | 93% | 0.00 | 0 | 614 | 835 | 2.10 |
| + corrective retrieval | 0.74 | 0.60 | 0.74 | 94% | 87% | 93% | 0.56 | 38 | 3355 | 10890 | 2.10 |
| + query decomposition | 0.74 | 0.60 | 0.74 | 96% | 87% | 94% | 0.12 | 0 | 1053 | 4196 | 2.13 |
| + routing | 0.74 | 0.60 | 0.74 | 94% | 87% | 93% | 0.00 | 0 | 606 | 856 | 2.09 |
| + corrective + decomposition + routing | 0.74 | 0.60 | 0.74 | 96% | 87% | 94% | 0.82 | 48 | 4765 | 20494 | 2.12 |

Held-out half only:

| Configuration | Recall@3 | MRR | Evidence in context | Answerable answered | Unanswerable refused | Refusal accuracy | LLM calls / q | Retries | Mean ms | P95 ms | Chunks / q |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Phase 2 baseline (cut-off 0.05, as in old results.md) | 0.81 | 0.63 | 0.81 | 88% | 71% | 85% | 0.00 | 0 | 653 | 864 | 2.09 |
| Phase 2 baseline (all Phase 3 off) | 0.81 | 0.63 | 0.81 | 88% | 86% | 88% | 0.00 | 0 | 632 | 836 | 1.94 |
| + corrective retrieval | 0.81 | 0.63 | 0.81 | 88% | 86% | 88% | 0.67 | 22 | 3951 | 11111 | 1.94 |
| + query decomposition | 0.81 | 0.63 | 0.81 | 92% | 86% | 91% | 0.15 | 0 | 1227 | 5122 | 2.00 |
| + routing | 0.81 | 0.63 | 0.81 | 88% | 86% | 88% | 0.00 | 0 | 611 | 798 | 1.94 |
| + corrective + decomposition + routing | 0.81 | 0.63 | 0.81 | 92% | 86% | 91% | 0.94 | 26 | 5746 | 21501 | 2.00 |

Change against the Phase 2 baseline (all 68): recovered = answerable now found in the top 3 but not before;
lost = found before but not now; wrongly answered = unanswerable that the baseline refused but now gets context.

| Configuration | Recovered | Lost | Wrongly answered |
|---|---|---|---|
| + corrective retrieval | 0 | 0 | 0 |
| + query decomposition | 0 | 0 | 0 |
| + routing | 0 | 0 | 0 |
| + corrective + decomposition + routing | 0 | 0 | 0 |

## B. Corrective retrieval: retry threshold

Simulated from recorded attempts (original, multi-query, HyDE; the same pooling and cut-off code as
src/agent/corrective.py). Tuned on validation by (Recall@3 + refused) / 2, ties by fewer LLM calls.

| Retry when best score below | Half | Recall@3 | Answered | Refused | Recovered | Lost | Wrongly answered | LLM calls / q |
|---|---|---|---|---|---|---|---|---|
| never (off) | validation | 0.67 | 100% | 88% | 0 | 0 | 0 | 0.00 |
| never (off) | held-out | 0.81 | 88% | 86% | 0 | 0 | 0 | 0.00 |
| 0.15 (best on validation) | validation | 0.67 | 100% | 88% | 0 | 0 | 0 | 0.40 |
| 0.15 (best on validation) | held-out | 0.81 | 88% | 86% | 0 | 0 | 0 | 0.55 |
| 0.3 (default) | validation | 0.67 | 100% | 88% | 0 | 0 | 0 | 0.46 |
| 0.3 (default) | held-out | 0.81 | 88% | 86% | 0 | 0 | 0 | 0.67 |
| 0.5 | validation | 0.67 | 100% | 88% | 0 | 0 | 0 | 0.63 |
| 0.5 | held-out | 0.81 | 88% | 86% | 0 | 0 | 0 | 0.67 |
| 0.7 | validation | 0.67 | 100% | 88% | 0 | 0 | 0 | 0.69 |
| 0.7 | held-out | 0.81 | 88% | 86% | 0 | 0 | 0 | 0.73 |

Mean LLM time per retry: multi-query 3858 ms, HyDE 4527 ms (llama3.2:3b, CPU).

## C. Routing thresholds

Routed = the router picked one paper (only that paper is searched; if nothing passes the cut-off there,
every paper is searched again = fallback). Wrong routes = answerable questions routed to a paper other
than their own. Tuned on validation by Recall@3, then fewer wrong routes, then fewer documents searched.

| Min similarity | Margin | Half | Routed | Wrong routes | Fallbacks | Recall@3 | MRR | Docs searched / q |
|---|---|---|---|---|---|---|---|---|
| no routing | - | validation | 0 | 0 | 0 | 0.67 | 0.568 | 5.00 |
| no routing | - | held-out | 0 | 0 | 0 | 0.81 | 0.635 | 5.00 |
| 0.35 | 0.0 | validation | 35 | 10 | 14 | 0.63 | 0.531 | 3.00 |
| 0.35 | 0.0 | held-out | 33 | 6 | 15 | 0.77 | 0.615 | 3.27 |
| 0.35 | 0.03 | validation | 12 | 2 | 2 | 0.67 | 0.568 | 3.91 |
| 0.35 | 0.03 | held-out | 10 | 0 | 2 | 0.81 | 0.628 | 4.09 |
| 0.35 | 0.06 | validation | 4 | 1 | 1 | 0.67 | 0.568 | 4.69 |
| 0.35 | 0.06 | held-out | 0 | 0 | 0 | 0.81 | 0.635 | 5.00 |
| 0.35 | 0.1 | validation | 0 | 0 | 0 | 0.67 | 0.568 | 5.00 |
| 0.35 | 0.1 | held-out | 0 | 0 | 0 | 0.81 | 0.635 | 5.00 |
| 0.45 | 0.0 | validation | 31 | 10 | 10 | 0.63 | 0.531 | 2.89 |
| 0.45 | 0.0 | held-out | 30 | 6 | 12 | 0.77 | 0.615 | 3.18 |
| 0.45 (default) | 0.03 | validation | 12 | 2 | 2 | 0.67 | 0.568 | 3.91 |
| 0.45 (default) | 0.03 | held-out | 9 | 0 | 1 | 0.81 | 0.628 | 4.06 |
| 0.45 | 0.06 | validation | 4 | 1 | 1 | 0.67 | 0.568 | 4.69 |
| 0.45 | 0.06 | held-out | 0 | 0 | 0 | 0.81 | 0.635 | 5.00 |
| 0.45 | 0.1 | validation | 0 | 0 | 0 | 0.67 | 0.568 | 5.00 |
| 0.45 | 0.1 | held-out | 0 | 0 | 0 | 0.81 | 0.635 | 5.00 |
| 0.55 | 0.0 | validation | 25 | 8 | 7 | 0.67 | 0.568 | 3.14 |
| 0.55 | 0.0 | held-out | 24 | 3 | 8 | 0.77 | 0.615 | 3.30 |
| 0.55 | 0.03 | validation | 10 | 2 | 1 | 0.67 | 0.568 | 4.00 |
| 0.55 | 0.03 | held-out | 9 | 0 | 1 | 0.81 | 0.628 | 4.06 |
| 0.55 | 0.06 | validation | 4 | 1 | 1 | 0.67 | 0.568 | 4.69 |
| 0.55 | 0.06 | held-out | 0 | 0 | 0 | 0.81 | 0.635 | 5.00 |
| 0.55 | 0.1 | validation | 0 | 0 | 0 | 0.67 | 0.568 | 5.00 |
| 0.55 | 0.1 | held-out | 0 | 0 | 0 | 0.81 | 0.635 | 5.00 |
| 0.65 | 0.0 | validation | 11 | 3 | 3 | 0.67 | 0.568 | 4.17 |
| 0.65 | 0.0 | held-out | 12 | 1 | 3 | 0.81 | 0.635 | 4.00 |
| 0.65 (best on validation) | 0.03 | validation | 5 | 0 | 0 | 0.67 | 0.568 | 4.43 |
| 0.65 (best on validation) | 0.03 | held-out | 5 | 0 | 0 | 0.81 | 0.628 | 4.39 |
| 0.65 | 0.06 | validation | 3 | 0 | 0 | 0.67 | 0.568 | 4.66 |
| 0.65 | 0.06 | held-out | 0 | 0 | 0 | 0.81 | 0.635 | 5.00 |
| 0.65 | 0.1 | validation | 0 | 0 | 0 | 0.67 | 0.568 | 5.00 |
| 0.65 | 0.1 | held-out | 0 | 0 | 0 | 0.81 | 0.635 | 5.00 |

Routing accuracy on all 53 answerable questions (label = the question's paper):

| Min similarity | Margin | Routed | Correct routes | Wrong routes | Accuracy when routed |
|---|---|---|---|---|---|
| 0.35 | 0.0 | 53 | 37 | 16 | 70% |
| 0.35 | 0.03 | 19 | 17 | 2 | 89% |
| 0.35 | 0.06 | 4 | 3 | 1 | 75% |
| 0.35 | 0.1 | 0 | 0 | 0 | 0% |
| 0.45 | 0.0 | 53 | 37 | 16 | 70% |
| 0.45 | 0.03 | 19 | 17 | 2 | 89% |
| 0.45 | 0.06 | 4 | 3 | 1 | 75% |
| 0.45 | 0.1 | 0 | 0 | 0 | 0% |
| 0.55 | 0.0 | 45 | 34 | 11 | 76% |
| 0.55 | 0.03 | 18 | 16 | 2 | 89% |
| 0.55 | 0.06 | 4 | 3 | 1 | 75% |
| 0.55 | 0.1 | 0 | 0 | 0 | 0% |
| 0.65 | 0.0 | 22 | 18 | 4 | 82% |
| 0.65 | 0.03 | 10 | 10 | 0 | 100% |
| 0.65 | 0.06 | 3 | 3 | 0 | 100% |
| 0.65 | 0.1 | 0 | 0 | 0 | 0% |

Caveats: 68 questions (34 per half); one question is about 2% of a column, so differences of
1-2 questions are noise and nothing here is statistically significant. Rewrites and splits come
from a small local model (cached). The corpus has 5 clearly distinct papers, which makes routing
easier than in a real library.
