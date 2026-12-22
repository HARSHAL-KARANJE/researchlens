# Routing evaluation

Run on 2026-12-22. 53 answerable questions over 5 papers, default pipeline, k = 3, cut-off RERANK_MIN = 0.12. Differences of 1-2 questions are noise.

Thresholds here are judged on ALL questions (no held-out split): see evaluate_phase3.py part C
for validation/held-out tuning.

## 1. Thresholds

Routed = the router picked one paper. Wrong = it picked a paper other than the question's own.

| Min similarity | Margin | Routed | Wrong routes | Not routed (search all) |
|---|---|---|---|---|
| 0.35 | 0.0 | 53/53 | 16 | 0 |
| 0.35 | 0.03 | 19/53 | 2 | 34 |
| 0.35 | 0.06 | 4/53 | 1 | 49 |
| 0.45 | 0.0 | 53/53 | 16 | 0 |
| 0.45 (default) | 0.03 | 19/53 | 2 | 34 |
| 0.45 | 0.06 | 4/53 | 1 | 49 |
| 0.55 | 0.0 | 45/53 | 11 | 8 |
| 0.55 | 0.03 | 18/53 | 2 | 35 |
| 0.55 | 0.06 | 4/53 | 1 | 49 |

## 2. Retrieval (default thresholds: similarity 0.45, margin 0.03)

| Search | Recall@3 | MRR |
|---|---|---|
| All papers | 0.74 | 0.601 |
| Routed (+ fallback to all) | 0.74 | 0.597 |

19/53 questions were routed; 1 of those found nothing in the routed paper and fell back to searching everything.
