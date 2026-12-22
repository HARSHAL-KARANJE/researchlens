# Corrective retrieval: search once; if the best result looks weak, rewrite the
# question and search again (multi-query, then HyDE), within a fixed retry budget.
#
# Why not always rewrite? evaluation/results.md shows rewriting on every question
# added about 4 s each and changed results by at most one question. Here the extra
# LLM calls are only paid when the first search looks weak.
#
# Safety: every attempt is reranked against the user's ORIGINAL question (the rewrites
# only decide which candidates get reranked), so scores from different attempts are
# comparable, and a rewrite or an invented HyDE passage cannot make an unanswerable
# question look answerable: a chunk must still reach min_rerank against the original
# question to be used.
#
# The chunks of all attempts are pooled and the best k kept, so the result is never
# worse than the first search alone.

from config.settings import CORRECTIVE_MAX_RETRIES, CORRECTIVE_WEAK_BELOW
from src.retrieval.query_rewriter import hyde, multi_query
from src.retrieval.retriever import Retriever

WEAK_BELOW = CORRECTIVE_WEAK_BELOW
MAX_RETRIES = CORRECTIVE_MAX_RETRIES


# Highest reranker score among the chunks (0 if there are none)
def best_score(chunks: list[dict]) -> float:
    return max((c["rerank"] for c in chunks), default=0.0)


# The k best chunks of several attempts, each chunk (same page, same text) once
def pool(attempts: list[list[dict]], k: int) -> list[dict]:
    best = {}
    for chunks in attempts:
        for chunk in chunks:
            key = (chunk["source"], chunk["page"], chunk["text"])
            if key not in best or chunk["rerank"] > best[key]["rerank"]:
                best[key] = chunk
    return sorted(best.values(), key=lambda c: c["rerank"], reverse=True)[:k]


# Returns (chunks to use, trace). The trace lists every step that ran, its best score
# and its LLM calls, so the caller can see (and count) what the agent did.
def corrective_retrieve(
    retriever: Retriever,
    question: str,
    k: int,
    min_score: float,
    min_rerank: float,
    sources: set[str] | None = None,
    weak_below: float | None = None,
    max_retries: int | None = None,
) -> tuple[list[dict], list[dict]]:
    # Read at call time, so a changed setting takes effect without re-importing
    weak_below = WEAK_BELOW if weak_below is None else weak_below
    max_retries = MAX_RETRIES if max_retries is None else max_retries
    if retriever.reranker is None:
        raise ValueError("Corrective retrieval needs the reranker (its score says 'weak')")

    # min_rerank=0 keeps weak chunks too, because their scores decide whether to
    # retry; the real cut-off is applied once, at the end
    def search(queries=None, passages=None) -> list[dict]:
        return retriever.retrieve(question, k, min_score, 0.0, queries, passages, sources)

    attempts = [search()]
    trace = [{"step": "retrieve", "best_score": round(best_score(attempts[0]), 3), "llm_calls": 0}]

    # Rewrites, cheapest first; each costs one LLM call
    rewrites = (
        ("multi-query", lambda: {"queries": multi_query(question)}),
        ("hyde", lambda: {"passages": [hyde(question)]}),
    )
    for step, make in rewrites[:max_retries]:
        if best_score(pool(attempts, k)) >= weak_below:
            break
        try:
            extra = make()
        except RuntimeError:
            # LLM unavailable: keep what we have, don't try further rewrites
            trace.append({"step": step, "error": "LLM unavailable", "llm_calls": 1})
            break
        # An empty rewrite would only repeat the first search
        if not any(v and any(s.strip() for s in v) for v in extra.values()):
            trace.append({"step": step, "skipped": "empty rewrite", "llm_calls": 1})
            continue
        attempts.append(search(**extra))
        trace.append({"step": step, "best_score": round(best_score(attempts[-1]), 3), "llm_calls": 1})

    # The real cut-off, against the original question
    kept = [c for c in pool(attempts, k) if c["rerank"] >= min_rerank]
    return kept, trace
