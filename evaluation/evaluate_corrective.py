# Corrective retrieval, ON versus OFF, with the real pipeline code path.
#
# Run from the project root:
#   python -X utf8 evaluation/evaluate_corrective.py
# Writes evaluation/corrective_results.md
#
# Rewrites come from evaluation/rewrite_cache.json (the multi-query and HyDE rewrites the
# Phase 2 evaluation made with the same model), so no new LLM calls are needed and the
# numbers are reproducible; their recorded LLM time is added to the latency.
# The retry-threshold study (validation vs held-out) is in evaluate_phase3.py, part B.

from datetime import date

from common import (  # noqa: E402
    ROOT, CachedLLM, build_pipeline, first_hit, main_questions, percentile, timed_retrieve,
)
import src.agent.corrective as corr  # noqa: E402

RESULTS = ROOT / "evaluation/corrective_results.md"
K = 3


def main():
    questions, gold = main_questions()
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    unanswerable = [q for q in questions if q["type"] == "unanswerable"]
    pipeline = build_pipeline()
    pipeline.retriever.retrieve("warm up", 3)

    runs = {}
    with CachedLLM() as cache:
        for on in (False, True):
            pipeline.corrective = on
            runs[on] = {}
            for q in questions:
                result, ms, calls = timed_retrieve(pipeline, cache, q["question"], K)
                retries = [s for s in result["trace"] if s["step"] in ("multi-query", "hyde")]
                runs[on][q["id"]] = (result["chunks"], ms, calls, retries)

    def metrics(on):
        r = runs[on]
        ranks = [first_hit(r[q["id"]][0], gold[q["id"]]) for q in answerable]
        ms = [r[q["id"]][1] for q in questions]
        return {
            "Recall@3": sum(x is not None and x <= 3 for x in ranks) / len(answerable),
            "MRR": sum(1 / x for x in ranks if x) / len(answerable),
            "Answered": sum(bool(r[q["id"]][0]) for q in answerable) / len(answerable),
            "Refused": sum(not r[q["id"]][0] for q in unanswerable) / len(unanswerable),
            "Retried questions": sum(bool(r[q["id"]][3]) for q in questions),
            "LLM calls / q": sum(r[q["id"]][2] for q in questions) / len(questions),
            "Mean ms": sum(ms) / len(ms),
            "P95 ms": percentile(ms, 0.95),
        }

    off, on = metrics(False), metrics(True)
    recovered, lost, wrong, retried = [], [], [], []
    for q in questions:
        before, after = runs[False][q["id"]][0], runs[True][q["id"]][0]
        if runs[True][q["id"]][3]:
            retried.append(q["id"])
        if q["type"] == "unanswerable":
            if after and not before:
                wrong.append(q["id"])
            continue
        hit_b = (first_hit(before, gold[q["id"]]) or 9) <= 3
        hit_a = (first_hit(after, gold[q["id"]]) or 9) <= 3
        if hit_a and not hit_b:
            recovered.append(q["id"])
        if hit_b and not hit_a:
            lost.append(q["id"])

    retried_answerable = [x for x in retried if x not in {q["id"] for q in unanswerable}]
    lines = [
        "# Corrective retrieval evaluation",
        "",
        f"Run on {date.today()}. {len(answerable)} answerable + {len(unanswerable)} unanswerable questions, default "
        f"pipeline, k = {K}, cut-off {0.12}, retry when the best reranker score is below {corr.WEAK_BELOW} "
        f"(at most {corr.MAX_RETRIES} retries: multi-query, then HyDE).",
        "",
        "| Corrective | " + " | ".join(off) + " |",
        "|---|" + "---|" * len(off),
        "| off | " + " | ".join(f"{v:.0f}" if "ms" in k or k == "Retried questions" else f"{v:.2f}"
                                if k in ("Recall@3", "MRR", "LLM calls / q") else f"{v:.0%}" for k, v in off.items()) + " |",
        "| on | " + " | ".join(f"{v:.0f}" if "ms" in k or k == "Retried questions" else f"{v:.2f}"
                               if k in ("Recall@3", "MRR", "LLM calls / q") else f"{v:.0%}" for k, v in on.items()) + " |",
        "",
        f"- Retried: {len(retried)} questions ({len(retried_answerable)} answerable, "
        f"{len(retried) - len(retried_answerable)} unanswerable)",
        f"- Successful recoveries (answerable, evidence now in the top 3, not before): {len(recovered)} {recovered}",
        f"- Recovery rate among retried answerable questions: "
        f"{len(recovered) / len(retried_answerable):.0%}" if retried_answerable else "- No answerable question was retried",
        f"- Lost (evidence in the top 3 before, not after): {len(lost)} {lost}",
        f"- Incorrect recoveries (unanswerable that now gets context): {len(wrong)} {wrong}",
        "",
        "The final evidence is always judged against the original question (every attempt is reranked",
        "against it), so a rewrite can widen the search but cannot lower the bar.",
        "",
    ]
    RESULTS.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
