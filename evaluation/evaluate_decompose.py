# Query decomposition, ON versus OFF, on questions that ask for two things.
#
# Run from the project root (needs Ollama for prompts not cached yet):
#   python -X utf8 evaluation/evaluate_decompose.py
# Writes evaluation/decompose_results.md. LLM replies are cached in evaluation/llm_cache.json.
#
# Retrieval (10 two-part questions, evaluation/questions_multi.json):
#   Part recall:       share of all parts whose evidence page is in the context
#   All parts:         questions where EVERY part's evidence is in the context
#   Partial:           questions where some but not all parts are covered
# Answers (the full pipeline with the LLM, same 10 questions):
#   Both facts:        the answer contains the key fact of every part
#   One fact:          only some parts answered
# Safety on the main set (53 single-part answerable questions):
#   False splits:      single-part questions the splitter split anyway
#   Recall@3 change:   does decomposition hurt ordinary questions?
# 10 questions is a very small sample: one question is 10 percentage points.

import json
from datetime import date

from common import (  # noqa: E402
    ROOT, CachedLLM, build_pipeline, first_hit, main_questions, percentile, timed_retrieve,
)
from evaluation.evaluate import find_gold, load_pages  # noqa: E402
from evaluation.evaluate_answers import is_correct  # noqa: E402
from src.agent.decompose import split_question  # noqa: E402

MULTI = ROOT / "evaluation/questions_multi.json"
RESULTS = ROOT / "evaluation/decompose_results.md"
K = 3


def main():
    multi = json.loads(MULTI.read_text(encoding="utf-8"))
    pseudo = [{"id": f"{q['id']}/{i}", "type": "part", "file": p["file"], "evidence": p["evidence"]}
              for q in multi for i, p in enumerate(q["parts"])]
    gold, problems = find_gold(pseudo, load_pages())
    if problems:
        raise SystemExit("Fix questions_multi.json:\n  " + "\n  ".join(problems))
    singles, single_gold = main_questions()
    singles = [q for q in singles if q["type"] != "unanswerable"]

    pipeline = build_pipeline()
    pipeline.retriever.retrieve("warm up", 3)

    retrieval, answers, splits = {}, {}, {}
    with CachedLLM() as cache:
        for on in (False, True):
            pipeline.decompose = on
            retrieval[on], answers[on] = {}, {}
            for q in multi:
                result, ms, calls = timed_retrieve(pipeline, cache, q["question"], K)
                pages = {(c["source"], c["page"]) for c in result["chunks"]}
                covered = [bool(pages & gold[f"{q['id']}/{i}"]) for i in range(len(q["parts"]))]
                retrieval[on][q["id"]] = {"covered": covered, "ms": ms, "calls": calls,
                                         "chunks": len(result["chunks"]), "trace": result["trace"]}
                if on:
                    splits[q["id"]] = result["trace"][0].get("parts", [q["question"]])
            # Answers with the real LLM (one call per question)
            import src.pipeline.rag_pipeline as rp
            real_generate = rp.generate
            rp.generate = cache.generate          # cache answers too, so reruns repeat
            try:
                for q in multi:
                    result = pipeline.ask(q["question"])
                    facts = [is_correct(result["answer"], p["answer"]) for p in q["parts"]]
                    answers[on][q["id"]] = {"facts": facts, "answer": result["answer"]}
            finally:
                rp.generate = real_generate
            print(f"  decomposition {'on' if on else 'off'}: done")

        # False splits and Recall@3 on ordinary questions
        false_splits = []
        for q in singles:
            parts, _ = split_question(q["question"])
            if len(parts) > 1:
                false_splits.append((q["question"], parts))
        single_recall = {}
        for on in (False, True):
            pipeline.decompose = on
            hits = 0
            for q in singles:
                result, _, _ = timed_retrieve(pipeline, cache, q["question"], K)
                rank = first_hit(result["chunks"], single_gold[q["id"]])
                hits += rank is not None and rank <= 3
            single_recall[on] = hits / len(singles)

    def summary(on):
        r = retrieval[on]
        parts = [c for q in multi for c in r[q["id"]]["covered"]]
        ms = [r[q["id"]]["ms"] for q in multi]
        facts = [answers[on][q["id"]]["facts"] for q in multi]
        return {
            "Part recall": sum(parts) / len(parts),
            "All parts": sum(all(r[q["id"]]["covered"]) for q in multi) / len(multi),
            "Partial": sum(any(r[q["id"]]["covered"]) and not all(r[q["id"]]["covered"]) for q in multi) / len(multi),
            "Answer: both facts": sum(all(f) for f in facts) / len(multi),
            "Answer: one fact": sum(any(f) and not all(f) for f in facts) / len(multi),
            "Chunks / q": sum(r[q["id"]]["chunks"] for q in multi) / len(multi),
            "LLM calls / q (retrieval)": sum(r[q["id"]]["calls"] for q in multi) / len(multi),
            "Mean ms": sum(ms) / len(ms),
            "P95 ms": percentile(ms, 0.95),
        }

    off, on = summary(False), summary(True)
    fmt = lambda k, v: f"{v:.0f}" if "ms" in k else f"{v:.2f}" if "/ q" in k else f"{v:.0%}"  # noqa: E731
    lines = [
        "# Query decomposition evaluation",
        "",
        f"Run on {date.today()}. {len(multi)} two-part questions (7 across two papers, 3 within one), default "
        "pipeline, k = 3; decomposed: up to 2 chunks per part, at most 4 in total.",
        "Sample size: 10 questions, so one question = 10 percentage points. Treat this as a smoke test, not a benchmark.",
        "",
        "| Decomposition | " + " | ".join(off) + " |",
        "|---|" + "---|" * len(off),
        "| off | " + " | ".join(fmt(k, v) for k, v in off.items()) + " |",
        "| on | " + " | ".join(fmt(k, v) for k, v in on.items()) + " |",
        "",
        f"Ordinary single-part questions ({len(singles)}): Recall@3 {single_recall[False]:.2f} off, "
        f"{single_recall[True]:.2f} on. False splits: {len(false_splits)}.",
    ]
    lines += [f"- {q!r} -> {p}" for q, p in false_splits]
    lines += ["", "## Splits", "", "| Question | Parts |", "|---|---|"]
    lines += [f"| {q['question']} | {' / '.join(splits[q['id']])} |" for q in multi]
    lines += ["", "## Answers", "", "| Question | Off: facts | On: facts |", "|---|---|---|"]
    lines += [f"| {q['id']} | {sum(answers[False][q['id']]['facts'])}/2 | {sum(answers[True][q['id']]['facts'])}/2 |"
              for q in multi]
    lines.append("")
    RESULTS.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
