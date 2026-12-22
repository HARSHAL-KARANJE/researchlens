# Conversation memory: follow-up questions with and without the standalone rewrite.
#
# Run from the project root (needs Ollama for prompts not cached yet):
#   python -X utf8 evaluation/evaluate_memory.py
# Writes evaluation/memory_results.md. LLM replies are cached in evaluation/llm_cache.json.
#
# Data: evaluation/questions_followup.json: 9 follow-ups (8 after one turn, 1 after two
# turns) and 3 standalone controls (short questions that must NOT change meaning).
#   Resolution rate:    the rewrite names what the follow-up referred to ("entity")
#   Recall@3:           evidence page in the top 3, searching as typed vs with memory
#   Preserved:          standalone controls whose rewrite keeps their wording
#   Unnecessary rewrite: standalone controls the rewriter changed
# Session isolation, deletion, limits and restart behaviour are covered by tests/.
# A sample this small (9 + 3) only shows whether the mechanism works, not how well in general.

import json
import re
from datetime import date

from common import ROOT, CachedLLM, build_pipeline, first_hit, percentile, timed_retrieve  # noqa: E402
from evaluation.evaluate import find_gold, load_pages  # noqa: E402

CASES = ROOT / "evaluation/questions_followup.json"
RESULTS = ROOT / "evaluation/memory_results.md"
K = 3


def words(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def main():
    data = json.loads(CASES.read_text(encoding="utf-8"))
    followups, controls = data["followups"], data["standalone"]
    gold, problems = find_gold([dict(c, type="followup") for c in followups], load_pages())
    if problems:
        raise SystemExit("Fix questions_followup.json:\n  " + "\n  ".join(problems))

    pipeline = build_pipeline()
    pipeline.retriever.retrieve("warm up", 3)

    rows = []
    with CachedLLM() as cache:
        for case in followups:
            history = [tuple(turn) for turn in case["history"]]
            typed, typed_ms, _ = timed_retrieve(pipeline, cache, case["question"], K)
            memory, memory_ms, calls = timed_retrieve(pipeline, cache, case["question"], K, history=history)
            rewritten = memory["question"]
            rows.append({
                "id": case["id"], "question": case["question"], "rewritten": rewritten,
                "resolved": any(e in words(rewritten).split() for e in case["entity"]),
                "typed_hit": (first_hit(typed["chunks"], gold[case["id"]]) or 9) <= 3,
                "memory_hit": (first_hit(memory["chunks"], gold[case["id"]]) or 9) <= 3,
                "extra_ms": memory_ms - typed_ms, "calls": calls,
            })
        kept = []
        for case in controls:
            history = [tuple(turn) for turn in case["history"]]
            result, _, calls = timed_retrieve(pipeline, cache, case["question"], K, history=history)
            kept.append((case["question"], result["question"], words(result["question"]) == words(case["question"]), calls))

    n = len(rows)
    extra = [r["extra_ms"] for r in rows]
    lines = [
        "# Memory evaluation",
        "",
        f"Run on {date.today()}. {n} follow-up questions (one after two turns) and {len(kept)} standalone controls; "
        f"default pipeline, k = {K}. Memory is in-process (lost on restart), per session id.",
        "Sample size: 9 + 3 cases, so one case is 11 / 33 percentage points: a check that the mechanism works.",
        "",
        "| Search with | Recall@3 |",
        "|---|---|",
        f"| The follow-up as typed | {sum(r['typed_hit'] for r in rows) / n:.2f} |",
        f"| The memory rewrite | {sum(r['memory_hit'] for r in rows) / n:.2f} |",
        "",
        f"- Follow-up resolution rate (the rewrite names the referent): {sum(r['resolved'] for r in rows)}/{n}",
        f"- LLM calls per follow-up: {sum(r['calls'] for r in rows) / n:.2f}",
        f"- Extra latency of memory per follow-up: mean {sum(extra) / n:.0f} ms, P95 {percentile(extra, 0.95):.0f} ms",
        f"- Standalone controls preserved: {sum(k for _, _, k, _ in kept)}/{len(kept)} "
        f"(unnecessary rewrites: {sum(not k for _, _, k, _ in kept)}; all {len(kept)} are short, so they DO reach the rewriter)",
        "",
        "## Rewrites",
        "",
        "| Id | As typed | Rewritten | Resolved | Found as typed | Found with memory |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {r['id']} | {r['question']} | {r['rewritten']} | {'yes' if r['resolved'] else 'no'} | "
              f"{'yes' if r['typed_hit'] else 'no'} | {'yes' if r['memory_hit'] else 'no'} |" for r in rows]
    lines += ["", "| Control | Rewritten | Preserved |", "|---|---|---|"]
    lines += [f"| {q} | {r} | {'yes' if k else 'no'} |" for q, r, k, _ in kept]
    lines.append("")
    RESULTS.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
