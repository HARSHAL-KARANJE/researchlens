# Phase 3 benchmark and ablation on the main question set (68 questions, 5 papers).
#
# Run from the project root (needs Ollama only for prompts not cached yet):
#   python -X utf8 evaluation/evaluate_phase3.py
# Writes evaluation/phase3_results.md and evaluation/phase3_details.json
#
# Part A, ablation: the real pipeline (retrieve_context: everything before the answer)
#   with each Phase 3 feature on its own and all together, plus the Phase 2 baseline at
#   both refusal cut-offs (0.12 now, 0.05 as in the old results.md).
# Part B, corrective threshold: tuned on the validation half, reported on the held-out half.
# Part C, routing thresholds: same.
# Retrieval-stage metrics only; answer quality is measured by evaluate_answers.py.
# (Memory needs a conversation, so it is measured on the follow-up set by evaluate_memory.py.)

import json
import time
from datetime import date

from common import (  # noqa: E402  (also puts the project root on sys.path)
    ROOT, CachedLLM, build_pipeline, first_hit, main_questions, percentile, split, timed_retrieve,
)
import src.agent.corrective as corr  # noqa: E402
import src.pipeline.rag_pipeline as rp  # noqa: E402

RESULTS = ROOT / "evaluation/phase3_results.md"
DETAILS = ROOT / "evaluation/phase3_details.json"
K = 3


def flatten(trace: list[dict]) -> list[dict]:
    out = []
    for step in trace:
        out.append(step)
        out += flatten(step.get("trace", []))
    return out


# Metrics over runs: {qid: {"chunks", "latency", "calls", "trace"}}
def score(runs: dict, questions: list[dict], gold: dict) -> dict:
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    unanswerable = [q for q in questions if q["type"] == "unanswerable"]
    ranks = {q["id"]: first_hit(runs[q["id"]]["chunks"], gold[q["id"]]) for q in answerable}
    latencies = [runs[q["id"]]["latency"] for q in questions]
    retries = sum(1 for q in questions for s in flatten(runs[q["id"]]["trace"]) if s["step"] in ("multi-query", "hyde"))
    answered = sum(bool(runs[q["id"]]["chunks"]) for q in answerable)
    refused = sum(not runs[q["id"]]["chunks"] for q in unanswerable)
    return {
        "Recall@3": sum(r is not None and r <= 3 for r in ranks.values()) / len(answerable),
        "Evidence in context": sum(r is not None for r in ranks.values()) / len(answerable),
        "MRR": sum(1 / r for r in ranks.values() if r) / len(answerable),
        "Answerable answered": answered / len(answerable),
        "Unanswerable refused": refused / len(unanswerable),
        "Refusal accuracy": (answered + refused) / len(questions),
        "LLM calls / q": sum(runs[q["id"]]["calls"] for q in questions) / len(questions),
        "Retries": retries,
        "Mean ms": sum(latencies) / len(latencies),
        "P95 ms": percentile(latencies, 0.95),
        "Chunks / q": sum(len(runs[q["id"]]["chunks"]) for q in questions) / len(questions),
    }


def row(name: str, m: dict, columns: list[str]) -> str:
    cells = []
    for c in columns:
        v = m[c]
        cells.append(f"{v:.0f}" if c.endswith("ms") or c == "Retries" else
                     f"{v:.2f}" if c in ("LLM calls / q", "Chunks / q", "Recall@3", "MRR", "Evidence in context") else
                     f"{v:.0%}")
    return f"| {name} | " + " | ".join(cells) + " |"


def main():
    questions, gold = main_questions()
    answerable_ids = {q["id"] for q in questions if q["type"] != "unanswerable"}
    validation, held_out = split(questions)
    print(f"{len(questions)} questions; validation {len(validation)}, held-out {len(held_out)}")

    print("Indexing ...")
    pipeline = build_pipeline()
    pipeline.retriever.retrieve("warm up the models", 3)
    pipeline.get_router()

    configs = {
        "Phase 2 baseline (cut-off 0.05, as in old results.md)": dict(cut=0.05),
        "Phase 2 baseline (all Phase 3 off)": {},
        "+ corrective retrieval": dict(corrective=True),
        "+ query decomposition": dict(decompose=True),
        "+ routing": dict(route=True),
        "+ corrective + decomposition + routing": dict(corrective=True, decompose=True, route=True),
    }

    all_runs = {}
    with CachedLLM() as cache:
        # ---- Part A: ablation with the real pipeline ----
        for name, flags in configs.items():
            pipeline.corrective = flags.get("corrective", False)
            pipeline.decompose = flags.get("decompose", False)
            pipeline.routing = flags.get("route", False)
            rp.RERANK_MIN = flags.get("cut", 0.12)
            runs = {}
            for q in questions:
                result, latency, calls = timed_retrieve(pipeline, cache, q["question"], K)
                runs[q["id"]] = {"chunks": result["chunks"], "latency": latency, "calls": calls, "trace": result["trace"]}
            all_runs[name] = runs
            print(f"  {name}: done ({cache.live_calls} live LLM calls so far)")
        rp.RERANK_MIN = 0.12
        pipeline.corrective = pipeline.decompose = pipeline.routing = False

        # ---- Part B: corrective threshold, from recorded attempts ----
        # Every attempt of every question, searched once (min_rerank 0: keep scores)
        attempts = {}
        for q in questions:
            first = pipeline.retriever.retrieve(q["question"], K, rp.MIN_SCORE, 0.0)
            multi = pipeline.retriever.retrieve(q["question"], K, rp.MIN_SCORE, 0.0,
                                                corr.multi_query(q["question"]))
            hyde = pipeline.retriever.retrieve(q["question"], K, rp.MIN_SCORE, 0.0, None,
                                               [corr.hyde(q["question"])])
            attempts[q["id"]] = [first, multi, hyde]
        rewrite_ms = {
            q["id"]: (cache.rewrites.get(q["question"], {}).get("multi_ms", 0.0),
                      cache.rewrites.get(q["question"], {}).get("hyde_ms", 0.0))
            for q in questions
        }

    # Same rule as corrective_retrieve: retry while the pooled best is below `weak`
    def corrective_outcome(qid: str, weak: float | None) -> tuple[list[dict], int]:
        tried = [attempts[qid][0]]
        calls = 0
        for attempt in attempts[qid][1:]:
            if weak is None or corr.best_score(corr.pool(tried, K)) >= weak:
                break
            calls += 1
            tried.append(attempt)
        return [c for c in corr.pool(tried, K) if c["rerank"] >= 0.12], calls

    def corrective_table(subset: list[dict], weak: float | None) -> dict:
        hits = recovered = lost = wrong = answered = refused = calls = 0
        for q in subset:
            base, _ = corrective_outcome(q["id"], None)
            chunks, used = corrective_outcome(q["id"], weak)
            calls += used
            if q["id"] in answerable_ids:
                rank, base_rank = first_hit(chunks, gold[q["id"]]), first_hit(base, gold[q["id"]])
                hit, base_hit = rank is not None and rank <= 3, base_rank is not None and base_rank <= 3
                hits += hit
                recovered += hit and not base_hit
                lost += base_hit and not hit
                answered += bool(chunks)
            else:
                refused += not chunks
                wrong += bool(chunks) and not base
        n_a = sum(q["id"] in answerable_ids for q in subset)
        n_u = len(subset) - n_a
        return {"Recall@3": hits / n_a, "Answered": answered / n_a, "Refused": refused / n_u,
                "Recovered": recovered, "Lost": lost, "Wrongly answered": wrong, "LLM calls / q": calls / len(subset)}

    weak_values = [None, 0.15, 0.30, 0.50, 0.70]
    corr_rows = {w: (corrective_table(validation, w), corrective_table(held_out, w)) for w in weak_values}

    def objective(m: dict) -> tuple:
        # Best: recall and refusals; ties broken by fewer LLM calls
        return (round((m["Recall@3"] + m["Refused"]) / 2, 4), -m["LLM calls / q"])

    best_weak = max(weak_values[1:], key=lambda w: objective(corr_rows[w][0]))

    # ---- Part C: routing thresholds ----
    router = pipeline.get_router()
    route_data = {}
    for q in questions:
        ranked = router.scores(q["question"])
        top_doc = ranked[0][0]
        start = time.perf_counter()
        routed_chunks = pipeline.retriever.retrieve(q["question"], K, rp.MIN_SCORE, 0.12, sources={top_doc})
        routed_ms = 1000 * (time.perf_counter() - start)
        route_data[q["id"]] = {"ranked": ranked, "routed": routed_chunks, "routed_ms": routed_ms}
    base_runs = all_runs["Phase 2 baseline (all Phase 3 off)"]

    def routing_table(subset: list[dict], sim: float, margin: float) -> dict:
        routed = wrong = fallbacks = hits = docs = 0
        rr = 0.0
        n_a = 0
        for q in subset:
            data = route_data[q["id"]]
            (best, top), (_, second) = data["ranked"][:2]
            chunks = base_runs[q["id"]]["chunks"]
            searched = 5
            if top >= sim and top - second >= margin:
                routed += 1
                searched = 1
                if q["id"] in answerable_ids and best != q["file"]:
                    wrong += 1
                if data["routed"]:
                    chunks = data["routed"]
                else:
                    fallbacks += 1
                    searched = 6
            docs += searched
            if q["id"] in answerable_ids:
                n_a += 1
                rank = first_hit(chunks, gold[q["id"]])
                hits += rank is not None and rank <= 3
                rr += 1 / rank if rank else 0
        return {"Routed": routed, "Wrong routes": wrong, "Fallbacks": fallbacks,
                "Recall@3": hits / n_a, "MRR": rr / n_a, "Docs searched / q": docs / len(subset)}

    grid = [(s, m) for s in (0.35, 0.45, 0.55, 0.65) for m in (0.0, 0.03, 0.06, 0.10)]
    route_rows = {g: (routing_table(validation, *g), routing_table(held_out, *g)) for g in grid}
    no_route = (routing_table(validation, 9, 9), routing_table(held_out, 9, 9))
    best_route = max(grid, key=lambda g: (round(route_rows[g][0]["Recall@3"], 4), -route_rows[g][0]["Wrong routes"],
                                         -route_rows[g][0]["Docs searched / q"]))
    # Routing accuracy on ALL answerable questions (labels: the question's paper)
    acc_rows = {}
    for g in grid:
        r = routing_table([q for q in questions if q["id"] in answerable_ids], *g)
        acc_rows[g] = r

    # ---- Report ----
    columns = ["Recall@3", "MRR", "Evidence in context", "Answerable answered", "Unanswerable refused",
               "Refusal accuracy", "LLM calls / q", "Retries", "Mean ms", "P95 ms", "Chunks / q"]
    scored = {name: score(runs, questions, gold) for name, runs in all_runs.items()}
    held = {name: score(runs, held_out, gold) for name, runs in all_runs.items()}
    base = all_runs["Phase 2 baseline (all Phase 3 off)"]
    corr_runs = all_runs["+ corrective retrieval"]

    def changes(runs):
        rec = lost = wrong = 0
        for q in questions:
            if q["id"] in answerable_ids:
                a = first_hit(runs[q["id"]]["chunks"], gold[q["id"]])
                b = first_hit(base[q["id"]]["chunks"], gold[q["id"]])
                hit, base_hit = a is not None and a <= 3, b is not None and b <= 3
                rec += hit and not base_hit
                lost += base_hit and not hit
            else:
                wrong += bool(runs[q["id"]]["chunks"]) and not base[q["id"]]["chunks"]
        return rec, lost, wrong

    lines = [
        "# Phase 3 evaluation: retrieval stage",
        "",
        f"Run on {date.today()}. Corpus: 5 arXiv papers (data/raw/eval). {len(questions)} questions "
        f"({len(answerable_ids)} answerable, {len(questions) - len(answerable_ids)} unanswerable). "
        f"Default pipeline (hybrid + reranker + parent-child + sections), k = {K}.",
        f"Validation half: {len(validation)} questions; held-out half: {len(held_out)} (alternating within each type).",
        "",
        "Recall@3 / MRR: rank of the first chunk from an evidence page in the final context.",
        "Evidence in context: the evidence page is anywhere in the context (decomposition may send up to 4 chunks).",
        "Answered / refused: the context is non-empty / empty after the refusal cut-off (the LLM is not run here;",
        "evaluate_answers.py measures the final answers). Latency: retrieval stage including rewrite/split LLM calls.",
        "LLM time of cached calls is the time recorded when they were first made.",
        "",
        "## A. Ablation (all 68 questions)",
        "",
        "| Configuration | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    lines += [row(name, m, columns) for name, m in scored.items()]
    lines += ["", "Held-out half only:", "",
              "| Configuration | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    lines += [row(name, m, columns) for name, m in held.items()]
    lines += ["", "Change against the Phase 2 baseline (all 68): recovered = answerable now found in the top 3 but not before;",
              "lost = found before but not now; wrongly answered = unanswerable that the baseline refused but now gets context.",
              "", "| Configuration | Recovered | Lost | Wrongly answered |", "|---|---|---|---|"]
    for name, runs in all_runs.items():
        if "baseline" in name:
            continue
        rec, lost, wrong = changes(runs)
        lines.append(f"| {name} | {rec} | {lost} | {wrong} |")

    lines += [
        "",
        "## B. Corrective retrieval: retry threshold",
        "",
        "Simulated from recorded attempts (original, multi-query, HyDE; the same pooling and cut-off code as",
        "src/agent/corrective.py). Tuned on validation by (Recall@3 + refused) / 2, ties by fewer LLM calls.",
        "",
        "| Retry when best score below | Half | Recall@3 | Answered | Refused | Recovered | Lost | Wrongly answered | LLM calls / q |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for w, halves in corr_rows.items():
        for half, m in zip(("validation", "held-out"), halves):
            label = "never (off)" if w is None else f"{w}" + (" (default)" if w == corr.WEAK_BELOW else "") + \
                (" (best on validation)" if w == best_weak else "")
            lines.append(f"| {label} | {half} | {m['Recall@3']:.2f} | {m['Answered']:.0%} | {m['Refused']:.0%} | "
                         f"{m['Recovered']} | {m['Lost']} | {m['Wrongly answered']} | {m['LLM calls / q']:.2f} |")
    mean_multi = sum(v[0] for v in rewrite_ms.values()) / len(rewrite_ms)
    mean_hyde = sum(v[1] for v in rewrite_ms.values()) / len(rewrite_ms)
    lines += ["", f"Mean LLM time per retry: multi-query {mean_multi:.0f} ms, HyDE {mean_hyde:.0f} ms (llama3.2:3b, CPU)."]

    lines += [
        "",
        "## C. Routing thresholds",
        "",
        "Routed = the router picked one paper (only that paper is searched; if nothing passes the cut-off there,",
        "every paper is searched again = fallback). Wrong routes = answerable questions routed to a paper other",
        "than their own. Tuned on validation by Recall@3, then fewer wrong routes, then fewer documents searched.",
        "",
        "| Min similarity | Margin | Half | Routed | Wrong routes | Fallbacks | Recall@3 | MRR | Docs searched / q |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for half, m in zip(("validation", "held-out"), no_route):
        lines.append(f"| no routing | - | {half} | 0 | 0 | 0 | {m['Recall@3']:.2f} | {m['MRR']:.3f} | 5.00 |")
    from src.agent.router import MARGIN, MIN_SIMILARITY
    for g, halves in route_rows.items():
        tag = (" (default)" if g == (MIN_SIMILARITY, MARGIN) else "") + (" (best on validation)" if g == best_route else "")
        for half, m in zip(("validation", "held-out"), halves):
            lines.append(f"| {g[0]}{tag} | {g[1]} | {half} | {m['Routed']} | {m['Wrong routes']} | {m['Fallbacks']} | "
                         f"{m['Recall@3']:.2f} | {m['MRR']:.3f} | {m['Docs searched / q']:.2f} |")
    lines += ["", "Routing accuracy on all 53 answerable questions (label = the question's paper):", "",
              "| Min similarity | Margin | Routed | Correct routes | Wrong routes | Accuracy when routed |",
              "|---|---|---|---|---|---|"]
    for g, m in acc_rows.items():
        correct = m["Routed"] - m["Wrong routes"]
        acc = correct / m["Routed"] if m["Routed"] else 0
        lines.append(f"| {g[0]} | {g[1]} | {m['Routed']} | {correct} | {m['Wrong routes']} | {acc:.0%} |")

    lines += ["", "Caveats: 68 questions (34 per half); one question is about 2% of a column, so differences of",
              "1-2 questions are noise and nothing here is statistically significant. Rewrites and splits come",
              "from a small local model (cached). The corpus has 5 clearly distinct papers, which makes routing",
              "easier than in a real library.", ""]
    RESULTS.write_text("\n".join(lines), encoding="utf-8")

    def slim(runs):
        return {qid: {"pages": [[c["source"], c["page"]] for c in r["chunks"]],
                      "rerank": [round(c.get("rerank", 0), 4) for c in r["chunks"]],
                      "latency_ms": round(r["latency"], 1), "llm_calls": r["calls"],
                      "steps": [s["step"] for s in flatten(r["trace"])]} for qid, r in runs.items()}
    DETAILS.write_text(json.dumps({
        "date": str(date.today()), "best_weak_below_on_validation": best_weak,
        "best_route_on_validation": best_route,
        "runs": {name: slim(runs) for name, runs in all_runs.items()},
    }, indent=1), encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
