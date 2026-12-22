# Does the router pick the right paper, and does routing help retrieval?
# No LLM needed (embeddings and the reranker only), so this is quick.
#
# Run from the project root:
#   python -X utf8 evaluation/evaluate_routing.py
# Writes evaluation/routing_results.md
#
# Part 1, thresholds: for each (min similarity, margin) pair, how many answerable
#   questions are routed, and how many of those go to the WRONG paper. A wrong route
#   is the costly mistake; the pipeline's fallback (search everything when the routed
#   search finds nothing) only helps when the wrong paper has no relevant chunk.
# Part 2, retrieval: Recall@3 without routing vs with routing + fallback, using the
#   router's default thresholds.

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import CORPUS, QUESTIONS, find_gold, load_pages  # noqa: E402
from src.agent.router import MARGIN, MIN_SIMILARITY, Router  # noqa: E402
from src.pipeline.rag_pipeline import RERANK_MIN, RAGPipeline  # noqa: E402

RESULTS = ROOT / "evaluation/routing_results.md"
K = 3
GRID = [(sim, margin) for sim in (0.35, 0.45, 0.55) for margin in (0.0, 0.03, 0.06)]


def main():
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    pdfs = sorted(CORPUS.glob("*.pdf"))
    if not pdfs:
        sys.exit("No PDFs in data/raw/eval. Run: python -X utf8 evaluation/download_corpus.py")
    gold, problems = find_gold(questions, load_pages())
    if problems:
        sys.exit("Fix the questions first: python -X utf8 evaluation/evaluate.py --check")
    answerable = [q for q in questions if q["type"] != "unanswerable"]

    pipeline = RAGPipeline()
    for pdf in pdfs:
        pipeline.add_pdf(str(pdf))
    # Profiles from the parents (non-overlapping), as the pipeline does
    router = Router(pipeline.parents or pipeline.store.chunks)
    ranked = {q["id"]: router.scores(q["question"]) for q in answerable}

    # Part 1: thresholds
    grid_rows = []
    for sim, margin in GRID:
        routed = wrong = 0
        for q in answerable:
            (best, top), (_, second) = ranked[q["id"]][:2]
            if top >= sim and top - second >= margin:
                routed += 1
                wrong += best != q["file"]
        grid_rows.append((sim, margin, routed, wrong))

    # Part 2: retrieval with and without routing, default thresholds
    retriever = pipeline.retriever
    plain_hits = routed_hits = routed_count = fallbacks = 0
    plain_rr = routed_rr = 0.0
    for q in answerable:
        found = lambda chunks: any((c["source"], c["page"]) in gold[q["id"]] for c in chunks)  # noqa: E731
        plain = retriever.retrieve(q["question"], K, 0.0, RERANK_MIN)
        plain_hits += found(plain)
        plain_rr += next((1 / r for r, c in enumerate(plain, 1) if (c["source"], c["page"]) in gold[q["id"]]), 0)

        files = router.route(q["question"])
        if files:
            routed_count += 1
            chunks = retriever.retrieve(q["question"], K, 0.0, RERANK_MIN, sources=files)
            if not chunks:
                fallbacks += 1
                chunks = plain
        else:
            chunks = plain
        routed_hits += found(chunks)
        routed_rr += next((1 / r for r, c in enumerate(chunks, 1) if (c["source"], c["page"]) in gold[q["id"]]), 0)

    n = len(answerable)
    lines = [
        "# Routing evaluation",
        "",
        f"Run on {date.today()}. {n} answerable questions over 5 papers, default pipeline, "
        f"k = {K}, cut-off RERANK_MIN = {RERANK_MIN}. Differences of 1-2 questions are noise.",
        "",
        "Thresholds here are judged on ALL questions (no held-out split): see evaluate_phase3.py part C",
        "for validation/held-out tuning.",
        "",
        "## 1. Thresholds",
        "",
        "Routed = the router picked one paper. Wrong = it picked a paper other than the question's own.",
        "",
        "| Min similarity | Margin | Routed | Wrong routes | Not routed (search all) |",
        "|---|---|---|---|---|",
    ]
    for sim, margin, routed, wrong in grid_rows:
        mark = " (default)" if (sim, margin) == (MIN_SIMILARITY, MARGIN) else ""
        lines.append(f"| {sim}{mark} | {margin} | {routed}/{n} | {wrong} | {n - routed} |")
    lines += [
        "",
        f"## 2. Retrieval (default thresholds: similarity {MIN_SIMILARITY}, margin {MARGIN})",
        "",
        "| Search | Recall@3 | MRR |",
        "|---|---|---|",
        f"| All papers | {plain_hits / n:.2f} | {plain_rr / n:.3f} |",
        f"| Routed (+ fallback to all) | {routed_hits / n:.2f} | {routed_rr / n:.3f} |",
        "",
        f"{routed_count}/{n} questions were routed; {fallbacks} of those found nothing in the routed paper "
        "and fell back to searching everything.",
    ]
    report = "\n".join(lines) + "\n"
    RESULTS.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
