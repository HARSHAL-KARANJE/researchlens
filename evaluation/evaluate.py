# Compares retrieval methods on real papers and writes evaluation/results.md
#
# Run from the project root:
#   python -X utf8 evaluation/download_corpus.py      (once)
#   python -X utf8 evaluation/evaluate.py             (full run)
#   python -X utf8 evaluation/evaluate.py --check     (only check the questions)

import json
import math
import re
import sys
import time
import unicodedata
from datetime import date
from pathlib import Path

# Make "src" importable when run as a script
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.embeddings.embedding_model import embed_query  # noqa: E402
from src.ingestion.pdf_loader import load_pdf  # noqa: E402
from src.ingestion.preprocessing import clean_text  # noqa: E402
from src.pipeline.rag_pipeline import (  # noqa: E402
    MIN_SCORE,
    RERANK_MIN,
    RAGPipeline,
)
from src.retrieval.bm25_store import tokenize  # noqa: E402
from src.retrieval.reranker import MODEL_NAME as RERANKER_MODEL  # noqa: E402
from src.retrieval.reranker import Reranker  # noqa: E402
from src.retrieval.retriever import Retriever  # noqa: E402

CORPUS = ROOT / "data/raw/eval"
QUESTIONS = ROOT / "evaluation/questions.json"
RESULTS = ROOT / "evaluation/results.md"

DEPTH = 10  # how many results each method returns
K_VALUES = (1, 3, 5)


# Lowercase letters and digits only, so line breaks, hyphens and spacing don't matter
def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


# --- 1. Load the corpus and find the correct page(s) for every question ---

def load_pages() -> dict[str, dict[int, str]]:
    pages = {}
    for pdf in sorted(CORPUS.glob("*.pdf")):
        pages[pdf.name] = {p["page"]: normalize(clean_text(p["text"])) for p in load_pdf(str(pdf))}
    return pages


# Gold pages = pages of the question's file that contain its evidence phrase
def find_gold(questions: list[dict], pages: dict) -> dict[str, set]:
    gold, problems = {}, []
    for q in questions:
        if q["type"] == "unanswerable":
            continue
        evidence = normalize(q["evidence"])
        found = {(q["file"], n) for n, text in pages.get(q["file"], {}).items() if evidence in text}
        if not found:
            problems.append(f"{q['id']}: evidence not found in {q['file']}: {q['evidence']!r}")
        gold[q["id"]] = found
    return gold, problems


# --- 2. Metrics ---

# 1-based rank of the first result on a correct page, or None
def first_hit(results: list[dict], gold: set) -> int | None:
    for rank, chunk in enumerate(results, start=1):
        if (chunk["source"], chunk["page"]) in gold:
            return rank
    return None


# NDCG@k with binary relevance: a chunk is relevant if it is on a correct page
def ndcg(results: list[dict], gold: set, relevant_in_corpus: int, k: int = 5) -> float:
    dcg = sum(
        1 / math.log2(i + 1)
        for i, c in enumerate(results[:k], start=1)
        if (c["source"], c["page"]) in gold
    )
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(relevant_in_corpus, k) + 1))
    return dcg / ideal if ideal else 0.0


# Probability that a random answerable question scores higher than a random
# unanswerable one (1.0 = perfect separation, 0.5 = coin flip)
def auroc(positives: list[float], negatives: list[float]) -> float:
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


# The single threshold that best separates the two groups (balanced accuracy)
def best_threshold(positives: list[float], negatives: list[float]) -> tuple[float, float]:
    best = (0.0, 0.0)
    for t in sorted(set(positives + negatives)):
        accepted = sum(p >= t for p in positives) / len(positives)
        refused = sum(n < t for n in negatives) / len(negatives)
        balanced = (accepted + refused) / 2
        if balanced > best[1]:
            best = (t, balanced)
    return best


# --- 3. Run ---

def main():
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    pdfs = sorted(CORPUS.glob("*.pdf"))
    if not pdfs:
        sys.exit("No PDFs in data/raw/eval. Run: python -X utf8 evaluation/download_corpus.py")

    pages = load_pages()
    gold, problems = find_gold(questions, pages)
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    unanswerable = [q for q in questions if q["type"] == "unanswerable"]

    print(f"Corpus: {len(pdfs)} PDFs, {sum(len(p) for p in pages.values())} pages")
    print(f"Questions: {len(answerable)} answerable, {len(unanswerable)} unanswerable")
    for q in answerable:
        pages_found = sorted(n for _, n in gold[q["id"]])
        print(f"  {q['id']:8} {q['file']:14} gold pages {pages_found}")
    if problems:
        print("\nFix these questions first:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    if "--check" in sys.argv:
        return

    # Index everything once; all methods share the same stores
    print("\nIndexing ...")
    pipeline = RAGPipeline(hybrid=True, rerank=False)  # only used for indexing
    for pdf in pdfs:
        pipeline.add_pdf(str(pdf))
    store, bm25 = pipeline.store, pipeline.bm25
    chunk_count = len(store.chunks)
    print(f"{chunk_count} chunks")

    reranker = Reranker()
    reranker.score("warm up", ["load the model before timing"])

    def bm25_only(question: str, k: int) -> list[dict]:
        return [store.chunks[p] for p in bm25.search(question, k)]

    methods = {
        "Vector only": Retriever(store).retrieve,
        "BM25 only": bm25_only,
        "Hybrid (BM25 + vector, RRF)": Retriever(store, bm25).retrieve,
        "Hybrid + reranker": Retriever(store, bm25, reranker).retrieve,
    }

    # How many chunks lie on each question's gold pages (needed for NDCG)
    relevant = {
        q["id"]: sum((c["source"], c["page"]) in gold[q["id"]] for c in store.chunks)
        for q in answerable
    }

    # Retrieval quality
    rows, by_type, latency = {}, {}, {}
    rerank_top = {}
    for name, retrieve in methods.items():
        ranks, ndcgs, times = [], [], []
        type_hits = {}
        for q in answerable:
            start = time.perf_counter()
            results = retrieve(q["question"], DEPTH)
            times.append(time.perf_counter() - start)

            rank = first_hit(results, gold[q["id"]])
            ranks.append(rank)
            ndcgs.append(ndcg(results, gold[q["id"]], relevant[q["id"]]))
            type_hits.setdefault(q["type"], []).append(rank is not None and rank <= 3)
            if name == "Hybrid + reranker":
                rerank_top[q["id"]] = results[0]["rerank"] if results else 0.0

        n = len(answerable)
        rows[name] = {
            **{f"Recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in K_VALUES},
            "MRR": sum(1 / r for r in ranks if r) / n,
            "NDCG@5": sum(ndcgs) / n,
        }
        by_type[name] = {t: sum(h) / len(h) for t, h in type_hits.items()}
        latency[name] = 1000 * sum(times) / len(times)

    # Abstention: can each method's best score tell answerable from unanswerable?
    signals = {"Vector similarity": {}, "BM25 score": {}, "Reranker score": {}}
    for q in questions:
        text = q["question"]
        signals["Vector similarity"][q["id"]] = store.rank(embed_query(text), 1)[0][1]
        words = tokenize(text)
        signals["BM25 score"][q["id"]] = float(max(bm25.index.get_scores(words))) if words else 0.0
        if q["id"] not in rerank_top:
            results = methods["Hybrid + reranker"](text, 1)
            rerank_top[q["id"]] = results[0]["rerank"] if results else 0.0
        signals["Reranker score"][q["id"]] = rerank_top[q["id"]]

    abstention = {}
    for name, values in signals.items():
        pos = [values[q["id"]] for q in answerable]
        neg = [values[q["id"]] for q in unanswerable]
        threshold, balanced = best_threshold(pos, neg)
        abstention[name] = (auroc(pos, neg), threshold, balanced)

    # The pipeline's actual answer/refuse rules
    policies = {
        f"Vector, cut-off {MIN_SCORE}": lambda t: Retriever(store).retrieve(t, 1, MIN_SCORE),
        f"Hybrid, cut-off {MIN_SCORE}":
            lambda t: Retriever(store, bm25).retrieve(t, 1, MIN_SCORE),
        f"Hybrid + reranker, cut-off {RERANK_MIN}":
            lambda t: Retriever(store, bm25, reranker).retrieve(t, 1, min_rerank=RERANK_MIN),
    }
    policy_rows = {}
    for name, decide in policies.items():
        answered = sum(bool(decide(q["question"])) for q in answerable) / len(answerable)
        refused = sum(not decide(q["question"]) for q in unanswerable) / len(unanswerable)
        policy_rows[name] = (answered, refused)

    # --- 4. Report ---
    lines = [
        "# Retrieval evaluation",
        "",
        f"Run on {date.today()}. Corpus: {len(pdfs)} arXiv papers "
        f"({', '.join(p.name for p in pdfs)}), {chunk_count} chunks.",
        f"{len(answerable)} answerable questions "
        f"({sum(q['type'] == 'exact' for q in answerable)} exact-term, "
        f"{sum(q['type'] == 'semantic' for q in answerable)} paraphrased), "
        f"{len(unanswerable)} unanswerable. Reranker: `{RERANKER_MODEL}`.",
        "",
        "A result counts as correct if it comes from a page containing the question's evidence phrase.",
        "",
        "## 1. Ranking quality",
        "",
        "| Method | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | ms / query |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {r['Recall@1']:.2f} | {r['Recall@3']:.2f} | {r['Recall@5']:.2f} "
            f"| {r['MRR']:.3f} | {r['NDCG@5']:.3f} | {latency[name]:.0f} |"
        )
    types = sorted({q["type"] for q in answerable})
    lines += [
        "",
        "## 2. Recall@3 by question type",
        "",
        "| Method | " + " | ".join(types) + " |",
        "|---|" + "---|" * len(types),
    ]
    for name, t in by_type.items():
        lines.append(f"| {name} | " + " | ".join(f"{t.get(x, 0):.2f}" for x in types) + " |")
    lines += [
        "",
        "## 3. Telling answerable from unanswerable questions",
        "",
        "AUROC: 1.0 = the top score always separates them, 0.5 = no better than chance.",
        "",
        "| Signal | AUROC | Best threshold | Balanced accuracy at that threshold |",
        "|---|---|---|---|",
    ]
    for name, (a, t, b) in abstention.items():
        lines.append(f"| {name} | {a:.3f} | {t:.3f} | {b:.2f} |")
    lines += [
        "",
        "## 4. The pipeline's answer / refuse rules",
        "",
        "| Rule | Answerable questions answered | Unanswerable questions refused |",
        "|---|---|---|",
    ]
    for name, (answered, refused) in policy_rows.items():
        lines.append(f"| {name} | {answered:.0%} | {refused:.0%} |")
    lines += [
        "",
        "Caveat: one small question set, and the reranker threshold was chosen by looking at it,",
        "so these numbers are optimistic. Add questions before trusting small differences.",
        "",
    ]

    report = "\n".join(lines)
    RESULTS.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
