# Compares retrieval methods on real papers and writes evaluation/results.md
#
# Run from the project root:
#   python -X utf8 evaluation/download_corpus.py      (once)
#   python -X utf8 evaluation/evaluate.py             (full run; needs Ollama for rewriting)
#   python -X utf8 evaluation/evaluate.py --check     (only check the questions)
#
# The LLM rewrites (multi-query, HyDE) are saved in evaluation/rewrite_cache.json,
# so later runs are fast and use exactly the same rewrites.
# Delete that file to generate them again.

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
from src.retrieval.query_rewriter import hyde, multi_query  # noqa: E402
from src.retrieval.reranker import MODEL_NAME as RERANKER_MODEL  # noqa: E402
from src.retrieval.reranker import Reranker  # noqa: E402
from src.retrieval.retriever import Retriever  # noqa: E402

CORPUS = ROOT / "data/raw/eval"
QUESTIONS = ROOT / "evaluation/questions.json"
RESULTS = ROOT / "evaluation/results.md"
REWRITE_CACHE = ROOT / "evaluation/rewrite_cache.json"

DEPTH = 10  # how many results each method returns
K_VALUES = (1, 3, 5)

# The methods compared: which index, which searches, which rewriting
#   index:   "fixed"    = 200-word chunks
#            "parent"   = 100-word children searched, 400-word parents returned
#            "sections" = parent-child, cut at section headings, searched with the section title
#   search:  "vector", "bm25" or "hybrid"
#   filter:  search only the paper the question is about (metadata filter)
FIXED, PARENT, SECTIONS = "fixed", "parent", "sections"
INDEXES = {  # index name -> RAGPipeline settings
    FIXED: dict(parent_child=False, sections=False),
    PARENT: dict(parent_child=True, sections=False),
    SECTIONS: dict(parent_child=True, sections=True),
}


def method(index, search="hybrid", rerank=True, rewrite=None, filter=False):
    return dict(index=index, search=search, rerank=rerank, rewrite=rewrite, filter=filter)


METHODS = {
    "Vector only":                            method(FIXED, "vector", rerank=False),
    "BM25 only":                              method(FIXED, "bm25", rerank=False),
    "Hybrid (BM25 + vector, RRF)":            method(FIXED, rerank=False),
    "Hybrid + reranker":                      method(FIXED),
    "Hybrid + reranker + multi-query":        method(FIXED, rewrite="multi"),
    "Hybrid + reranker + HyDE":               method(FIXED, rewrite="hyde"),
    "Parent-child + hybrid + reranker":       method(PARENT),
    "Parent-child + reranker + multi-query":  method(PARENT, rewrite="multi"),
    "Parent-child + reranker + HyDE":         method(PARENT, rewrite="hyde"),
    "Parent-child + sections + reranker":     method(SECTIONS),
    "Sections + filter to the right paper":   method(SECTIONS, filter=True),
}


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


# --- 2. LLM rewrites, cached on disk ---

# Makes sure every question has a multi-query and a HyDE rewrite, with how long it took
def load_rewrites(questions: list[dict]) -> dict:
    cache = json.loads(REWRITE_CACHE.read_text(encoding="utf-8")) if REWRITE_CACHE.exists() else {}
    missing = [q for q in questions if not {"multi", "hyde"} <= cache.get(q["question"], {}).keys()]
    if missing:
        print(f"\nRewriting {len(missing)} questions with the LLM (cached afterwards) ...")
    for i, q in enumerate(missing, start=1):
        entry = cache.setdefault(q["question"], {})
        try:
            if "multi" not in entry:
                start = time.perf_counter()
                entry["multi"] = multi_query(q["question"])
                entry["multi_ms"] = 1000 * (time.perf_counter() - start)
            if "hyde" not in entry:
                start = time.perf_counter()
                entry["hyde"] = hyde(q["question"])
                entry["hyde_ms"] = 1000 * (time.perf_counter() - start)
        except RuntimeError as error:
            sys.exit(f"LLM call failed ({error}). Start Ollama and run again; finished rewrites are kept.")
        # Save after every question, so an interrupted run loses nothing
        REWRITE_CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {i}/{len(missing)} {q['id']}")
    return cache


# --- 3. Metrics ---

# 1-based rank of the first result on a correct page, or None
def first_hit(results: list[dict], gold: set) -> int | None:
    for rank, chunk in enumerate(results, start=1):
        if (chunk["source"], chunk["page"]) in gold:
            return rank
    return None


# NDCG@k with binary relevance: a result is relevant if it is on a correct page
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


# Average of "answerable accepted" and "unanswerable refused" at threshold t
def balanced_accuracy(positives: list[float], negatives: list[float], t: float) -> float:
    accepted = sum(p >= t for p in positives) / len(positives)
    refused = sum(n < t for n in negatives) / len(negatives)
    return (accepted + refused) / 2


# The single threshold that best separates the two groups (balanced accuracy).
# Candidates are midpoints between neighbouring scores, so the threshold
# doesn't sit exactly on one question's score
def best_threshold(positives: list[float], negatives: list[float]) -> tuple[float, float]:
    values = sorted(set(positives + negatives))
    candidates = [(a + b) / 2 for a, b in zip(values, values[1:])] or values
    best = (0.0, 0.0)
    for t in candidates:
        balanced = balanced_accuracy(positives, negatives, t)
        if balanced > best[1]:
            best = (t, balanced)
    return best


# Honest estimate of a tuned threshold: tune on half the questions, test on the other
# half, and the other way round. Returns (threshold per half, held-out balanced accuracy)
def split_half(positives: list[float], negatives: list[float]) -> tuple[list[float], float]:
    thresholds, scores = [], []
    for half in (0, 1):
        tune_p, test_p = positives[half::2], positives[1 - half::2]
        tune_n, test_n = negatives[half::2], negatives[1 - half::2]
        t, _ = best_threshold(tune_p, tune_n)
        thresholds.append(t)
        scores.append(balanced_accuracy(test_p, test_n, t))
    return thresholds, sum(scores) / 2


# --- 4. Run ---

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

    rewrites = load_rewrites(questions)

    # Build every index once; the methods share them
    print("\nIndexing ...")
    indexes = {}
    for name, settings in INDEXES.items():
        pipeline = RAGPipeline(hybrid=True, rerank=False, **settings)
        for pdf in pdfs:
            pipeline.add_pdf(str(pdf))
        indexes[name] = pipeline
    fixed, parent, sectioned = indexes[FIXED], indexes[PARENT], indexes[SECTIONS]
    print(f"Fixed: {len(fixed.store.chunks)} chunks. "
          f"Parent-child: {len(parent.parents)} parents, {len(parent.store.chunks)} children. "
          f"Sections: {len(sectioned.parents)} parents, {len(sectioned.store.chunks)} children")

    reranker = Reranker()
    reranker.score("warm up", ["load the model before timing"])

    # A function (question, k) -> results for every method
    def make_method(spec: dict):
        pipeline = indexes[spec["index"]]
        if spec["search"] == "bm25":
            return lambda text, k: [pipeline.store.chunks[p] for p in pipeline.bm25.search(text, k)]
        retriever = Retriever(
            pipeline.store,
            pipeline.bm25 if spec["search"] == "hybrid" else None,
            reranker if spec["rerank"] else None,
            pipeline.parents,
        )

        def run(text, k, file=None):
            entry = rewrites[text]
            return retriever.retrieve(
                text, k,
                extra_queries=entry["multi"] if spec["rewrite"] == "multi" else None,
                extra_passages=[entry["hyde"]] if spec["rewrite"] == "hyde" else None,
                sources={file} if spec["filter"] and file else None,
            )
        return run

    # How many results could be correct for each question (needed for NDCG):
    # chunks on the gold pages, or parents for the parent-child index
    def relevant_count(index: str, qid: str) -> int:
        pipeline = indexes[index]
        units = pipeline.parents if pipeline.parents is not None else pipeline.store.chunks
        return sum((c["source"], c["page"]) in gold[qid] for c in units)

    # Run every method on every question
    rows, by_type, timing, top_rerank = {}, {}, {}, {}
    for name, spec in METHODS.items():
        print(f"  {name}")
        retrieve = make_method(spec)
        ranks, ndcgs, times, words = [], [], [], []
        type_hits = {}
        top_rerank[name] = {}
        for q in questions:
            # The filter needs to know the paper, so it only runs on answerable questions
            if q["type"] == "unanswerable" and spec["filter"]:
                continue
            start = time.perf_counter()
            if spec["search"] == "bm25":
                results = retrieve(q["question"], DEPTH)
            else:
                results = retrieve(q["question"], DEPTH, q.get("file"))
            elapsed = time.perf_counter() - start
            if spec["rerank"] and not spec["filter"]:
                top_rerank[name][q["id"]] = results[0]["rerank"] if results else 0.0
            if q["type"] == "unanswerable":
                continue

            times.append(elapsed)
            rank = first_hit(results, gold[q["id"]])
            ranks.append(rank)
            ndcgs.append(ndcg(results, gold[q["id"]], relevant_count(spec["index"], q["id"])))
            type_hits.setdefault(q["type"], []).append(rank is not None and rank <= 3)
            # How much text the LLM would read with the default k=3
            words.append(sum(len(c["text"].split()) for c in results[:3]))

        n = len(answerable)
        rows[name] = {
            **{f"Recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in K_VALUES},
            "MRR": sum(1 / r for r in ranks if r) / n,
            "NDCG@5": sum(ndcgs) / n,
        }
        by_type[name] = {t: sum(h) / len(h) for t, h in type_hits.items()}
        llm_ms = (
            sum(rewrites[q["question"]][f"{spec['rewrite']}_ms"] for q in answerable) / n
            if spec["rewrite"] else 0.0
        )
        timing[name] = (1000 * sum(times) / n, llm_ms, sum(words) / n)

    # Abstention: can the best score tell answerable from unanswerable questions?
    signals = {"Vector similarity (cut-off rule: MIN_SCORE)": {}, "BM25 score": {}}
    for q in questions:
        text = q["question"]
        signals["Vector similarity (cut-off rule: MIN_SCORE)"][q["id"]] = (
            fixed.store.rank(embed_query(text), 1)[0][1]
        )
        terms = tokenize(text)
        signals["BM25 score"][q["id"]] = float(max(fixed.bm25.index.get_scores(terms))) if terms else 0.0
    for name, scores in top_rerank.items():
        if scores:
            signals[f"Reranker: {name}"] = scores

    abstention = {}
    for name, values in signals.items():
        pos = [values[q["id"]] for q in answerable]
        neg = [values[q["id"]] for q in unanswerable]
        threshold, balanced = best_threshold(pos, neg)
        half_thresholds, held_out = split_half(pos, neg)
        # The pipeline's own rule: MIN_SCORE for the vector score, RERANK_MIN for the reranker
        rule = MIN_SCORE if name.startswith("Vector") else RERANK_MIN if name.startswith("Reranker") else None
        if rule is None:
            answered = refused = None
        else:
            answered = sum(p >= rule for p in pos) / len(pos)
            refused = sum(v < rule for v in neg) / len(neg)
        abstention[name] = (auroc(pos, neg), threshold, balanced, half_thresholds, held_out,
                            rule, answered, refused)

    # --- 5. Report ---
    lines = [
        "# Retrieval evaluation",
        "",
        f"Run on {date.today()}. Corpus: {len(pdfs)} arXiv papers "
        f"({', '.join(p.name for p in pdfs)}).",
        f"Fixed index: {len(fixed.store.chunks)} chunks of 200 words. "
        f"Parent-child index: {len(parent.store.chunks)} children of 100 words "
        f"searched, {len(parent.parents)} parents of up to 400 words returned. "
        f"Sections index: the same, but cut at section headings ({len(sectioned.parents)} parents, "
        f"{len(sectioned.store.chunks)} children) and searched with the section title.",
        "The filter method searches only the paper the question is about (metadata filtering).",
        f"{len(questions)} questions: {len(answerable)} answerable "
        f"({sum(q['type'] == 'exact' for q in answerable)} exact-term, "
        f"{sum(q['type'] == 'semantic' for q in answerable)} paraphrased), "
        f"{len(unanswerable)} unanswerable. Reranker: `{RERANKER_MODEL}`.",
        "",
        "A result counts as correct if it comes from a page containing the question's evidence phrase.",
        "",
        "## 1. Ranking quality",
        "",
        "Search ms = retrieval only. Rewrite ms = the extra LLM call (local llama3.2:3b).",
        "Words to LLM = text in the top 3 results, what the model would read.",
        "",
        "| Method | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | Search ms | Rewrite ms | Words to LLM |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        search_ms, llm_ms, words = timing[name]
        lines.append(
            f"| {name} | {r['Recall@1']:.2f} | {r['Recall@3']:.2f} | {r['Recall@5']:.2f} "
            f"| {r['MRR']:.3f} | {r['NDCG@5']:.3f} | {search_ms:.0f} | {llm_ms:.0f} | {words:.0f} |"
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
        "Best threshold is tuned on all questions, so its accuracy is optimistic. Split-half tunes",
        "on one half of the questions and tests on the other (both ways): an honest estimate.",
        "The last columns apply the pipeline's own cut-off "
        f"(MIN_SCORE = {MIN_SCORE} without reranker, RERANK_MIN = {RERANK_MIN} with it).",
        "",
        "| Signal | AUROC | Best threshold | Balanced accuracy | Split-half thresholds "
        "| Held-out balanced accuracy | Pipeline cut-off | Answerable answered | Unanswerable refused |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, (a, t, b, halves, held, rule, answered, refused) in abstention.items():
        tail = "| - | - | - |" if rule is None else f"| {rule} | {answered:.0%} | {refused:.0%} |"
        lines.append(
            f"| {name} | {a:.3f} | {t:.3f} | {b:.2f} | {halves[0]:.3f} / {halves[1]:.3f} "
            f"| {held:.2f} " + tail
        )
    lines += [
        "",
        "Caveats: one small question set; rewrites come from a small local model and are cached",
        "from one run. Parent-child returns bigger results, so compare 'Words to LLM' as well as",
        f"recall. Differences of 1-2 questions (about {1 / len(answerable):.0%} each) are noise.",
        "The filter row assumes the user picked the right paper, so it is an upper bound.",
        "",
    ]

    report = "\n".join(lines)
    RESULTS.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
