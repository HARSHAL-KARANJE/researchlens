# Evaluates the ANSWERS (not just retrieval): runs the full pipeline, LLM included,
# on every question and writes evaluation/answer_results.md
#
# Run from the project root (needs Ollama; about 20 minutes per setup on a laptop CPU):
#   python -X utf8 evaluation/evaluate_answers.py
#
# Every answer is saved to evaluation/answer_details.json as soon as it is made, so an
# interrupted run continues where it stopped. Delete that file to start from scratch.
#
# Saved answers are reused ONLY if they were made with the same model, corpus, questions,
# prompt and settings: each setup stores a fingerprint of those, and a setup whose
# fingerprint differs is answered again. A file from before fingerprints existed is
# refused unless you pass --adopt-legacy (it then records that it was adopted).
#
# What is measured, per setup:
#   Correct:            the answer contains the expected key fact ("answer" in questions.json)
#   Wrongly refused:    an answerable question got "I don't know"
#   Cites a real page:  the answer cites at least one page it was given
#   Cites the evidence: one of the cited pages holds the evidence phrase
#   Invented numbers:   the answer has a number that is not in the question or the text
#                       the LLM was given (a simple, objective hallucination check)
#   Refused:            unanswerable questions answered with "I don't know"

import gc
import hashlib
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import CORPUS, QUESTIONS, find_gold, load_pages  # noqa: E402
import config.settings as cfg  # noqa: E402
from src.generation.llm import MODEL_NAME as LLM_MODEL  # noqa: E402
from src.generation.prompt_builder import INSTRUCTIONS  # noqa: E402
from src.pipeline.rag_pipeline import CITATION, RAGPipeline  # noqa: E402

RESULTS = ROOT / "evaluation/answer_results.md"
DETAILS = ROOT / "evaluation/answer_details.json"

# The setups compared (RAGPipeline settings), most important first
SETUPS = {
    "Parent-child + sections": dict(parent_child=True, sections=True),
    "Parent-child + sections + compression": dict(parent_child=True, sections=True, compress=True),
    "Fixed chunks": dict(parent_child=False, sections=False),
}

REFUSAL = "i don't know"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


# Everything that changes the answers of a setup
def fingerprint(settings: dict, pdfs: list[Path]) -> dict:
    return {
        "llm_model": LLM_MODEL,
        "temperature": cfg.LLM_TEMPERATURE,
        "num_ctx": cfg.LLM_NUM_CTX,
        "embedding_model": cfg.EMBEDDING_MODEL,
        "reranker_model": cfg.RERANKER_MODEL,
        "rerank_min": cfg.RERANK_MIN,
        "min_score": cfg.MIN_SCORE,
        "top_k": cfg.TOP_K,
        "chunking": [cfg.CHUNK_SIZE, cfg.CHUNK_OVERLAP, cfg.PARENT_SIZE, cfg.CHILD_SIZE, cfg.CHILD_OVERLAP],
        "phase3_flags": {"corrective": cfg.CORRECTIVE, "decompose": cfg.DECOMPOSE, "route": cfg.ROUTE},
        # Phase 4 changes what is indexed. Only recorded when on, so answers saved with
        # it off (all of them so far) keep matching
        **({"phase4_flags": {"tables": cfg.TABLES, "figures": cfg.FIGURES, "ocr": cfg.OCR}}
           if cfg.TABLES or cfg.FIGURES or cfg.OCR else {}),
        "setup": settings,
        "prompt": sha(INSTRUCTIONS.encode("utf-8")),
        "questions": sha(QUESTIONS.read_bytes()),
        "corpus": {p.name: sha(p.read_bytes()) for p in pdfs},
    }


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


# Answer text without its citations (so "[bert.pdf, page 4]" doesn't count as a number)
def without_citations(answer: str) -> str:
    return CITATION.sub("", answer)


# Does the answer contain one of the expected key facts?
# A term must start at a word boundary; a term ending in a digit must also end at one
# ("10" matches "10%" but not "100")
def is_correct(answer: str, expected: list[str]) -> bool:
    text = without_citations(answer).lower()
    for term in expected:
        pattern = r"(?<![a-z0-9])" + re.escape(term.lower())
        if term[-1].isdigit():
            pattern += r"(?![0-9]|[.,][0-9])"
        if re.search(pattern, text):
            return True
    return False


# Numbers in the answer that appear neither in the question nor in the LLM's context
def invented_numbers(answer: str, question: str, context: list[dict]) -> list[str]:
    def numbers(text: str) -> set[str]:
        return {n.replace(",", "") for n in NUMBER.findall(text)}

    known = numbers(question) | numbers(" ".join(c["text"] for c in context))
    return sorted(numbers(without_citations(answer)) - known)


def main():
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    pdfs = sorted(CORPUS.glob("*.pdf"))
    if not pdfs:
        sys.exit("No PDFs in data/raw/eval. Run: python -X utf8 evaluation/download_corpus.py")
    gold, problems = find_gold(questions, load_pages())
    if problems:
        sys.exit("Fix the questions first: python -X utf8 evaluation/evaluate.py --check")
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    unanswerable = [q for q in questions if q["type"] == "unanswerable"]

    # Answers saved by an earlier (interrupted) run: setup -> question id -> record,
    # plus "_meta": setup -> the fingerprint the answers were made with
    details = json.loads(DETAILS.read_text(encoding="utf-8")) if DETAILS.exists() else {}
    meta = details.setdefault("_meta", {})
    for name, settings in SETUPS.items():
        current = fingerprint(settings, pdfs)
        saved = meta.get(name)
        if name not in details:
            meta[name] = current
        elif saved is None:
            # Answers from before fingerprints existed
            if "--adopt-legacy" not in sys.argv:
                sys.exit(f"{DETAILS.name} has answers for '{name}' without a fingerprint. Pass --adopt-legacy "
                         "if they were made with the current model, corpus, questions and settings, or "
                         "delete the file to start again.")
            meta[name] = {**current, "adopted_legacy": True}
            print(f"Adopted saved answers for '{name}' (made before fingerprints existed)")
        elif {k: v for k, v in saved.items() if k != "adopted_legacy"} != current:
            changed = sorted(k for k in current if saved.get(k) != current[k])
            print(f"'{name}': settings changed ({', '.join(changed)}); its saved answers are discarded")
            details[name] = {}
            meta[name] = current

    def save():
        DETAILS.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, settings in SETUPS.items():
        done = details.setdefault(name, {})
        save()
        todo = [q for q in questions if q["id"] not in done]
        if not todo:
            print(f"\n== {name}: all {len(questions)} answers already saved")
            continue

        print(f"\n== {name}: indexing ...")
        pipeline = RAGPipeline(**settings)
        for pdf in pdfs:
            pipeline.add_pdf(str(pdf))

        for i, q in enumerate(todo, start=1):
            start = time.perf_counter()
            try:
                result = pipeline.ask(q["question"])
            except RuntimeError as error:
                sys.exit(f"Stopped ({error}). Answers so far are saved; run again to continue.")
            elapsed = time.perf_counter() - start
            answer = result["answer"]
            refused = REFUSAL in answer.lower()
            record = {"answer": answer, "seconds": round(elapsed, 1), "refused": refused}

            if q["type"] != "unanswerable":
                cited_pages = (
                    {(s["source"], s["page"]) for s in result["sources"]} if result["cited"] else set()
                )
                record.update(
                    correct=is_correct(answer, q["answer"]),
                    cited=result["cited"],
                    cites_evidence=bool(cited_pages & gold[q["id"]]),
                    invented_numbers=[] if refused else invented_numbers(
                        answer, q["question"], result["context"]
                    ),
                    words=sum(len(c["text"].split()) for c in result["context"]),
                )

            done[q["id"]] = record
            save()
            print(f"  {i}/{len(todo)} {q['id']:9} {elapsed:5.1f}s  {answer[:70]!r}")

        # Free the models and index before the next setup (RAM is tight next to Ollama)
        del pipeline
        gc.collect()

    # Scores per setup, from the saved answers
    rows = {}
    for name in SETUPS:
        a = [details[name][q["id"]] for q in answerable]
        u = [details[name][q["id"]] for q in unanswerable]
        n = len(a)
        answered = [r for r in a if not r["refused"]]
        seconds = [r["seconds"] for r in a + u]
        rows[name] = {
            "Answered (coverage)": len(answered) / n,
            "Correct": sum(r["correct"] for r in a) / n,
            "Correct when answered": sum(r["correct"] for r in answered) / max(len(answered), 1),
            "Cites a real page": sum(r["cited"] for r in a) / n,
            "Cites the evidence page": sum(r["cites_evidence"] for r in a) / n,
            "Has an invented number": sum(bool(r["invented_numbers"]) for r in a) / n,
            "Unanswerable refused": sum(r["refused"] for r in u) / len(u),
            "Refusal accuracy": (sum(not r["refused"] for r in a) + sum(r["refused"] for r in u)) / (n + len(u)),
            "Words to LLM": sum(r["words"] for r in a) / n,
            "Mean s": sum(seconds) / len(seconds),
            "P95 s": percentile(seconds, 0.95),
        }

    # --- Report ---
    columns = list(next(iter(rows.values())).keys())
    lines = [
        "# Answer evaluation",
        "",
        f"Run on {date.today()}. Full pipeline (hybrid search + reranker, k=3) with `{LLM_MODEL}`",
        f"on {len(pdfs)} papers: {len(answerable)} answerable and {len(unanswerable)} unanswerable questions.",
        "",
        "- **Answered (coverage)**: answerable questions that got an answer instead of \"I don't know\".",
        "  This is NOT correctness: an answer can be given and still be wrong",
        "- **Correct**: the answer contains the expected key fact (e.g. \"8\" heads, \"28.4\" BLEU), out of all",
        "  answerable questions; **Correct when answered** divides by the answered ones only",
        "- **Cites a real page**: the model itself cited a page it was given (citation validity)",
        "- **Cites the evidence page**: a cited page contains the question's evidence phrase",
        "- **Has an invented number**: a number in the answer appears neither in the question nor in",
        "  the text the LLM was given (a simple, objective hallucination check)",
        "- **Refusal accuracy**: answerable answered + unanswerable refused, over all questions",
        "- **Mean s / P95 s**: seconds per question including the LLM, over all questions",
        "",
        "Not measured: answer *relevance* and *claim-level* support. They need human labels or a",
        "judge model, which this set does not have; key-fact matching is the only correctness signal.",
        "",
        "| Setup | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for name, row in rows.items():
        cells = [f"{v:.0f}" if c.startswith("Words") else f"{v:.1f}" if c.endswith(" s")
                 else f"{v:.0%}" for c, v in row.items()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Caveats: key-fact matching is lenient (it checks one term, not the whole answer), the LLM",
        f"is a small local model with some randomness, and each question is about {1 / len(answerable):.0%}.",
        "Every answer is in evaluation/answer_details.json.",
        "",
    ]
    report = "\n".join(lines)
    RESULTS.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
