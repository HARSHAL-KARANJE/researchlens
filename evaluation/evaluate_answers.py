# Evaluates the ANSWERS (not just retrieval): runs the full pipeline, LLM included,
# on every question and writes evaluation/answer_results.md
#
# Run from the project root (needs Ollama; about 20 minutes per setup on a laptop CPU):
#   python -X utf8 evaluation/evaluate_answers.py
#
# Every answer is saved to evaluation/answer_details.json as soon as it is made, so an
# interrupted run continues where it stopped. Delete that file to start from scratch.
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
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import CORPUS, QUESTIONS, find_gold, load_pages  # noqa: E402
from src.generation.llm import MODEL_NAME as LLM_MODEL  # noqa: E402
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

    # Answers saved by an earlier (interrupted) run: setup -> question id -> record
    details = json.loads(DETAILS.read_text(encoding="utf-8")) if DETAILS.exists() else {}

    def save():
        DETAILS.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, settings in SETUPS.items():
        done = details.setdefault(name, {})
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
        rows[name] = {
            "Correct": sum(r["correct"] for r in a) / n,
            "Wrongly refused": sum(r["refused"] for r in a) / n,
            "Cites a real page": sum(r["cited"] for r in a) / n,
            "Cites the evidence page": sum(r["cites_evidence"] for r in a) / n,
            "Has an invented number": sum(bool(r["invented_numbers"]) for r in a) / n,
            "Unanswerable refused": sum(r["refused"] for r in u) / len(u),
            "Words to LLM": sum(r["words"] for r in a) / n,
            "Seconds / answer": sum(r["seconds"] for r in a) / n,
        }

    # --- Report ---
    columns = list(next(iter(rows.values())).keys())
    lines = [
        "# Answer evaluation",
        "",
        f"Run on {date.today()}. Full pipeline (hybrid search + reranker, k=3) with `{LLM_MODEL}`",
        f"on {len(pdfs)} papers: {len(answerable)} answerable and {len(unanswerable)} unanswerable questions.",
        "",
        "- **Correct**: the answer contains the expected key fact (e.g. \"8\" heads, \"28.4\" BLEU)",
        "- **Cites the evidence page**: a cited page contains the question's evidence phrase",
        "- **Has an invented number**: a number in the answer appears neither in the question nor in",
        "  the text the LLM was given (a simple, objective hallucination check)",
        "",
        "| Setup | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for name, row in rows.items():
        cells = [f"{v:.0f}" if c.startswith("Words") else f"{v:.1f}" if c.startswith("Seconds")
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
