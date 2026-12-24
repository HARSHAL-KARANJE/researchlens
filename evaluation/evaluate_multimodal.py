# Phase 4 evaluation: multimodal ingestion (tables, figures, OCR), with the real models.
#
# Run from the project root (needs Ollama for part C, unless the answers are cached):
#   python -X utf8 evaluation/evaluate_multimodal.py            # everything
#   python -X utf8 evaluation/evaluate_multimodal.py --check    # part A only
#   python -X utf8 evaluation/evaluate_multimodal.py --no-answers
# Writes evaluation/multimodal_results.md and evaluation/multimodal_details.json
#
# A. Check: every question's key fact is on its evidence page, and whether it is ALSO in
#    the page's ordinary text (outside the table), where Phase 2 could already find it.
# B. Retrieval ablation: tables / figures / OCR off and on, on the 29 table and figure
#    questions (questions_multimodal.json) and on the 68 main questions (no regression).
# C. Answers: the full pipeline with llama3.2:3b, Phase 4 off vs on, key-fact correctness.
# D. OCR: two papers turned into image-only "scans" (pages rendered at 200 dpi, grey, JPEG),
#    indexed with OCR off and on; Recall@3 of their questions and OCR word accuracy.

import argparse
import difflib
import gc
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

from common import (  # noqa: E402  (also puts the project root on sys.path)
    ROOT, CachedLLM, first_hit, main_questions, pdfs, percentile, timed_retrieve,
)
import pymupdf  # noqa: E402

import src.pipeline.rag_pipeline as rp  # noqa: E402
from src.ingestion.multimodal import extract_figures, extract_tables  # noqa: E402

QUESTIONS = ROOT / "evaluation/questions_multimodal.json"
RESULTS = ROOT / "evaluation/multimodal_results.md"
DETAILS = ROOT / "evaluation/multimodal_details.json"
SCANNED = ROOT / "data/raw/eval_scanned"      # ignored by Git, like data/raw/eval
SCANNED_PAPERS = ["attention.pdf", "sbert.pdf"]  # one single-column, one two-column paper
K = 3

CONFIGS = [
    ("Phase 3 default (text only)", {}),
    ("+ tables", {"tables": True}),
    ("+ figures (text layer only)", {"figures": True}),
    ("+ figures with OCR of figure images", {"figures": True, "ocr": True}),
    ("+ tables + OCR", {"tables": True, "ocr": True}),
    ("+ tables + figures + OCR", {"tables": True, "figures": True, "ocr": True}),
]
# Asked with the LLM: the default, the candidate default and everything on
ANSWER_CONFIGS = ["Phase 3 default (text only)", "+ tables + OCR", "+ tables + figures + OCR"]


def norm(text: str) -> str:
    return " ".join(text.lower().replace(",", "").split())


def has_answer(text: str, answers: list[str]) -> bool:
    text = norm(text)
    return any(norm(a) in text for a in answers)


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))


# --- A. Check ---

def check(questions: list[dict]) -> list[dict]:
    rows = []
    docs = {p.name: pymupdf.open(p) for p in pdfs()}
    for q in questions:
        page = docs[q["file"]][q["page"] - 1]
        text = page.get_text()
        items = extract_tables(page) if q["type"] == "table" else extract_figures(page)
        item = next((i for i in items if i["label"] == q["label"]), None)
        # The page's text outside every detected table / figure region
        boxes = [pymupdf.Rect(i["bbox"]) for i in items if i.get("bbox")]
        outside = " ".join(
            b[4] for b in page.get_text("blocks")
            if not any(pymupdf.Rect(b[:4]).intersects(box) for box in boxes)
        )
        rows.append({
            "id": q["id"],
            "on_page": has_answer(text, q["answer"]),
            "item_found": item is not None,
            "in_item": bool(item) and has_answer(item["text"], q["answer"]),
            "in_body_text": has_answer(outside, q["answer"]),
        })
    return rows


# --- B. Retrieval ---

def item_hit(chunks: list[dict], q: dict) -> bool:
    return any(c.get("label") == q["label"] and c["source"] == q["file"] and c["page"] == q["page"]
               for c in chunks)


def run_retrieval(pipeline, cache, questions, main, gold) -> dict:
    runs = {}
    for q in questions + main:
        result, latency, _ = timed_retrieve(pipeline, cache, q["question"], K)
        runs[q["id"]] = {
            "chunks": [{k: c.get(k) for k in ("source", "page", "kind", "label", "rerank")} for c in result["chunks"]],
            "latency": latency,
        }
    return runs


def score_mm(runs: dict, questions: list[dict]) -> dict:
    out = {}
    for kind in ("table", "figure"):
        group = [q for q in questions if q["type"] == kind]
        ranks = [first_hit(runs[q["id"]]["chunks"], {(q["file"], q["page"])}) for q in group]
        out[kind] = {
            "n": len(group),
            "Recall@3": sum(r is not None for r in ranks) / len(group),
            "MRR": sum(1 / r for r in ranks if r) / len(group),
            "Item retrieved": sum(item_hit(runs[q["id"]]["chunks"], q) for q in group) / len(group),
            "Refused": sum(not runs[q["id"]]["chunks"] for q in group) / len(group),
        }
    return out


def score_main(runs: dict, main: list[dict], gold: dict) -> dict:
    answerable = [q for q in main if q["type"] != "unanswerable"]
    unanswerable = [q for q in main if q["type"] == "unanswerable"]
    ranks = {q["id"]: first_hit(runs[q["id"]]["chunks"], gold[q["id"]]) for q in answerable}
    latencies = [runs[q["id"]]["latency"] for q in main]
    return {
        "Recall@3": sum(r is not None for r in ranks.values()) / len(answerable),
        "MRR": sum(1 / r for r in ranks.values() if r) / len(answerable),
        "Answered": sum(bool(runs[q["id"]]["chunks"]) for q in answerable) / len(answerable),
        "Refused": sum(not runs[q["id"]]["chunks"] for q in unanswerable) / len(unanswerable),
        "Mean ms": sum(latencies) / len(latencies),
        "P95 ms": percentile(latencies, 0.95),
        "ranks": ranks,
        "wrongly answered": sorted(q["id"] for q in unanswerable if runs[q["id"]]["chunks"]),
    }


# --- C. Answers ---

def run_answers(pipeline, cache, questions) -> dict:
    out = {}
    real = rp.generate
    rp.generate = cache.generate
    try:
        for q in questions:
            start = time.perf_counter()
            live_before = cache.live_ms
            llm_before = cache.llm_ms
            result = pipeline.ask(q["question"], K)
            wall = 1000 * (time.perf_counter() - start)
            latency = wall - (cache.live_ms - live_before) + (cache.llm_ms - llm_before)
            refused = not result["context"] or result["answer"].lower().startswith("i don't know")
            out[q["id"]] = {
                "answer": result["answer"],
                "refused": refused,
                "correct": (not refused) and has_answer(result["answer"], q["answer"]),
                "cited": result["cited"],
                "labels": sorted({l for s in result["sources"] for l in s.get("labels", [])}),
                "latency": latency,
            }
    finally:
        rp.generate = real
    return out


def score_answers(answers: dict, questions: list[dict]) -> dict:
    out = {}
    for kind in ("table", "figure"):
        group = [q for q in questions if q["type"] == kind]
        if not group:
            continue
        a = [answers[q["id"]] for q in group]
        out[kind] = {
            "n": len(group),
            "Answered": sum(not x["refused"] for x in a) / len(a),
            "Correct": sum(x["correct"] for x in a) / len(a),
            "Mean s": sum(x["latency"] for x in a) / len(a) / 1000,
        }
    return out


# --- D. OCR ---

def make_scans() -> None:
    SCANNED.mkdir(parents=True, exist_ok=True)
    for name in SCANNED_PAPERS:
        target = SCANNED / name
        if target.exists():
            continue
        with pymupdf.open(ROOT / "data/raw/eval" / name) as src, pymupdf.open() as out:
            for page in src:
                pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
                new = out.new_page(width=page.rect.width, height=page.rect.height)
                new.insert_image(new.rect, stream=pix.tobytes("jpeg", jpg_quality=80))
            out.save(target)


def words_of(text: str) -> list[str]:
    import unicodedata
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).lower())


def ocr_part(main: list[dict], gold: dict, cache) -> dict:
    from src.ingestion.multimodal import ocr_page

    make_scans()
    # OCR quality: word-level similarity with the real text layer, and time per page
    quality, seconds = [], []
    for name in SCANNED_PAPERS:
        with pymupdf.open(ROOT / "data/raw/eval" / name) as real, pymupdf.open(SCANNED / name) as scan:
            for page_real, page_scan in zip(real, scan):
                start = time.perf_counter()
                text = ocr_page(page_scan)
                seconds.append(time.perf_counter() - start)
                a, b = words_of(page_real.get_text()), words_of(text)
                quality.append(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio())

    files = [SCANNED / n for n in SCANNED_PAPERS] + [p for p in pdfs() if p.name not in SCANNED_PAPERS]
    subset = [q for q in main if q["type"] == "unanswerable" or q["file"] in SCANNED_PAPERS]
    out = {"pages": len(seconds), "word accuracy": sum(quality) / len(quality),
           "word accuracy min": min(quality), "seconds / page": sum(seconds) / len(seconds),
           "questions": len([q for q in subset if q["type"] != "unanswerable"]), "rows": {}}
    for label, flags in [("Text PDFs (upper bound)", None), ("Scans, OCR off", {"ocr": False}),
                         ("Scans, OCR on", {"ocr": True})]:
        pipeline = rp.RAGPipeline(**(flags or {}))
        skipped = []
        start = time.perf_counter()
        for f in (pdfs() if flags is None else files):
            try:
                pipeline.add_pdf(str(f))
            except ValueError:
                skipped.append(f.name)
        build = time.perf_counter() - start
        runs = run_retrieval(pipeline, cache, [], subset, gold)
        s = score_main(runs, subset, gold)
        out["rows"][label] = {**{k: s[k] for k in ("Recall@3", "MRR", "Answered", "Refused")},
                              "Index s": build, "Skipped": skipped}
    return out


# --- Report ---

def write_report(checks, retrieval, answers, ocr, questions):
    lines = [
        "# Phase 4 evaluation: multimodal ingestion",
        "",
        f"Run on {date.today()}. Corpus: the 5 arXiv papers of data/raw/eval. Default pipeline "
        "(hybrid + reranker + parent-child + sections, cut-off 0.12), k = 3, real models.",
        f"Questions: {sum(q['type'] == 'table' for q in questions)} whose answer is a table cell and "
        f"{sum(q['type'] == 'figure' for q in questions)} about a figure (evaluation/questions_multimodal.json), "
        "plus the 68 main questions to check that nothing else gets worse.",
        "Sample sizes are small: one table question is about 4 points, one figure question about 17.",
        "",
        "## A. Where the answers are",
        "",
        "| Questions | Key fact on the page | Table / figure detected | Key fact in the extracted item | Also in the ordinary text |",
        "|---|---|---|---|---|",
    ]
    for kind in ("table", "figure"):
        group = [c for c, q in zip(checks, questions) if q["type"] == kind]
        n = len(group)
        lines.append(f"| {kind} ({n}) | {sum(c['on_page'] for c in group)}/{n} | "
                     f"{sum(c['item_found'] for c in group)}/{n} | {sum(c['in_item'] for c in group)}/{n} | "
                     f"{sum(c['in_body_text'] for c in group)}/{n} |")
    missing = [c["id"] for c in checks if not c["in_item"]]
    lines += ["", f"Not in the extracted item: {missing or 'none'}.", ""]

    lines += ["## B. Retrieval", "",
              "Recall@3: the evidence page is among the 3 chunks sent to the LLM. Item retrieved: the "
              "table or figure chunk itself is among them.", "",
              "| Configuration | Index s | Chunks | Tables: Recall@3 | Tables: item retrieved | Figures: Recall@3 | "
              "Figures: item retrieved | Main 68: Recall@3 | Main: MRR | Main: answered | Main: refused | Mean ms | P95 ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, r in retrieval.items():
        t, f, m = r["mm"]["table"], r["mm"]["figure"], r["main"]
        lines.append(
            f"| {label} | {r['index_s']:.0f} | {r['chunks']} | {t['Recall@3']:.2f} | {t['Item retrieved']:.0%} | "
            f"{f['Recall@3']:.2f} | {f['Item retrieved']:.0%} | {m['Recall@3']:.2f} | {m['MRR']:.2f} | "
            f"{m['Answered']:.0%} | {m['Refused']:.0%} | {m['Mean ms']:.0f} | {m['P95 ms']:.0f} |")
    base = retrieval[CONFIGS[0][0]]["main"]
    lines += ["", "Change on the 68 main questions against the text-only default:", "",
              "| Configuration | Recovered | Lost | Wrongly answered |", "|---|---|---|---|"]
    for label, r in list(retrieval.items())[1:]:
        m = r["main"]
        hit = lambda ranks, i: ranks[i] is not None
        recovered = [i for i in base["ranks"] if not hit(base["ranks"], i) and hit(m["ranks"], i)]
        lost = [i for i in base["ranks"] if hit(base["ranks"], i) and not hit(m["ranks"], i)]
        wrong = sorted(set(m["wrongly answered"]) - set(base["wrongly answered"]))
        lines.append(f"| {label} | {len(recovered)} {recovered or ''} | {len(lost)} {lost or ''} | {len(wrong)} {wrong or ''} |")

    if answers:
        first = next(iter(answers.values()))["main"]
        lines += ["", "## C. Answers (llama3.2:3b)", "",
                  "Correct: the answer contains the key fact. Of the 68 main questions only those whose "
                  f"context Phase 4 changes are asked again ({first['n']} answerable, {first['n_unanswerable']} "
                  "unanswerable); every other one gets the identical prompt, so the identical answer.", "",
                  "| Configuration | Tables: answered | Tables: correct | Figures: answered | Figures: correct | "
                  "Changed main: answered | Changed main: correct | Changed unanswerable: refused | Mean s (tables) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        pct = lambda v: "-" if v != v else f"{v:.0%}"
        for label, a in answers.items():
            t, f, m = a["mm"]["table"], a["mm"]["figure"], a["main"]
            lines.append(f"| {label} | {t['Answered']:.0%} | {t['Correct']:.0%} | {f['Answered']:.0%} | "
                         f"{f['Correct']:.0%} | {pct(m['answered'])} | {pct(m['correct'])} | {pct(m['refused'])} | {t['Mean s']:.1f} |")
        labels = list(answers)
        mark = lambda x: "refused" if x["refused"] else ("correct" if x["correct"] else "wrong")
        lines += ["", "| Question | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        asked = [q["id"] for q in questions] + list(next(iter(answers.values()))["per_question"])[len(questions):]
        for qid in asked:
            lines.append(f"| {qid} | " + " | ".join(mark(answers[l]["per_question"][qid]) for l in labels) + " |")

    if ocr:
        lines += ["", "## D. OCR on scanned papers", "",
                  f"{', '.join(SCANNED_PAPERS)} rendered as image-only PDFs (200 dpi, grey, JPEG) in "
                  f"data/raw/eval_scanned; the other 3 papers stay text PDFs. {ocr['questions']} answerable "
                  "questions are about the scanned papers; the 15 unanswerable questions are included.", "",
                  f"- OCR word accuracy against the real text layer: mean {ocr['word accuracy']:.0%}, "
                  f"worst page {ocr['word accuracy min']:.0%} ({ocr['pages']} pages)",
                  f"- OCR time: {ocr['seconds / page']:.1f} s per page (CPU, RapidOCR)", "",
                  "| Index | Recall@3 | MRR | Answerable answered | Unanswerable refused | Index s | Files skipped |",
                  "|---|---|---|---|---|---|---|"]
        for label, r in ocr["rows"].items():
            lines.append(f"| {label} | {r['Recall@3']:.2f} | {r['MRR']:.2f} | {r['Answered']:.0%} | "
                         f"{r['Refused']:.0%} | {r['Index s']:.0f} | {', '.join(r['Skipped']) or '-'} |")

    RESULTS.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Written after every stage, so a crash (e.g. out of memory) keeps what was measured
def save(details: dict) -> None:
    DETAILS.write_text(json.dumps(details, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only part A")
    parser.add_argument("--no-answers", action="store_true", help="skip part C (no LLM)")
    parser.add_argument("--no-ocr", action="store_true", help="skip part D")
    args = parser.parse_args()

    questions = load_questions()
    checks = check(questions)
    for c in checks:
        if not c["on_page"]:
            sys.exit(f"{c['id']}: the key fact is not on its page. Fix questions_multimodal.json")
    if args.check:
        for c in checks:
            print(c)
        return

    main_qs, gold = main_questions()
    details = {"checks": checks, "retrieval": {}, "answers": {}, "ocr": None}
    retrieval, answers = {}, {}
    with CachedLLM() as cache:
        pipelines = {}
        for label, flags in CONFIGS:
            print(f"Indexing: {label}", flush=True)
            start = time.perf_counter()
            pipeline = rp.RAGPipeline(**flags)
            for pdf in pdfs():
                pipeline.add_pdf(str(pdf))
            index_s = time.perf_counter() - start
            runs = run_retrieval(pipeline, cache, questions, main_qs, gold)
            retrieval[label] = {"index_s": index_s, "chunks": len(pipeline.store.chunks),
                                "mm": score_mm(runs, questions), "main": score_main(runs, main_qs, gold)}
            details["retrieval"][label] = runs
            # Keep only the pipelines the answer part needs: RAM is tight next to Ollama
            if label in ANSWER_CONFIGS and not args.no_answers:
                pipelines[label] = pipeline
            del pipeline
            gc.collect()
        save(details)

        if not args.no_answers:
            off_label = ANSWER_CONFIGS[0]
            # Main questions whose context any asked configuration changes. The others get
            # the same prompt, so the same answer: only the changed ones need asking
            key = lambda runs, q: [(c["source"], c["page"], c["label"]) for c in runs[q["id"]]["chunks"]]
            changed = [q for q in main_qs if any(
                key(details["retrieval"][off_label], q) != key(details["retrieval"][label], q)
                for label in ANSWER_CONFIGS[1:])]
            details["changed_main"] = [q["id"] for q in changed]
            for label in ANSWER_CONFIGS:
                print(f"Answering: {label} ({len(questions)} + {len(changed)} questions)", flush=True)
                per_q = run_answers(pipelines[label], cache, questions + changed)
                answerable = [q for q in changed if q["type"] != "unanswerable"]
                unanswerable = [q for q in changed if q["type"] == "unanswerable"]
                frac = lambda hits, group: hits / len(group) if group else float("nan")
                answers[label] = {
                    "mm": score_answers(per_q, questions),
                    "main": {
                        "n": len(answerable), "n_unanswerable": len(unanswerable),
                        "answered": frac(sum(not per_q[q["id"]]["refused"] for q in answerable), answerable),
                        "correct": frac(sum(per_q[q["id"]]["correct"] for q in answerable), answerable),
                        "refused": frac(sum(per_q[q["id"]]["refused"] for q in unanswerable), unanswerable),
                    },
                    "per_question": per_q,
                }
                details["answers"][label] = per_q
                pipelines.pop(label, None)
                gc.collect()
                save(details)
        pipelines.clear()
        gc.collect()

        ocr = None
        if not args.no_ocr:
            print("OCR on scanned papers", flush=True)
            ocr = ocr_part(main_qs, gold, cache)
            details["ocr"] = ocr

    DETAILS.write_text(json.dumps(details, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    write_report(checks, retrieval, answers, ocr, questions)
    print(RESULTS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
