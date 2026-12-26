# Phase 5 evaluation: research mode, measured with the real local models.
#
#   python -X utf8 evaluation/evaluate_research.py [--out DIR] [--fixture-extractors rules llm]
#                  [--corpus-extractor rules|llm] [--llm-units N]
#
# Everything is built in --out (default: a folder in the system temp dir), never in data/:
# the indexes, the extracted facts and the graphs of this run. The corpus PDFs in
# data/raw/eval are only read.
#
# Part A. FIXTURE papers A-E (tests/research_fixtures.py) with the REAL embedding model,
#         reranker and, for the llm extractor, the REAL llama3.2:3b. Labels come from how
#         the fixtures were written. These numbers show the mechanism works on clearly
#         written text; they are not a claim about real papers.
# Part B. REAL corpus (5 arXiv papers): the 10 labelled two-part questions of
#         evaluation/questions_multi.json and 2 labelled dependent questions, under
#         plain hybrid / + multi-hop / + multi-hop + graph; and the 68-question retrieval
#         benchmark as a regression check (research mode must not change plain retrieval).
#
# Writes evaluation/research_results.md and evaluation/research_details.json.

import argparse
import gc
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from evaluation.common import first_hit, main_questions, pdfs, percentile  # noqa: E402
from evaluation.evaluate import normalize  # noqa: E402
from src.research.documents import doc_id_of  # noqa: E402
from src.research.extract import get_extractor  # noqa: E402
from src.research.graph import LocalGraph  # noqa: E402
from src.research.resolve import Resolution  # noqa: E402
from src.research.schemas import normalize_name  # noqa: E402
from src.research.service import ResearchService  # noqa: E402

RESULTS = ROOT / "evaluation/research_results.md"
DETAILS = ROOT / "evaluation/research_details.json"
MULTI = ROOT / "evaluation/questions_multi.json"
CONFIGS = [
    ("plain hybrid", {"use_graph": False, "multihop": False}),
    ("hybrid + multi-hop", {"use_graph": False, "multihop": True}),
    ("hybrid + multi-hop + graph", {"use_graph": True, "multihop": True}),
]

# --- fixture labels (from how tests/research_fixtures.py was written) ---

A, B, C, D, E = (doc_id_of(f"paper_{x}.pdf") for x in "abcde")
GOLD_ENTITIES = {(A, "leaf"), (A, "textcls"), (B, "leafplus"), (B, "leaf"), (B, "textcls"),
                 (C, "leafplus"), (C, "textcls"), (D, "leafplus"), (D, "textcls"),
                 (E, "leafplusplus"), (E, "textcls")}
OPTIONAL_ENTITIES = {(E, "leaf")}       # "the Leaf family": neither right nor wrong
GOLD_RELATIONS = {(A, "PROPOSES", "PAPER", "leaf"), (B, "PROPOSES", "PAPER", "leafplus"),
                  (B, "EXTENDS", "leafplus", "leaf"), (E, "PROPOSES", "PAPER", "leafplusplus")}
SCORED_RELATIONS = ("PROPOSES", "EXTENDS", "VARIANT_OF")
GOLD_EXPERIMENTS = {(A, "leaf", 88.0, "english", False), (B, "leafplus", 91.0, "english", False),
                    (C, "leafplus", 84.0, "hindi", False), (D, "leafplus", 89.0, "english", True),
                    (E, "leafplusplus", 79.0, "english", False)}
GOLD_SAME = [("Leaf+", "Leaf Plus", True), ("Leaf", "Leaf+", False), ("Leaf+", "Leaf++", False),
             ("Leaf", "Leaf++", False)]
DEPENDENT_Q = "What accuracy does the model that extends Leaf reach on the Hindi test?"
FIXTURE_QUESTIONS = [
    {"id": "fx-dependent", "question": DEPENDENT_Q, "evidence_docs": ["paper_b.pdf", "paper_c.pdf"]},
    {"id": "fx-compare", "question": "Compare Leaf and Leaf++ on English accuracy",
     "evidence_docs": ["paper_a.pdf", "paper_e.pdf"]},
    {"id": "fx-improve", "question": "How much does Leaf+ improve over Leaf?", "evidence_docs": ["paper_a.pdf", "paper_b.pdf"]},
    {"id": "fx-conflict", "question": "Do the papers report consistent results for Leaf+?",
     "evidence_docs": ["paper_b.pdf", "paper_d.pdf"]},
    {"id": "fx-scoped", "question": DEPENDENT_Q, "evidence_docs": ["paper_b.pdf"],
     "sources": ["paper_a.pdf", "paper_b.pdf", "paper_d.pdf", "paper_e.pdf"]},
]

# --- real-corpus dependent questions (labelled by hand from the papers' text) ---

REAL_DEPENDENT = [
    {"id": "d-1", "question": "What is the default pooling strategy of the model that extends BERT?",
     "bridge": ["sbert", "sentencebert"],
     "parts": [{"file": "sbert.pdf", "evidence": "default configuration is MEAN", "answer": ["mean"]}]},
    {"id": "d-2", "question": "What hidden size does the base version of the model that builds on Transformer use?",
     "bridge": ["bert"],
     "parts": [{"file": "bert.pdf", "evidence": "L=12, H=768", "answer": ["768"]}]},
]


def prf(pred: set, gold: set, optional: set = frozenset()) -> dict:
    pred = pred - optional
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"precision": round(p, 2), "recall": round(r, 2), "f1": round(2 * p * r / (p + r), 2) if p + r else 0.0,
            "tp": tp, "predicted": len(pred), "gold": len(gold)}


def extraction_scores(facts) -> dict:
    ents = {(f.doc_id, normalize_name(f.data["name"])) for f in facts if f.kind == "entity"}
    rels = {(f.doc_id, f.data["type"], "PAPER" if f.data["head"] == "PAPER" else normalize_name(f.data["head"]),
             normalize_name(f.data["tail"])) for f in facts if f.kind == "relation" and f.data["type"] in SCORED_RELATIONS}
    exps = {(f.doc_id, normalize_name(f.data["model"]), float(f.data["value"]),
             (f.data.get("language") or "").lower(), bool(f.data.get("attributed_to"))) for f in facts if f.kind == "experiment"}
    res = Resolution(facts)
    same = [res.same(a, b) == want for a, b, want in GOLD_SAME]
    return {
        "entities": prf(ents, GOLD_ENTITIES, OPTIONAL_ENTITIES),
        "relations": prf(rels, GOLD_RELATIONS),
        "experiments": prf(exps, GOLD_EXPERIMENTS),
        "entity_resolution_accuracy": round(sum(same) / len(same), 2),
        "entity_resolution": [f"{a} {'=' if want else '!='} {b}: {'ok' if ok else 'WRONG'}"
                              for (a, b, want), ok in zip(GOLD_SAME, same)],
        "aliases": sorted({(f.data["alias"], f.data["name"]) for f in facts if f.kind == "alias"}),
    }


def cited_sources(result) -> set:
    return {r["source"] for r in result["references"]}


def evidence_docs(result) -> set:
    return {e["source"] for h in result["hops"] for e in h["evidence"]}


def citation_ok(finding) -> bool:
    return all(c["ok"] for c in finding["checks"] if c["check"] in ("source", "quotation"))


def score_fixture_question(q, r) -> dict:
    found = evidence_docs(r)
    out = {"evidence_recall": len(set(q["evidence_docs"]) & found) / len(q["evidence_docs"]),
           "seconds": r["seconds"], "status": r["status"]}
    supported = [f for f in r["findings"] if f["verification"] == "supported"]
    if q["id"] == "fx-dependent":
        out["correct"] = (any(f["kind"] == "result" and "84%" in f["text"] for f in supported)
                          and {"paper_b.pdf", "paper_c.pdf"} <= cited_sources(r))
    elif q["id"] == "fx-improve":
        comp = [f for f in supported if f["kind"] == "comparison"]
        out["correct"] = (any("+3 percentage points" in f["text"] and "+3.41% relative" in f["text"] for f in comp)
                          and any("missing baseline" in f["text"] and "Hindi" in f["text"] for f in comp))
    elif q["id"] == "fx-conflict":
        pred = {frozenset(re.findall(r"paper_\w\.pdf", f["text"])) for f in r["findings"] if f["kind"] == "conflict"}
        out["contradiction"] = prf(pred, {frozenset({"paper_b.pdf", "paper_d.pdf"})})
        out["correct"] = out["contradiction"]["f1"] == 1.0 and any(
            f["kind"] == "distinction" and "paper_b.pdf" in f["text"] and "paper_c.pdf" in f["text"] for f in r["findings"])
    elif q["id"] == "fx-scoped":
        text = json.dumps(r, default=str)
        out["correct"] = (re.search(r"(?<![\w.])84(?:\.0)?(?![\w.])", text) is None and "paper_c" not in text
                          and bool(r["uncertainty"]))
    elif q["id"] == "fx-compare":
        out["correct"] = out["evidence_recall"] == 1.0
    out["citations_ok"] = [citation_ok(f) for f in r["findings"]]
    out["supported"] = sum(f["verification"] == "supported" for f in r["findings"])
    out["findings"] = len(r["findings"])
    return out


def fixture_part(out: Path, extractor_name: str) -> dict:
    from research_fixtures import write_papers
    from src.pipeline.rag_pipeline import RAGPipeline

    # The facts folder is kept: rewritten PDFs with the same text reuse their extraction
    # (and stored LLM output is validated again), so a rerun does not ask the model again
    folder = out / f"fixture_{extractor_name}"
    shutil.rmtree(folder / "raw", ignore_errors=True)
    paths = write_papers(folder / "raw")
    pipeline = RAGPipeline()
    for p in paths:
        pipeline.add_pdf(str(p))
    svc = ResearchService(pipeline, folder / "raw", folder / "research",
                          graph=LocalGraph(folder / "research" / "graph.json"), extractor=extractor_name)
    started = time.perf_counter()
    report = svc.backfill(extractor=get_extractor(extractor_name), progress=print)
    extract_s = time.perf_counter() - started
    facts = svc.kb.facts(set(svc.kb.docs()))
    scores = extraction_scores(facts)
    runs = {}
    for name, flags in CONFIGS:
        runs[name] = {}
        for q in FIXTURE_QUESTIONS:
            r = svc.ask(q["question"], q.get("sources"), **flags)
            runs[name][q["id"]] = {"score": score_fixture_question(q, r), "trace": {
                "plan": r["plan"], "hops": r["hops"], "findings": [{k: f[k] for k in ("kind", "text", "verification")}
                                                                   for f in r["findings"]],
                "uncertainty": r["uncertainty"], "searcher": r["searcher"]}}
    return {"extractor": extractor_name, "extract_seconds": round(extract_s, 1), "backfill": report,
            "failed_units": report["failed"], "scores": scores, "runs": runs,
            "rejected": sum(len(e["extraction"]["rejected"]) for d in svc.kb.docs()
                            for e in (svc.kb._load_doc(d) or {"extractions": {}})["extractions"].values())}


def part_found(part, chunks) -> bool:
    ev = normalize(part["evidence"])
    return any(c["source"] == part["file"] and ev in normalize(c["text"]) for c in chunks)


def corpus_part(out: Path, extractor_name: str, llm_units: int) -> dict:
    from src.pipeline.rag_pipeline import RAGPipeline
    from src.research.graph_retrieval import HybridSearch

    # Not wiped: the backfill is incremental, so a rerun reuses every passage already
    # extracted and retries only the failed ones
    folder = out / f"corpus_{extractor_name}"
    raw = pdfs()[0].parent
    pipeline = RAGPipeline()
    started = time.perf_counter()
    for p in pdfs():
        pipeline.add_pdf(str(p))
    index_s = time.perf_counter() - started
    svc = ResearchService(pipeline, raw, folder / "research", graph=LocalGraph(folder / "research" / "graph.json"),
                          extractor=extractor_name)
    started = time.perf_counter()
    report = svc.backfill(extractor=get_extractor(extractor_name), max_units=llm_units if extractor_name == "llm" else 0,
                          progress=print)
    extract_s = time.perf_counter() - started
    facts = svc.kb.facts(set(svc.kb.docs()))
    kinds = {}
    for f in facts:
        kinds[f.kind] = kinds.get(f.kind, 0) + 1
    cmap = svc.chunk_map()

    questions = json.loads(MULTI.read_text(encoding="utf-8")) + REAL_DEPENDENT
    runs = {}
    for name, flags in CONFIGS:
        runs[name] = {}
        for q in questions:
            r = svc.ask(q["question"], None, **flags)
            chunks = [cmap[e["chunk_id"]] for h in r["hops"] for e in h["evidence"] if e["chunk_id"] in cmap]
            parts = [part_found(p, chunks) for p in q["parts"]]
            entry = {"parts_found": parts, "all_parts": all(parts), "seconds": r["seconds"], "plan": r["plan"]["kind"],
                     "hops": [{k: h.get(k) for k in ("hop", "kind", "query", "stop_reason", "result")} |
                              {"evidence": [f"{e['source']} p.{e['page']} ({e.get('via')})" for e in h["evidence"]]}
                              for h in r["hops"]],
                     "findings": len(r["findings"]),
                     "supported": sum(f["verification"] == "supported" for f in r["findings"]),
                     "citations_ok": [citation_ok(f) for f in r["findings"]],
                     "uncertainty": r["uncertainty"]}
            if "bridge" in q:
                found = [normalize_name(h["result"]) for h in r["hops"] if h.get("result")]
                entry["bridge_found"] = any(b in found for b in q["bridge"])
            runs[name][q["id"]] = entry

    # Regression: research mode's plain hybrid search vs the pipeline itself, 68 questions
    main, gold = main_questions()
    hybrid = HybridSearch(pipeline)
    same, ranks_pipe, ranks_research = 0, {}, {}
    for q in main:
        a = pipeline.retrieve_context(q["question"])["chunks"]
        b = hybrid.search(q["question"], sorted(pipeline.files))["chunks"]
        same += [(c["source"], c["page"], c["text"]) for c in a] == [(c["source"], c["page"], c["text"]) for c in b]
        if q["type"] != "unanswerable":
            ranks_pipe[q["id"]] = first_hit(a, gold[q["id"]])
            ranks_research[q["id"]] = first_hit(b, gold[q["id"]])
    answerable = len(ranks_pipe)
    regression = {
        "questions": len(main), "identical_results": same,
        "pipeline_recall@3": round(sum(r is not None for r in ranks_pipe.values()) / answerable, 2),
        "research_hybrid_recall@3": round(sum(r is not None for r in ranks_research.values()) / answerable, 2),
    }
    return {"extractor": extractor_name, "llm_units": llm_units, "index_seconds": round(index_s, 1),
            "extract_seconds": round(extract_s, 1), "backfill": report, "facts": kinds,
            "graph": svc.graph.stats(), "runs": runs, "regression": regression,
            "questions": [q["id"] for q in questions]}


def table(rows, head):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


def write_report(details):
    lines = ["# Phase 5 evaluation: research mode", "",
             f"Run on {time.strftime('%Y-%m-%d')}. Real local models: bge-small embeddings, ms-marco-MiniLM "
             "reranker, llama3.2:3b (Ollama) where the llm extractor is used. Separate test location; "
             "data/ and earlier results untouched.", "",
             "Two kinds of numbers, never to be mixed:", "",
             "- **Fixture** (Part A): five synthetic one-page papers written for the tests. They show the "
             "mechanism works on clearly written text. They are not a claim about real papers.",
             "- **Real corpus** (Part B): the 5 arXiv papers of data/raw/eval with hand-labelled questions. "
             "Small samples: 10 two-part and 2 dependent questions.", ""]
    lines += ["## A. Fixture papers (real models)", ""]
    for fx in details["fixture"]:
        s = fx["scores"]
        lines += [f"### Extractor: {fx['extractor']}", "",
                  f"Extraction: {fx['extract_seconds']} s for 5 passages; failed passages: {fx['failed_units']}; "
                  f"items rejected by validation: {fx['rejected']}.", ""]
        lines += table([[k, s[k]["precision"], s[k]["recall"], s[k]["f1"], f"{s[k]['tp']}/{s[k]['gold']}"]
                        for k in ("entities", "relations", "experiments")],
                       ["Extraction", "Precision", "Recall", "F1", "Found / gold"])
        lines += ["", f"Entity resolution accuracy: {s['entity_resolution_accuracy']} "
                      f"({'; '.join(s['entity_resolution'])}). Aliases extracted: {s['aliases'] or 'none'}.", ""]
        rows = []
        for name, _ in CONFIGS:
            run = fx["runs"][name]
            sc = [run[q["id"]]["score"] for q in FIXTURE_QUESTIONS]
            cites = [ok for x in sc for ok in x["citations_ok"]]
            rows.append([name, sum(x["correct"] for x in sc), round(sum(x["evidence_recall"] for x in sc) / len(sc), 2),
                         run["fx-conflict"]["score"]["contradiction"]["f1"],
                         f"{sum(cites)}/{len(cites)}",
                         round(sum(x["seconds"] for x in sc) / len(sc), 2)])
        lines += table(rows, ["Configuration", f"Correct (of {len(FIXTURE_QUESTIONS)})", "Evidence recall",
                              "Contradiction F1", "Citations pass source+quote", "Mean s"])
        lines += ["", "| Question | " + " | ".join(n for n, _ in CONFIGS) + " |", "|---|" + "---|" * len(CONFIGS)]
        for q in FIXTURE_QUESTIONS:
            lines.append(f"| {q['id']} | " + " | ".join(
                ("correct" if fx["runs"][n][q["id"]]["score"]["correct"] else "wrong") +
                f" ({fx['runs'][n][q['id']]['score']['status']})" for n, _ in CONFIGS) + " |")
        lines.append("")

    cp = details["corpus"]
    lines += ["## B. Real corpus", "",
              f"Extractor: {cp['extractor']}" + (f" (first {cp['llm_units']} passages per paper)" if cp["llm_units"] else "")
              + f". Index {cp['index_seconds']} s, extraction {cp['extract_seconds']} s. Facts: {cp['facts']}. "
              f"Graph: {cp['graph']}.", ""]
    multi = [q for q in cp["questions"] if q.startswith("m-")]
    dep = [q for q in cp["questions"] if q.startswith("d-")]
    rows = []
    for name, _ in CONFIGS:
        run = cp["runs"][name]
        parts = [p for q in multi for p in run[q]["parts_found"]]
        dep_ok = [run[q]["all_parts"] for q in dep]
        bridges = [run[q].get("bridge_found", False) for q in dep]
        cites = [ok for q in cp["questions"] for ok in run[q]["citations_ok"]]
        secs = [run[q]["seconds"] for q in cp["questions"]]
        rows.append([name, f"{sum(parts)}/{len(parts)}", f"{sum(run[q]['all_parts'] for q in multi)}/{len(multi)}",
                     f"{sum(bridges)}/{len(bridges)}", f"{sum(dep_ok)}/{len(dep_ok)}",
                     f"{sum(cites)}/{len(cites)}" if cites else "no findings",
                     round(sum(secs) / len(secs), 2), round(percentile(secs, 0.95), 2)])
    lines += table(rows, ["Configuration", "Two-part: parts' evidence found", "Two-part: both parts",
                          "Dependent: bridge found", "Dependent: final evidence", "Findings' citations pass",
                          "Mean s", "P95 s"])
    reg = cp["regression"]
    lines += ["", f"Regression check (68 main questions): research-mode plain hybrid returned the identical chunks "
                  f"as the pipeline for {reg['identical_results']}/{reg['questions']} questions; Recall@3 "
                  f"{reg['research_hybrid_recall@3']} vs {reg['pipeline_recall@3']} (pipeline; README: 0.74).", ""]
    lines += ["## Not measured", "",
              "- Faithfulness of free text: there is no grounding / NLI model in this repository. Findings are "
              "checked by source, quote, number and entity checks only; sentences without a number or entity are "
              "labelled 'not verified'.",
              "- Entity / relation F1 and comparison / contradiction accuracy on real papers: no labels exist "
              "for them; only the fixture labels above.",
              "- Neo4j: the adapter is tested with a fake driver (fixed, parameterized Cypher); no Neo4j server "
              "was run here.", ""]
    RESULTS.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "researchlens_phase5_eval"))
    parser.add_argument("--fixture-extractors", nargs="*", default=["rules", "llm"])
    parser.add_argument("--corpus-extractor", default="rules", choices=["rules", "llm"])
    parser.add_argument("--skip-corpus", action="store_true", help="Part A only")
    parser.add_argument("--reuse-fixture", action="store_true", help="keep Part A of the last run")
    parser.add_argument("--llm-units", type=int, default=0, help="llm extractor: passages per paper (0 = all)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    details = {"fixture": [], "corpus": None, "args": vars(args)}
    if args.reuse_fixture and DETAILS.exists():
        # Part A of the previous run (same code, saved before Part B started)
        details["fixture"] = json.loads(DETAILS.read_text(encoding="utf-8"))["fixture"]
        print(f"Part A reused from {DETAILS}: {[f['extractor'] for f in details['fixture']]}")
    for name in ([] if args.reuse_fixture else args.fixture_extractors):
        print(f"\nPart A, fixture papers, extractor {name}", flush=True)
        details["fixture"].append(fixture_part(out, name))
        DETAILS.write_text(json.dumps(details, indent=1, default=str), encoding="utf-8")
        gc.collect()   # each part loads its own models; free them before the next
    if args.skip_corpus:
        DETAILS.write_text(json.dumps(details, indent=1, default=str), encoding="utf-8")
        print("Part A done (Part B skipped)")
        return
    print(f"\nPart B, real corpus, extractor {args.corpus_extractor}", flush=True)
    details["corpus"] = corpus_part(out, args.corpus_extractor, args.llm_units)
    DETAILS.write_text(json.dumps(details, indent=1, default=str), encoding="utf-8")
    write_report(details)
    print(f"\nWrote {RESULTS} and {DETAILS}")


if __name__ == "__main__":
    main()
