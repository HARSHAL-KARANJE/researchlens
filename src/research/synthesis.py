# Synthesis: findings built from the evidence, each one checked before it is shown.
#
# The findings are written by code, from stored facts whose quotes lie in the retrieved
# evidence: bridges ("Leaf+ is an extension of Leaf"), results ("Leaf+ reaches 84% ..."),
# computed changes ("+3 percentage points, 3.41% relative"), conflicts and gaps. Every
# finding carries its citations and goes through the verifier; its label is shown.
#
# Optionally (generate=True) the local LLM also writes a prose answer from the same
# evidence. Each of its sentences is checked the same way and labelled; a sentence that
# fails is marked unverified, never silently kept as fact.
#
# Nothing is invented to fill a gap: what is missing is said, with the document scope.

import re

import src.generation.llm as llm
from src.generation.compressor import split_sentences
from src.generation.prompt_builder import build_prompt
from src.pipeline.rag_pipeline import CITATION, check_citations
from src.research.compare import describe_setting, _v
from src.research.multihop import constraints_of


def _cite(evidence: dict) -> dict:
    return {k: evidence.get(k) for k in ("doc_id", "chunk_id", "source", "page", "quote")}


def _fact_cite(f) -> dict:
    e = f.evidence
    return {"doc_id": e.doc_id, "chunk_id": e.chunk_id, "source": e.source, "page": e.page_start, "quote": e.quote}


def _matches(data: dict, constraints: dict) -> bool:
    for k, v in constraints.items():
        have = data.get(k)
        if have is None or str(have).lower() != str(v).lower():
            return False
    return True


def _pct(value, unit):
    return f"{value:g}{'%' if unit in ('%', 'percent') else (' ' + unit if unit else '')}"


class Synthesizer:
    def __init__(self, verifier, resolution, facts: list, docs: dict):
        self.verifier = verifier
        self.resolution = resolution
        self.facts = facts
        self.docs = docs
        self.references = []   # [{"n", "source", "page", "doc_id", "chunk_id", "quote"}]

    def ref(self, cite: dict) -> int:
        for r in self.references:
            if (r["chunk_id"], r["quote"]) == (cite["chunk_id"], cite["quote"]):
                return r["n"]
        n = len(self.references) + 1
        self.references.append({"n": n, **cite})
        return n

    def finding(self, kind: str, text: str, cites: list[dict], derived=(), entities=()) -> dict:
        claim = {"text": text, "citations": cites, "derived": list(derived), "entities": list(entities)}
        verdict = self.verifier.verify(claim)
        marks = [self.ref(c) for c in cites]
        return {"kind": kind, "text": text, "refs": marks, "citations": cites,
                "verification": verdict["status"], "checks": verdict["checks"]}

    # --- the parts ---

    def bridge_findings(self, bridges: list[dict]) -> list[dict]:
        out = []
        for b in bridges:
            words = {"EXTENDS": "is an extension of", "VARIANT_OF": "is a variant of",
                     "PROPOSES": "is introduced in"}[b["relation"]]
            found = b["found"]
            if b["relation"] == "PROPOSES":
                found = self.docs.get(found, {}).get("source", found)
                text = f"{b['target']} {words} {found}."
            else:
                text = f"{found} {words} {b['target']}."
            ev = b["evidence"]
            cite = _cite({**ev, "page": ev.get("page") or ev.get("page_start")})
            out.append(self.finding("bridge", text, [cite],
                                    entities=[x for x in (b["found"], b["target"]) if b["relation"] != "PROPOSES" or x == b["target"]]))
        return out

    def result_findings(self, evidence: list[dict], models: list[str], constraints: dict) -> tuple[list, list]:
        ids = {c["chunk_id"] for c in evidence}
        wanted = {self.resolution.lookup(m) for m in models if self.resolution.lookup(m)}
        out, seen = [], set()
        for f in self.facts:
            if f.kind != "experiment" or f.evidence.chunk_id not in ids:
                continue
            d = f.data
            if wanted and self.resolution.lookup(d["model"]) not in wanted:
                continue
            if not _matches(d, constraints):
                continue
            key = (d["model"], d["value"], f.doc_id)
            if key in seen:
                continue
            seen.add(key)
            setting = describe_setting({k: d.get(k) for k in
                                        ("task", "metric", "unit", "dataset", "dataset_version", "split", "language", "conditions")})
            who = f" ({f.evidence.source} attributes this to {d['attributed_to']})" if d.get("attributed_to") else ""
            text = f"{d['model']} reaches {_pct(d['value'], d.get('unit'))} {d['metric']} ({setting}){who}."
            out.append(self.finding("result", text, [_fact_cite(f)], entities=[d["model"]]))
        missing = []
        if not out and (wanted or constraints):
            names = ", ".join(self.resolution.entities[w]["name"] for w in wanted) if wanted else "the subject"
            cond = ", ".join(f"{k} {v}" for k, v in constraints.items())
            missing.append(f"no result for {names}" + (f" with {cond}" if cond else "") + " in the evidence retrieved")
        return out, missing

    def improvement_findings(self, improvements: list[dict]) -> list[dict]:
        out = []
        for e in improvements:
            if e["status"] == "compared":
                c = e["change"]
                rel = (f", {c['relative_pct']:+g}% relative" if c["relative_pct"] is not None else f" ({c['note']})")
                text = (f"{e['model']} vs {e['baseline']} ({e['setting']}): {c['new']:g} vs {c['baseline']:g}, "
                        f"{c['absolute']:+g} {c['absolute_unit']}{rel}.")
                cites = [_cite({**e["new"], **self._ids(e["new"])}), _cite({**e["baseline_result"], **self._ids(e["baseline_result"])})]
                derived = [c["absolute"], abs(c["absolute"])] + ([c["relative_pct"], abs(c["relative_pct"])] if c["relative_pct"] is not None else [])
                out.append(self.finding("comparison", text, cites, derived=derived, entities=[e["model"], e["baseline"]]))
            else:
                text = f"{e['model']} vs {e['baseline']}: {e['status']}. {e['explanation']}"
                out.append(self.finding("comparison", text, [_cite({**e["new"], **self._ids(e["new"])})],
                                        entities=[e["model"]]))
        return out

    def conflict_findings(self, result: dict) -> list[dict]:
        out = []
        for c in result["conflicts"]:
            cites = [_cite({**r, **self._ids(r)}) for r in c["reports"]]
            out.append(self.finding("conflict", c["explanation"], cites, entities=[c["model"]]))
        for d in result["different_experiments"]:
            cites = [_cite({**r, **self._ids(r)}) for r in d["results"]]
            for c, r in zip(cites, d["results"]):
                c["quote"] = c.get("quote") or self._quote(r)
            out.append(self.finding("distinction", d["explanation"], cites, entities=[d["model"]]))
        return out

    def gap_findings(self, gaps: list[dict]) -> list[dict]:
        return [self.finding("gap", f"{g['type'].capitalize()}: {g['text']}", [_cite({**g, **self._ids(g)})])
                for g in gaps]

    # Fills doc_id / chunk_id / quote for a citation known by source, page and quote
    def _ids(self, row: dict) -> dict:
        for f in self.facts:
            if f.evidence.source == row.get("source") and f.evidence.page_start == row.get("page") and \
                    (not row.get("quote") or f.evidence.quote == row.get("quote")):
                if "value" in row and (f.kind != "experiment" or abs(f.data["value"] - float(row["value"])) > 1e-9):
                    continue
                return {"doc_id": f.evidence.doc_id, "chunk_id": f.evidence.chunk_id, "quote": row.get("quote") or f.evidence.quote}
        return {"doc_id": None, "chunk_id": None}

    def _quote(self, row):
        return self._ids(row).get("quote", "")

    # --- the optional LLM prose, sentence by sentence verified ---

    def llm_answer(self, question: str, evidence: list[dict]) -> dict:
        try:
            answer = llm.generate(build_prompt(question, evidence))
        except RuntimeError as e:
            return {"text": None, "error": str(e), "sentences": []}
        answer, cited = check_citations(answer, evidence)
        sentences = []
        for s in split_sentences(answer):
            pages = [(m.group(1).strip(), int(m.group(2))) for m in CITATION.finditer(s)]
            cites = []
            for c in evidence:
                if (c["source"], c["page"]) in pages:
                    cites.append({"doc_id": self._doc_of(c["source"]), "chunk_id": c["chunk_id"], "source": c["source"],
                                  "page": c["page"], "quote": " ".join(c["text"].split()[:60])})
            plain = CITATION.sub("", s)
            names = [self.resolution.entities[e]["name"] for e in self.resolution.find_in(plain)]
            verdict = self.verifier.verify({"text": plain, "citations": cites, "entities": names}) if cites else \
                {"status": "unsupported", "checks": [{"check": "source", "ok": False, "why": "no citation"}]}
            # The checks compare against the first words of each cited passage only when the
            # model gave no quote; re-check numbers against the whole passage
            if cites and verdict["status"] == "unsupported" and all(ch["check"] != "source" for ch in verdict["checks"]):
                full = [{**c, "quote": " ".join(next(x for x in evidence if x["chunk_id"] == c["chunk_id"])["text"].split()[:400])}
                        for c in cites]
                verdict = self.verifier.verify({"text": plain, "citations": full, "entities": names})
            sentences.append({"text": s, "verification": verdict["status"], "checks": verdict["checks"]})
        return {"text": answer, "sentences": sentences}

    def _doc_of(self, source):
        for doc_id, e in self.docs.items():
            if e["source"] == source:
                return doc_id
        return None


def uncertainty(scope_sources: list[str], missing: list[str]) -> str | None:
    if not missing:
        return None
    files = ", ".join(scope_sources) if scope_sources else "no documents"
    return (f"Insufficient evidence in the selected documents ({files}): " + "; ".join(missing) +
            ". Other documents were not searched.")


def question_models(question: str, resolution, bridges: list[dict]) -> list[str]:
    names = [resolution.entities[e]["name"] for e in resolution.find_in(question)]
    for b in bridges:
        if b["relation"] != "PROPOSES":
            names = [n for n in names if resolution.lookup(n) != resolution.lookup(b["target"])]
            names.append(b["found"])
    return names


def wants(question: str, *words) -> bool:
    return any(re.search(rf"\b{w}", question, re.I) for w in words)


__all__ = ["Synthesizer", "uncertainty", "question_models", "wants", "constraints_of", "_v"]
