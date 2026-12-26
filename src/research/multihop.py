# Multi-document and multi-hop retrieval, with limits and a trace.
#
# Two kinds of question that need more than one search:
#
#   independent subquestions   "Compare Leaf and Leaf+": one search PER SUBJECT, each with
#                              its own share of the context, so one paper cannot crowd out
#                              the other. The searches do not depend on each other
#   dependent hops             "What does the model that extends Leaf reach on Hindi?":
#                              hop 1 finds the bridge ("Leaf+", from B); hop 2 is built FROM
#                              that result ("... Leaf+ (also: Leaf Plus) ... Hindi") and
#                              finds C. Hop 2 cannot be written before hop 1 has run
#
# Bridges are read from evidence, not guessed: an EXTENDS / VARIANT_OF / PROPOSES fact whose
# quote lies in a passage this hop retrieved (or, without stored facts, the same pattern
# matched in that passage).
#
# Limits: hops, retries per hop, repeated queries, total context, wall-clock time. Hitting
# one stops the run with what was found so far, and says what is missing.
# Every hop records: its query, the evidence ids it got, and why it stopped.

import re
import time

from config import settings as cfg
from src.research.documents import chunk_id_of
from src.research.extract import LANGUAGES, PATTERNS, SPLITS
from src.agent.decompose import split_question
from src.research.schemas import normalize_name

RELATION_WORDS = {
    "EXTENDS": r"extends|is\s+an?\s+extension\s+of|builds\s+on|was\s+built\s+on",
    "VARIANT_OF": r"is\s+an?\s+(?:\w+\s+)?variant\s+of",
}
NAME = r"[A-Z][A-Za-z0-9]*(?:[-+][A-Za-z0-9]*)*\+*"
DEPENDENT = re.compile(
    rf"\bthe\s+(?:model|method|system|approach|architecture)\s+(?:that|which)\s+"
    rf"(?P<rel>{'|'.join(RELATION_WORDS.values())})\s+(?P<target>{NAME})")
INTRODUCED = re.compile(rf"\bthe\s+paper\s+(?:that|which)\s+(?:introduced|introduces|proposed|proposes)\s+(?P<target>{NAME})")
COMPARE = re.compile(r"\b(compare|comparison|versus|vs\.?|differ|difference|better than|than)\b", re.I)


def constraints_of(question: str) -> dict:
    out = {}
    lang = next((l for l in LANGUAGES if re.search(rf"\b{l}\b", question, re.I)), None)
    if lang:
        out["language"] = lang
    split = next((v for k, v in SPLITS.items() if re.search(rf"\b{k}\b", question, re.I)), None)
    if split:
        out["split"] = split
    for metric in ("accuracy", "f1", "bleu", "exact match"):
        if re.search(rf"\b{metric}\b", question, re.I):
            out["metric"] = metric
    return out


def plan(question: str, resolution) -> dict:
    m = DEPENDENT.search(question)
    if m:
        rel = next(t for t, words in RELATION_WORDS.items() if re.fullmatch(words, m["rel"]))
        return {"kind": "dependent", "relation": rel, "target": m["target"], "phrase": m.group(0)}
    m = INTRODUCED.search(question)
    if m:
        return {"kind": "dependent", "relation": "PROPOSES", "target": m["target"], "phrase": m.group(0)}
    subjects = resolution.find_in(question, ordered=True) if resolution else []
    if len(subjects) >= 2 and COMPARE.search(question):
        return {"kind": "independent", "subjects": subjects}
    return {"kind": "single"}


class MultiHop:
    def __init__(self, searcher, scope_sources: list[str], facts: list, resolution, versions: dict,
                 max_hops=cfg.RESEARCH_MAX_HOPS, max_retries=cfg.RESEARCH_MAX_RETRIES,
                 max_context=cfg.RESEARCH_MAX_CONTEXT, time_budget_s=cfg.RESEARCH_TIME_BUDGET_S,
                 k=cfg.TOP_K, split: bool = True):
        self.searcher = searcher
        self.scope = sorted(scope_sources)
        self.facts = facts
        self.resolution = resolution
        self.versions = versions
        self.max_hops = max_hops
        self.max_retries = max_retries
        self.max_context = max_context
        self.time_budget_s = time_budget_s
        self.k = k
        self.split = split   # use the Phase 3 splitter for many-part questions
        self.hops = []
        self.queries = set()
        self.started = time.perf_counter()
        self.evidence = []

    # --- helpers ---

    def _expired(self):
        return time.perf_counter() - self.started > self.time_budget_s

    def _chunk_id(self, chunk):
        version = self.versions.get(chunk["source"])
        return chunk.get("chunk_id") or (chunk_id_of(version, chunk["page"], chunk["text"]) if version else None)

    def _names(self, name: str) -> list[str]:
        eid = self.resolution.lookup(name) if self.resolution else None
        names = self.resolution.names_of(eid) if eid else []
        return names or [name]

    # One search, with retries and the repeated-query guard. Returns (chunks, hop record)
    def _search(self, query: str, kind: str, budget: int, retry_queries=()):
        record = {"hop": len(self.hops) + 1, "kind": kind, "query": query, "attempts": [], "evidence": []}
        self.hops.append(record)
        if len(self.hops) > self.max_hops:
            record["stop_reason"] = "hop limit reached"
            return [], record
        for attempt, q in enumerate([query, *retry_queries][: self.max_retries + 1]):
            if self._expired():
                record["stop_reason"] = "time budget exhausted"
                return [], record
            norm = " ".join(q.lower().split())
            if norm in self.queries:
                record["attempts"].append({"query": q, "skipped": "repeated query"})
                continue
            self.queries.add(norm)
            found = self.searcher.search(q, self.scope, self.k)
            chunks = found["chunks"][:budget]
            record["attempts"].append({"query": q, "chunks": len(chunks), "info": found["info"]})
            if chunks:
                for c in chunks:
                    c["chunk_id"] = self._chunk_id(c)
                record["evidence"] = [{"chunk_id": c["chunk_id"], "source": c["source"], "page": c["page"],
                                       "via": c.get("via")} for c in chunks]
                return chunks, record
        record.setdefault("stop_reason", "repeated query" if all("skipped" in a for a in record["attempts"])
                          else "no evidence in scope")
        return [], record

    def _add(self, chunks):
        have = {c["chunk_id"] for c in self.evidence}
        for c in chunks:
            if len(self.evidence) >= self.max_context:
                return False
            if c["chunk_id"] not in have:
                self.evidence.append(c)
                have.add(c["chunk_id"])
        return True

    # The entity a relation links to `target`, read from the evidence of this hop
    def _bridge(self, relation: str, target: str, chunks: list[dict]):
        target_id = self.resolution.lookup(target) if self.resolution else None
        same = (lambda n: self.resolution.lookup(n) == target_id) if target_id else \
            (lambda n: normalize_name(n) == normalize_name(target))
        ids = {c["chunk_id"] for c in chunks}
        for f in self.facts:
            if f.kind != "relation" or f.data["type"] != relation or f.evidence.chunk_id not in ids:
                continue
            if relation == "PROPOSES" and same(f.data["tail"]):
                return {"value": f.doc_id, "fact": f}
            if relation != "PROPOSES" and same(f.data["tail"]):
                return {"value": f.data["head"], "fact": f}
        # No stored fact: the same patterns, on the retrieved passages themselves
        if relation in ("EXTENDS", "VARIANT_OF"):
            keys = ("extension", "extends") if relation == "EXTENDS" else ("variant",)
            for c in chunks:
                for key in keys:
                    for m in PATTERNS[key].finditer(" ".join(c["text"].split())):
                        if same(m["b"]):
                            return {"value": m["a"], "chunk": c, "quote": m.group(0)}
        return None

    # --- runs ---

    # One search, no plan: the "plain hybrid" baseline, with the same output shape
    def run_single(self, question: str) -> dict:
        return self.run(question, single=True)

    def run(self, question: str, single: bool = False) -> dict:
        self.started = time.perf_counter()
        p = {"kind": "single"} if single else plan(question, self.resolution)
        result = {"question": question, "plan": p, "scope": self.scope, "status": "complete",
                  "missing": [], "bridges": []}

        # No subjects recognized, but the question may still have several parts ("X, and Y?"):
        # the Phase 3 splitter (one LLM call; its parts must use the user's own words)
        if p["kind"] == "single" and not single and self.split:
            parts, calls = split_question(question)
            if len(parts) > 1:
                p = result["plan"] = {"kind": "independent", "parts": parts, "llm_calls": calls}

        if p["kind"] == "independent" and "parts" in p:
            share = max(1, self.max_context // len(p["parts"]))
            for part in p["parts"]:
                chunks, record = self._search(part, "independent", share)
                record["subject"] = part
                if chunks:
                    self._add(chunks)
                    record["stop_reason"] = "part evidence found"
                else:
                    result["status"] = "partial"
                    result["missing"].append(f"no evidence in the selected documents for: {part}")
        elif p["kind"] == "independent":
            share = max(1, self.max_context // len(p["subjects"]))
            names = {eid: self.resolution.entities[eid]["name"] for eid in p["subjects"]}
            for eid in p["subjects"]:
                name = names[eid]
                alias = [n for n in self.resolution.names_of(eid) if n != name]
                # The question about THIS subject only: the other subjects' names and the
                # comparison words are taken out, so one subject's search is not pulled
                # towards the other's papers
                rest = question
                for other, other_name in names.items():
                    if other != eid:
                        for n in sorted(self.resolution.names_of(other) or [other_name], key=len, reverse=True):
                            rest = re.sub(rf"(?<![\w+]){re.escape(n)}(?![\w+])", " ", rest)
                rest = COMPARE.sub(" ", rest)
                rest = re.sub(rf"(?<![\w+]){re.escape(name)}(?![\w+])", " ", rest)
                rest = " ".join(w for w in rest.split() if w.lower() not in ("and", "or", "with", "between"))
                q = f"{name} {rest}".strip() + (f" (also: {', '.join(alias)})" if alias else "")
                chunks, record = self._search(q, "independent", share, retry_queries=[f"{name} results"])
                record["subject"] = name
                if chunks:
                    self._add(chunks)
                    record["stop_reason"] = "subject evidence found"
                else:
                    result["status"] = "partial"
                    result["missing"].append(f"no evidence about {name} in the selected documents")
        elif p["kind"] == "dependent":
            target = p["target"]
            words = {"EXTENDS": "extension of", "VARIANT_OF": "variant of", "PROPOSES": "introduce"}[p["relation"]]
            q1 = f"Which model is an {words} {target}?" if p["relation"] != "PROPOSES" else f"We introduce {target}"
            chunks, record = self._search(q1, "dependent", self.max_context,
                                          retry_queries=[f"{target} {words}", f"{words} {' '.join(self._names(target))}"])
            bridge = self._bridge(p["relation"], target, chunks) if chunks else None
            if bridge is None:
                record["stop_reason"] = record.get("stop_reason") or "bridge not found in the evidence"
                result["status"] = "partial"
                result["missing"].append(f"no passage in the selected documents states which model "
                                         f"{p['relation'].lower().replace('_', ' ')} {target}")
            else:
                value = bridge["value"]
                record["stop_reason"] = "bridge found"
                record["result"] = value
                bridge_chunk = next((c for c in chunks if bridge.get("fact") and
                                     c["chunk_id"] == bridge["fact"].evidence.chunk_id), bridge.get("chunk"))
                self._add([bridge_chunk] if bridge_chunk else chunks[:1])
                result["bridges"].append({"relation": p["relation"], "target": target, "found": value,
                                          "evidence": bridge["fact"].evidence.model_dump() if bridge.get("fact")
                                          else {"source": bridge["chunk"]["source"], "page": bridge["chunk"]["page"],
                                                "quote": bridge["quote"]}})
                # Hop 2 is written from hop 1's result, with the bridge's known aliases
                names = self._names(value)
                rest = question.replace(p["phrase"], value)
                q2 = rest + (f" (also: {', '.join(n for n in names if n != value)})" if len(names) > 1 else "")
                chunks2, record2 = self._search(q2, "dependent", self.max_context - len(self.evidence),
                                                retry_queries=[f"{' '.join(names)} {' '.join(constraints_of(question).values())}"])
                record2["uses"] = value
                if chunks2:
                    self._add(chunks2)
                    record2["stop_reason"] = "evidence found"
                else:
                    result["status"] = "partial"
                    result["missing"].append(f"no evidence in the selected documents for: {rest}")
        else:
            chunks, record = self._search(question, "single", self.max_context)
            if chunks:
                self._add(chunks)
                record["stop_reason"] = "evidence found"
            else:
                result["status"] = "partial"
                result["missing"].append("no evidence in the selected documents")

        if any(h.get("stop_reason") in ("hop limit reached", "time budget exhausted") for h in self.hops):
            result["status"] = "partial"
        result["hops"] = self.hops
        result["evidence"] = self.evidence
        result["seconds"] = round(time.perf_counter() - self.started, 2)
        return result
