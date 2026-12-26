# Research mode as one service, used by the CLI and the API. Opt-in: the ordinary
# /ask and CLI paths never touch it.
#
# One service per process holds what is expensive or shared: the RAG pipeline (its models),
# the knowledge base and the graph connection. Everything that belongs to one request
# (scope, resolution, hops, findings) is built inside that request and never kept on the
# service, so two requests cannot see each other's state. The answer cache is keyed by
# the question, the exact document scope, the options and the knowledge-base state, so an
# entry made with a paper in scope is never served to a request without it.

import threading
from collections import OrderedDict
from pathlib import Path

from config import settings as cfg
from src.research import compare
from src.research.documents import doc_id_of
from src.research.extract import get_extractor
from src.research.graph import open_graph
from src.research.graph_retrieval import GraphAssistedSearch, HybridSearch
from src.research.knowledge import KnowledgeBase
from src.research.multihop import MultiHop, constraints_of
from src.research.report import build_pdf
from src.research.resolve import Resolution
from src.research.synthesis import Synthesizer, question_models, uncertainty, wants
from src.research.verify import CheckVerifier

CACHE_SIZE = 64


class ScopeError(ValueError):
    pass


class ResearchService:
    def __init__(self, pipeline, raw_dir: str | Path = cfg.RAW_DIR, folder: str | Path = cfg.RESEARCH_DIR,
                 backend: str = cfg.GRAPH_BACKEND, extractor: str = cfg.RESEARCH_EXTRACTOR, graph="config"):
        self.pipeline = pipeline
        self.raw_dir = Path(raw_dir)
        self.kb = KnowledgeBase(folder)
        self.extractor_name = extractor
        if graph == "config":
            self.graph, self.graph_reason = open_graph(backend, folder, cfg.NEO4J_URI, cfg.NEO4J_USER,
                                                       cfg.NEO4J_PASSWORD, cfg.NEO4J_DATABASE)
        else:
            # Given directly (tests); None means unavailable
            self.graph, self.graph_reason = graph, (None if graph is not None else "graph unavailable")
        self.lock = threading.Lock()      # writes (backfill) vs reads
        self.cache = OrderedDict()
        self._chunk_map = None
        self._state = 0                   # bumped by every backfill: invalidates the cache

    # --- state ---

    def capabilities(self) -> dict:
        missing = ["semantic grounding (NLI) model"]
        if self.graph is None:
            missing.insert(0, f"graph traversal: {self.graph_reason}")
        return {
            "graph": self.graph is not None,
            "graph_backend": getattr(self.graph, "backend", None),
            "graph_reason": self.graph_reason,
            "extractor": self.extractor_name,
            "verifier": CheckVerifier.name,
            "semantic": CheckVerifier.semantic,
            "missing": missing,
        }

    def status(self) -> dict:
        return {
            "documents": {e["source"]: {k: e[k] for k in ("version_id", "status", "units", "failed_units", "extractor")}
                          for e in self.kb.docs().values()},
            "indexed": sorted(self.pipeline.files),
            "not_extracted": sorted(set(self.pipeline.files) - {e["source"] for e in self.kb.docs().values()}),
            "stale": self.kb.stale(self.raw_dir),
            "graph": self.graph.stats() if self.graph is not None else None,
            "capabilities": self.capabilities(),
        }

    def backfill(self, sources=None, max_units: int = 0, extractor=None, progress=print) -> dict:
        ex = extractor or get_extractor(self.extractor_name)
        with self.lock:
            report = self.kb.backfill(self.pipeline, self.raw_dir, ex, self.graph, max_units, sources, progress)
            self._chunk_map = None
            self._state += 1
            self.cache.clear()
        return report

    def chunk_map(self):
        if self._chunk_map is None:
            self._chunk_map = self.kb.chunk_map(self.pipeline)
        return self._chunk_map

    # --- one request ---

    def _scope(self, sources):
        indexed = set(self.pipeline.files)
        if sources:
            unknown = sorted(set(sources) - indexed)
            if unknown:
                raise ScopeError(f"not indexed: {', '.join(unknown)}")
            chosen = sorted(set(sources))
        else:
            chosen = sorted(indexed)
        stale = set(self.kb.stale(self.raw_dir))
        with_facts = {e["source"] for e in self.kb.docs().values()}
        # Facts only from documents whose extraction matches the current file
        fact_docs = {doc_id_of(s) for s in chosen if s in with_facts and s not in stale}
        warnings = []
        if stale & set(chosen):
            warnings.append(f"stale facts ignored (run backfill): {', '.join(sorted(stale & set(chosen)))}")
        if set(chosen) - with_facts:
            warnings.append(f"no extracted facts yet (run backfill): {', '.join(sorted(set(chosen) - with_facts))}")
        return chosen, fact_docs, warnings

    def ask(self, question: str, sources=None, use_graph: bool = True, multihop: bool = True,
            require_graph: bool = False, generate: bool = False, include_report_parts: bool = False) -> dict:
        chosen, fact_docs, warnings = self._scope(sources)
        key = (question.strip(), tuple(chosen), use_graph, multihop, require_graph, generate,
               include_report_parts, self._state)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return {**self.cache[key], "cached": True}

            facts = self.kb.facts(fact_docs)
            docs = {d: e for d, e in self.kb.docs().items() if d in fact_docs}
            resolution = Resolution(facts)
            chunk_map = self.chunk_map()
            if use_graph:
                searcher = GraphAssistedSearch(self.pipeline, self.kb, self.graph, resolution, cfg.GRAPH_MAX_DEPTH,
                                               self.graph_reason, require_graph)
                searcher._chunks = chunk_map
            else:
                searcher = HybridSearch(self.pipeline)
            versions = {e["source"]: e["version_id"] for e in self.kb.docs().values()}

            if multihop:
                run = MultiHop(searcher, chosen, facts, resolution, versions).run(question)
            else:
                run = MultiHop(searcher, chosen, facts, resolution, versions, max_hops=1).run_single(question)

            verifier = CheckVerifier(chunk_map, fact_docs, resolution)
            synth = Synthesizer(verifier, resolution, facts, docs)
            findings = synth.bridge_findings(run["bridges"])
            models = question_models(question, resolution, run["bridges"])
            results, missing = synth.result_findings(run["evidence"], models, constraints_of(question))
            findings += results
            df = compare.matrix(facts, resolution, docs)
            improvements = compare.improvements(df, facts, resolution)
            if models:
                ids = {resolution.lookup(m) for m in models}
                improvements = [e for e in improvements
                                if resolution.lookup(e["model"]) in ids or resolution.lookup(e["baseline"]) in ids]
            contra = compare.contradictions(df)
            if include_report_parts or wants(question, "improv", "gain", "better", "compar", "vs", "versus", "over"):
                findings += synth.improvement_findings(improvements)
            if include_report_parts or wants(question, "conflict", "disagree", "contradict", "consistent", "report"):
                findings += synth.conflict_findings(contra)
            gap_list = compare.gaps(df, facts, resolution)
            if include_report_parts or wants(question, "gap", "limitation", "future", "open"):
                findings += synth.gap_findings(gap_list)
            prose = synth.llm_answer(question, run["evidence"]) if generate and run["evidence"] else None

            missing = run["missing"] + [m for m in missing if m not in run["missing"]]
            if not any(f["verification"] == "supported" for f in findings) and not missing:
                missing.append("no verified finding answers the question")
            result = {
                "question": question,
                "scope": chosen,
                "status": run["status"] if not missing else "partial",
                "plan": run["plan"],
                "hops": run["hops"],
                "findings": findings,
                "references": synth.references,
                "uncertainty": uncertainty(chosen, missing),
                "missing": missing,
                "warnings": warnings,
                "entities": {
                    "resolved": [{"name": e["name"], "type": e["type"], "names": e["names"], "documents": e["documents"]}
                                 for e in resolution.entities.values() if len(e["names"]) > 1],
                    "unresolved": resolution.unresolved,
                },
                "prose": prose,
                "searcher": searcher.name if use_graph and self.graph is not None else "hybrid",
                "capabilities": self.capabilities(),
                "seconds": run["seconds"],
                "cached": False,
            }
            if include_report_parts:
                result["matrix"] = compare.table_for_report(df)
                result["documents"] = [{"source": e["source"], "title": e.get("title")} for e in docs.values()]
            self.cache[key] = result
            if len(self.cache) > CACHE_SIZE:
                self.cache.popitem(last=False)
            return result

    def report(self, question: str, path: str | Path, sources=None, use_graph=True, generate=False) -> dict:
        result = self.ask(question, sources, use_graph, True, False, generate, include_report_parts=True)
        data = {**result, "title": f"ResearchLens report: {question}",
                "prose": (result["prose"] or {}).get("sentences") if result.get("prose") else None}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        build_pdf(data, str(path))
        return {"path": str(path), "result": result}
