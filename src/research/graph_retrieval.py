# Retrieval for research mode. Two searchers with one interface:
#
#   HybridSearch          the existing pipeline: BM25 + vectors + RRF + cross-encoder
#   GraphAssistedSearch   1. link the entities named in the query (resolve.find_in)
#                         2. traverse the graph from them, depth-limited, in scope only
#                         3. recover the ORIGINAL passages the walked relationships rest on
#                         4. merge them with the hybrid results and rerank all of them with
#                            the same cross-encoder, one passage per parent
#
# search(query, scope_sources, k) -> {"chunks": [...], "info": {...}}
# The document scope is applied in every step: the hybrid search gets the in-scope files,
# the traversal follows only in-scope support, recovered passages are filtered again.
#
# Graph unavailable (off, Neo4j down): GraphAssistedSearch falls back to hybrid and says so
# in info["missing"]. With require_graph=True it raises instead, so a test that is about the
# graph can never pass on the fallback.

from config.settings import RERANK_MIN, TOP_K
from src.research.documents import doc_id_of


class GraphRequired(RuntimeError):
    pass


def _key(chunk: dict):
    return (chunk["source"], chunk["page"], hash(chunk["text"]))


class HybridSearch:
    name = "hybrid"

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def search(self, query: str, scope_sources: list[str], k: int = TOP_K) -> dict:
        if not scope_sources:
            return {"chunks": [], "info": {"searcher": self.name, "reason": "empty scope"}}
        found = self.pipeline.retrieve_context(query, k, sorted(scope_sources))
        chunks = [{**c, "via": "hybrid"} for c in found["chunks"] if c["source"] in scope_sources]
        return {"chunks": chunks, "info": {"searcher": self.name, "steps": [s["step"] for s in found["trace"]]}}


class GraphAssistedSearch:
    name = "hybrid+graph"

    def __init__(self, pipeline, kb, graph, resolution, depth: int = 2, unavailable: str | None = None,
                 require_graph: bool = False):
        self.pipeline = pipeline
        self.kb = kb
        self.graph = graph
        self.resolution = resolution
        self.depth = depth
        self.unavailable = unavailable
        self.require_graph = require_graph
        self.hybrid = HybridSearch(pipeline)
        self._chunks = None

    def chunk_map(self):
        if self._chunks is None:
            self._chunks = self.kb.chunk_map(self.pipeline)
        return self._chunks

    def search(self, query: str, scope_sources: list[str], k: int = TOP_K) -> dict:
        base = self.hybrid.search(query, scope_sources, k)
        if self.graph is None:
            reason = self.unavailable or "no graph"
            if self.require_graph:
                raise GraphRequired(f"graph-assisted retrieval required, but the graph is unavailable: {reason}")
            base["info"].update(searcher="hybrid (graph fallback)", missing=["graph traversal"], reason=reason)
            return base

        scope = {doc_id_of(s) for s in scope_sources}
        linked = self.resolution.find_in(query)
        keys = sorted({key for eid in linked for key in self.resolution.entities[eid]["keys"]})
        walk = self.graph.traverse(keys, scope, self.depth) if keys else {"start": [], "nodes": {}, "edges": []}

        # Passages behind the walked relationships, in scope, each once
        chunk_ids = []
        for edge in walk["edges"]:
            for s in edge["support"]:
                doc, chunk_id, _ = s.split("|")
                if doc in scope and chunk_id not in chunk_ids:
                    chunk_ids.append(chunk_id)
        recovered = []
        stale = []
        for cid in chunk_ids:
            unit = self.chunk_map().get(cid)
            if unit is None:
                stale.append(cid)   # graph points at a passage the index no longer has
            elif unit["source"] in scope_sources:
                recovered.append({"source": unit["source"], "page": unit["page"], "text": unit["text"],
                                  "section": unit.get("section"), "kind": unit.get("kind"),
                                  "label": unit.get("label"), "chunk_id": cid, "via": "graph"})

        # Merge, one per passage, rerank everything with the same cross-encoder
        merged = {}
        for c in base["chunks"] + recovered:
            merged.setdefault(_key(c), c)
        candidates = list(merged.values())
        reranker = self.pipeline.reranker
        if reranker is not None and candidates:
            scores = reranker.score(query, [c["text"] for c in candidates])
            for c, s in zip(candidates, scores):
                c["rerank"] = float(s)
                c.setdefault("score", float(s))
            candidates = [c for c in candidates if c["rerank"] >= RERANK_MIN or c["via"] == "graph"]
            candidates.sort(key=lambda c: c["rerank"], reverse=True)
        # Graph passages are kept even under the cut-off: they were reached by a relation,
        # not by wording, and their relevance is decided by the hop that asked for them
        chunks = candidates[:k + min(len(recovered), k)]
        info = {
            "searcher": self.name, "backend": getattr(self.graph, "backend", "?"),
            "linked_entities": [self.resolution.entities[e]["name"] for e in linked],
            "paths": [{"type": e["type"], "from": e["from"], "to": e["to"],
                       "support": [s.split("|")[1] for s in e["support"]]} for e in walk["edges"][:30]],
            "graph_passages": len(recovered),
            "hybrid_passages": len(base["chunks"]),
        }
        if stale:
            info["stale_graph_passages"] = len(stale)
        return {"chunks": chunks, "info": info}
