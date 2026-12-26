# The knowledge graph: a projection of the stored facts, with two interchangeable backends.
#
#   LocalGraph   a JSON file under data/research (always available, no server)
#   Neo4jGraph   an optional local Neo4j server (pip install neo4j; see README)
#
# Both receive the SAME projection (project()) and answer the SAME traversal, so a test of
# one describes the other. Schema (labels, relationship types, properties):
#
#   (:Paper      {id, version_id, source, title})
#   (:Entity     {id, key, type})                 key = normalize_name(name), one node per key
#   (:Experiment {id, doc_id, model_key, metric, value, unit, dataset, dataset_version,
#                 language, split, task, conditions, attributed_to, chunk_id, page, quote})
#
#   (:Paper)-[:PROPOSES]->(:Entity)
#   (:Entity)-[:EXTENDS | VARIANT_OF | USES | EVALUATED_ON]->(:Entity)
#   (:Entity)-[:ALIAS_OF]->(:Entity)              alias -> name, from an alias statement
#   (:Entity)-[:HAS_RESULT]->(:Experiment)-[:REPORTED_IN]->(:Paper)
#   (:Entity)-[:MENTIONED_IN {names}]->(:Paper)
#
# Every relationship has `support`: a list of "doc_id|chunk_id|fact_id" strings, one per
# source that states it. So
#   - a relationship two papers state survives when one of them is removed
#   - a traversal in a document scope only follows relationships with support in scope,
#     and returns only the in-scope support (no out-of-scope chunk id or quote leaks)
#   - writing a document is repeatable: its old support is removed, then written again
#
# Constraints: Paper.id, Entity.id and Experiment.id are unique.

import json
import os
import tempfile
from collections import defaultdict, deque
from pathlib import Path

from src.research.schemas import normalize_name

LINKS = ("PROPOSES", "EXTENDS", "VARIANT_OF", "USES", "EVALUATED_ON", "ALIAS_OF",
         "HAS_RESULT", "REPORTED_IN", "MENTIONED_IN")
EXPERIMENT_FIELDS = ("metric", "value", "unit", "dataset", "dataset_version", "language", "split",
                     "task", "conditions", "attributed_to", "model_version")
MAX_DEPTH = 4


class GraphUnavailable(RuntimeError):
    pass


def entity_id(key: str) -> str:
    return "ent:" + key


def support_of(fact) -> str:
    return f"{fact.doc_id}|{fact.evidence.chunk_id}|{fact.fact_id}"


def doc_of(support: str) -> str:
    return support.split("|", 1)[0]


# Facts of one document -> nodes and edges to write. Pure, so both backends get the same
def project(doc: dict, facts: list) -> dict:
    nodes = {"Paper": [{"id": doc["doc_id"], "version_id": doc["version_id"],
                        "source": doc["source"], "title": doc.get("title", "")}],
             "Entity": {}, "Experiment": []}
    edges = defaultdict(set)   # (type, from, to) -> support strings
    names = defaultdict(set)   # entity id -> names as written in this document

    def entity(name, kind=None):
        key = normalize_name(name)
        if not key:
            return None
        eid = entity_id(key)
        node = nodes["Entity"].setdefault(eid, {"id": eid, "key": key, "type": None})
        if node["type"] is None and kind:
            node["type"] = kind   # the first stated type wins
        names[eid].add(name)
        return eid

    for f in facts:
        d, s = f.data, support_of(f)
        if f.kind == "entity":
            e = entity(d["name"], d["type"])
            edges[("MENTIONED_IN", e, doc["doc_id"])].add(s)
        elif f.kind == "relation":
            tail = entity(d["tail"])
            if d["head"] == "PAPER":
                edges[("PROPOSES", doc["doc_id"], tail)].add(s)
            else:
                edges[(d["type"], entity(d["head"]), tail)].add(s)
        elif f.kind == "alias":
            a, b = entity(d["alias"]), entity(d["name"])
            if a != b:
                edges[("ALIAS_OF", a, b)].add(s)
        elif f.kind == "experiment":
            model = entity(d["model"], "MODEL")
            node = {"id": "exp:" + f.fact_id, "doc_id": f.doc_id, "model_key": normalize_name(d["model"]),
                    "model": d["model"], "chunk_id": f.evidence.chunk_id, "page": f.evidence.page_start,
                    "quote": f.evidence.quote}
            node.update({k: d.get(k) for k in EXPERIMENT_FIELDS})
            nodes["Experiment"].append(node)
            edges[("HAS_RESULT", model, node["id"])].add(s)
            edges[("REPORTED_IN", node["id"], doc["doc_id"])].add(s)
            if d.get("dataset"):
                ds = entity(d["dataset"], "DATASET")
                edges[("EVALUATED_ON", model, ds)].add(s)
                edges[("MENTIONED_IN", ds, doc["doc_id"])].add(s)
    for eid in names:
        key = ("MENTIONED_IN", eid, doc["doc_id"])
        if key not in edges:
            # Named only inside a relation / alias / result: still mentioned, with that support
            edges[key] = {s for (t, a, b), sup in edges.items() if eid in (a, b) for s in sup}
    for node in nodes["Entity"].values():
        node["type"] = node["type"] or "MODEL"
    return {
        "doc_id": doc["doc_id"],
        "nodes": {"Paper": nodes["Paper"], "Entity": list(nodes["Entity"].values()),
                  "Experiment": nodes["Experiment"]},
        "edges": [{"type": t, "from": a, "to": b, "support": sorted(sup),
                   **({"names": sorted(names[a])} if t == "MENTIONED_IN" else {})}
                  for (t, a, b), sup in sorted(edges.items())],
    }


class LocalGraph:
    backend = "local"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.nodes, self.edges = {}, {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.nodes = data["nodes"]
            self.edges = {tuple(k.split("\t")): v for k, v in data["edges"].items()}

    def available(self) -> bool:
        return True

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"nodes": self.nodes, "edges": {"\t".join(k): v for k, v in sorted(self.edges.items())}}
        # Write-then-rename: a crash mid-write never leaves a half file
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def remove_document(self, doc_id: str, save: bool = True):
        for key in list(self.edges):
            edge = self.edges[key]
            edge["support"] = [s for s in edge["support"] if doc_of(s) != doc_id]
            if not edge["support"]:
                del self.edges[key]
        for nid in list(self.nodes):
            node = self.nodes[nid]
            if node["label"] in ("Paper", "Experiment") and (node.get("doc_id") or nid) == doc_id:
                del self.nodes[nid]
        # An entity no remaining paper mentions is gone
        mentioned = {k[1] for k in self.edges if k[0] == "MENTIONED_IN"}
        for nid in [n for n, v in self.nodes.items() if v["label"] == "Entity" and n not in mentioned]:
            del self.nodes[nid]
        if save:
            self._save()

    def write_document(self, projection: dict):
        self.remove_document(projection["doc_id"], save=False)
        for label, items in projection["nodes"].items():
            for item in items:
                if label == "Entity" and item["id"] in self.nodes:
                    continue   # first writer keeps the type; the key is the identity
                self.nodes[item["id"]] = {"label": label, **item}
        for e in projection["edges"]:
            key = (e["type"], e["from"], e["to"])
            edge = self.edges.setdefault(key, {"support": []})
            edge["support"] = sorted(set(edge["support"]) | set(e["support"]))
            if "names" in e:
                edge["names"] = sorted(set(edge.get("names", [])) | set(e["names"]))
        self._save()

    def stats(self) -> dict:
        labels = defaultdict(int)
        for n in self.nodes.values():
            labels[n["label"]] += 1
        types = defaultdict(int)
        for k in self.edges:
            types[k[0]] += 1
        return {"nodes": dict(labels), "relationships": dict(types)}

    # Breadth-first from the entities with these keys, following relationships (either
    # direction) that have support inside the scope. Returns the relationships walked,
    # each with its in-scope support only, and the nodes they touch
    def traverse(self, keys: list[str], scope: set[str], depth: int = 2, limit: int = 200) -> dict:
        depth = max(1, min(int(depth), MAX_DEPTH))
        adjacency = defaultdict(list)
        for (t, a, b), edge in self.edges.items():
            support = [s for s in edge["support"] if doc_of(s) in scope]
            if support:
                adjacency[a].append((t, a, b, support))
                adjacency[b].append((t, a, b, support))
        start = [entity_id(k) for k in keys if entity_id(k) in self.nodes]
        seen, walked = set(start), {}
        queue = deque((n, 0) for n in start)
        while queue and len(walked) < limit:
            node, d = queue.popleft()
            if d >= depth:
                continue
            for t, a, b, support in adjacency[node]:
                walked.setdefault((t, a, b), support)
                other = b if node == a else a
                if other not in seen:
                    seen.add(other)
                    queue.append((other, d + 1))
        nodes = {n: self.nodes[n] for n in seen if n in self.nodes}
        return {
            "start": start,
            "nodes": nodes,
            "edges": [{"type": t, "from": a, "to": b, "support": s} for (t, a, b), s in walked.items()],
        }


class Neo4jGraph:
    """Same interface as LocalGraph, on a local Neo4j server. Every query is a fixed
    string with parameters; nothing a model or a paper wrote is ever put into Cypher."""
    backend = "neo4j"

    CONSTRAINTS = [
        "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (n:Paper) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT experiment_id IF NOT EXISTS FOR (n:Experiment) REQUIRE n.id IS UNIQUE",
    ]
    # Remove one document's support everywhere, then whatever is left without support
    REMOVE = [
        "MATCH ()-[r]->() WHERE any(s IN r.support WHERE s STARTS WITH $prefix) "
        "SET r.support = [s IN r.support WHERE NOT s STARTS WITH $prefix]",
        "MATCH ()-[r]->() WHERE size(r.support) = 0 DELETE r",
        "MATCH (n:Experiment {doc_id: $doc_id}) DETACH DELETE n",
        "MATCH (n:Paper {id: $doc_id}) DETACH DELETE n",
        "MATCH (n:Entity) WHERE NOT (n)-[:MENTIONED_IN]->(:Paper) DETACH DELETE n",
    ]
    WRITE_NODES = {
        "Paper": "UNWIND $rows AS row MERGE (n:Paper {id: row.id}) SET n += row",
        "Entity": "UNWIND $rows AS row MERGE (n:Entity {id: row.id}) ON CREATE SET n += row",
        "Experiment": "UNWIND $rows AS row MERGE (n:Experiment {id: row.id}) SET n += row",
    }
    # One fixed query per relationship type (a type cannot be a parameter in Cypher)
    WRITE_EDGE = (
        "UNWIND $rows AS row MATCH (a {{id: row.from}}) MATCH (b {{id: row.to}}) "
        "MERGE (a)-[r:{type}]->(b) "
        "SET r.support = [s IN coalesce(r.support, []) WHERE NOT s IN row.support] + row.support, "
        "r.names = CASE WHEN row.names IS NULL THEN r.names ELSE row.names END"
    )
    # depth is validated to an int in 1..MAX_DEPTH before it is placed in the pattern
    TRAVERSE = (
        "MATCH (s:Entity) WHERE s.key IN $keys "
        "MATCH p = (s)-[*1..{depth}]-(n) "
        "WHERE all(r IN relationships(p) WHERE any(x IN r.support WHERE split(x, '|')[0] IN $scope)) "
        "WITH p LIMIT $limit UNWIND relationships(p) AS r "
        "RETURN DISTINCT type(r) AS type, startNode(r).id AS from, endNode(r).id AS to, "
        "[x IN r.support WHERE split(x, '|')[0] IN $scope] AS support, "
        "properties(startNode(r)) AS a, labels(startNode(r))[0] AS a_label, "
        "properties(endNode(r)) AS b, labels(endNode(r))[0] AS b_label"
    )
    START = "MATCH (s:Entity) WHERE s.key IN $keys RETURN s.id AS id"
    STATS = ("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count",
             "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count")

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j", driver=None):
        self.database = database
        if driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as e:
                raise GraphUnavailable("the neo4j package is not installed (pip install neo4j)") from e
            if not password:
                raise GraphUnavailable("RESEARCHLENS_NEO4J_PASSWORD is not set")
            driver = GraphDatabase.driver(uri, auth=(user, password))
        self.driver = driver
        try:
            self.driver.verify_connectivity()
            for q in self.CONSTRAINTS:
                self._run(q)
        except GraphUnavailable:
            raise
        except Exception as e:
            raise GraphUnavailable(f"Neo4j is not reachable at {uri}: {type(e).__name__}") from e

    def available(self) -> bool:
        return True

    def _run(self, query: str, **params):
        records, _, _ = self.driver.execute_query(query, params, database_=self.database)
        return records

    def remove_document(self, doc_id: str):
        for q in self.REMOVE:
            self._run(q, prefix=doc_id + "|", doc_id=doc_id)

    def write_document(self, projection: dict):
        self.remove_document(projection["doc_id"])
        for label, rows in projection["nodes"].items():
            if rows:
                self._run(self.WRITE_NODES[label], rows=rows)
        by_type = defaultdict(list)
        for e in projection["edges"]:
            by_type[e["type"]].append({"from": e["from"], "to": e["to"], "support": e["support"],
                                       "names": e.get("names")})
        for t, rows in by_type.items():
            if t not in LINKS:
                raise ValueError(f"unknown relationship type {t}")
            self._run(self.WRITE_EDGE.format(type=t), rows=rows)

    def stats(self) -> dict:
        nodes = {r["label"]: r["count"] for r in self._run(self.STATS[0])}
        rels = {r["type"]: r["count"] for r in self._run(self.STATS[1])}
        return {"nodes": nodes, "relationships": rels}

    def traverse(self, keys: list[str], scope: set[str], depth: int = 2, limit: int = 200) -> dict:
        depth = max(1, min(int(depth), MAX_DEPTH))
        start = [r["id"] for r in self._run(self.START, keys=list(keys))]
        rows = self._run(self.TRAVERSE.format(depth=depth), keys=list(keys), scope=sorted(scope), limit=limit)
        nodes, edges = {}, []
        for r in rows:
            nodes[r["from"]] = {"label": r["a_label"], **r["a"]}
            nodes[r["to"]] = {"label": r["b_label"], **r["b"]}
            edges.append({"type": r["type"], "from": r["from"], "to": r["to"], "support": list(r["support"])})
        for s in start:
            nodes.setdefault(s, {"label": "Entity", "id": s})
        return {"start": start, "nodes": nodes, "edges": edges}


# The configured graph, or (None, reason) when it is off or cannot be reached
def open_graph(backend: str, folder: str | Path, uri=None, user=None, password=None, database="neo4j"):
    if backend in ("off", "none", ""):
        return None, "graph disabled (RESEARCHLENS_GRAPH_BACKEND=off)"
    if backend == "local":
        return LocalGraph(Path(folder) / "graph.json"), None
    if backend == "neo4j":
        try:
            return Neo4jGraph(uri, user, password, database), None
        except GraphUnavailable as e:
            return None, str(e)
    raise ValueError("graph backend must be 'local', 'neo4j' or 'off'")
