# The research knowledge base: extracted facts per document, on disk, kept in step with
# the RAG index. This is the source of truth; the graph is rebuilt from it.
#
#   data/research/manifest.json        one entry per document: version, extractor, status
#   data/research/facts/<doc_id>.json  its extractions, keyed by a hash of each passage's text
#
# Incremental backfill (backfill()):
#   unchanged PDF, same extractor          skipped, nothing re-extracted
#   changed PDF                            passages whose text is unchanged reuse their
#                                          extraction (re-bound to the new version / chunk id);
#                                          only new text is extracted
#   PDF removed from the index             its facts and its graph support are deleted; facts
#                                          other papers also support stay in the graph
#   passages that failed                   retried on the next backfill (failures are never cached)
#   interrupted run                        each document is saved when it is finished, so a
#                                          restart continues where it stopped
#   stale index (PDF changed, RAG index    refused for that document, reported as stale:
#   not rebuilt yet)                       facts must come from the text the index holds

import json
import os
import tempfile
import time
from pathlib import Path

from src.pipeline.rag_pipeline import fingerprint
from src.research.documents import chunk_id_of, doc_id_of, title_of, units_of, version_of
from src.research.extract import EXTRACTOR_VERSION, VALIDATION_VERSION, build_facts
from src.research.schemas import Extraction, Fact, short_hash


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def text_key(extractor_name: str, text: str) -> str:
    return short_hash(extractor_name, EXTRACTOR_VERSION, " ".join(text.split()))


# A cached extraction moved onto a passage with the same text in a new version. If only the
# validation changed since, the stored raw LLM output is validated again (no model call)
def rebind(extraction: dict, unit: dict) -> Extraction:
    ex = Extraction.model_validate(extraction)
    if ex.validation_version != VALIDATION_VERSION and ex.raw is not None:
        again = build_facts(ex.raw, unit, ex.attempts)
        again.raw, again.validation_version = ex.raw, VALIDATION_VERSION
        return again
    for fact in ex.facts:
        fact.evidence.version_id = unit["version_id"]
        fact.evidence.chunk_id = unit["chunk_id"]
        fact.evidence.page_start = fact.evidence.page_end = unit["page"]
    ex.chunk_id = unit["chunk_id"]
    return ex


class KnowledgeBase:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.manifest_path = self.folder / "manifest.json"
        self.manifest = {"docs": {}}
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._facts = {}   # doc_id -> [Fact], loaded on demand

    # --- reading ---

    def _doc_path(self, doc_id: str) -> Path:
        return self.folder / "facts" / f"{doc_id.replace(':', '_')}.json"

    def _load_doc(self, doc_id: str) -> dict | None:
        path = self._doc_path(doc_id)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def docs(self) -> dict:
        return self.manifest["docs"]

    def doc_ids_for(self, sources: list[str] | None) -> set[str]:
        """The documents in scope: the named files, or every document with facts."""
        if sources:
            return {doc_id_of(s) for s in sources}
        return set(self.docs())

    def source_of(self, doc_id: str) -> str | None:
        entry = self.docs().get(doc_id)
        return entry["source"] if entry else None

    def facts(self, scope: set[str]) -> list[Fact]:
        out = []
        for doc_id in sorted(scope):
            if doc_id not in self.docs():
                continue
            if doc_id not in self._facts:
                data = self._load_doc(doc_id) or {"extractions": {}}
                facts = {}
                for entry in data["extractions"].values():
                    for f in entry["extraction"]["facts"]:
                        fact = Fact.model_validate(f)
                        facts[fact.fact_id] = fact
                self._facts[doc_id] = list(facts.values())
            out += self._facts[doc_id]
        return out

    # Documents whose PDF has changed since its facts were extracted
    def stale(self, raw_dir: str | Path) -> list[str]:
        out = []
        for doc_id, entry in self.docs().items():
            path = Path(raw_dir) / entry["source"]
            if not path.exists() or version_of(path) != entry["version_id"]:
                out.append(entry["source"])
        return sorted(out)

    # --- writing ---

    def _save_manifest(self):
        _write_json(self.manifest_path, self.manifest)

    def remove(self, doc_id: str, graph=None):
        self.docs().pop(doc_id, None)
        self._facts.pop(doc_id, None)
        path = self._doc_path(doc_id)
        if path.exists():
            path.unlink()
        if graph is not None:
            graph.remove_document(doc_id)
        self._save_manifest()

    def backfill(self, pipeline, raw_dir: str | Path, extractor, graph=None, max_units: int = 0,
                 sources: list[str] | None = None, progress=print) -> dict:
        report = {"extractor": extractor.name, "documents": {}, "removed": [], "stale": [],
                  "extracted": 0, "reused": 0, "failed": 0, "seconds": 0.0}
        started = time.perf_counter()
        raw_dir = Path(raw_dir)

        # Documents no longer in the index (deleted or replaced PDF)
        for doc_id, entry in list(self.docs().items()):
            if entry["source"] not in pipeline.files:
                self.remove(doc_id, graph)
                report["removed"].append(entry["source"])

        for source in sorted(pipeline.files):
            if sources and source not in sources:
                continue
            path = raw_dir / source
            if not path.exists():
                report["stale"].append(source)
                continue
            # The index must hold this file's current text
            if fingerprint(path) != pipeline.files[source]:
                report["stale"].append(source)
                continue
            version = version_of(path)
            doc_id = doc_id_of(source)
            entry = self.docs().get(doc_id)
            if (entry and entry["version_id"] == version and entry["extractor"] == extractor.name
                    and entry["extractor_version"] == EXTRACTOR_VERSION and entry["status"] == "complete"
                    and entry.get("validation_version") == VALIDATION_VERSION):
                report["documents"][source] = "unchanged"
                continue

            units = units_of(pipeline, source, version)
            if max_units:
                units = units[:max_units]
            old = (self._load_doc(doc_id) or {}).get("extractions", {})
            extractions, counts = {}, {"extracted": 0, "reused": 0, "failed": 0}
            for i, unit in enumerate(units):
                key = text_key(extractor.name, unit["text"])
                cached = old.get(key, {}).get("extraction")
                # Reusable: an ok result, of the current validation or with raw output to redo it
                if cached and cached["status"] == "ok" and (
                        cached.get("validation_version") == VALIDATION_VERSION or cached.get("raw") is not None):
                    ex = rebind(cached, unit)
                    counts["reused"] += 1
                else:
                    ex = extractor.extract(unit)
                    ex.validation_version = VALIDATION_VERSION
                    counts["extracted" if ex.status == "ok" else "failed"] += 1
                    if progress:
                        progress(f"  {source} passage {i + 1}/{len(units)}: {ex.status}, {len(ex.facts)} facts")
                extractions[key] = {"page": unit["page"], "chunk_id": unit["chunk_id"],
                                    "extraction": ex.model_dump()}

            _write_json(self._doc_path(doc_id), {
                "doc_id": doc_id, "source": source, "version_id": version, "extractions": extractions})
            failed = counts["failed"]
            self.docs()[doc_id] = {
                "doc_id": doc_id, "source": source, "version_id": version, "title": title_of(units),
                "extractor": extractor.name, "extractor_version": EXTRACTOR_VERSION,
                "validation_version": VALIDATION_VERSION,
                "status": "complete" if not failed and not max_units else ("partial" if failed else "sampled"),
                "units": len(units), "failed_units": failed,
            }
            self._facts.pop(doc_id, None)
            self._save_manifest()
            if graph is not None:
                from src.research.graph import project
                graph.write_document(project(self.docs()[doc_id], self.facts({doc_id})))
            report["documents"][source] = f"{'updated' if entry else 'new'}: {counts}"
            for k, v in counts.items():
                report[k] += v

        report["seconds"] = round(time.perf_counter() - started, 1)
        return report

    # Rebuild the whole graph from the stored facts (after switching backend, say)
    def rebuild_graph(self, graph):
        from src.research.graph import project
        for doc_id, entry in self.docs().items():
            graph.write_document(project(entry, self.facts({doc_id})))

    # chunk id -> passage of the RAG index, for the documents with facts. The graph keeps
    # ids, not text; this recovers the original passage a graph path points to
    def chunk_map(self, pipeline) -> dict[str, dict]:
        versions = {e["source"]: e["version_id"] for e in self.docs().values()}
        pool = pipeline.parents if pipeline.parents is not None else pipeline.store.chunks
        out = {}
        for position, unit in enumerate(pool):
            v = versions.get(unit["source"])
            if v:
                out[chunk_id_of(v, unit["page"], unit["text"])] = {**unit, "position": position}
        return out
