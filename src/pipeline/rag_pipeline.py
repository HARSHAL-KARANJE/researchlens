# For finding citations in the answer
import re

# For saving the index to disk
import json
import time
from pathlib import Path

import config.settings as cfg

# Agent (Phase 3): memory, routing, decomposition, corrective retrieval
from src.agent.corrective import corrective_retrieve
from src.agent.decompose import decompose_retrieve
from src.agent.memory import rewrite_follow_up
from src.agent.router import Router

# Ingestion: PDF -> clean chunks
from src.ingestion.chunking import chunk_pages, chunk_parent_child, search_text
from src.ingestion.multimodal import item_chunks, load_pdf_multimodal
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.preprocessing import clean_text
from src.ingestion.sections import split_sections

# Embeddings and retrieval: chunks -> searchable vectors
from src.embeddings.embedding_model import MODEL_NAME as EMBEDDING_MODEL
from src.embeddings.embedding_model import embed_chunks
from src.retrieval.bm25_store import BM25Store
from src.retrieval.query_rewriter import hyde, multi_query
from src.retrieval.reranker import Reranker
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore

# Generation: chunks + question -> answer
from src.generation.compressor import compress, split_sentences
from src.generation import llm
from src.generation.llm import generate
from src.generation.prompt_builder import build_prompt
from src.utils.logger import get_logger

log = get_logger("pipeline")


# Reranker off: chunks with a vector similarity below this are dropped (tuned on sample.pdf)
MIN_SCORE = cfg.MIN_SCORE

# Reranker on (the default): chunks the cross-encoder scores below this are dropped.
# Measured for the default setup (parent-child + sections) in evaluation/phase3_results.md.
# This model scores academic text low, so 0.5 would be far too strict
RERANK_MIN = cfg.RERANK_MIN

# Matches citations like [sample.pdf, page 4]
CITATION = re.compile(r"\[([^\[\]]+?),\s*page\s*(\d+)\]", re.IGNORECASE)

# Where the index is saved, and its format (bump it when the saved data changes)
INDEX_DIR = cfg.INDEX_DIR
INDEX_FORMAT = 1


# Size + last-modified time: changes when the file changes
def fingerprint(path: str | Path) -> str:
    stat = Path(path).stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


# Keeps only citations that point to a page we really retrieved
# Returns the cleaned answer and the list of real (file, page) pairs
def check_citations(answer: str, chunks: list[dict]) -> tuple[str, list[tuple]]:
    # Pages the LLM was really given
    valid = {(c["source"], c["page"]) for c in chunks}
    cited = []

    def check(match):
        pair = (match.group(1).strip(), int(match.group(2)))
        if pair not in valid:
            # Fake citation: remove it from the answer
            return ""
        if pair not in cited:
            cited.append(pair)
        return match.group(0)

    cleaned = CITATION.sub(check, answer)
    # Tidy the space a removed citation leaves behind
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, cited


# The one sentence in the chunks that is closest in meaning to the answer
def best_sentence(answer: str, chunk_texts: list[str]) -> str:
    sentences = []
    for text in chunk_texts:
        sentences.extend(s for s in split_sentences(text) if len(s) > 20 and s != "...")
    if not sentences:
        return chunk_texts[0][:200]

    # No usable answer to compare with: use the first sentence
    if not answer.strip():
        return sentences[0]

    # Normalized vectors, so dot product = cosine similarity
    vectors = embed_chunks(sentences + [answer])
    scores = vectors[:-1] @ vectors[-1]
    return sentences[int(scores.argmax())]


# One entry per page, with the best sentence from that page as proof
def build_sources(pairs: list[tuple], chunks: list[dict], answer: str = "") -> list[dict]:
    sources = []
    for source, page in pairs:
        # All retrieved chunks from this page, best first
        on_page = [c for c in chunks if (c["source"], c["page"]) == (source, page)]
        # A table is quoted by its best row, not by "sentences" cut out of Markdown
        texts = []
        for c in on_page:
            if c.get("kind") == "table":
                texts += [line for line in c["text"].splitlines() if line.startswith("|") and "---" not in line]
            else:
                texts.append(c["text"])
        labels = list(dict.fromkeys(c["label"] for c in on_page if c.get("label")))
        sources.append({
            "source": source,
            "page": page,
            "quote": best_sentence(answer, texts),
            "score": on_page[0]["score"],
            "section": on_page[0].get("section") or None,
            # Tables / figures among the evidence on this page, e.g. ["Table 2"]
            "labels": labels,
        })
    return sources


class RAGPipeline:
    # hybrid=True:       keyword + vector search merged with RRF. False: vector search only
    # rerank=True:       a cross-encoder re-orders the top candidates and decides relevance
    # parent_child=True: search small child chunks, send their larger parents to the LLM
    # sections=True:     cut at the paper's headings and search with the section title
    # compress=True:     send the LLM only the most relevant sentences of each chunk
    # rewrite:           None, "multi" (multi-query) or "hyde"; costs one extra LLM call
    # corrective=True:   rewrite and search again, but only when the first search looks weak
    # decompose=True:    split a many-part question, search each part, combine the evidence
    # route=True:        search only the document a question is about (falls back to all)
    # Phase 4, multimodal ingestion (changes what is indexed, so the index is rebuilt):
    # tables=True:       also index every table as Markdown with its caption
    # figures=True:      also index every figure's caption and the words inside it
    # ocr=True:          read scanned pages (and the words in figure images) with local OCR
    # Defaults chosen from evaluation/results.md and evaluation/answer_results.md
    def __init__(
        self,
        hybrid: bool = True,
        rerank: bool = True,
        parent_child: bool = True,
        sections: bool = True,
        compress: bool = False,
        rewrite: str | None = None,
        corrective: bool = cfg.CORRECTIVE,
        decompose: bool = cfg.DECOMPOSE,
        route: bool = cfg.ROUTE,
        tables: bool = cfg.TABLES,
        figures: bool = cfg.FIGURES,
        ocr: bool = cfg.OCR,
    ):
        if rewrite not in (None, "multi", "hyde"):
            raise ValueError("rewrite must be None, 'multi' or 'hyde'")
        if corrective and not rerank:
            raise ValueError("corrective retrieval needs rerank=True")
        self.tables = tables
        self.figures = figures
        self.ocr = ocr
        self.corrective = corrective
        self.decompose = decompose
        self.routing = route
        self._router = None
        self._router_key = None

        self.store = VectorStore()
        self.bm25 = BM25Store() if hybrid else None
        self.reranker = Reranker() if rerank else None
        # Parents live here; the stores hold the children
        self.parents = [] if parent_child else None
        self.sections = sections
        self.compress = compress
        self.rewrite = rewrite
        # Indexed files: name -> fingerprint, to notice changed files after a restart
        self.files = {}
        self.retriever = Retriever(self.store, self.bm25, self.reranker, self.parents)

    @property
    def multimodal(self) -> bool:
        return self.tables or self.figures or self.ocr

    # Run once per PDF. Returns how many chunks were added
    def add_pdf(self, path: str) -> int:
        parents, chunks = self.extract(path)

        # Parent-child: parent_id counts from 0 for each PDF; shift it past the parents stored
        if self.parents is not None:
            for chunk in chunks:
                chunk["parent_id"] += len(self.parents)

        # 4. Embed (with the section title, if any) and store
        vectors = embed_chunks([search_text(chunk) for chunk in chunks])
        self.store.add(vectors, chunks)
        if self.parents is not None:
            self.parents.extend(parents)

        # Same chunks, same order, so positions match in both stores
        if self.bm25 is not None:
            self.bm25.add(chunks)

        self.files[Path(path).name] = fingerprint(path)
        return len(chunks)

    # Steps 1-3 of add_pdf (read, split into sections, chunk), without embedding or storing.
    # Returns (parents, chunks); a chunk's parent_id is the position of its parent in this
    # PDF's parents (from 0). Used by add_pdf and by the multi-user ingestion worker
    # (src/services/ingestion.py), so both index a PDF in exactly the same way
    #
    # report: optional list; when given, one entry per step is appended (what was found and
    # how long it took), for the ingestion workflow trace. It changes nothing else
    def extract(self, path: str, report: list | None = None) -> tuple[list[dict], list[dict]]:
        clock = time.perf_counter()

        def note(step: str, **fields) -> None:
            nonlocal clock
            if report is not None:
                now = time.perf_counter()
                report.append({"step": step, "ms": round(1000 * (now - clock), 1), **fields})
                clock = now

        # 1. Read (with the multimodal parts: tables, figures, OCR of scanned pages)
        items = []
        ocr_used = self.ocr
        if self.multimodal:
            try:
                pages, items = load_pdf_multimodal(path, self.tables, self.figures, self.ocr)
            except RuntimeError as e:
                # The OCR model is missing: index without OCR rather than not at all
                log.warning("ocr unavailable", extra={"fields": {"error": str(e)}})
                pages, items = load_pdf_multimodal(path, self.tables, self.figures, False)
                ocr_used = False
            ocr_pages = sum(1 for page in pages if page["ocr"])
            # Mark only the pages that were OCR'd, so other chunks look as before
            for page in pages:
                if not page["ocr"]:
                    del page["ocr"]
        else:
            pages = load_pdf(path)
            ocr_used, ocr_pages = False, 0
        note(
            "parse",
            pages=len(pages),
            ocr=ocr_used,
            ocr_pages=ocr_pages,
            tables=sum(1 for i in items if i.get("kind") == "table"),
            figures=sum(1 for i in items if i.get("kind") == "figure"),
        )

        # 2. Split at section headings (needs the raw line breaks), then clean
        if self.sections:
            pages = split_sections(pages)
        size = cfg.PARENT_SIZE if self.parents is not None else cfg.CHUNK_SIZE
        item_pages = [
            chunk for item in items
            for chunk in item_chunks(item, self._section_of(item, pages) if self.sections else "", size)
        ]
        for page in pages:
            page["text"] = clean_text(page["text"])
        pages = [p for p in pages if p["text"]]
        if self.sections:
            titles = list(dict.fromkeys(p.get("section", "") for p in pages if p.get("section")))
            note("sections", count=len(titles), titles=titles[:12])
        else:
            note("sections", count=0, titles=[], skipped=True)

        # 3. Chunk (parent-child: the children are what gets searched)
        if self.parents is not None:
            parents, chunks = chunk_parent_child(pages)
            # A table or figure is a parent of its own (its Markdown kept whole), and its
            # children are cut from it like from any parent
            for item in item_pages:
                parent_id = len(parents)
                parents.append(item)
                for child in chunk_pages([item], cfg.CHILD_SIZE, cfg.CHILD_OVERLAP):
                    child["parent_id"] = parent_id
                    chunks.append(child)
        else:
            # Tables and figures are already cut to CHUNK_SIZE, in whole rows
            parents, chunks = [], chunk_pages(pages) + item_pages
        note(
            "chunk",
            parent_child=self.parents is not None,
            parents=len(parents),
            children=len(chunks),
            parent_size=cfg.PARENT_SIZE if self.parents is not None else None,
            child_size=cfg.CHILD_SIZE if self.parents is not None else cfg.CHUNK_SIZE,
            overlap=cfg.CHILD_OVERLAP if self.parents is not None else cfg.CHUNK_OVERLAP,
        )
        if not chunks:
            hint = "" if self.ocr else " Is it a scanned PDF? Turn on OCR (RESEARCHLENS_OCR=true)."
            raise ValueError(f"No text found in {path}.{hint}")
        return parents, chunks

    # The section a table or figure belongs to: the segment of its page whose text
    # contains its caption, else the section the page starts in
    @staticmethod
    def _section_of(item: dict, segments: list[dict]) -> str:
        on_page = [s for s in segments if s["source"] == item["source"] and s["page"] == item["page"]]
        if not on_page:
            return ""
        start = " ".join(item.get("caption", "").split()[:6])
        for segment in on_page:
            if start and start in " ".join(segment["text"].split()):
                return segment.get("section", "")
        return on_page[0].get("section", "")

    # --- Saving the index, so a restart doesn't re-embed every PDF ---

    # A saved index only fits a pipeline built the same way
    def settings(self) -> dict:
        settings = {
            "format": INDEX_FORMAT,
            "embedding_model": EMBEDDING_MODEL,
            "parent_child": self.parents is not None,
            "sections": self.sections,
        }
        # Only when used, so an index saved before Phase 4 still loads with the defaults
        if self.multimodal:
            settings["multimodal"] = {"tables": self.tables, "figures": self.figures, "ocr": self.ocr}
        return settings

    def save(self, folder: str = INDEX_DIR) -> None:
        path = Path(folder)
        self.store.save(folder)  # index.faiss + chunks.json
        (path / "parents.json").write_text(
            json.dumps(self.parents or [], ensure_ascii=False), encoding="utf-8"
        )
        (path / "manifest.json").write_text(
            json.dumps({"settings": self.settings(), "files": self.files}, indent=2),
            encoding="utf-8",
        )

    # Returns False (and changes nothing) if there's no saved index or it was built differently
    def load(self, folder: str = INDEX_DIR) -> bool:
        path = Path(folder)
        manifest = path / "manifest.json"
        if not manifest.exists():
            return False
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("settings") != self.settings():
            return False

        # Fill the existing objects, so the retriever keeps pointing at them
        saved = VectorStore.load(folder)
        self.store.index, self.store.chunks = saved.index, saved.chunks
        if self.bm25 is not None:
            # BM25 is quick to rebuild from the chunks, so it isn't saved
            self.bm25.chunks, self.bm25.index = [], None
            self.bm25.add(self.store.chunks)
        if self.parents is not None:
            self.parents[:] = json.loads((path / "parents.json").read_text(encoding="utf-8"))
        self.files = data["files"]
        return True

    # The router, rebuilt whenever the indexed documents change. Built from the parents
    # when there are any (they don't overlap), else from the chunks
    def get_router(self) -> Router:
        key = (len(self.store.chunks), tuple(sorted(self.files.items())))
        if self._router is None or self._router_key != key:
            self._router = Router(self.parents or self.store.chunks)
            self._router_key = key
        return self._router

    # Empty everything (used when the saved index no longer matches the folder)
    def reset(self) -> None:
        self.store.index.reset()
        self.store.chunks = []
        if self.bm25 is not None:
            self.bm25.chunks, self.bm25.index = [], None
        if self.parents is not None:
            self.parents.clear()
        self.files = {}

    # Make the index match the PDFs in a folder: load what was saved, add new files,
    # rebuild if a saved file was changed or deleted. Returns (loaded from disk, files added)
    def sync_folder(self, raw_dir: str, index_dir: str = INDEX_DIR) -> tuple[bool, list[str]]:
        pdfs = {p.name: p for p in sorted(Path(raw_dir).glob("*.pdf"))}

        loaded = self.load(index_dir)
        changed = any(
            name not in pdfs or fingerprint(pdfs[name]) != saved
            for name, saved in self.files.items()
        )
        if loaded and changed:
            self.reset()
            loaded = False

        added = []
        for name, path in pdfs.items():
            if name in self.files:
                continue
            try:
                self.add_pdf(str(path))
                added.append(name)
            except Exception as e:
                print(f"Skipped {name}: {e}")

        if added or not loaded:
            self.save(index_dir)
        return loaded, added

    # --- Answering ---

    # Run for every question. sources: only search these files (None = all)
    # history: earlier [(question, answer), ...] of this conversation, oldest first.
    # It is used for one thing: turning a follow-up ("what about its dropout?") into a
    # question that stands alone. Search and reranking never see the history itself
    #
    # Order of the steps (each optional step only runs when its flag is on):
    #   memory -> rewrite -> [decompose -> per part: route -> retrieve (corrective)]
    #   -> cut-off -> compress -> prompt -> LLM -> citation check
    def ask(
        self,
        question: str,
        k: int = cfg.TOP_K,
        sources: list[str] | None = None,
        history: list[tuple[str, str]] | None = None,
    ) -> dict:
        started = time.perf_counter()
        calls_before = llm.calls
        found = self.retrieve_context(question, k, sources, history)
        question, chunks, trace = found["question"], found["chunks"], found["trace"]
        retrieval_ms = found["stats"]["retrieval_ms"]

        # Nothing useful found, so don't call the LLM
        if not chunks:
            return self._finish({
                "answer": "I don't know based on the given documents.",
                "sources": [],
                "retrieved": [],
                "cited": False,
                "context": [],
            }, trace, question, started, calls_before, retrieval_ms, 0.0)

        # 3. Optional compression: keep only the sentences about the question
        if self.compress:
            chunks = compress(question, chunks)

        # 4. Augment
        prompt = build_prompt(question, chunks)

        # 5. Generate
        generate_start = time.perf_counter()
        answer = generate(prompt)
        generation_ms = 1000 * (time.perf_counter() - generate_start)

        # 6. Verify: remove citations that don't match a retrieved page
        answer, cited = check_citations(answer, chunks)

        # Every retrieved page once, best first
        pages = list(dict.fromkeys((c["source"], c["page"]) for c in chunks))

        if cited:
            # The answer cites real pages: show those, with quotes
            sources_out = build_sources(cited, chunks, answer)
            retrieved = build_sources([p for p in pages if p not in cited], chunks, answer)
        else:
            # The model cited nothing valid, so our code attaches the pages it was given
            sources_out = build_sources(pages, chunks, answer)
            retrieved = []

        return self._finish({
            "answer": answer,
            "sources": sources_out,
            "retrieved": retrieved,
            "cited": bool(cited),
            # The chunks the LLM read (for evaluation; the API doesn't send them)
            "context": chunks,
        }, trace, question, started, calls_before, retrieval_ms, generation_ms)

    # Steps 0-2 of ask(): everything up to the chunks the LLM would read, no answer.
    # Returns {"question": the question searched, "chunks": [...] (after the cut-off),
    #          "trace": [...], "stats": {"llm_calls", "retrieval_ms", "rerank_ms"}}
    # Used by ask() and by the evaluations (to measure retrieval without generating)
    def retrieve_context(
        self,
        question: str,
        k: int = cfg.TOP_K,
        sources: list[str] | None = None,
        history: list[tuple[str, str]] | None = None,
    ) -> dict:
        started = time.perf_counter()
        calls_before = llm.calls
        self.retriever.rerank_ms = 0.0
        self.retriever.searches = []
        asked = question
        trace = []

        # 0. Memory: a follow-up becomes a standalone question (others pass unchanged)
        question, calls = rewrite_follow_up(question, history)
        if history:
            trace.append({"step": "memory", "rewritten": question != asked, "llm_calls": calls})

        # 1. Optional query rewriting (only widens the search)
        extra_queries, extra_passages = [], []
        try:
            if self.rewrite == "multi":
                extra_queries = multi_query(question)
            elif self.rewrite == "hyde":
                extra_passages = [hyde(question)]
        except RuntimeError:
            # LLM unavailable: search with the original question only
            pass

        # 2. Retrieve
        # Weak chunks are dropped: by RERANK_MIN, or MIN_SCORE if the reranker is off
        allowed = set(sources) if sources else None

        # Search the given files (None = all) for one question: (chunks, trace)
        def search_in(text: str, count: int, files: set[str] | None):
            if self.corrective:
                return corrective_retrieve(self.retriever, text, count, MIN_SCORE, RERANK_MIN, files)
            # Rewrites were made for the user's question, not for its parts
            own = text == question
            chunks = self.retriever.retrieve(
                text, count, MIN_SCORE, RERANK_MIN,
                extra_queries if own else None, extra_passages if own else None, files,
            )
            return chunks, [{"step": "retrieve", "chunks": len(chunks)}]

        # Search for one question. Used once, or once per part when the question is
        # decomposed. The router may narrow the search to one document, but only ever
        # among the files the user allowed; if that finds nothing, the allowed files
        # are searched again (never more than the user allowed)
        def search(text: str, count: int):
            routed = self.get_router().route(text, allowed) if self.routing else None
            if not routed:
                return search_in(text, count, allowed)
            chunks, inner = search_in(text, count, routed)
            steps = [{"step": "route", "documents": sorted(routed)}] + inner
            if chunks:
                return chunks, steps
            chunks, more = search_in(text, count, allowed)
            return chunks, steps + [{"step": "route-fallback", "documents": sorted(allowed) if allowed else "all"}] + more

        if self.decompose:
            chunks, steps = decompose_retrieve(question, search, k)
        else:
            chunks, steps = search(question, k)
        trace += steps

        return {
            "question": question,
            "chunks": chunks,
            "trace": trace,
            # What each stage of each search found (vector, BM25, RRF, reranker), for the
            # workflow trace in the UI
            "searches": self.retriever.searches,
            "stats": {
                "llm_calls": llm.calls - calls_before,
                # Everything before generation: memory, rewrites, searches, reranking
                "retrieval_ms": 1000 * (time.perf_counter() - started),
                "rerank_ms": self.retriever.rerank_ms,
            },
        }

    # Adds what every result carries (trace, the searched question, stats) and logs it
    def _finish(self, result, trace, question, started, calls_before, retrieval_ms, generation_ms) -> dict:
        stats = {
            "llm_calls": llm.calls - calls_before,
            "retrieval_ms": round(retrieval_ms, 1),
            "rerank_ms": round(self.retriever.rerank_ms, 1),
            "generation_ms": round(generation_ms, 1),
            "total_ms": round(1000 * (time.perf_counter() - started), 1),
        }
        result.update(
            # What ran, in order: memory, decompose, route, retrieve, retries, fallbacks
            trace=trace,
            # The question that was really searched (differs from the user's for follow-ups)
            standalone_question=question,
            stats=stats,
        )
        log.info("ask", extra={"fields": {
            **stats,
            "refused": not result["context"],
            "chunks": len(result["context"]),
            "cited": result["cited"],
            "strategy": {
                "corrective": self.corrective, "decompose": self.decompose,
                "route": self.routing, "rewrite": self.rewrite, "compress": self.compress,
            },
            "steps": [s["step"] for s in trace],
        }})
        return result
