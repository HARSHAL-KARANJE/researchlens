# For finding citations in the answer
import re

# For saving the index to disk
import json
from pathlib import Path

# Ingestion: PDF -> clean chunks
from src.ingestion.chunking import chunk_pages, chunk_parent_child, search_text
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
from src.generation.llm import generate
from src.generation.prompt_builder import build_prompt


# Reranker off: chunks with a vector similarity below this are dropped (tuned on sample.pdf)
MIN_SCORE = 0.55

# Reranker on (the default): chunks the cross-encoder scores below this are dropped.
# Tuned for the default setup (parent-child + sections) in evaluation/results.md:
# split-half tuning gave 0.082 and 0.127, and every value from 0.10 to 0.15 answers
# 94% of answerable and refuses 87% of unanswerable questions, so 0.12 sits in the
# middle. This model scores academic text low, so 0.5 would be far too strict
RERANK_MIN = 0.12

# Matches citations like [sample.pdf, page 4]
CITATION = re.compile(r"\[([^\[\]]+?),\s*page\s*(\d+)\]", re.IGNORECASE)

# Where the index is saved, and its format (bump it when the saved data changes)
INDEX_DIR = "data/indexes"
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
        sources.append({
            "source": source,
            "page": page,
            "quote": best_sentence(answer, [c["text"] for c in on_page]),
            "score": on_page[0]["score"],
            "section": on_page[0].get("section") or None,
        })
    return sources


class RAGPipeline:
    # hybrid=True:       keyword + vector search merged with RRF. False: vector search only
    # rerank=True:       a cross-encoder re-orders the top candidates and decides relevance
    # parent_child=True: search small child chunks, send their larger parents to the LLM
    # sections=True:     cut at the paper's headings and search with the section title
    # compress=True:     send the LLM only the most relevant sentences of each chunk
    # rewrite:           None, "multi" (multi-query) or "hyde"; costs one extra LLM call
    # Defaults chosen from evaluation/results.md and evaluation/answer_results.md
    def __init__(
        self,
        hybrid: bool = True,
        rerank: bool = True,
        parent_child: bool = True,
        sections: bool = True,
        compress: bool = False,
        rewrite: str | None = None,
    ):
        if rewrite not in (None, "multi", "hyde"):
            raise ValueError("rewrite must be None, 'multi' or 'hyde'")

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

    # Run once per PDF. Returns how many chunks were added
    def add_pdf(self, path: str) -> int:
        # 1. Read
        pages = load_pdf(path)

        # 2. Split at section headings (needs the raw line breaks), then clean
        if self.sections:
            pages = split_sections(pages)
        for page in pages:
            page["text"] = clean_text(page["text"])

        # 3. Chunk (parent-child: the children are what gets searched)
        if self.parents is not None:
            parents, chunks = chunk_parent_child(pages)
            # parent_id counts from 0 for each PDF; shift it past the parents already stored
            for chunk in chunks:
                chunk["parent_id"] += len(self.parents)
        else:
            parents, chunks = [], chunk_pages(pages)
        if not chunks:
            raise ValueError(f"No text found in {path}. Is it a scanned PDF?")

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

    # --- Saving the index, so a restart doesn't re-embed every PDF ---

    # A saved index only fits a pipeline built the same way
    def settings(self) -> dict:
        return {
            "format": INDEX_FORMAT,
            "embedding_model": EMBEDDING_MODEL,
            "parent_child": self.parents is not None,
            "sections": self.sections,
        }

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
    def ask(self, question: str, k: int = 3, sources: list[str] | None = None) -> dict:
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
        chunks = self.retriever.retrieve(
            question, k, MIN_SCORE, RERANK_MIN, extra_queries, extra_passages,
            set(sources) if sources else None,
        )

        # Nothing useful found, so don't call the LLM
        if not chunks:
            return {
                "answer": "I don't know based on the given documents.",
                "sources": [],
                "retrieved": [],
                "cited": False,
                "context": [],
            }

        # 3. Optional compression: keep only the sentences about the question
        if self.compress:
            chunks = compress(question, chunks)

        # 4. Augment
        prompt = build_prompt(question, chunks)

        # 5. Generate
        answer = generate(prompt)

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

        return {
            "answer": answer,
            "sources": sources_out,
            "retrieved": retrieved,
            "cited": bool(cited),
            # The chunks the LLM read (for evaluation; the API doesn't send them)
            "context": chunks,
        }
