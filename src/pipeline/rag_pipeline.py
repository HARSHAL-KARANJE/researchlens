# For finding citations in the answer
import re

# Ingestion: PDF -> clean chunks
from src.ingestion.chunking import chunk_pages, chunk_parent_child
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.preprocessing import clean_text

# Embeddings and retrieval: chunks -> searchable vectors
from src.embeddings.embedding_model import embed_chunks
from src.retrieval.bm25_store import BM25Store
from src.retrieval.query_rewriter import hyde, multi_query
from src.retrieval.reranker import Reranker
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore

# Generation: chunks + question -> answer
from src.generation.llm import generate
from src.generation.prompt_builder import build_prompt


# Reranker off: chunks with a vector similarity below this are dropped (tuned on sample.pdf)
MIN_SCORE = 0.55

# Reranker on (the default): chunks the cross-encoder scores below this are dropped.
# Chosen from evaluation/results.md, where the best threshold was 0.058;
# this model gives low scores on academic text, so 0.5 was far too strict
RERANK_MIN = 0.05

# Matches citations like [sample.pdf, page 4]
CITATION = re.compile(r"\[([^\[\]]+?),\s*page\s*(\d+)\]", re.IGNORECASE)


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


# Splits text into sentences at . ! ? followed by a capital letter or digit
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


# The one sentence in the chunks that is closest in meaning to the answer
def best_sentence(answer: str, chunk_texts: list[str]) -> str:
    sentences = []
    for text in chunk_texts:
        sentences.extend(s.strip() for s in SENTENCE_END.split(text) if len(s.strip()) > 20)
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
        })
    return sources


class RAGPipeline:
    # hybrid=True:       keyword + vector search merged with RRF. False: vector search only
    # rerank=True:       a cross-encoder re-orders the top candidates and decides relevance
    # parent_child=True: search small child chunks, send their larger parents to the LLM
    #                   (default: better recall and faster reranking, see evaluation/results.md)
    # rewrite:           None, "multi" (multi-query) or "hyde"; costs one extra LLM call
    def __init__(
        self,
        hybrid: bool = True,
        rerank: bool = True,
        parent_child: bool = True,
        rewrite: str | None = None,
    ):
        if rewrite not in (None, "multi", "hyde"):
            raise ValueError("rewrite must be None, 'multi' or 'hyde'")

        self.store = VectorStore()
        self.bm25 = BM25Store() if hybrid else None
        self.reranker = Reranker() if rerank else None
        # Parents live here; the stores hold the children
        self.parents = [] if parent_child else None
        self.rewrite = rewrite
        self.retriever = Retriever(self.store, self.bm25, self.reranker, self.parents)

    # Run once per PDF. Returns how many chunks were added
    def add_pdf(self, path: str) -> int:
        # 1. Read
        pages = load_pdf(path)

        # 2. Clean
        for page in pages:
            page["text"] = clean_text(page["text"])

        # 3. Chunk (parent-child: the children are what gets searched)
        if self.parents is not None:
            parents, chunks = chunk_parent_child(pages)
            # parent_id counts from 0 for each PDF; shift it past the parents already stored
            for chunk in chunks:
                chunk["parent_id"] += len(self.parents)
            self.parents.extend(parents)
        else:
            chunks = chunk_pages(pages)
        if not chunks:
            raise ValueError(f"No text found in {path}. Is it a scanned PDF?")

        # 4. Embed and store
        vectors = embed_chunks([chunk["text"] for chunk in chunks])
        self.store.add(vectors, chunks)

        # Same chunks, same order, so positions match in both stores
        if self.bm25 is not None:
            self.bm25.add(chunks)
        return len(chunks)

    # Run for every question
    def ask(self, question: str, k: int = 3) -> dict:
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
            question, k, MIN_SCORE, RERANK_MIN, extra_queries, extra_passages
        )

        # Nothing useful found, so don't call the LLM
        if not chunks:
            return {
                "answer": "I don't know based on the given documents.",
                "sources": [],
                "retrieved": [],
                "cited": False,
            }

        # 3. Augment
        prompt = build_prompt(question, chunks)

        # 4. Generate
        answer = generate(prompt)

        # 5. Verify: remove citations that don't match a retrieved page
        answer, cited = check_citations(answer, chunks)

        # Every retrieved page once, best first
        pages = list(dict.fromkeys((c["source"], c["page"]) for c in chunks))

        if cited:
            # The answer cites real pages: show those, with quotes
            sources = build_sources(cited, chunks, answer)
            retrieved = build_sources([p for p in pages if p not in cited], chunks, answer)
        else:
            # The model cited nothing valid, so our code attaches the pages it was given
            sources = build_sources(pages, chunks, answer)
            retrieved = []

        return {
            "answer": answer,
            "sources": sources,
            "retrieved": retrieved,
            "cited": bool(cited),
        }
