# Turn questions (and passages, for HyDE) into vectors
from src.embeddings.embedding_model import embed_chunks, embed_query

# Keyword search, vector search and the cross-encoder
from src.retrieval.bm25_store import BM25Store
from src.retrieval.reranker import Reranker
from src.retrieval.vector_store import VectorStore

# RRF constant: bigger = lower ranks matter more (60 is the usual value)
RRF_K = 60

# How many candidates each search contributes before merging
POOL = 20


# Reciprocal Rank Fusion: merges ranked lists using only the positions
# Each list gives a chunk 1 / (60 + rank). Returns (chunk position, score), best first
def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            scores[position] = scores.get(position, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class Retriever:
    # bm25:     add keyword search (hybrid)
    # reranker: re-score the top candidates with a cross-encoder
    # parents:  the store holds CHILD chunks; return their parents instead (parent-child)
    # Leave them all out for plain vector search
    def __init__(
        self,
        store: VectorStore,
        bm25: BM25Store | None = None,
        reranker: Reranker | None = None,
        parents: list[dict] | None = None,
    ):
        self.store = store
        self.bm25 = bm25
        self.reranker = reranker
        self.parents = parents

    # Question in, top k matching chunks out
    #
    # Without a reranker, relevance is judged by the VECTOR score:
    #   min_score:  keep chunks at least this similar
    # With a reranker, its score decides instead:
    #   min_rerank: keep chunks the cross-encoder scores at least this high
    # Query rewriting (only widens the search; relevance is always judged
    # against the original question):
    #   extra_queries:  rephrasings of the question (multi-query)
    #   extra_passages: hypothetical answer passages (HyDE)
    def retrieve(
        self,
        question: str,
        k: int = 3,
        min_score: float = 0.0,
        min_rerank: float | None = None,
        extra_queries: list[str] | None = None,
        extra_passages: list[str] | None = None,
    ) -> list[dict]:
        # 1. Vector search with the original question: every chunk's similarity, best first
        ranked = self.store.rank(embed_query(question))
        vector_scores = dict(ranked)

        # 2. Collect ranked lists: one per search (vector / keyword) per text
        lists = [[position for position, _ in ranked[:POOL]]]
        if self.bm25 is not None:
            lists.append(self.bm25.search(question, POOL))

        for text in extra_queries or []:
            lists.append([position for position, _ in self.store.rank(embed_query(text), POOL)])
            if self.bm25 is not None:
                lists.append(self.bm25.search(text, POOL))

        for text in extra_passages or []:
            # A passage is embedded like a document, not like a question
            lists.append([position for position, _ in self.store.rank(embed_chunks([text])[0], POOL)])
            if self.bm25 is not None:
                lists.append(self.bm25.search(text, POOL))

        # 3. One list: use it as it is. Several: merge them with RRF
        rrf_scores = {}
        if len(lists) == 1:
            order = [position for position, _ in ranked]
        else:
            fused = rrf(lists)
            order = [position for position, _ in fused]
            rrf_scores = dict(fused)

        # 4. Rerank: the cross-encoder reads the ORIGINAL question with each of the
        #    top candidates and puts them in a new order
        rerank_scores = {}
        if self.reranker is not None:
            candidates = order[:POOL]
            texts = [self.store.chunks[position]["text"] for position in candidates]
            rerank_scores = dict(zip(candidates, self.reranker.score(question, texts)))
            order = sorted(candidates, key=lambda position: rerank_scores[position], reverse=True)

        # 5. Take the first k chunks that are relevant enough
        results = []
        used_parents = set()
        for position in order:
            score = vector_scores[position]

            if self.reranker is not None:
                # The cross-encoder decides
                if min_rerank is not None and rerank_scores[position] < min_rerank:
                    continue
            elif score < min_score:
                # No reranker: the vector score decides
                continue

            chunk = {**self.store.chunks[position], "score": score}
            if position in rrf_scores:
                chunk["rrf"] = rrf_scores[position]
            if position in rerank_scores:
                chunk["rerank"] = rerank_scores[position]

            # Parent-child: give back the parent, once, even if several children matched
            if self.parents is not None:
                parent_id = chunk["parent_id"]
                if parent_id in used_parents:
                    continue
                used_parents.add(parent_id)
                chunk["child_text"] = chunk["text"]
                chunk["text"] = self.parents[parent_id]["text"]

            results.append(chunk)

            if len(results) == k:
                break

        return results


# Quick test on sample.pdf: vector only vs hybrid
if __name__ == "__main__":
    from src.embeddings.embedding_model import embed_chunks
    from src.ingestion.chunking import chunk_pages
    from src.ingestion.pdf_loader import load_pdf
    from src.ingestion.preprocessing import clean_text

    # Read, clean and chunk the PDF
    pages = load_pdf("data/raw/sample.pdf")
    for page in pages:
        page["text"] = clean_text(page["text"])
    chunks = chunk_pages(pages)

    # Put the chunks in both stores, in the same order
    store = VectorStore()
    store.add(embed_chunks([c["text"] for c in chunks]), chunks)
    bm25 = BM25Store()
    bm25.add(chunks)

    question = "What is BM25?"
    print(f"Question: {question}")

    for name, retriever in [("vector only", Retriever(store)), ("hybrid", Retriever(store, bm25))]:
        print(f"\n--- {name}")
        for result in retriever.retrieve(question):
            rrf_part = f"  rrf {result['rrf']:.4f}" if "rrf" in result else ""
            print(f"[{result['score']:.3f}]{rrf_part}  page {result['page']}: {result['text'][:90]}...")
