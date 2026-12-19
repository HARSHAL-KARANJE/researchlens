# Turns a question into a vector
from src.embeddings.embedding_model import embed_query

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
    # bm25: add keyword search (hybrid). reranker: re-score the top candidates.
    # Leave both out for vector search only
    def __init__(
        self,
        store: VectorStore,
        bm25: BM25Store | None = None,
        reranker: Reranker | None = None,
    ):
        self.store = store
        self.bm25 = bm25
        self.reranker = reranker

    # Question in, top k matching chunks out
    #
    # Without a reranker, relevance is judged by the VECTOR score:
    #   min_score:  keep chunks at least this similar
    # With a reranker, its score decides instead:
    #   min_rerank: keep chunks the cross-encoder scores at least this high
    def retrieve(
        self,
        question: str,
        k: int = 3,
        min_score: float = 0.0,
        min_rerank: float | None = None,
    ) -> list[dict]:
        # 1. Vector search: every chunk with its similarity score, best first
        vector = embed_query(question)
        ranked = self.store.rank(vector)
        vector_scores = dict(ranked)

        # 2. Decide the order of the chunks
        rrf_scores = {}
        if self.bm25 is None:
            order = [position for position, _ in ranked]
        else:
            vector_list = [position for position, _ in ranked[:POOL]]
            keyword_list = self.bm25.search(question, POOL)
            fused = rrf([vector_list, keyword_list])
            order = [position for position, _ in fused]
            rrf_scores = dict(fused)

        # 3. Rerank: the cross-encoder reads the question with each of the
        #    top candidates and puts them in a new order
        rerank_scores = {}
        if self.reranker is not None:
            candidates = order[:POOL]
            texts = [self.store.chunks[position]["text"] for position in candidates]
            rerank_scores = dict(zip(candidates, self.reranker.score(question, texts)))
            order = sorted(candidates, key=lambda position: rerank_scores[position], reverse=True)

        # 4. Take the first k chunks that are relevant enough
        results = []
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
