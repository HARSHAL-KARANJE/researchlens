# Turns a question into a vector
from src.embeddings.embedding_model import embed_query

# Searches the saved vectors
from src.retrieval.vector_store import VectorStore


class Retriever:
    def __init__(self, store: VectorStore):
        self.store = store

    # Question in, top k matching chunks out
    def retrieve(self, question: str, k: int = 3) -> list[dict]:
        # 1. Convert the question into a vector
        vector = embed_query(question)

        # 2. Ask the store for the closest chunks
        return self.store.search(vector, k)


# Quick test on sample.pdf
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

    # Embed the chunks and put them in the store
    store = VectorStore()
    store.add(embed_chunks([c["text"] for c in chunks]), chunks)

    # Ask a question
    question = "What is cosine similarity?"
    print(f"Question: {question}")

    for result in Retriever(store).retrieve(question):
        print(f"\n[{result['score']:.3f}] {result['source']}, page {result['page']}")
        print(result["text"][:200] + "...")
