# For splitting text into words
import re

# BM25 keyword scoring
from rank_bm25 import BM25Okapi

# Section title + chunk text
from src.ingestion.chunking import search_text


# Very common words that tell us nothing about the topic
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "on", "for",
    "and", "or", "it", "its", "this", "that", "what", "how", "why", "do", "does",
    "i", "we", "you", "my", "me", "can", "be", "by", "with", "as", "at", "from",
}


# "What is FAISS?" -> ["faiss"]
def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25Store:
    def __init__(self):
        # chunks[i] is the same chunk as position i in the VectorStore
        self.chunks = []
        self.index = None

    # Add chunks (in the same order as the VectorStore)
    def add(self, chunks: list[dict]) -> None:
        self.chunks.extend(chunks)
        # BM25 can't add one by one, so rebuild the index over all chunks.
        # No chunks (an empty saved index): no index; rank_bm25 divides by the corpus size
        self.index = BM25Okapi([tokenize(search_text(c)) for c in self.chunks]) if self.chunks else None

    # Positions of the best keyword matches, best first
    def search(self, question: str, k: int = 20) -> list[int]:
        words = tokenize(question)
        if self.index is None or not words:
            return []

        scores = self.index.get_scores(words)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        # Keep only chunks that share at least one word with the question
        return [i for i in ranked[:k] if scores[i] > 0]


# Quick test with tiny fake chunks
if __name__ == "__main__":
    store = BM25Store()
    store.add([
        {"text": "FAISS is a library for fast vector search"},
        {"text": "Cosine similarity measures the angle between vectors"},
        {"text": "Ollama runs language models on your computer"},
    ])

    for question in ["What is FAISS?", "angle between vectors", "biryani recipe"]:
        positions = store.search(question)
        print(f"{question!r:28} -> {positions}")
