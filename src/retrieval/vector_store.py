#vector_store.py saves your embeddings and searches through them. 
# It's like a small database, but for vectors.

#You don't read every book to answer one question. Someone organised the books once, and you go to the right shelf.

#You ask a question
#   → read the PDF
#   → clean it
#   → chunk it
#   → embed all chunks     ← slow
#   → compare
#   → answer
#
#    You ask another question
#    → do ALL of it again   ← wasteful


# For saving chunks as text
import json

# For file paths
from pathlib import Path

# For vector search
import faiss

# FAISS works with numpy arrays
import numpy as np


from config.settings import EMBEDDING_DIM


class VectorStore:
    def __init__(self, dim: int = EMBEDDING_DIM):
        # IP = inner product (dot product) = cosine similarity for normalized vectors
        self.index = faiss.IndexFlatIP(dim)
        # chunks[i] belongs to the vector at position i
        self.chunks = []

    # Remember these vectors and their chunks
    def add(self, vectors, chunks: list[dict]) -> None:
        if len(vectors) != len(chunks):
            raise ValueError("need exactly one vector per chunk")

        # FAISS needs float32
        self.index.add(np.asarray(vectors, dtype="float32"))
        self.chunks.extend(chunks)

    # Find the k chunks closest to the query vector
    def search(self, query_vector, k: int = 3) -> list[dict]:
        # Can't return more chunks than we have
        k = min(k, len(self.chunks))
        if k <= 0:
            return []

        # FAISS expects a 2D array: (1 query, dim numbers)
        query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        scores, positions = self.index.search(query, k)

        # Turn positions back into chunks, and attach the score
        return [
            {**self.chunks[i], "score": float(score)}
            for score, i in zip(scores[0], positions[0])
        ]

    # Positions and scores of chunks for this query, best first (k=None: all of them)
    def rank(self, query_vector, k: int | None = None) -> list[tuple[int, float]]:
        total = len(self.chunks)
        k = total if k is None else min(k, total)
        if k <= 0:
            return []

        query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        scores, positions = self.index.search(query, k)
        return [(int(i), float(s)) for s, i in zip(scores[0], positions[0])]

    # Keep the index and chunks on disk
    def save(self, folder: str = "data/indexes") -> None:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)

        # Vectors go in one file
        data = faiss.serialize_index(self.index)
        (path / "index.faiss").write_bytes(data.tobytes())

        # Text and metadata go in another
        text = json.dumps(self.chunks, ensure_ascii=False, indent=2)
        (path / "chunks.json").write_text(text, encoding="utf-8")

    # Get them back after a restart
    @classmethod
    def load(cls, folder: str = "data/indexes") -> "VectorStore":
        path = Path(folder)
        store = cls()

        data = np.frombuffer((path / "index.faiss").read_bytes(), dtype="uint8")
        store.index = faiss.deserialize_index(data.copy())
        store.chunks = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
        return store


# Quick test with tiny fake vectors (2 numbers instead of 384)
if __name__ == "__main__":
    store = VectorStore(dim=2)
    store.add(
        [[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]],
        [{"text": "cats"}, {"text": "python"}, {"text": "dogs"}],
    )

    for result in store.search([0.0, 1.0], k=3):
        print(f"{result['score']:.2f}  {result['text']}")

