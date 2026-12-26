# For loading and running the embedding model
from sentence_transformers import SentenceTransformer


from config.settings import EMBEDDING_MODEL

MODEL_NAME = EMBEDDING_MODEL

# bge recommends this prefix for questions only, not for chunks
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Holds the model after the first load
_model = None


# Loads the model once and reuses it
def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


# List of chunk texts in, one vector per chunk out
def embed_chunks(texts: list[str]):
    # normalize_embeddings scales every vector to length 1
    return get_model().encode(texts, normalize_embeddings=True)


# Optional cache for question vectors (Phase 6: Redis or in-memory, see src/cache/cache.py).
# An object with get_vector(model, text) -> array | None and set_vector(model, text, array).
# None (the default) = no cache, exactly as before
query_cache = None


def set_query_cache(cache) -> None:
    global query_cache
    query_cache = cache


# One question in, one vector out
def embed_query(question: str):
    if query_cache is not None:
        cached = query_cache.get_vector(MODEL_NAME, question)
        if cached is not None:
            return cached
    vector = get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    if query_cache is not None:
        query_cache.set_vector(MODEL_NAME, question, vector)
    return vector


# Quick test, runs only when executed directly
if __name__ == "__main__":
    texts = [
        "Chunks overlap so that an idea on a boundary is not cut in half.",
        "FAISS is a library for fast vector search.",
        "Ollama runs language models on your own computer.",
    ]
    question = "Why do chunks overlap?"

    chunk_vectors = embed_chunks(texts)
    query_vector = embed_query(question)

    print("Chunk vectors:", chunk_vectors.shape)
    print("Query vector:", query_vector.shape)

    # Vectors have length 1, so dot product = cosine similarity
    scores = chunk_vectors @ query_vector

    print(f"\nQuestion: {question}")
    for text, score in zip(texts, scores):
        print(f"{score:.3f}  {text}")
