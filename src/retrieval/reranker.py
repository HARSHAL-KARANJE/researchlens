# Cross-encoder: reads the question and a chunk TOGETHER and scores how well they match
from sentence_transformers import CrossEncoder

import numpy as np
import torch

from config.settings import RERANKER_MODEL

MODEL_NAME = RERANKER_MODEL


class Reranker:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        # Loaded on first use, so starting the app stays fast
        self._model = None

    def _load(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    # One relevance score per chunk, between 0 and 1 (higher = answers the question)
    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []

        pairs = [(question, text) for text in texts]
        # The model outputs raw logits; sigmoid squeezes them into 0..1
        logits = self._load().predict(pairs, activation_fn=torch.nn.Identity())
        logits = np.asarray(logits, dtype="float64")
        return (1 / (1 + np.exp(-logits))).tolist()


# Quick test: a chunk that answers the question vs one that only shares the topic
if __name__ == "__main__":
    reranker = Reranker()
    question = "Does FAISS return the text of the chunk?"
    texts = [
        "FAISS is a library for fast vector search.",
        "FAISS returns positions and scores, so we keep a separate mapping from each position to its text.",
        "Ollama runs language models on your own computer.",
    ]
    for text, score in sorted(zip(texts, reranker.score(question, texts)), key=lambda x: -x[1]):
        print(f"{score:.3f}  {text}")
