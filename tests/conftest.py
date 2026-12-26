# Shared fixtures.
#
# Unit and integration tests never download a model or call Ollama: an autouse fixture
# swaps in deterministic fakes
#   - embeddings: a bag-of-words hash vector (same words -> similar vectors)
#   - reranker:   word overlap between question and passage, squashed into 0..1
#   - Ollama:     urllib.request.urlopen is replaced, so src.generation.llm.generate
#                 (and its call counter) runs for real against a scripted "server"
#
# Real models are used only by tests marked e2e (run with --e2e) and benchmark
# (run with --benchmark).

import hashlib
import io
import json
import re
import urllib.error
from pathlib import Path

import numpy as np
import pymupdf
import pytest

ROOT = Path(__file__).resolve().parent.parent

STOP = {"a", "an", "the", "is", "are", "of", "to", "in", "on", "for", "and", "or", "it", "its",
        "this", "that", "what", "how", "why", "do", "does", "which", "by", "with", "as", "be",
        "was", "were", "we", "use", "used", "uses", "about", "represent", "sentence", "searching",
        "relevant", "passages"}


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


# --- command-line options for the slow test groups ---

def pytest_addoption(parser):
    parser.addoption("--e2e", action="store_true", help="run end-to-end tests with the real models and Ollama")
    parser.addoption("--benchmark", action="store_true", help="run performance benchmarks (real models)")
    parser.addoption("--integration", action="store_true",
                     help="run Phase 6 integration tests against real PostgreSQL / Redis / Qdrant / MinIO")


def pytest_configure(config):
    config.addinivalue_line("markers", "e2e: needs the real embedding/reranker models and Ollama")
    config.addinivalue_line("markers", "benchmark: performance measurement with the real models")
    config.addinivalue_line("markers", "integration: needs the Docker services (run with --integration)")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "integration" in item.keywords and not config.getoption("--integration"):
            item.add_marker(pytest.mark.skip(reason="integration test: run with --integration"))
        if "e2e" in item.keywords and not config.getoption("--e2e"):
            item.add_marker(pytest.mark.skip(reason="end-to-end test: run with --e2e"))
        if "benchmark" in item.keywords and not config.getoption("--benchmark"):
            item.add_marker(pytest.mark.skip(reason="benchmark: run with --benchmark"))


# --- fakes ---

class FakeEmbedder:
    dim = 384

    def encode(self, texts, normalize_embeddings=True):
        single = isinstance(texts, str)
        rows = []
        for text in [texts] if single else texts:
            vector = np.zeros(self.dim, dtype="float32")
            for w in words(text):
                vector[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = np.linalg.norm(vector)
            rows.append(vector / norm if norm else vector)
        out = np.vstack(rows) if rows else np.zeros((0, self.dim), dtype="float32")
        return out[0] if single else out


class FakeCrossEncoder:
    # Logit from word overlap: no shared words -> about 0.02, all words shared -> about 0.98
    def predict(self, pairs, activation_fn=None):
        logits = []
        for question, passage in pairs:
            q, p = set(words(question)), set(words(passage))
            overlap = len(q & p) / len(q) if q else 0.0
            logits.append(8 * overlap - 4)
        return np.asarray(logits)


class FakeOllama:
    """Scripted LLM. `handler(prompt) -> str` decides the reply; `down = True` makes
    every call fail like an unreachable server. `prompts` records every call."""

    def __init__(self):
        self.prompts = []
        self.down = False
        self.handler = self.default

    @staticmethod
    def default(prompt: str) -> str:
        # Answer prompts: cite the first context label, like a well-behaved model
        label = re.search(r"\[([^\[\]]+\.pdf), page (\d+)\]", prompt)
        if "Answer:" in prompt and label:
            return f"The answer is in the context [{label.group(1)}, page {label.group(2)}]."
        if "Answer:" in prompt:
            return "I don't know based on the given documents."
        # Rewriters: echo the question back
        # (the last "Question:" line: prompts may contain an example question first)
        questions = re.findall(r"(?:Last question|Question): (.+)", prompt)
        return questions[-1] if questions else ""

    def urlopen(self, request, timeout=None):
        if self.down:
            raise urllib.error.URLError("connection refused")
        prompt = json.loads(request.data)["prompt"]
        self.prompts.append(prompt)
        body = json.dumps({"response": self.handler(prompt)}).encode()
        return _Response(body)


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def fake_models(request, monkeypatch):
    # e2e and benchmark tests use the real models
    if "e2e" in request.keywords or "benchmark" in request.keywords:
        yield None
        return
    import src.embeddings.embedding_model as embedding_model
    import src.generation.llm as llm
    import src.retrieval.reranker as reranker

    embedder = FakeEmbedder()
    monkeypatch.setattr(embedding_model, "get_model", lambda: embedder)
    monkeypatch.setattr(reranker.Reranker, "_load", lambda self: FakeCrossEncoder())
    ollama = FakeOllama()
    monkeypatch.setattr(llm.urllib.request, "urlopen", ollama.urlopen)
    yield ollama


@pytest.fixture
def ollama(fake_models):
    return fake_models


# --- tiny PDFs ---

PAPERS = {
    "alpha.pdf": [
        "Attention Transformer Paper\nAbstract\nThe Transformer model uses attention only.\n"
        "1 Introduction\nThe Transformer encoder has six identical layers.\n"
        "The Transformer was trained with the Adam optimizer on eight GPUs.",
        "2 Training\nThe Transformer dropout rate is 0.1 for the base model.\n"
        "Training the big Transformer took 3.5 days.",
    ],
    "beta.pdf": [
        "BERT Language Model Paper\nAbstract\nBERT is a bidirectional encoder pre-trained on text.\n"
        "1 Pre-training\nBERT masks 15 percent of the WordPiece tokens during pre-training.",
        "2 Vocabulary\nBERT uses a WordPiece vocabulary of 30000 tokens.\n"
        "BERT-Large has 340M parameters.",
    ],
    "gamma.pdf": [
        "Dense Passage Retrieval DPR Paper\nAbstract\nDPR retrieves passages with dense vectors.\n"
        "1 Indexing\nDPR indexes the passage embeddings with FAISS.\n"
        "Building the FAISS index takes 8.5 hours.",
        "2 Speed\nDPR processes 995 questions per second with an HNSW index.",
    ],
}


def make_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        y = 72
        for line in text.split("\n"):
            page.insert_text((72, y), line, fontsize=10)
            y += 14
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def papers(tmp_path) -> dict[str, Path]:
    folder = tmp_path / "raw"
    folder.mkdir()
    return {name: make_pdf(folder / name, pages) for name, pages in PAPERS.items()}


@pytest.fixture
def make_pipeline(papers):
    from src.pipeline.rag_pipeline import RAGPipeline

    def build(**flags) -> RAGPipeline:
        pipeline = RAGPipeline(**flags)
        for path in papers.values():
            pipeline.add_pdf(str(path))
        return pipeline

    return build
