# Embeddings (fake model), FAISS store, BM25, RRF, reranker and the Retriever

import numpy as np
import pytest

from src.embeddings.embedding_model import embed_chunks, embed_query
from src.retrieval.bm25_store import BM25Store, tokenize
from src.retrieval.reranker import Reranker
from src.retrieval.retriever import Retriever, rrf
from src.retrieval.vector_store import VectorStore


# --- embeddings (with the fake model from conftest) ---

def test_embeddings_are_unit_length():
    vectors = embed_chunks(["attention layers", "masked tokens"])
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.isclose(np.linalg.norm(embed_query("attention")), 1.0)


# --- vector store ---

def test_vector_store_ranks_by_cosine():
    store = VectorStore(dim=2)
    store.add([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]], [{"text": "a"}, {"text": "b"}, {"text": "c"}])
    assert [r["text"] for r in store.search([0.0, 1.0], k=3)] == ["b", "c", "a"]
    assert [p for p, _ in store.rank([1.0, 0.0])] == [0, 2, 1]


def test_vector_store_needs_one_vector_per_chunk():
    with pytest.raises(ValueError):
        VectorStore(dim=2).add([[1.0, 0.0]], [{"text": "a"}, {"text": "b"}])


def test_vector_store_empty_search():
    assert VectorStore(dim=2).search([1.0, 0.0]) == []
    assert VectorStore(dim=2).rank([1.0, 0.0]) == []


def test_vector_store_save_and_load(tmp_path):
    store = VectorStore(dim=2)
    store.add([[1.0, 0.0], [0.0, 1.0]], [{"text": "a", "page": 1}, {"text": "b", "page": 2}])
    store.save(str(tmp_path))
    loaded = VectorStore.load(str(tmp_path))
    assert loaded.chunks == store.chunks
    assert loaded.rank([0.0, 1.0]) == store.rank([0.0, 1.0])


# --- BM25 ---

def test_tokenize_drops_stopwords():
    assert tokenize("What is FAISS?") == ["faiss"]


def test_bm25_search_and_no_match():
    # (3 documents: in a 2-document corpus a word in 1 of them gets BM25 IDF log(1.5/1.5) = 0)
    store = BM25Store()
    store.add([{"text": "FAISS is a vector library"}, {"text": "Ollama runs models"},
               {"text": "BERT masks tokens"}])
    assert store.search("What is FAISS?") == [0]
    assert store.search("biryani recipe") == []
    assert store.search("the of is") == []          # only stopwords


# --- RRF ---

def test_rrf_rewards_agreement():
    fused = dict(rrf([[1, 2, 3], [3, 1, 2]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert max(fused, key=fused.get) == 1           # ranked high in both lists


# --- reranker ---

def test_reranker_scores_between_0_and_1():
    scores = Reranker().score("faiss index", ["faiss index build", "cooking rice"])
    assert all(0 < s < 1 for s in scores)
    assert scores[0] > scores[1]


def test_reranker_empty():
    assert Reranker().score("q", []) == []


# --- Retriever ---

def build(chunks, parents=None, rerank=True):
    store = VectorStore()
    store.add(embed_chunks([c["text"] for c in chunks]), chunks)
    bm25 = BM25Store()
    bm25.add(chunks)
    return Retriever(store, bm25, Reranker() if rerank else None, parents)


CHUNKS = [
    {"text": "FAISS builds the passage index", "source": "dpr.pdf", "page": 1},
    {"text": "BERT masks fifteen percent of tokens", "source": "bert.pdf", "page": 2},
    {"text": "the transformer uses six encoder layers", "source": "att.pdf", "page": 3},
]


def test_retriever_finds_the_matching_chunk():
    results = build(CHUNKS).retrieve("How does BERT mask tokens?", k=1, min_rerank=0.12)
    assert results[0]["source"] == "bert.pdf"
    assert {"score", "rrf", "rerank"} <= results[0].keys()


def test_retriever_metadata_filter_only_returns_allowed_files():
    results = build(CHUNKS).retrieve("How does BERT mask tokens?", k=3, min_rerank=0.0, sources={"dpr.pdf"})
    assert results and {r["source"] for r in results} == {"dpr.pdf"}


def test_retriever_unknown_filter_returns_nothing():
    assert build(CHUNKS).retrieve("BERT", k=3, sources={"missing.pdf"}) == []


def test_retriever_cut_off_refuses_unrelated_questions():
    assert build(CHUNKS).retrieve("How do I cook biryani?", k=3, min_rerank=0.12) == []


def test_retriever_without_reranker_uses_vector_cut_off():
    retriever = build(CHUNKS, rerank=False)
    assert retriever.retrieve("cook biryani", k=3, min_score=0.5) == []
    assert retriever.retrieve("BERT masks tokens", k=1, min_score=0.1)[0]["source"] == "bert.pdf"


def test_parent_child_returns_each_parent_once():
    parents = [{"text": "PARENT about BERT masking and tokens", "source": "bert.pdf", "page": 2}]
    children = [
        {"text": "BERT masks tokens", "source": "bert.pdf", "page": 2, "parent_id": 0},
        {"text": "masks fifteen percent of tokens", "source": "bert.pdf", "page": 2, "parent_id": 0},
    ]
    results = build(children, parents).retrieve("BERT masks tokens", k=3, min_rerank=0.0)
    assert len(results) == 1
    assert results[0]["text"] == parents[0]["text"]
    assert results[0]["child_text"] in {c["text"] for c in children}
