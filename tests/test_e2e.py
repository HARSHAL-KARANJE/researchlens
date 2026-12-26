# End-to-end with the REAL models and Ollama, on the evaluation corpus (data/raw/eval).
# Skipped unless run with --e2e / --benchmark; skipped too when the corpus or Ollama is missing.
#
#   python -X utf8 -m pytest tests/test_e2e.py --e2e -v
#   python -X utf8 -m pytest tests/test_e2e.py --benchmark -v -s

import time
from pathlib import Path

import pytest

from api.routes import check_ollama

CORPUS = Path(__file__).resolve().parent.parent / "data/raw/eval"
REFUSAL = "i don't know"


@pytest.fixture(scope="module")
def pipeline():
    if not sorted(CORPUS.glob("*.pdf")):
        pytest.skip("no evaluation corpus: run evaluation/download_corpus.py")
    from src.pipeline.rag_pipeline import RAGPipeline
    rag = RAGPipeline()
    for pdf in sorted(CORPUS.glob("*.pdf")):
        rag.add_pdf(str(pdf))
    return rag


@pytest.fixture(scope="module")
def ollama_up():
    running, model = check_ollama()
    if not (running and model):
        pytest.skip("Ollama or the model is not available")


@pytest.mark.e2e
def test_answerable_question_is_answered_with_a_real_citation(pipeline, ollama_up):
    result = pipeline.ask("What percentage of tokens does BERT mask during pre-training?")
    assert "15" in result["answer"]
    assert any(s["source"] == "bert.pdf" for s in result["sources"])


@pytest.mark.e2e
def test_off_topic_question_is_refused_without_the_llm(pipeline):
    result = pipeline.ask("How do I make biryani?")
    assert REFUSAL in result["answer"].lower() and result["stats"]["llm_calls"] == 0


@pytest.mark.e2e
@pytest.mark.xfail(strict=False, reason="known limitation: near-topic questions can pass the reranker cut-off")
def test_near_topic_unanswerable_question_is_refused(pipeline, ollama_up):
    result = pipeline.ask("How does LoRA reduce the number of trainable parameters?")
    assert REFUSAL in result["answer"].lower()


@pytest.mark.e2e
def test_follow_up_is_resolved_by_memory(pipeline, ollama_up):
    history = [("Which optimizer was used to train the Transformer?", "The Transformer was trained with Adam.")]
    result = pipeline.ask("What about its dropout rate?", history=history)
    assert "transformer" in result["standalone_question"].lower()
    assert "0.1" in result["answer"]


@pytest.fixture(scope="module")
def multimodal_pipeline():
    if not (CORPUS / "attention.pdf").exists():
        pytest.skip("no evaluation corpus: run evaluation/download_corpus.py")
    from src.pipeline.rag_pipeline import RAGPipeline
    rag = RAGPipeline(tables=True, figures=True, ocr=True)
    rag.add_pdf(str(CORPUS / "attention.pdf"))
    return rag


@pytest.mark.e2e
def test_table_value_is_answered_from_the_table(multimodal_pipeline, ollama_up):
    # 3.3 (x 10^18 FLOPs) is only in Table 2, not in the paper's ordinary text. Question tab-3 of
    # evaluation/questions_multimodal.json: refused text-only, correct with tables (run 3).
    # (tab-1, ConvS2S 40.46, is refused by the 3B model even with the table retrieved first)
    result = multimodal_pipeline.ask("What is the training cost in FLOPs of the base Transformer model?")
    assert "3.3" in result["answer"]
    assert any("Table 2" in s["labels"] for s in result["sources"] + result["retrieved"])


@pytest.mark.e2e
def test_figure_image_words_are_read_by_ocr(multimodal_pipeline):
    figure = [c for c in multimodal_pipeline.store.chunks if c.get("label") == "Figure 1"]
    assert figure and "Feed Forward" in " ".join(c["text"] for c in figure)


@pytest.mark.benchmark
def test_retrieval_latency(pipeline):
    questions = ["How many attention heads does the Transformer use?", "Which library does DPR use to index?",
                 "What GLUE score does BERT achieve?", "How many documents are in RAG's index?"] * 5
    pipeline.retriever.retrieve("warm up", 3)
    times = []
    for q in questions:
        start = time.perf_counter()
        pipeline.retriever.retrieve(q, 3, 0.55, 0.12)
        times.append(time.perf_counter() - start)
    times.sort()
    p95 = times[int(0.95 * (len(times) - 1))]
    print(f"\nretrieval over {len(times)} questions: mean {1000 * sum(times) / len(times):.0f} ms, p95 {1000 * p95:.0f} ms")
    assert p95 < 10
