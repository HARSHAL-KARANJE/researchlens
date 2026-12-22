# Prompt building, citation checking, quotes, compression and the Ollama client

import pytest

import src.generation.llm as llm
from src.generation.compressor import compress, split_sentences
from src.generation.prompt_builder import build_prompt
from src.pipeline.rag_pipeline import build_sources, check_citations

CHUNKS = [
    {"text": "FAISS builds the index. It is fast.", "source": "dpr.pdf", "page": 4, "score": 0.7,
     "section": "3 Indexing"},
    {"text": "BERT masks tokens.", "source": "bert.pdf", "page": 2, "score": 0.6},
]


def test_prompt_labels_every_chunk_with_source_page_and_section():
    prompt = build_prompt("What builds the index?", CHUNKS)
    assert "[dpr.pdf, page 4] (section 3 Indexing)" in prompt
    assert "[bert.pdf, page 2]\nBERT masks tokens." in prompt
    assert prompt.rstrip().endswith("Question: What builds the index?\nAnswer:")
    assert "I don't know based on the given documents" in prompt


def test_check_citations_keeps_real_and_removes_invented_pages():
    answer = "FAISS builds it [dpr.pdf, page 4]. Also [dpr.pdf, page 99] and [fake.pdf, page 1]."
    cleaned, cited = check_citations(answer, CHUNKS)
    assert cited == [("dpr.pdf", 4)]
    assert "page 99" not in cleaned and "fake.pdf" not in cleaned
    assert "[dpr.pdf, page 4]" in cleaned
    assert "  " not in cleaned and " ." not in cleaned          # tidy after removal


def test_check_citations_counts_a_page_once():
    _, cited = check_citations("a [dpr.pdf, page 4] b [DPR.pdf, Page 4] [dpr.pdf, page 4]", CHUNKS)
    assert cited.count(("dpr.pdf", 4)) == 1


def test_build_sources_quotes_a_sentence_from_the_page():
    [source] = build_sources([("dpr.pdf", 4)], CHUNKS, "FAISS builds the index")
    assert source["page"] == 4 and source["section"] == "3 Indexing"
    assert source["quote"] in CHUNKS[0]["text"]


def test_split_sentences():
    assert split_sentences("One. Two! Three? four") == ["One.", "Two!", "Three? four"]


def test_compress_keeps_relevant_sentences_in_order():
    chunk = {"source": "t.pdf", "page": 1, "text": "Cats sleep. Adam optimizer used. Dogs bark. Warmup steps used."}
    [result] = compress("Which optimizer was used?", [chunk], keep=2)
    assert "Adam optimizer used." in result["text"]
    assert result["full_text"] == chunk["text"]


def test_compress_leaves_short_chunks_alone():
    chunk = {"source": "t.pdf", "page": 1, "text": "One sentence only."}
    assert compress("q", [chunk], keep=4) == [chunk]


# --- Ollama client (fake server from conftest) ---

def test_generate_counts_calls(ollama):
    before = llm.calls
    ollama.handler = lambda prompt: "  hello  "
    assert llm.generate("hi") == "hello"
    assert llm.calls == before + 1


def test_generate_unreachable_server_raises_runtime_error(ollama):
    ollama.down = True
    with pytest.raises(RuntimeError, match="Can't reach Ollama"):
        llm.generate("hi")
