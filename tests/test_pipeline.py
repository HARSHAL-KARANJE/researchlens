# The whole pipeline on three small PDFs, with the fake models from conftest.
# Covers: Phase 2 behaviour with every Phase 3 flag off, all 16 on/off combinations of
# (corrective, decompose, route, memory), their order and interaction, refusal, the
# metadata filter, graceful degradation and the saved index.

import itertools
import re

import pymupdf
import pytest

from config.settings import MAX_CONTEXT_CHUNKS
from src.pipeline.rag_pipeline import MIN_SCORE, RERANK_MIN, RAGPipeline

REFUSAL = "I don't know based on the given documents."
MULTI = "How large is the BERT WordPiece vocabulary, and how long does building the FAISS index take?"
PARTS = ["How large is the BERT WordPiece vocabulary?", "How long does building the DPR FAISS index take?"]
HISTORY = [("What percentage of tokens does BERT mask?", "BERT masks 15 percent of the tokens.")]
FOLLOW_UP = "And how large is its vocabulary, and its FAISS index build time?"


def scripted(prompt: str) -> str:
    """A well-behaved model for every prompt the pipeline sends."""
    if "Standalone question:" in prompt:                          # memory rewriter
        return MULTI
    if "split it into separate questions" in prompt:              # decomposition
        return "\n".join(PARTS)
    if "different ways" in prompt:                                 # multi-query
        return "BERT WordPiece vocabulary size\nFAISS index build hours"
    if "Passage:" in prompt:                                       # HyDE
        return "BERT uses a WordPiece vocabulary and DPR builds a FAISS index."
    labels = re.findall(r"\[([^\[\]]+\.pdf), page (\d+)\]", prompt)
    cites = " ".join(f"[{s}, page {p}]" for s, p in dict.fromkeys(labels))
    return f"Answer from the context {cites}."


@pytest.fixture
def llm_script(ollama):
    ollama.handler = scripted
    return ollama


# --- Phase 2 behaviour is unchanged with every Phase 3 flag off ---

def test_flags_off_matches_plain_retrieval(make_pipeline, llm_script):
    pipeline = make_pipeline()
    question = "How large is the BERT WordPiece vocabulary?"
    expected = pipeline.retriever.retrieve(question, 3, MIN_SCORE, RERANK_MIN)
    result = pipeline.ask(question)
    assert [c["text"] for c in result["context"]] == [c["text"] for c in expected]
    assert result["trace"] == [{"step": "retrieve", "chunks": len(expected)}]
    assert result["stats"]["llm_calls"] == 1 == len(llm_script.prompts)
    assert result["standalone_question"] == question
    assert result["cited"] and result["sources"][0]["source"] == "beta.pdf"


def test_defaults_are_off():
    pipeline = RAGPipeline()
    assert (pipeline.corrective, pipeline.decompose, pipeline.routing) == (False, False, False)


def test_unrelated_question_is_refused_without_calling_the_llm(make_pipeline, llm_script):
    result = make_pipeline().ask("How do I cook biryani at home?")
    assert result["answer"] == REFUSAL and result["context"] == [] and llm_script.prompts == []


def test_metadata_filter(make_pipeline, llm_script):
    result = make_pipeline().ask("How large is the BERT WordPiece vocabulary?", sources=["gamma.pdf"])
    assert all(c["source"] == "gamma.pdf" for c in result["context"])


def test_scanned_pdf_is_rejected(tmp_path):
    doc = pymupdf.open()
    doc.new_page().draw_rect(pymupdf.Rect(50, 50, 100, 100), fill=(0, 0, 0))
    doc.save(str(tmp_path / "scan.pdf"))
    with pytest.raises(ValueError, match="scanned"):
        RAGPipeline().add_pdf(str(tmp_path / "scan.pdf"))


def test_saved_index_roundtrip_and_change_detection(papers, tmp_path):
    raw, index = papers["alpha.pdf"].parent, tmp_path / "index"
    first = RAGPipeline()
    assert first.sync_folder(str(raw), str(index)) == (False, ["alpha.pdf", "beta.pdf", "gamma.pdf"])
    second = RAGPipeline()
    assert second.sync_folder(str(raw), str(index)) == (True, [])
    assert second.store.chunks == first.store.chunks and second.parents == first.parents
    # A changed file makes the saved index stale: everything is rebuilt
    papers["beta.pdf"].write_bytes(papers["beta.pdf"].read_bytes() + b"\n%changed")
    assert RAGPipeline().sync_folder(str(raw), str(index))[0] is False
    # A pipeline built differently does not load it
    assert RAGPipeline(sections=False).load(str(index)) is False


# --- all 16 combinations of the Phase 3 features ---

COMBOS = list(itertools.product([False, True], repeat=4))


@pytest.mark.parametrize("corrective,decompose,route,memory", COMBOS,
                         ids=[f"corr{int(a)}-dec{int(b)}-route{int(c)}-mem{int(d)}" for a, b, c, d in COMBOS])
def test_every_combination(make_pipeline, llm_script, corrective, decompose, route, memory):
    pipeline = make_pipeline(corrective=corrective, decompose=decompose, route=route)
    if memory:
        result = pipeline.ask(FOLLOW_UP, history=HISTORY)
    else:
        result = pipeline.ask(MULTI)
    steps = [s["step"] for s in result["trace"]]

    # Memory resolves the follow-up FIRST, so everything after works on the full question
    assert result["standalone_question"] == MULTI
    assert ("memory" in steps) is memory and (not memory or steps[0] == "memory")
    assert ("decompose" in steps) is decompose
    if decompose:
        # decomposition comes right after memory (or first), before any search
        assert steps.index("decompose") == int(memory)
    if not route:
        assert "route" not in str(steps)

    # An answer with valid evidence
    assert result["answer"] != REFUSAL and result["context"]
    parents = {p["text"] for p in pipeline.parents}
    for chunk in result["context"]:
        assert chunk["text"] in parents                       # parent-child reference is valid
        assert chunk["source"].endswith(".pdf") and chunk["page"] >= 1   # citation metadata survives
    cited_pages = {(s["source"], s["page"]) for s in result["sources"]}
    assert cited_pages <= {(c["source"], c["page"]) for c in result["context"]}

    # Duplicates removed and the context budget respected
    keys = [(c["source"], c["page"], c["text"]) for c in result["context"]]
    assert len(keys) == len(set(keys))
    assert len(keys) <= max(3, MAX_CONTEXT_CHUNKS)

    # A decomposed comparison keeps evidence for BOTH papers, also when routed
    if decompose:
        assert {"beta.pdf", "gamma.pdf"} <= {c["source"] for c in result["context"]}

    # LLM calls: counted exactly, and within budget (memory 1 + decompose 1 + 2 retries
    # per searched question + 1 answer)
    assert result["stats"]["llm_calls"] == len(llm_script.prompts)
    searches = len(PARTS) if decompose else 1
    assert result["stats"]["llm_calls"] <= memory + decompose + 2 * searches * corrective + 1


# --- interactions ---

def test_memory_runs_before_routing(make_pipeline, ollama):
    ollama.handler = lambda p: ("How large is the BERT WordPiece vocabulary?" if "Standalone question:" in p
                                else scripted(p))
    pipeline = make_pipeline(route=True)
    pipeline.get_router().min_similarity = 0.1
    result = pipeline.ask("And how large is its vocabulary?", history=HISTORY)
    route = next(s for s in result["trace"] if s["step"] == "route")
    assert route["documents"] == ["beta.pdf"]     # routed on the rewritten question


def test_routing_never_broadens_an_explicit_filter(make_pipeline, llm_script):
    pipeline = make_pipeline(route=True)
    result = pipeline.ask("How large is the BERT WordPiece vocabulary?", sources=["alpha.pdf"])
    assert all(c["source"] == "alpha.pdf" for c in result["context"])
    for step in result["trace"]:
        if step["step"] == "route-fallback":
            assert step["documents"] == ["alpha.pdf"]


def test_routing_chooses_within_the_users_files(make_pipeline, llm_script):
    pipeline = make_pipeline(route=True)
    pipeline.get_router().min_similarity = 0.1
    result = pipeline.ask("How large is the BERT WordPiece vocabulary?", sources=["alpha.pdf", "beta.pdf"])
    assert result["trace"][0] == {"step": "route", "documents": ["beta.pdf"]}
    assert {c["source"] for c in result["context"]} == {"beta.pdf"}


def test_wrong_route_falls_back_to_all_documents(make_pipeline, llm_script, monkeypatch):
    pipeline = make_pipeline(route=True)
    monkeypatch.setattr(pipeline.get_router(), "route", lambda question, among=None: {"alpha.pdf"})
    result = pipeline.ask("How large is the BERT WordPiece vocabulary?")
    steps = [s["step"] for s in result["trace"]]
    assert steps[:3] == ["route", "retrieve", "route-fallback"]
    assert result["context"][0]["source"] == "beta.pdf"


def test_router_is_rebuilt_when_a_document_is_added(papers, llm_script, tmp_path):
    from tests.conftest import PAPERS, make_pdf
    pipeline = RAGPipeline(route=True)
    pipeline.add_pdf(str(papers["alpha.pdf"]))
    pipeline.add_pdf(str(papers["gamma.pdf"]))
    assert pipeline.get_router().sources == ["alpha.pdf", "gamma.pdf"]
    pipeline.add_pdf(str(make_pdf(tmp_path / "beta.pdf", PAPERS["beta.pdf"])))
    assert pipeline.get_router().sources == ["alpha.pdf", "beta.pdf", "gamma.pdf"]


def test_corrective_retry_is_recorded_and_judged_on_the_original(make_pipeline, llm_script, monkeypatch):
    import src.agent.corrective as corr
    monkeypatch.setattr(corr, "WEAK_BELOW", 1.01)       # every search looks weak
    pipeline = make_pipeline(corrective=True)
    result = pipeline.ask("How large is the BERT WordPiece vocabulary?")
    steps = [s["step"] for s in result["trace"]]
    assert steps == ["retrieve", "multi-query", "hyde"]
    assert result["stats"]["llm_calls"] == 3            # 2 rewrites + 1 answer
    assert result["standalone_question"] == "How large is the BERT WordPiece vocabulary?"


# --- graceful degradation ---

def test_llm_down_every_feature_degrades_and_generation_reports_it(make_pipeline, ollama):
    ollama.down = True
    pipeline = make_pipeline(corrective=True, decompose=True, route=True)
    with pytest.raises(RuntimeError, match="Can't reach Ollama"):
        pipeline.ask("How large is the BERT WordPiece vocabulary, and its FAISS index?", history=HISTORY)


def test_llm_down_refusal_still_works(make_pipeline, ollama):
    ollama.down = True
    result = make_pipeline(corrective=True, decompose=True, route=True).ask("How do I cook biryani?")
    assert result["answer"] == REFUSAL
    assert any(s.get("error") == "LLM unavailable" for s in result["trace"])


def test_invalid_model_answer_citations_are_removed(make_pipeline, ollama):
    ollama.handler = lambda p: "It is 30000 [made-up.pdf, page 77]."
    result = make_pipeline().ask("How large is the BERT WordPiece vocabulary?")
    assert "made-up.pdf" not in result["answer"]
    assert result["cited"] is False and result["sources"]       # our code attaches the real pages
