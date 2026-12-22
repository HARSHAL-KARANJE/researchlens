# Phase 3 components on their own: corrective retrieval, decomposition, routing, memory

import pytest

import src.generation.llm as llm
from src.agent import corrective as corr
from src.agent.decompose import decompose_retrieve, interleave, split_question
from src.agent.memory import (
    Sessions, looks_like_follow_up, parse_reply, rewrite_follow_up, standalone_question,
)
from src.agent.router import Router


# ---------------- corrective retrieval ----------------

def chunk(text, rerank, page=1, source="a.pdf"):
    return {"text": text, "rerank": rerank, "page": page, "source": source}


class ScriptedRetriever:
    """Returns a fixed result per kind of search; records the calls."""
    reranker = object()

    def __init__(self, original, multi=None, hyde=None):
        self.results = {"original": original, "multi": multi or [], "hyde": hyde or []}
        self.calls = []

    def retrieve(self, question, k, min_score, min_rerank, queries=None, passages=None, sources=None):
        kind = "multi" if queries else "hyde" if passages else "original"
        self.calls.append((kind, question, min_rerank, sources))
        return self.results[kind][:k]


@pytest.fixture
def rewrites(monkeypatch):
    calls = []
    monkeypatch.setattr(corr, "multi_query", lambda q: calls.append("multi") or ["rephrased"])
    monkeypatch.setattr(corr, "hyde", lambda q: calls.append("hyde") or "a passage")
    return calls


def test_strong_first_search_makes_no_llm_call(rewrites):
    retriever = ScriptedRetriever([chunk("good", 0.9)])
    chunks, trace = corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12)
    assert rewrites == [] and [c["text"] for c in chunks] == ["good"]
    assert [s["step"] for s in trace] == ["retrieve"]


def test_weak_search_retries_multi_then_hyde(rewrites):
    retriever = ScriptedRetriever([chunk("weak", 0.05)], multi=[chunk("still weak", 0.1)],
                                  hyde=[chunk("found", 0.8, page=2)])
    chunks, trace = corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12)
    assert rewrites == ["multi", "hyde"]
    assert [s["step"] for s in trace] == ["retrieve", "multi-query", "hyde"]
    assert sum(s["llm_calls"] for s in trace) == 2
    assert [c["text"] for c in chunks] == ["found"]       # 0.05 and 0.1 are below the cut-off


def test_stops_retrying_once_strong(rewrites):
    retriever = ScriptedRetriever([chunk("weak", 0.05)], multi=[chunk("found", 0.8)])
    corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12)
    assert rewrites == ["multi"]


def test_every_attempt_is_judged_against_the_original_question(rewrites):
    retriever = ScriptedRetriever([chunk("weak", 0.05)], multi=[chunk("x", 0.1)], hyde=[chunk("y", 0.1)])
    corr.corrective_retrieve(retriever, "original question", 3, 0.5, 0.12)
    assert {question for _, question, _, _ in retriever.calls} == {"original question"}


def test_irrelevant_retry_results_cannot_pass_the_cut_off(rewrites):
    # The rewrite finds chunks that score HIGHER than the first search, but still below
    # the cut-off against the original question: the answer must be a refusal
    retriever = ScriptedRetriever([chunk("a", 0.01)], multi=[chunk("b", 0.08)], hyde=[chunk("c", 0.11)])
    chunks, _ = corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12)
    assert chunks == []


def test_pooling_is_never_worse_than_the_first_search(rewrites):
    retriever = ScriptedRetriever([chunk("first", 0.25, page=1)], multi=[chunk("other", 0.2, page=2)],
                                  hyde=[chunk("third", 0.15, page=3)])
    chunks, _ = corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12, weak_below=0.3)
    assert [c["text"] for c in chunks] == ["first", "other", "third"]


def test_duplicate_chunks_across_attempts_are_kept_once(rewrites):
    same = chunk("same", 0.2)
    retriever = ScriptedRetriever([same], multi=[dict(same, rerank=0.25)], hyde=[same])
    chunks, _ = corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12, weak_below=0.3)
    assert len(chunks) == 1 and chunks[0]["rerank"] == 0.25


def test_retry_budget(rewrites):
    retriever = ScriptedRetriever([chunk("weak", 0.05)])
    corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12, max_retries=1)
    assert rewrites == ["multi"]
    rewrites.clear()
    corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12, max_retries=0)
    assert rewrites == []


def test_empty_rewrite_is_skipped(monkeypatch):
    monkeypatch.setattr(corr, "multi_query", lambda q: [])
    monkeypatch.setattr(corr, "hyde", lambda q: "passage")
    retriever = ScriptedRetriever([chunk("weak", 0.05)], hyde=[chunk("found", 0.9)])
    _, trace = corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12)
    assert trace[1] == {"step": "multi-query", "skipped": "empty rewrite", "llm_calls": 1}
    assert [kind for kind, *_ in retriever.calls] == ["original", "hyde"]


def test_llm_down_keeps_the_first_search(ollama):
    ollama.down = True
    retriever = ScriptedRetriever([chunk("weak but relevant", 0.2)])
    chunks, trace = corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12, weak_below=0.3)
    assert [c["text"] for c in chunks] == ["weak but relevant"]
    assert trace[-1]["error"] == "LLM unavailable"
    assert len(trace) == 2                              # no HyDE attempt after a failure


def test_corrective_needs_a_reranker():
    retriever = ScriptedRetriever([])
    retriever.reranker = None
    with pytest.raises(ValueError):
        corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12)


def test_filter_is_passed_to_every_attempt(rewrites):
    retriever = ScriptedRetriever([chunk("weak", 0.05)])
    corr.corrective_retrieve(retriever, "q", 3, 0.5, 0.12, sources={"a.pdf"})
    assert len(retriever.calls) == 3 and all(s == {"a.pdf"} for *_, s in retriever.calls)


# ---------------- decomposition ----------------

def test_simple_question_is_not_sent_to_the_llm(ollama):
    assert split_question("Which optimizer was used?") == (["Which optimizer was used?"], 0)
    assert ollama.prompts == []


def test_split_parses_numbering_bullets_and_chatter(ollama):
    ollama.handler = lambda p: ("Here are the questions:\n1. How many layers does BERT have?\n"
                                "- How big is RAG's index?\n")
    parts, calls = split_question("How many layers does BERT have, and how big is RAG's index?")
    assert parts == ["How many layers does BERT have?", "How big is RAG's index?"] and calls == 1


@pytest.mark.parametrize("reply", ["Only one question here?", "", "a?\nb?\nc?\nd?\ne?",
                                   "q one is long enough?\nq two is long enough?\nq three is long enough?\nq four is long enough?"])
def test_split_falls_back_to_the_question(ollama, reply):
    ollama.handler = lambda p: reply
    question = "What is A, and what is B?"
    assert split_question(question)[0] == [question]


def test_split_rejects_parts_that_were_not_asked(ollama):
    # Measured failure: the 3B model copied the prompt's example / swapped the paper name
    ollama.handler = lambda p: "Which optimizer does BERT use?\nHow many GPUs was BERT trained on?"
    question = "On what GPUs was the Transformer trained, and which optimizer did it use?"
    assert split_question(question)[0] == [question]


def test_split_accepts_faithful_parts(ollama):
    ollama.handler = lambda p: "On what GPUs was the Transformer trained?\nWhich optimizer did the Transformer use?"
    question = "On what GPUs was the Transformer trained, and which optimizer did it use?"
    assert len(split_question(question)[0]) == 2


def test_is_faithful():
    from src.agent.decompose import is_faithful
    assert is_faithful("What networks encode the passages in DPR?", "What networks encode questions and passages in DPR?")
    assert not is_faithful("Which optimizer does the Transformer use?", "What special token starts every input?")


def test_split_llm_down(ollama):
    ollama.down = True
    assert split_question("What is A, and what is B?") == (["What is A, and what is B?"], 1)


def test_interleave_gives_every_part_a_slot_and_dedupes():
    a = [chunk("a1", 0.9), chunk("a2", 0.8, page=2)]
    b = [chunk("b1", 0.9, page=3), chunk("a1", 0.9)]            # duplicate of a1
    c = [chunk("c1", 0.9, page=4)]
    merged = interleave([a, b, c], limit=4)
    assert [x["text"] for x in merged] == ["a1", "b1", "c1", "a2"]


def test_decompose_retrieve_searches_each_part():
    searched = []

    def retrieve(text, k):
        searched.append((text, k))
        return [chunk(text, 0.9, page=len(searched))], [{"step": "retrieve"}]

    chunks, trace = decompose_retrieve("A and B?", retrieve, k=3, per_part=2, max_chunks=4,
                                       splitter=lambda q: (["part A?", "part B?"], 1))
    assert searched == [("part A?", 2), ("part B?", 2)]
    assert [c["text"] for c in chunks] == ["part A?", "part B?"]
    assert trace[0] == {"step": "decompose", "parts": ["part A?", "part B?"], "llm_calls": 1}
    assert [s["step"] for s in trace[1:]] == ["sub-question", "sub-question"]


def test_decompose_retrieve_single_part_is_unchanged():
    chunks, trace = decompose_retrieve("Just A?", lambda t, k: ([chunk(t, 0.9)], []), k=3,
                                       splitter=lambda q: ([q], 0))
    assert [c["text"] for c in chunks] == ["Just A?"] and trace[0]["parts"] == ["Just A?"]


def test_decompose_respects_a_larger_k():
    chunks, _ = decompose_retrieve(
        "A and B?", lambda t, k: ([chunk(f"{t}{i}", 0.9, page=i) for i in range(k)], []),
        k=6, per_part=3, max_chunks=4, splitter=lambda q: (["x", "y"], 1))
    assert len(chunks) == 6


# ---------------- routing ----------------

UNITS = [
    {"source": "alpha.pdf", "page": 1, "text": "Transformer attention encoder layers dropout"},
    {"source": "alpha.pdf", "page": 2, "text": "unrelated later page"},
    {"source": "beta.pdf", "page": 1, "text": "BERT masked language model WordPiece vocabulary"},
    {"source": "gamma.pdf", "page": 1, "text": "DPR dense passage retrieval FAISS index"},
]


def test_router_picks_the_clear_document():
    router = Router(UNITS, min_similarity=0.2, margin=0.05)
    assert router.route("BERT WordPiece vocabulary size") == {"beta.pdf"}


def test_router_profile_uses_the_first_page_only():
    router = Router(UNITS, min_similarity=0.1, margin=0.0)
    # Page 2's words are not in alpha's profile, so they don't match it at all
    assert dict(router.scores("unrelated later page"))["alpha.pdf"] == pytest.approx(0.0, abs=1e-6)


def test_router_ambiguous_question_searches_everything():
    router = Router(UNITS, min_similarity=0.2, margin=0.05)
    assert router.route("cooking rice") is None                     # below min similarity
    assert router.route("Transformer attention BERT masked") is None  # 2 words each: no clear margin


def test_router_only_chooses_among_allowed_documents():
    router = Router(UNITS, min_similarity=0.2, margin=0.05)
    # BERT is the best match overall, but the user allowed only alpha and gamma
    assert router.route("BERT WordPiece vocabulary", among={"alpha.pdf", "gamma.pdf"}) != {"beta.pdf"}
    assert router.route("DPR FAISS index", among={"alpha.pdf", "gamma.pdf"}) == {"gamma.pdf"}


def test_router_with_one_or_no_document():
    assert Router(UNITS[:2]).route("Transformer") is None
    assert Router([]).route("anything") is None
    assert Router(UNITS).route("BERT", among={"beta.pdf"}) is None    # one allowed: nothing to choose


# ---------------- memory ----------------

HISTORY = [("Which optimizer trains the Transformer?", "The Transformer uses Adam [alpha.pdf, page 1].")]


@pytest.mark.parametrize("question,expected", [
    ("What about its dropout rate?", True),
    ("And the vocabulary?", True),
    ("Dropout rate?", True),                                          # short
    ("How many parameters does BERT-Large have in total?", False),
])
def test_follow_up_detection(question, expected):
    assert looks_like_follow_up(question) is expected


def test_no_history_means_no_rewrite_and_no_llm_call(ollama):
    assert rewrite_follow_up("What about its dropout rate?", None) == ("What about its dropout rate?", 0)
    assert rewrite_follow_up("What about its dropout rate?", []) == ("What about its dropout rate?", 0)
    assert ollama.prompts == []


def test_standalone_question_with_history_is_not_rewritten(ollama):
    question = "How many parameters does BERT-Large have in total?"
    assert rewrite_follow_up(question, HISTORY) == (question, 0)


def test_follow_up_is_rewritten_with_the_history(ollama):
    ollama.handler = lambda p: "What is the Transformer's dropout rate?"
    assert rewrite_follow_up("What about its dropout rate?", HISTORY) == ("What is the Transformer's dropout rate?", 1)
    # The rewriter saw the earlier turn, without its citation noise only in the store (the
    # prompt shows the history as given)
    assert "Which optimizer trains the Transformer?" in ollama.prompts[0]


@pytest.mark.parametrize("reply,expected", [
    ("Here is the rewritten question:\nWhat is the Transformer's dropout rate?", "What is the Transformer's dropout rate?"),
    ('Standalone question: "What is BERT?"', "What is BERT?"),
    ("Sure.\nThe dropout rate of the Transformer\nWhat is its value?", "What is its value?"),
    ("", ""),
])
def test_parse_reply(reply, expected):
    assert parse_reply(reply) == expected


@pytest.mark.parametrize("reply", ["", "x", "y" * 400])
def test_bad_rewrite_keeps_the_original(ollama, reply):
    ollama.handler = lambda p: reply
    assert standalone_question("What about its dropout rate?", HISTORY) == "What about its dropout rate?"


def test_rewrite_llm_down_keeps_the_original(ollama):
    ollama.down = True
    assert rewrite_follow_up("What about its dropout rate?", HISTORY) == ("What about its dropout rate?", 1)


def test_sessions_are_isolated():
    sessions = Sessions()
    sessions.add("alice", "q1", "a1")
    sessions.add("bob", "q2", "a2")
    assert sessions.history("alice") == [("q1", "a1")]
    assert sessions.history("bob") == [("q2", "a2")]
    assert sessions.history("carol") == []


def test_sessions_keep_the_last_turns_and_drop_the_oldest_session():
    sessions = Sessions(max_sessions=2, max_turns=2)
    for i in range(3):
        sessions.add("a", f"q{i}", f"a{i}")
    assert [q for q, _ in sessions.history("a")] == ["q1", "q2"]
    sessions.add("b", "q", "a")
    sessions.add("a", "q3", "a3")          # "a" becomes the most recently used
    sessions.add("c", "q", "a")            # so "b" is dropped
    assert sessions.history("b") == [] and sessions.history("a") and len(sessions) == 2


def test_sessions_strip_citations_cap_answers_and_return_copies():
    sessions = Sessions()
    sessions.add("s", "q", "Adam [alpha.pdf, page 1]." + "x" * 5000)
    [(question, answer)] = sessions.history("s")
    assert "[alpha.pdf" not in answer and len(answer) <= 1000
    sessions.history("s").append(("injected", "turn"))
    assert len(sessions.history("s")) == 1


def test_sessions_clear():
    sessions = Sessions()
    sessions.add("s", "q", "a")
    assert sessions.clear("s") is True
    assert sessions.clear("s") is False and sessions.history("s") == []


def test_llm_counter_counts_rewrites(ollama):
    before = llm.calls
    ollama.handler = lambda p: "What is the Transformer's dropout rate?"
    standalone_question("What about its dropout rate?", HISTORY)
    assert llm.calls == before + 1
