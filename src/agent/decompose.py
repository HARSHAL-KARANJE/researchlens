# Query decomposition: a question that asks about several things ("compare DPR and
# BM25", "what X does BERT use and what Y does RAG use") is split into simple
# questions. Each one is searched on its own, and the results are combined, so that
# every part gets its own evidence instead of competing for the same top 3 slots.
#
# The answer is still written once, for the user's ORIGINAL question, from the combined
# context. The relevance cut-off still applies to every part, so a part with no
# evidence in the documents contributes nothing (and if no part has any, we refuse).

import re

from config.settings import DECOMPOSE_MAX_PARTS, DECOMPOSE_PER_PART, MAX_CONTEXT_CHUNKS
from src.generation.llm import generate
from src.retrieval.bm25_store import tokenize

# Only questions with one of these words/marks might hold several questions.
# Everything else skips the LLM call completely
MAYBE_MANY = re.compile(r"\b(and|compare|versus|vs\.?|differ\w*|both|between)\b|[,;]", re.IGNORECASE)

PROMPT = """If the question below asks about more than one thing, split it into separate questions. Each must make sense on its own: write names out ("BERT", "the Transformer") instead of "it" or "they".
If it asks about only one thing, write it again unchanged.
Write one question per line. Do not number them and do not add any other text.

Example
Question: When was the Eiffel Tower built, and how tall is it?
When was the Eiffel Tower built?
How tall is the Eiffel Tower?

Question: {question}
"""

# A part counts as faithful if at least this share of its content words come from the
# user's question. Measured: without this check the 3B model copied the prompt's example
# or swapped in another paper's name ("Which optimizer does BERT use?" for a question
# about the Transformer), see evaluation/decompose_results.md
FAITHFUL = 0.75

# Reply lines that are the model talking, not a question ("Here are the questions:")
CHATTER = re.compile(r"^(here|sure|the question|questions?:|separate|split)", re.IGNORECASE)


# "transformers" ~ "transformer", "encodes" ~ "encode": compare the first 5 letters
def _stem(word: str) -> str:
    return word[:5]


# Is every content word of the part (mostly) taken from the question? Words like
# "does" or "many" are not content; numbers and names are
def is_faithful(part: str, question: str, threshold: float = FAITHFUL) -> bool:
    asked = {_stem(w) for w in tokenize(question)}
    words = [_stem(w) for w in tokenize(part)]
    if not words:
        return False
    return sum(w in asked for w in words) / len(words) >= threshold


# The parts of a question; just [question] if it holds only one (or the LLM is down)
# Returns (parts, LLM calls made)
def split_question(question: str, max_parts: int = DECOMPOSE_MAX_PARTS) -> tuple[list[str], int]:
    if not MAYBE_MANY.search(question):
        return [question], 0

    try:
        reply = generate(PROMPT.format(question=question))
    except RuntimeError:
        return [question], 1

    parts = []
    for line in reply.splitlines():
        # Drop numbering or bullets the model may add anyway ("1.", "-", "*")
        line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip('"')
        if len(line) > 10 and not CHATTER.match(line) and line not in parts:
            parts.append(line)

    # A single part is not a split, and more than max_parts is the model rambling
    if not 2 <= len(parts) <= max_parts:
        return [question], 1
    # A part that brings in words the user never used is invented: keep the question
    if not all(is_faithful(part, question) for part in parts):
        return [question], 1
    return parts, 1


# Kept for callers that only want the parts
def decompose(question: str, max_parts: int = DECOMPOSE_MAX_PARTS) -> list[str]:
    return split_question(question, max_parts)[0]


# Takes the 1st chunk of every part, then the 2nd of every part, ... so that each part
# keeps its best evidence when the total is cut. The same chunk is kept once.
def interleave(results: list[list[dict]], limit: int) -> list[dict]:
    merged, seen = [], set()
    for rank in range(max((len(r) for r in results), default=0)):
        for chunks in results:
            if rank < len(chunks):
                chunk = chunks[rank]
                key = (chunk["source"], chunk["page"], chunk["text"])
                if key not in seen:
                    seen.add(key)
                    merged.append(chunk)
    return merged[:limit]


# retrieve_fn(question, k) -> (chunks, trace) searches for one question.
# Returns (chunks for all parts, trace). Each part gets up to per_part chunks; in total
# at most max(k, max_chunks), so a decomposed question stays inside the context budget.
def decompose_retrieve(
    question: str,
    retrieve_fn,
    k: int = 3,
    per_part: int = DECOMPOSE_PER_PART,
    max_chunks: int = MAX_CONTEXT_CHUNKS,
    splitter=None,
) -> tuple[list[dict], list[dict]]:
    parts, calls = (splitter or split_question)(question)
    trace = [{"step": "decompose", "parts": parts, "llm_calls": calls}]

    # One thing asked: nothing changes
    if len(parts) == 1:
        chunks, inner = retrieve_fn(question, k)
        return chunks, trace + inner

    results = []
    for part in parts:
        chunks, inner = retrieve_fn(part, per_part)
        results.append(chunks)
        trace.append({"step": "sub-question", "question": part, "chunks": len(chunks), "trace": inner})

    return interleave(results, max(k, max_chunks)), trace


# Quick test (needs Ollama running)
if __name__ == "__main__":
    for q in [
        "How many parameters does BERT-Large have, and how many does the BART generator in RAG have?",
        "Which optimizer was used to train the Transformer?",
        "Compare DPR and BM25 for finding passages",
    ]:
        print(q, "->", decompose(q))
