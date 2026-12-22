# Routing: decide WHICH document(s) a question should search, before searching.
#
# Each PDF gets a "profile": the start of its first page (title + abstract), embedded
# once. A question is compared with every profile. If one document wins clearly, only
# that document is searched (the same metadata filter the API's `sources` field uses).
# If no document wins clearly, everything allowed is searched, as before.
#
# This is semantic routing: no LLM call, so it costs a few milliseconds, and nothing is
# hard-coded to a particular set of papers.
#
# Two rules keep it safe (both enforced in rag_pipeline.py):
#   - a route only ever NARROWS the search: with a user filter, the router picks among
#     the user's files, and its fallback is the user's files, never more;
#   - a wrong route must not hide the answer: if the routed search finds nothing
#     relevant, the allowed documents are searched again without the route.

import numpy as np

from config.settings import ROUTER_MARGIN, ROUTER_MIN_SIMILARITY, ROUTER_PROFILE_WORDS
from src.embeddings.embedding_model import embed_chunks, embed_query

PROFILE_WORDS = ROUTER_PROFILE_WORDS
MIN_SIMILARITY = ROUTER_MIN_SIMILARITY
MARGIN = ROUTER_MARGIN


class Router:
    # units: text units with "source", "page", "text", in reading order. Pass the
    # parents when parent-child chunking is on (they don't overlap), else the chunks
    def __init__(
        self,
        units: list[dict],
        min_similarity: float = MIN_SIMILARITY,
        margin: float = MARGIN,
        profile_words: int = PROFILE_WORDS,
    ):
        self.min_similarity = min_similarity
        self.margin = margin

        # Profile text: the words of each document's first page, in order
        first_page = {}
        for unit in units:
            source = unit["source"]
            if source not in first_page or unit["page"] < first_page[source]:
                first_page[source] = unit["page"]
        words = {}
        for unit in units:
            if unit["page"] == first_page[unit["source"]]:
                words.setdefault(unit["source"], []).extend(unit["text"].split())

        self.sources = sorted(words)
        self.vectors = (
            embed_chunks([" ".join(words[s][:profile_words]) for s in self.sources])
            if self.sources else np.zeros((0, 1))
        )

    # Similarity of the question to every document (or only to `among`), best first
    def scores(self, question: str, among: set[str] | None = None) -> list[tuple[str, float]]:
        if not self.sources:
            return []
        similarity = self.vectors @ embed_query(question)
        ranked = [(self.sources[i], float(similarity[i])) for i in np.argsort(-similarity)]
        return [(s, v) for s, v in ranked if among is None or s in among]

    # {source} if one document clearly wins, otherwise None (search everything allowed)
    # among: the documents the user allowed (None = all)
    def route(self, question: str, among: set[str] | None = None) -> set[str] | None:
        ranked = self.scores(question, among)
        # Zero or one candidate: nothing to choose
        if len(ranked) < 2:
            return None
        (best, top), (_, second) = ranked[0], ranked[1]
        if top >= self.min_similarity and top - second >= self.margin:
            return {best}
        return None


# Quick test on the evaluation corpus (needs data/raw/eval)
if __name__ == "__main__":
    from pathlib import Path

    from src.pipeline.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline()
    for pdf in sorted(Path("data/raw/eval").glob("*.pdf")):
        pipeline.add_pdf(str(pdf))
    router = Router(pipeline.parents or pipeline.store.chunks)
    for q in [
        "What percentage of tokens does BERT mask during pre-training?",
        "Which library does DPR use to index passage embeddings?",
        "Compare DPR and RAG",
        "How do I make biryani?",
    ]:
        print(q, "->", router.route(q), [(s, round(v, 2)) for s, v in router.scores(q)[:2]])
