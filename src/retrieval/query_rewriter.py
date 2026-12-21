# Query rewriting: use the LLM to turn the user's question into better search text
#
# multi_query: several rephrasings of the question, each searched, results merged with RRF
# hyde:        a short made-up answer passage, searched as if it were a document
#              (HyDE = Hypothetical Document Embeddings; an answer looks more like
#              the text we are searching than a question does)
#
# The rewritten text is only used to FIND candidates. The reranker and the relevance
# cut-off still judge against the user's original question, so an invented passage
# can't make an unanswerable question look answerable.

# For cleaning the LLM's list
import re

from src.generation.llm import generate


# A few rephrasings of the question, using the words a paper would use
def multi_query(question: str, n: int = 3) -> list[str]:
    prompt = f"""Rewrite the question below in {n} different ways, using the technical terms a research paper would use.
Write one question per line. Do not number them and do not add any other text.

Question: {question}"""

    lines = []
    for line in generate(prompt).splitlines():
        # Drop numbering or bullets the model may add anyway ("1.", "-", "*")
        line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip()
        if len(line) > 10 and line.lower() != question.lower():
            lines.append(line)

    return lines[:n]


# A short hypothetical passage that answers the question
def hyde(question: str) -> str:
    prompt = f"""Write a short passage of 2 to 3 sentences, in the style of a research paper, that answers the question below.
If you are not sure, write your best guess. It is only used to search, never shown to the user.

Question: {question}
Passage:"""

    return generate(prompt).strip()


# Quick test (needs Ollama running)
if __name__ == "__main__":
    question = "How does the model know the order of the words without recurrence?"
    print("Question:", question)
    print("\nMulti-query:")
    for q in multi_query(question):
        print("  -", q)
    print("\nHyDE passage:\n ", hyde(question))
