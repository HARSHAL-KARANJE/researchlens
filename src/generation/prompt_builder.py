# Rules the LLM must follow
INSTRUCTIONS = """You are a research assistant.
Answer the question using only the context below.
Cite the source after each fact, like this: [file.pdf, page 3].
If the answer is not in the context, say: I don't know based on the given documents."""


# Turns the chunks into one block of text, each labelled with its source (and section)
def build_context(chunks: list[dict]) -> str:
    parts = []
    for chunk in chunks:
        label = f"[{chunk['source']}, page {chunk['page']}]"
        if chunk.get("label"):
            # A table or figure (Phase 4): "[bert.pdf, page 6] (Table 1)"
            label += f" ({chunk['label']})"
        elif chunk.get("section"):
            label += f" (section {chunk['section']})"
        parts.append(f"{label}\n{chunk['text']}")

    # Blank line between chunks
    return "\n\n".join(parts)


# Joins instructions + chunks + question into the final prompt
def build_prompt(question: str, chunks: list[dict]) -> str:
    context = build_context(chunks)

    return f"""{INSTRUCTIONS}

Context:
{context}

Question: {question}
Answer:"""


# Quick test, runs only when executed directly
if __name__ == "__main__":
    chunks = [
        {"text": "Cosine similarity measures the angle between two vectors.",
         "page": 3, "source": "sample.pdf"},
        {"text": "A value of 1 means the same direction.",
         "page": 3, "source": "sample.pdf"},
    ]

    print(build_prompt("What is cosine similarity?", chunks))
