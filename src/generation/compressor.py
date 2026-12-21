# Context compression: keep only the sentences of each chunk that are about the question
#
# Parent-child sends 400-word parents to the LLM. Most of a parent is about something
# else, and a small model gets distracted by it. Here every sentence is compared with
# the question (embedding similarity) and only the best few per chunk are kept,
# in their original order. Removed stretches are marked with "...".

# For splitting text into sentences
import re

from src.embeddings.embedding_model import embed_chunks, embed_query

# A sentence ends at . ! ? followed by a capital letter, digit, quote or bracket
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text) if s.strip()]


# Returns new chunks whose text holds only the `keep` most relevant sentences
def compress(question: str, chunks: list[dict], keep: int = 4) -> list[dict]:
    sentences = [split_sentences(chunk["text"]) for chunk in chunks]

    # One embedding call for all sentences of all chunks (normalized, so dot = cosine)
    flat = [s for group in sentences for s in group]
    if not flat:
        return chunks
    scores = embed_chunks(flat) @ embed_query(question)

    compressed, start = [], 0
    for chunk, group in zip(chunks, sentences):
        group_scores = scores[start : start + len(group)]
        start += len(group)

        # Short chunk: nothing to remove
        if len(group) <= keep:
            compressed.append(chunk)
            continue

        # Indexes of the best sentences, back in reading order
        best = sorted(sorted(range(len(group)), key=lambda i: group_scores[i], reverse=True)[:keep])

        # Join them, with "..." where sentences were removed
        parts = []
        for n, i in enumerate(best):
            if n == 0 and i > 0 or n > 0 and i != best[n - 1] + 1:
                parts.append("...")
            parts.append(group[i])
        if best[-1] != len(group) - 1:
            parts.append("...")

        compressed.append({**chunk, "text": " ".join(parts), "full_text": chunk["text"]})

    return compressed


# Quick test
if __name__ == "__main__":
    chunk = {
        "source": "test.pdf",
        "page": 1,
        "text": (
            "The Transformer has no recurrence. Training took 12 hours on 8 GPUs. "
            "To give the model word order, positional encodings are added to the embeddings. "
            "We used the Adam optimizer. The encodings use sine and cosine functions. "
            "Results are shown in Table 2."
        ),
    }
    [result] = compress("How does the model know the word order?", [chunk], keep=2)
    print("Before:", chunk["text"])
    print("After: ", result["text"])
