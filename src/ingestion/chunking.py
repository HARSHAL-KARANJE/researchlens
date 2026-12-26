from config.settings import CHILD_OVERLAP, CHILD_SIZE, CHUNK_OVERLAP, CHUNK_SIZE, PARENT_SIZE


# Splits pages into overlapping chunks
def chunk_pages(pages: list[dict], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    # Stop bad values (overlap >= size would loop forever)
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")

    chunks = []

    for page in pages:
        # Split the page text into words
        words = page["text"].split()
        start = 0

        while start < len(words):
            # Take `size` words from the current position
            chunk_words = words[start : start + size]

            # Save the chunk with its page, source (and section, if known)
            chunks.append({**page, "text": " ".join(chunk_words)})

            # Stop if this chunk reached the end of the page
            if start + size >= len(words):
                break

            # Move forward, but step back by `overlap`
            start += size - overlap

    return chunks


# Parent-child chunking: small children are searched, big parents are sent to the LLM
# Returns (parents, children); each child has "parent_id" = its parent's index
def chunk_parent_child(
    pages: list[dict],
    parent_size: int = PARENT_SIZE,
    child_size: int = CHILD_SIZE,
    child_overlap: int = CHILD_OVERLAP,
) -> tuple[list[dict], list[dict]]:
    # Parents don't overlap, so the same text isn't sent to the LLM twice
    parents = chunk_pages(pages, parent_size, 0)

    children = []
    for parent_id, parent in enumerate(parents):
        # Children are cut from inside one parent, so they never cross it
        for child in chunk_pages([parent], child_size, child_overlap):
            child["parent_id"] = parent_id
            children.append(child)

    return parents, children


# The text used for SEARCHING a chunk: its section title + its text
# ("3.5 Positional Encoding: Since our model contains no recurrence ...")
# The title adds the topic words a chunk from the middle of a section is missing.
# A piece of a table or figure (Phase 4) gets its caption and column names instead
# ("Table 2: ... BLEU EN-DE | EN-FR: | Transformer (big) | 28.4 | 41.8 |")
def search_text(chunk: dict) -> str:
    if chunk.get("context"):
        return f"{chunk['context']}: {chunk['text']}"
    if chunk.get("section"):
        return f"{chunk['section']}: {chunk['text']}"
    return chunk["text"]


# Quick test, runs only when executed directly
if __name__ == "__main__":
    pages = [{
        "text": "Python is used for AI and data science",
        "page": 1,
        "source": "test.pdf",
    }]

    for chunk in chunk_pages(pages, size=3, overlap=1):
        print(chunk)

    # Parent-child: parents of 4 words, children of 2 words overlapping by 1
    print("\nParent-child:")
    parents, children = chunk_parent_child(pages, parent_size=4, child_size=2, child_overlap=1)
    for parent_id, parent in enumerate(parents):
        print(f"parent {parent_id}: {parent['text']!r}")
        for child in children:
            if child["parent_id"] == parent_id:
                print(f"    child: {child['text']!r}")
