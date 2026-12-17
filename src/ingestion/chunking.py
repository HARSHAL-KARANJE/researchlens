# Splits pages into overlapping chunks
def chunk_pages(pages: list[dict], size: int = 200, overlap: int = 40) -> list[dict]:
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

            # Save the chunk with its page and source
            chunks.append({
                "text": " ".join(chunk_words),
                "page": page["page"],
                "source": page["source"],
            })

            # Stop if this chunk reached the end of the page
            if start + size >= len(words):
                break

            # Move forward, but step back by `overlap`
            start += size - overlap

    return chunks


# Quick test, runs only when executed directly
if __name__ == "__main__":
    pages = [{
        "text": "Python is used for AI and data science",
        "page": 1,
        "source": "test.pdf",
    }]

    for chunk in chunk_pages(pages, size=3, overlap=1):
        print(chunk)
