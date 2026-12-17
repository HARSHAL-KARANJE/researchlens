# For file paths
from pathlib import Path

# For reading PDFs
import pymupdf


# Returns text + metadata for each page
def load_pdf(path: str) -> list[dict]:
    pages = []

    # Open the PDF (auto-closes)
    with pymupdf.open(path) as doc:
        # Loop over pages
        for page in doc:
            # Extract text
            text = page.get_text()

            # Save text with metadata
            pages.append({
                "text": text,
                "page": page.number + 1,  # 0-based -> 1-based
                "source": Path(path).name,  # filename only
            })

    return pages


# Quick test, runs only when executed directly
if __name__ == "__main__":
    result = load_pdf("data/raw/sample.pdf")
    print(f"Pages: {len(result)}")
    print(result[0])

