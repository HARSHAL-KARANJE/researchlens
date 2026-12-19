# Downloads the open-access arXiv papers used for evaluation into data/raw/eval/
# Run from the project root:  python -X utf8 evaluation/download_corpus.py

# For waiting between downloads and talking to arXiv
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("data/raw/eval")

# name on disk -> arXiv id
PAPERS = {
    "attention.pdf": "1706.03762",  # Attention Is All You Need
    "bert.pdf": "1810.04805",  # BERT
    "rag.pdf": "2005.11401",  # Retrieval-Augmented Generation
    "dpr.pdf": "2004.04906",  # Dense Passage Retrieval
    "sbert.pdf": "1908.10084",  # Sentence-BERT
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, arxiv_id in PAPERS.items():
        path = OUT_DIR / name
        if path.exists():
            print(f"skip {name} (already there)")
            continue

        request = urllib.request.Request(
            f"https://arxiv.org/pdf/{arxiv_id}", headers={"User-Agent": "research-eval-script"}
        )

        # Try 3 times, because the connection can drop
        data = None
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = response.read()
                break
            except OSError as e:
                print(f"  {name}: attempt {attempt} failed ({e}), retrying ...")
                time.sleep(10)
        if data is None:
            print(f"FAILED {name}: run the script again later")
            continue

        # A real PDF starts with %PDF
        if not data.startswith(b"%PDF"):
            print(f"FAILED {name}: not a PDF")
            continue

        path.write_bytes(data)
        print(f"saved {name}: {len(data) / 1024:.0f} KB")

        # Be polite to arXiv
        time.sleep(3)


if __name__ == "__main__":
    main()
