# Stable identifiers for documents, versions and chunks, and the "units" research mode
# reads: the passages the RAG pipeline already keeps (its parents, or its chunks when
# parent-child is off). Nothing is re-chunked, so a research citation points at exactly
# the text the ordinary pipeline would show.
#
#   doc_id      from the file name: the same paper keeps it when its PDF is updated
#   version_id  from the file's bytes: changes whenever the PDF changes
#   chunk_id    from version + page + text: changes when the passage changes

import hashlib
import re
import unicodedata
from pathlib import Path

from src.research.schemas import Evidence, short_hash


def doc_id_of(source: str) -> str:
    return "doc:" + short_hash(Path(source).name.lower())[:12]


def version_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def chunk_id_of(version_id: str, page: int, text: str) -> str:
    return "chk:" + short_hash(version_id, page, text)


# The passages of one document, each with its ids: [{"chunk_id", "doc_id", "version_id",
# "source", "page", "text", "section", "kind", "label"}]
def units_of(pipeline, source: str, version_id: str) -> list[dict]:
    pool = pipeline.parents if pipeline.parents is not None else pipeline.store.chunks
    out = []
    for unit in pool:
        if unit["source"] != source:
            continue
        out.append({
            "chunk_id": chunk_id_of(version_id, unit["page"], unit["text"]),
            "doc_id": doc_id_of(source),
            "version_id": version_id,
            "source": source,
            "page": unit["page"],
            "text": unit["text"],
            "section": unit.get("section") or None,
            "kind": unit.get("kind"),
            "label": unit.get("label"),
        })
    return out


# The first line of page 1, used as the title in reports and to resolve "Paper B" style
# references between documents
def title_of(units: list[dict]) -> str:
    first = sorted(units, key=lambda u: u["page"])
    if not first:
        return ""
    words = first[0]["text"].split()
    return " ".join(words[:14])


_SPACE = re.compile(r"\s+")


# The text with every character NFKC-folded ("ﬁ" -> "fi"), and for each folded character
# the position of the original one, so a match can be mapped back to the exact span
def _fold(text: str) -> tuple[str, list[int]]:
    chars, index = [], []
    for i, ch in enumerate(text):
        for folded in unicodedata.normalize("NFKC", ch):
            chars.append(folded)
            index.append(i)
    return "".join(chars), index


# Between two quote words: spaces, line breaks, hyphens, and quotation marks, brackets or
# commas the model left out ('"Leaf Plus" refers to' quoted as 'Leaf Plus refers to')
SEP = r"[\s\-\"\u201c\u201d\u2018\u2019'(),;:]*"


# One quote word as a pattern: a hyphen in it may be a line break in the PDF, and the PDF
# may break the word itself at a line end ("sec- onds" for "seconds")
def _word(word: str) -> str:
    word = word.strip("\"\u201c\u201d\u2018\u2019'(),;:")
    pieces = [r"(?:-\s*)?".join(re.escape(ch) for ch in piece) for piece in word.split("-") if piece]
    return r"[\s\-]*".join(pieces)


def _span(quote: str, text: str) -> tuple[int, int] | None:
    quote = unicodedata.normalize("NFKC", quote)
    words = [w for w in (_word(x) for x in _SPACE.split(quote.strip())) if w]
    if len(words) < 2:
        return None
    folded, index = _fold(text)
    match = re.search(SEP.join(words), folded, re.IGNORECASE)
    if not match:
        return None
    return index[match.start()], index[match.end() - 1] + 1


# Finds a quote in a passage, ignoring case, whitespace, ligatures ("ﬁ" = "fi"),
# hyphenation at line ends and left-out quotation marks. Returns the passage's own text
# for it (the exact span), or None. This is what makes every stored fact traceable: an
# extractor's quote that is not really in the chunk (paraphrased or invented) is rejected
def locate(quote: str, text: str) -> str | None:
    span = _span(quote, text)
    return text[span[0]:span[1]] if span else None


SENTENCE_END = re.compile(r"[.!?][\"\u201d)]?(?=\s+[A-Z\"\u201c(]|\s*$)")
MAX_SENTENCE = 600


# The whole sentence of the passage a quote lies in. A small model often quotes only part
# of it ("reaches 88% accuracy on ..."), leaving out the subject; the sentence has it
def sentence_around(text: str, start: int, end: int) -> tuple[int, int]:
    left = 0
    for m in SENTENCE_END.finditer(text, 0, start):
        left = m.end()
    m = SENTENCE_END.search(text, max(end - 1, 0))
    right = m.end() if m else len(text)
    while left < start and text[left].isspace():
        left += 1
    if right - left > MAX_SENTENCE:
        return start, end
    return left, right


# Evidence for a quote: its exact span, widened to the whole sentence of the passage
def evidence_for(unit: dict, quote: str) -> Evidence | None:
    span = _span(quote, unit["text"])
    if span is None:
        return None
    left, right = sentence_around(unit["text"], *span)
    return Evidence(
        doc_id=unit["doc_id"], version_id=unit["version_id"], source=unit["source"],
        page_start=unit["page"], page_end=unit["page"], chunk_id=unit["chunk_id"],
        quote=unit["text"][left:right],
    )
