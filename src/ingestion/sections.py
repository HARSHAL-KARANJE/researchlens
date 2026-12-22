# Section-aware splitting: cut pages at the paper's headings
# ("3.2.1 Scaled Dot-Product Attention"), so a chunk never mixes two sections
# and every chunk knows which section it came from.
#
# Works on the RAW page text (before clean_text), because headings are found by lines.

import re

# A line that is only a section number: "3", "3.2", "3.2.1", "3."
NUMBER_ONLY = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\.?$")

# A number and a title on one line: "3.2 Attention"
NUMBER_AND_TITLE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+(.+)$")

# Headings that have no number
NAMED = {"abstract", "introduction", "references", "acknowledgements",
         "acknowledgments", "conclusion", "conclusions", "appendix"}


# Looks like a heading title: starts with a capital, short, not a sentence
def is_title(text: str) -> bool:
    words = text.split()
    return (
        0 < len(words) <= 8
        and text[0].isupper()
        and not text.endswith((".", ",", ";", ":"))
        and sum(ch.isalpha() for ch in text) >= 0.7 * len(text.replace(" ", ""))
    )


# "3.2" -> (3, 2)
def as_tuple(number: str) -> tuple[int, ...]:
    return tuple(int(part) for part in number.split("."))


# Real section numbers have no zeros, small sub-numbers, and go forward: after 3.1
# comes 3.2, 4 or 3.1.1, never 74.0 (a table row) or 2 (a footnote after section 6)
def is_next_number(number: tuple, last: tuple) -> bool:
    return (
        all(part >= 1 for part in number)
        and all(part <= 15 for part in number[1:])
        and number > last
        and number[0] <= (last[0] if last else 0) + 1
    )


# Returns (heading, its number, how many lines it uses), or (None, None, 0)
def find_heading(lines: list[str], i: int, last: tuple) -> tuple[str | None, tuple | None, int]:
    line = lines[i].strip()

    if line.lower() in NAMED:
        return line, None, 1

    # Number on one line, title on the next
    match = NUMBER_ONLY.match(line)
    if match and i + 1 < len(lines) and is_title(lines[i + 1].strip()):
        number = as_tuple(match.group(1))
        if is_next_number(number, last):
            return f"{match.group(1)} {lines[i + 1].strip()}", number, 2

    # Number and title on the same line
    match = NUMBER_AND_TITLE.match(line)
    if match and is_title(match.group(2)):
        number = as_tuple(match.group(1))
        if is_next_number(number, last):
            return f"{match.group(1)} {match.group(2)}", number, 1

    return None, None, 0


# pages in, segments out: [{"text", "page", "source", "section"}]
# A page with two sections becomes two segments; a section can continue onto the next page
def split_sections(pages: list[dict]) -> list[dict]:
    segments = []
    section = ""  # text before the first heading (title, authors) gets no section
    last = ()     # number of the last numbered heading

    for page in pages:
        lines = page["text"].splitlines()
        current = []

        def flush():
            if "".join(current).strip():
                segments.append({**page, "text": "\n".join(current), "section": section})

        i = 0
        while i < len(lines):
            heading, number, used = find_heading(lines, i, last)
            if heading:
                # Close the segment before the heading, start a new section
                flush()
                current = []
                section = heading
                last = number or last
            current.extend(lines[i : i + max(used, 1)])
            i += max(used, 1)

        flush()

    return segments


# Quick test
if __name__ == "__main__":
    pages = [
        {"text": "Attention Is All You Need\nAbstract\nWe propose a model.\n1\nEncoder and Decoder Stacks\nThe encoder has 6 layers.",
         "page": 3, "source": "test.pdf"},
        {"text": "It continues here.\n74.0 BiLSTM (a table row, not a heading)\n2 Attention\nAn attention function maps a query.",
         "page": 4, "source": "test.pdf"},
    ]
    for segment in split_sections(pages):
        print(f"page {segment['page']} | {segment['section']!r:32} | {segment['text']!r}")
