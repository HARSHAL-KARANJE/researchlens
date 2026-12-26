# Phase 4: multimodal ingestion. Reads the parts of a PDF that plain text extraction
# loses or garbles, and turns each into text the existing search can use:
#
#   tables   -> a Markdown table with its caption ("Table 2: ..."), one chunk per table
#   figures  -> the figure's caption plus the words inside the figure (vector labels,
#               or OCR of the figure image), one chunk per figure
#   OCR      -> a scanned page (an image, no text layer) is read with a local OCR model
#
# Nothing here calls the LLM. Every item keeps "source" and "page", so citations work
# exactly as for text, and carries "kind" ("table" / "figure") and "label" ("Table 2").

import re

import pymupdf

from config.settings import OCR_DPI, OCR_MIN_CHARS, PARENT_SIZE

# "Table 2: The Transformer achieves ..."  (a caption, not "Table 2 shows ...")
TABLE_CAPTION = re.compile(r"^\s*(Table\s+\d+)\s*[:.]", re.IGNORECASE)
FIGURE_CAPTION = re.compile(r"^\s*((?:Figure|Fig\.)\s*\d+)\s*[:.]", re.IGNORECASE)

# PyMuPDF names columns without a header "Col3"
AUTO_HEADER = re.compile(r"^Col\d+$")

CAPTION_WORDS = 60   # captions can be long paragraphs; the first words carry the topic
LABEL_WORDS = 80     # words taken from inside a figure


def _clean(cell) -> str:
    return " ".join(str(cell or "").split())


def _words(text: str, limit: int) -> str:
    words = text.split()
    return " ".join(words[:limit]) + (" ..." if len(words) > limit else "")


# --- Tables ---

# PDF tables often stack several rows inside one cell: "BM25\nDPR\nBM25 + DPR" next to
# "59.1\n78.4\n76.6". When every multi-line cell of a row has the same number of lines,
# they are rows that were merged, so split them again. A one-line cell next to them
# spans those rows (e.g. "Single" for a group of models) and is repeated. If the counts
# disagree (a value is missing), the row is kept as one row: guessing would misalign it.
def unmerge_row(row: list) -> list[list[str]]:
    parts = [[_clean(p) for p in str(c).split("\n") if _clean(p)] if c else [] for c in row]
    counts = {len(p) for p in parts if len(p) > 1}
    if len(counts) != 1:
        return [[" ".join(p) for p in parts]]
    n = counts.pop()
    if any(len(p) not in (0, 1, n) for p in parts):
        return [[" ".join(p) for p in parts]]
    return [[(p[i] if len(p) == n else (p[0] if p else "")) for p in parts] for i in range(n)]


def to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    # A "|" inside a cell ("|u - v|") would split it in Markdown
    rows = [[c.replace("|", "\\|") for c in r] + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


# Text blocks of a page: (x0, y0, x1, y1, text)
def _blocks(page) -> list[tuple]:
    return [(b[0], b[1], b[2], b[3], b[4]) for b in page.get_text("blocks") if b[6] == 0]


def _overlaps_x(a, b) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > 0


# The caption block nearest to a box (above or below), that overlaps it horizontally
def find_caption(blocks: list[tuple], box, pattern: re.Pattern, max_gap: float = 60.0):
    best, best_gap = None, max_gap
    for block in blocks:
        if not pattern.match(block[4]) or not _overlaps_x(block, box):
            continue
        gap = block[1] - box[3] if block[1] >= box[3] - 2 else box[1] - block[3]
        if -2 <= gap < best_gap:
            best, best_gap = block, max(gap, 0)
    return best


NUMBER = re.compile(r"^[-+±]?\(?\d[\d.,]*%?\)?\*?$|^-$")


# Column x-ranges from the white space between words: an x position covered by
# (almost) no line of the table, over a gap wider than a word space, separates columns.
# words: PyMuPDF words (x0, y0, x1, y1, text, ...). Returns [(x0, x1), ...] left to right
def whitespace_columns(words: list, min_gap: float = 6.0) -> list[tuple]:
    if not words:
        return []
    lines = {}
    for w in words:
        lines.setdefault(round((w[1] + w[3]) / 2 / 3), []).append((w[0], w[2]))
    left = int(min(w[0] for w in words))
    right = int(max(w[2] for w in words)) + 1
    cover = [0] * (right - left + 1)
    for spans in lines.values():
        for x0, x1 in spans:
            for x in range(int(x0) - left, int(x1) - left + 1):
                cover[x] += 1
    limit = max(0, int(0.1 * len(lines)))
    columns, start, empty = [], None, 0
    for x, count in enumerate(cover):
        if count > limit:
            if start is None:
                start = x
            elif empty >= min_gap:
                columns.append((left + start, left + x - empty))
                start = x
            empty = 0
        elif start is not None:
            empty += 1
    if start is not None:
        columns.append((left + start, right))
    return [(float(a), float(b)) for a, b in columns]


# Rebuilds a table from the positions of its words, which survives what the cell
# text does not: a blank cell next to stacked rows, or a header written across two
# columns ("BLEU" over "EN-DE  EN-FR"). Each word goes to the column it sits under;
# in a row whose numbers are on several lines, each line is a row of its own.
# Returns (header, rows), or None to fall back to the cell text.
def rebuild_from_words(page, table) -> tuple[list[str], list[list[str]]] | None:
    columns = []
    for c in range(table.col_count):
        xs = [row.cells[c] for row in table.rows if c < len(row.cells) and row.cells[c]]
        if not xs:
            return None
        columns.append((min(b[0] for b in xs), max(b[2] for b in xs)))

    words_all = page.get_text("words", clip=pymupdf.Rect(table.bbox))
    if not words_all:
        return None
    # Columns found from white space between words are often finer than the cell
    # grid (which glues "EN-DE" and "EN-FR" under one header). They follow where the
    # values really are, so use them unless they find fewer columns than the grid,
    # or absurdly many
    body_y = table.rows[0].bbox[3] if len(table.rows) > 1 else table.bbox[1]
    gaps = whitespace_columns([w for w in words_all if (w[1] + w[3]) / 2 > body_y])
    if table.col_count <= len(gaps) <= 4 * table.col_count + 1:
        columns = gaps

    def column_of(word) -> int:
        middle = (word[0] + word[2]) / 2
        for c, (x0, x1) in enumerate(columns):
            if x0 - 1 <= middle <= x1 + 1:
                return c
        return min(range(len(columns)), key=lambda c: abs((columns[c][0] + columns[c][1]) / 2 - middle))

    words = page.get_text("words", clip=pymupdf.Rect(table.bbox))
    if not words:
        return None

    def in_row(row):
        y0, y1 = row.bbox[1], row.bbox[3]
        return [w for w in words if y0 - 1 <= (w[1] + w[3]) / 2 <= y1 + 1]

    def lines_of(row_words) -> list[list]:
        lines = []
        for w in sorted(row_words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
            middle = (w[1] + w[3]) / 2
            if lines and abs(lines[-1][0] - middle) <= 3:
                lines[-1][1].append(w)
            else:
                lines.append([middle, [w]])
        return [ws for _, ws in lines]

    def cells(line_words) -> list[str]:
        out = [[] for _ in columns]
        for w in sorted(line_words, key=lambda w: w[0]):
            out[column_of(w)].append(w[4])
        return [" ".join(c) for c in out]

    def merge(lines) -> list[str]:
        parts = [cells(line) for line in lines]
        return [" ".join(filter(None, (p[c] for p in parts))) for c in range(len(columns))]

    header = merge(lines_of(in_row(table.rows[0])))
    rows = []
    for row in table.rows[1:]:
        lines = lines_of(in_row(row))
        if not lines:
            continue
        split = [cells(line) for line in lines]
        # Numbers on more than one line of some column: these are stacked rows
        numeric = any(
            sum(1 for line in split if line[c] and NUMBER.match(line[c].split()[0])) >= 2
            for c in range(len(columns))
        )
        rows.extend(split if numeric and len(split) > 1 else [merge(lines)])
    return header, rows


MESSY_SHARE = 0.25


# A table whose rebuild failed. Two signs, both seen on bert.pdf page 7, where two
# tables stand side by side and are detected as one:
#  - a caption inside a cell ("Table 4: SWAG Dev and Test ..."): the detection swallowed
#    a neighbouring table
#  - names and several values glued into one cell ("Human - - 82.3 91.2") in more than a
#    quarter of the filled cells
def is_messy(rows: list[list[str]]) -> bool:
    cells = [c for row in rows for c in row if c]
    if not cells:
        return False
    if any(TABLE_CAPTION.match(c) or FIGURE_CAPTION.match(c) for c in cells):
        return True
    glued = sum(
        1 for c in cells
        if re.search(r"[A-Za-z]{2,}", c) and sum(bool(NUMBER.match(t)) for t in c.split()) >= 2
    )
    return glued / len(cells) > MESSY_SHARE


# Each table on a page: {"kind", "label", "caption", "header", "rows", "text", "bbox"}
def extract_tables(page) -> list[dict]:
    try:
        found = page.find_tables().tables
    except Exception:
        return []
    blocks = _blocks(page)
    tables = []
    for table in found:
        raw = table.extract()
        if not raw or len(raw) < 2 and table.col_count < 2:
            continue
        try:
            rebuilt = rebuild_from_words(page, table)
        except Exception:
            rebuilt = None
        if rebuilt:
            header, rows = rebuilt
        else:
            header = [_clean(c) for c in raw[0]]
            rows = [r for row in raw[1:] for r in unmerge_row(row)]
        header = ["" if AUTO_HEADER.match(h) else h for h in header]
        rows = [r for r in rows if any(r)]
        if not rows or is_messy(rows):
            # A jumbled table would hand the LLM numbers in the wrong places (it then
            # answers from the wrong cell): leave it to the page text instead
            continue
        caption_block = find_caption(blocks, table.bbox, TABLE_CAPTION)
        caption = _words(_clean(caption_block[4]), CAPTION_WORDS) if caption_block else ""
        label = TABLE_CAPTION.match(caption).group(1) if caption else f"Table on page {page.number + 1}"
        tables.append({
            "kind": "table",
            "label": " ".join(label.split()),
            "caption": caption,
            "header": header,
            "rows": rows,
            "text": "\n".join(filter(None, [caption, to_markdown([header] + rows)])),
            "bbox": tuple(round(v, 1) for v in table.bbox),
        })
    return tables


# A big table is cut into parts of whole rows, each repeating the caption and header,
# so every part still says what its numbers mean
def split_table(table: dict, max_words: int = PARENT_SIZE) -> list[str]:
    head = [table["caption"]] if table["caption"] else []
    header_md = to_markdown([table["header"]]) if any(table["header"]) else ""
    budget = max(max_words - len(" ".join(head + [header_md]).split()), 20)
    parts, current, used = [], [], 0
    for row in table["rows"]:
        size = len(" ".join(row).split()) + len(row)
        if current and used + size > budget:
            parts.append(current)
            current, used = [], 0
        current.append(row)
        used += size
    if current:
        parts.append(current)
    texts = []
    for rows in parts:
        body = to_markdown([table["header"]] + rows) if any(table["header"]) else to_markdown(rows[:1] + rows)
        texts.append("\n".join(head + [body]))
    return texts


# What is searched with every piece of an item: its label, the start of its caption
# and, for a table, its column names (a piece from the middle of a table would
# otherwise be numbers without meaning)
CONTEXT_WORDS = 25


def item_context(item: dict) -> str:
    caption = item.get("caption") or item["label"]
    context = _words(caption, CONTEXT_WORDS)
    header = " | ".join(h for h in item.get("header", []) if h)
    return f"{context} Columns: {header}" if header else context


# The chunks of one item: a table is cut into parts of whole rows; a figure is one
# chunk. Each is shaped like a page ({"text", "page", "source", ...}) so the usual
# chunking and storage code handles it. Newlines are kept: they make the Markdown table
def item_chunks(item: dict, section: str = "", max_words: int = PARENT_SIZE) -> list[dict]:
    import unicodedata

    texts = split_table(item, max_words) if item["kind"] == "table" else [item["text"]]
    out = []
    for text in texts:
        text = "\n".join(" ".join(unicodedata.normalize("NFKC", line).split()) for line in text.splitlines())
        out.append({
            "text": text,
            "page": item["page"],
            "source": item["source"],
            "section": section,
            "kind": item["kind"],
            "label": item["label"],
            "context": unicodedata.normalize("NFKC", item_context(item)),
        })
    return out


# --- Figures ---

# Boxes of the graphics on a page: images and clusters of vector drawings
def graphic_boxes(page) -> list[tuple]:
    boxes = [tuple(info["bbox"]) for info in page.get_image_info()]
    try:
        boxes += [tuple(r) for r in page.cluster_drawings()]
    except Exception:
        pass
    # Ignore hairlines and tiny marks
    return [b for b in boxes if b[2] - b[0] > 30 and b[3] - b[1] > 30]


# The graphic a caption belongs to: the nearest one above it (the usual layout),
# or just below it, overlapping horizontally. Several nearby boxes are merged,
# because one figure is often drawn as many pieces
def figure_region(caption_box, boxes: list[tuple], max_gap: float = 40.0):
    above = [b for b in boxes if _overlaps_x(b, caption_box) and -5 <= caption_box[1] - b[3] <= max_gap]
    below = [b for b in boxes if _overlaps_x(b, caption_box) and -5 <= b[1] - caption_box[3] <= max_gap]
    chosen = above or below
    if not chosen:
        return None
    region = list(chosen[0])
    changed = True
    while changed:
        changed = False
        for b in boxes:
            near = (b[0] < region[2] + 10 and b[2] > region[0] - 10
                    and b[1] < region[3] + 10 and b[3] > region[1] - 10)
            inside = all(abs(a - c) < 0.5 for a, c in zip(b, region))
            if near and not inside and (b[1] < caption_box[1] or chosen is below):
                grown = [min(region[0], b[0]), min(region[1], b[1]), max(region[2], b[2]), max(region[3], b[3])]
                if grown != region:
                    region, changed = grown, True
    return tuple(region)


# Each figure on a page: {"kind", "label", "caption", "labels", "text", "bbox", "image"}
# labels: words inside the figure. From the text layer for vector figures; for an image
# figure only when ocr is given (a function: page, clip -> text)
def extract_figures(page, ocr=None) -> list[dict]:
    blocks = _blocks(page)
    boxes = graphic_boxes(page)
    figures = []
    for block in blocks:
        match = FIGURE_CAPTION.match(block[4])
        if not match:
            continue
        caption = _words(_clean(block[4]), CAPTION_WORDS)
        region = figure_region(block[:4], boxes)
        labels, is_image = "", False
        if region:
            clip = pymupdf.Rect(region)
            labels = _clean(page.get_text("text", clip=clip))
            # Leave out the caption if the region touches it
            labels = labels.replace(_clean(block[4]), "").strip()
            is_image = any(pymupdf.Rect(info["bbox"]).intersects(clip) for info in page.get_image_info())
            if is_image and ocr is not None and len(labels.split()) < 5:
                labels = _clean(ocr(page, clip))
        text = caption
        if labels:
            text += f"\nText in the figure: {_words(labels, LABEL_WORDS)}"
        figures.append({
            "kind": "figure",
            "label": " ".join(match.group(1).replace("Fig.", "Figure").split()),
            "caption": caption,
            "labels": labels,
            "text": text,
            "bbox": tuple(round(v, 1) for v in region) if region else None,
            "image": is_image,
        })
    return figures


# --- OCR ---

_engine = None


# The local OCR model (RapidOCR: ONNX models, runs on the CPU, nothing leaves the machine).
# Loaded on first use. RuntimeError if it isn't installed
def get_ocr_engine():
    global _engine
    if _engine is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as e:
            raise RuntimeError(
                "OCR needs the rapidocr_onnxruntime package: python -m pip install rapidocr_onnxruntime"
            ) from e
        _engine = RapidOCR()
    return _engine


# OCR output is a list of (box, text, confidence). Put it in reading order: top to
# bottom, but on a two-column page the whole left column before the right one.
# Lines wider than ~55% of the page (titles, figures across both columns) end a band
def reading_order(lines: list[tuple], page_width: float) -> list[str]:
    items = []
    for box, text, *_ in lines:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append((min(ys), min(xs), max(xs), text))
    items.sort()
    out, band = [], []

    def flush():
        middle = page_width / 2
        left = [i for i in band if i[1] < middle]
        right = [i for i in band if i[1] >= middle]
        out.extend(i[3] for i in left + right)
        band.clear()

    for item in items:
        if item[2] - item[1] > 0.55 * page_width:
            flush()
            out.append(item[3])
        else:
            band.append(item)
    flush()
    return out


# Text of a page (or of a clip of it) read by OCR
def ocr_page(page, clip=None, dpi: int = OCR_DPI) -> str:
    import numpy as np

    pix = page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csRGB, alpha=False)
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    # use_cls=False: skip the text-direction classifier. Paper pages are upright, and it
    # cost ~40% of the time (measured: 18.3 s -> 10.7 s for one page, same lines found)
    result, _ = get_ocr_engine()(np.ascontiguousarray(image), use_cls=False)
    if not result:
        return ""
    return "\n".join(reading_order(result, pix.width))


# A page needs OCR when it has (almost) no text layer but does show an image
def needs_ocr(page, text: str) -> bool:
    return len(text.strip()) < OCR_MIN_CHARS and bool(page.get_image_info())


# The page's text without the text blocks that lie (mostly) inside the given boxes
def text_outside(page, boxes: list[tuple]) -> str:
    rects = [pymupdf.Rect(b) for b in boxes]
    kept = []
    for block in _blocks(page):
        r = pymupdf.Rect(block[:4])
        area = r.get_area() or 1.0
        if any((r & box).get_area() > 0.5 * area for box in rects):
            continue
        kept.append(block[4] if block[4].endswith("\n") else block[4] + "\n")
    return "".join(kept)


# --- One PDF ---

# Reads a PDF like load_pdf(), plus the multimodal parts.
# Returns (pages, items):
#   pages: [{"text", "page", "source", "ocr": bool}], OCR text for scanned pages
#   items: tables and figures, [{"kind", "label", "caption", "text", "page", "source"}]
def load_pdf_multimodal(path: str, tables: bool = True, figures: bool = True, ocr: bool = True,
                        ocr_fn=None) -> tuple[list[dict], list[dict]]:
    from pathlib import Path

    ocr_fn = ocr_fn or ocr_page
    name = Path(path).name
    pages, items = [], []
    with pymupdf.open(path) as doc:
        for page in doc:
            text = page.get_text()
            scanned = ocr and needs_ocr(page, text)
            if scanned:
                text = ocr_fn(page)
            pages.append({"text": text, "page": page.number + 1, "source": name, "ocr": scanned})
            # A scanned page has no text layer, so table and figure detection can't work on it
            if scanned:
                continue
            found = []
            if tables:
                page_tables = extract_tables(page)
                found += page_tables
                # The table is indexed once, as its clean Markdown: take its jumbled numbers
                # out of the page text, where they only compete with it
                if page_tables:
                    pages[-1]["text"] = text_outside(page, [t["bbox"] for t in page_tables])
            if figures:
                found += extract_figures(page, (lambda p, clip: ocr_fn(p, clip)) if ocr else None)
            for item in found:
                items.append({**item, "page": page.number + 1, "source": name})
    return pages, items


# Quick test
if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/eval/attention.pdf"
    pages, items = load_pdf_multimodal(path, ocr=False)
    print(f"{len(pages)} pages, {sum(i['kind'] == 'table' for i in items)} tables, "
          f"{sum(i['kind'] == 'figure' for i in items)} figures")
    for item in items:
        print(f"\n--- page {item['page']} {item['label']}")
        print(item["text"][:500])
