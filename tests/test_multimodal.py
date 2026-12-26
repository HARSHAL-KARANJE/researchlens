# Phase 4: multimodal ingestion. Tables, figures and OCR on small generated PDFs.
# The OCR model is replaced by a fake (it reads the text the test drew into the image).

import pytest
import pymupdf

import src.ingestion.multimodal as mm
from src.ingestion.multimodal import (
    extract_figures, extract_tables, find_caption, item_chunks, load_pdf_multimodal,
    needs_ocr, reading_order, split_table, to_markdown, unmerge_row, whitespace_columns,
    TABLE_CAPTION,
)


# --- PDF builders ---

def draw_table(page, x0, y0, rows, widths, height=16, fontsize=9):
    """A ruled table: every cell has borders, so PyMuPDF can find it."""
    y = y0
    for row in rows:
        x = x0
        lines = max(len(str(c).split("\n")) for c in row)
        h = height * lines
        for cell, w in zip(row, widths):
            page.draw_rect(pymupdf.Rect(x, y, x + w, y + h), color=(0, 0, 0), width=0.6)
            for i, line in enumerate(str(cell).split("\n")):
                page.insert_text((x + 3, y + 11 + i * height), line, fontsize=fontsize)
            x += w
        y += h
    return y


def table_pdf(path, rows, caption="Table 1: Results of the models on the benchmark.", widths=None, extra=None):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "1 Results", fontsize=11)
    page.insert_text((72, 80), caption, fontsize=9)
    widths = widths or [140] + [70] * (len(rows[0]) - 1)
    bottom = draw_table(page, 72, 90, rows, widths)
    page.insert_text((72, bottom + 30), extra or "The text below the table talks about something else.", fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def figure_pdf(path, image=False):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "2 Architecture", fontsize=11)
    box = pymupdf.Rect(150, 90, 420, 260)
    if image:
        # A picture with words drawn into it (no text layer inside the figure)
        src = pymupdf.open()
        p = src.new_page(width=270, height=170)
        p.insert_text((20, 60), "Encoder Decoder Softmax", fontsize=14)
        pix = p.get_pixmap(dpi=72)
        page.insert_image(box, pixmap=pix)
        src.close()
    else:
        page.draw_rect(box, color=(0, 0, 0), width=1)
        page.draw_rect(pymupdf.Rect(170, 110, 300, 150), color=(0, 0, 1), width=1)
        page.insert_text((180, 135), "Encoder", fontsize=9)
        page.insert_text((180, 200), "Softmax classifier", fontsize=9)
    page.insert_text((150, 280), "Figure 1: The model architecture with its parts.", fontsize=9)
    page.insert_text((72, 320), "The model is described in the text as well.", fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def scanned_pdf(path, text="Scanned paper about the Zebra method. The Zebra method reaches 91.5 accuracy."):
    src = pymupdf.open()
    p = src.new_page()
    y = 80
    for line in text.split(". "):
        p.insert_text((72, y), line, fontsize=12)
        y += 20
    pix = p.get_pixmap(dpi=100)
    doc = pymupdf.open()
    page = doc.new_page(width=p.rect.width, height=p.rect.height)
    page.insert_image(page.rect, pixmap=pix)
    doc.save(str(path))
    doc.close()
    src.close()
    return path


# Fake OCR: what was drawn into the scan / figure image, as text
def fake_ocr(text):
    return lambda page, clip=None: text


# --- unit: table helpers ---

def test_unmerge_splits_stacked_rows_and_repeats_a_spanning_cell():
    rows = unmerge_row(["Single", "BM25\nDPR", "59.1\n78.4"])
    assert rows == [["Single", "BM25", "59.1"], ["Single", "DPR", "78.4"]]


def test_unmerge_keeps_a_row_whose_line_counts_disagree():
    # Four models but three values: guessing would misalign, so it stays one row
    rows = unmerge_row(["A\nB\nC\nD", "1\n2\n3"])
    assert rows == [["A B C D", "1 2 3"]]


def test_markdown_escapes_pipes_and_pads_rows():
    md = to_markdown([["Model", "Score"], ["(|u-v|)", "80.4"], ["short"]])
    assert "\\|u-v\\|" in md
    assert md.splitlines()[1] == "|---|---|"
    assert md.splitlines()[-1] == "| short |  |"


def test_whitespace_columns_follow_the_gaps_between_values():
    words = []
    for y in (10, 25, 40):
        words += [(0, y, 40, y + 8, "name"), (100, y, 120, y + 8, "1.0"), (160, y, 180, y + 8, "2.0")]
    cols = whitespace_columns(words)
    assert len(cols) == 3
    assert cols[0][1] < 100 and cols[1][0] >= 100 and cols[2][0] >= 160


def test_caption_is_the_nearest_caption_block_not_a_sentence_about_the_table():
    blocks = [
        (72, 40, 400, 50, "Table 2 shows that our model is better."),
        (72, 75, 400, 85, "Table 1: Results."),
        (72, 400, 400, 410, "Table 3: Other results."),
    ]
    found = find_caption(blocks, (72, 90, 400, 200), TABLE_CAPTION)
    assert found[4] == "Table 1: Results."


def test_split_table_repeats_caption_and_header_and_keeps_whole_rows():
    table = {"caption": "Table 1: Scores.", "header": ["Model", "Score"],
             "rows": [[f"model-{i}", f"{i}.0"] for i in range(30)]}
    parts = split_table(table, max_words=40)
    assert len(parts) > 1
    for part in parts:
        assert part.startswith("Table 1: Scores.")
        assert "| Model | Score |" in part
    # No row is cut in half
    rows = [line for part in parts for line in part.splitlines() if line.startswith("| model-")]
    assert len(rows) == 30


def test_item_chunks_keep_markdown_lines_and_carry_label_and_context():
    item = {"kind": "table", "label": "Table 1", "caption": "Table 1: Scores of the models.",
            "header": ["Model", "Score"], "rows": [["A", "1"]], "page": 3, "source": "x.pdf"}
    chunk = item_chunks(item, "4 Results")[0]
    assert chunk["kind"] == "table" and chunk["label"] == "Table 1" and chunk["section"] == "4 Results"
    assert "\n| A | 1 |" in chunk["text"]
    assert chunk["context"].startswith("Table 1: Scores") and "Columns: Model | Score" in chunk["context"]


def test_reading_order_reads_the_left_column_before_the_right():
    width = 1000
    box = lambda x, y, w=300: [[x, y], [x + w, y], [x + w, y + 10], [x, y + 10]]
    lines = [
        (box(50, 10, 900), "Title across the page", 1.0),
        (box(50, 40), "left 1", 1.0), (box(550, 40), "right 1", 1.0),
        (box(50, 60), "left 2", 1.0), (box(550, 60), "right 2", 1.0),
    ]
    assert reading_order(lines, width) == ["Title across the page", "left 1", "left 2", "right 1", "right 2"]


def test_a_table_that_swallowed_a_caption_or_glues_values_is_messy():
    from src.ingestion.multimodal import is_messy
    assert is_messy([["BERT 86.6", "Table 4: SWAG Dev and Test accuracies."]])
    assert is_messy([["Human - - 82.3 91.2", ""], ["#1 Ensemble 86.0 91.7", ""]])
    assert not is_messy([["Transformer (big)", "28.4", "41.8"], ["ConvS2S", "25.16", "40.46"]])
    # Numbers together without names (hyperparameter columns) are not glued rows
    assert not is_messy([["3 768 12", "5.84", "77.9 79.8"]])


def test_messy_tables_are_left_to_the_page_text(tmp_path):
    rows = [["Model", "Score"], ["Alpha 10.5 20.5", "x"], ["Beta 30.5 40.5", "y"]]
    path = table_pdf(tmp_path / "t.pdf", rows)
    with pymupdf.open(path) as doc:
        assert extract_tables(doc[0]) == []


def test_with_tables_on_the_table_numbers_leave_the_page_text(tmp_path):
    path = table_pdf(tmp_path / "t.pdf", [["Model", "BLEU"], ["Big", "28.4"]],
                     extra="The big model is the best one.")
    pages, items = load_pdf_multimodal(str(path), figures=False, ocr=False)
    assert "28.4" not in pages[0]["text"]          # only in the table chunk now
    assert "Table 1: Results" in pages[0]["text"]  # the caption stays in the text
    assert "best one" in pages[0]["text"]
    assert "28.4" in items[0]["text"]
    # Tables off: the page text is untouched
    pages, _ = load_pdf_multimodal(str(path), tables=False, figures=False, ocr=False)
    assert "28.4" in pages[0]["text"]


# --- tables in a PDF ---

def test_extract_tables_finds_rows_caption_and_label(tmp_path):
    path = table_pdf(tmp_path / "t.pdf", [["Model", "BLEU", "Params"], ["Base", "27.3", "65"], ["Big", "28.4", "213"]])
    with pymupdf.open(path) as doc:
        tables = extract_tables(doc[0])
    assert len(tables) == 1
    t = tables[0]
    assert t["label"] == "Table 1"
    assert t["caption"].startswith("Table 1: Results")
    assert t["header"] == ["Model", "BLEU", "Params"]
    assert ["Big", "28.4", "213"] in t["rows"]


def test_stacked_rows_with_a_missing_value_are_aligned_by_position(tmp_path):
    # One cell holds three models, the next only two values (the middle one is blank):
    # the cell text cannot be aligned, the word positions can
    rows = [["Model", "Score"], ["Alpha\nBeta\nGamma", "10.5\n\n30.5"]]
    path = table_pdf(tmp_path / "t.pdf", rows)
    with pymupdf.open(path) as doc:
        t = extract_tables(doc[0])[0]
    assert ["Alpha", "10.5"] in t["rows"]
    assert ["Gamma", "30.5"] in t["rows"]
    assert ["Beta", ""] in t["rows"]


def test_a_page_without_tables_gives_none(tmp_path):
    path = figure_pdf(tmp_path / "f.pdf")
    with pymupdf.open(path) as doc:
        assert extract_tables(doc[0]) == []


# --- figures ---

def test_vector_figure_gets_caption_and_the_words_inside(tmp_path):
    path = figure_pdf(tmp_path / "f.pdf")
    with pymupdf.open(path) as doc:
        figures = extract_figures(doc[0])
    assert len(figures) == 1
    f = figures[0]
    assert f["label"] == "Figure 1" and not f["image"]
    assert "Encoder" in f["labels"] and "Softmax classifier" in f["labels"]
    assert f["text"].startswith("Figure 1: The model architecture")


def test_image_figure_words_come_from_ocr_only_when_ocr_is_given(tmp_path):
    path = figure_pdf(tmp_path / "f.pdf", image=True)
    with pymupdf.open(path) as doc:
        without = extract_figures(doc[0])[0]
        with_ocr = extract_figures(doc[0], ocr=fake_ocr("Encoder Decoder Softmax"))[0]
    assert without["image"] and without["labels"] == ""
    assert "Decoder" in with_ocr["text"]


# --- OCR ---

def test_needs_ocr_only_for_an_image_page_without_text(tmp_path):
    scan = scanned_pdf(tmp_path / "s.pdf")
    text = table_pdf(tmp_path / "t.pdf", [["A", "B"], ["1", "2"]])
    with pymupdf.open(scan) as doc:
        assert needs_ocr(doc[0], doc[0].get_text())
    with pymupdf.open(text) as doc:
        assert not needs_ocr(doc[0], doc[0].get_text())


def test_scanned_page_is_read_by_ocr_and_marked(tmp_path):
    scan = scanned_pdf(tmp_path / "s.pdf")
    pages, items = load_pdf_multimodal(str(scan), ocr_fn=fake_ocr("The Zebra method reaches 91.5 accuracy."))
    assert pages[0]["ocr"] is True
    assert "Zebra" in pages[0]["text"]
    assert items == []          # no text layer: no table / figure detection on a scan


def test_ocr_off_leaves_a_scanned_page_empty(tmp_path):
    scan = scanned_pdf(tmp_path / "s.pdf")
    pages, _ = load_pdf_multimodal(str(scan), ocr=False)
    assert pages[0]["text"].strip() == "" and pages[0]["ocr"] is False


def test_missing_ocr_package_raises_a_clear_error(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("rapidocr_onnxruntime"):
            raise ImportError("no module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(mm, "_engine", None)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="rapidocr_onnxruntime"):
        mm.get_ocr_engine()


# --- pipeline ---

@pytest.fixture
def mm_papers(tmp_path):
    folder = tmp_path / "mm"
    folder.mkdir()
    table_pdf(folder / "results.pdf",
              [["Model", "Accuracy", "Params"], ["Zebra", "91.5", "120"], ["Okapi", "88.2", "64"]],
              caption="Table 1: Accuracy of the Zebra and Okapi models on the benchmark.")
    figure_pdf(folder / "arch.pdf")
    return folder


def build(folder, **flags):
    from src.pipeline.rag_pipeline import RAGPipeline
    pipeline = RAGPipeline(**flags)
    for path in sorted(folder.glob("*.pdf")):
        pipeline.add_pdf(str(path))
    return pipeline


def test_defaults_index_text_only_as_before(mm_papers):
    # Default: OCR on, tables and figures off. Text PDFs give exactly the Phase 3 chunks
    pipeline = build(mm_papers)
    assert pipeline.ocr and not pipeline.tables and not pipeline.figures
    assert all("kind" not in c and "ocr" not in c for c in pipeline.store.chunks)
    assert pipeline.settings()["multimodal"] == {"tables": False, "figures": False, "ocr": True}
    plain = build(mm_papers, ocr=False)
    assert "multimodal" not in plain.settings()
    assert [c["text"] for c in plain.store.chunks] == [c["text"] for c in pipeline.store.chunks]


def test_tables_on_adds_table_chunks_and_finds_a_table_value(mm_papers):
    pipeline = build(mm_papers, tables=True)
    tables = [c for c in pipeline.store.chunks if c.get("kind") == "table"]
    assert tables and all(c["label"] == "Table 1" for c in tables)
    # The LLM gets the whole Markdown table (the parent), lines intact
    parent = pipeline.parents[tables[0]["parent_id"]]
    assert "| Zebra | 91.5 | 120 |" in parent["text"]

    found = pipeline.retrieve_context("What accuracy does the Zebra model reach?")
    assert any(c.get("label") == "Table 1" for c in found["chunks"])


def test_answer_labels_the_table_in_the_prompt_and_the_sources(mm_papers, ollama):
    pipeline = build(mm_papers, tables=True)
    result = pipeline.ask("What accuracy does the Zebra model reach?")
    assert "(Table 1)" in ollama.prompts[-1]
    assert any("Table 1" in s["labels"] for s in result["sources"] + result["retrieved"])
    # The quote of a table page is a table row
    quotes = [s["quote"] for s in result["sources"] if "Table 1" in s["labels"]]
    assert quotes and quotes[0].startswith("|")


def test_fixed_chunks_keep_a_table_whole(mm_papers):
    pipeline = build(mm_papers, tables=True, parent_child=False)
    tables = [c for c in pipeline.store.chunks if c.get("kind") == "table"]
    assert tables and "\n| Okapi | 88.2 | 64 |" in tables[0]["text"]


def test_figures_on_adds_a_figure_chunk(mm_papers):
    pipeline = build(mm_papers, figures=True)
    figures = [c for c in pipeline.store.chunks if c.get("kind") == "figure"]
    assert figures and figures[0]["label"] == "Figure 1"
    found = pipeline.retrieve_context("Which classifier is drawn in the architecture figure?")
    assert any(c.get("label") == "Figure 1" for c in found["chunks"])


def test_changing_a_multimodal_switch_rebuilds_the_saved_index(mm_papers, tmp_path):
    from src.pipeline.rag_pipeline import RAGPipeline
    index = tmp_path / "index"
    index.mkdir()
    loaded, added = RAGPipeline().sync_folder(str(mm_papers), str(index))
    assert not loaded and len(added) == 2
    # Same settings: loads. Tables switched on: does not load, so everything is re-indexed
    assert RAGPipeline().load(str(index))
    with_tables = RAGPipeline(tables=True)
    assert not with_tables.load(str(index))
    loaded, added = with_tables.sync_folder(str(mm_papers), str(index))
    assert not loaded and len(added) == 2
    assert any(c.get("kind") == "table" for c in with_tables.store.chunks)


def test_scanned_pdf_without_ocr_is_refused_with_a_hint(tmp_path):
    from src.pipeline.rag_pipeline import RAGPipeline
    scan = scanned_pdf(tmp_path / "s.pdf")
    with pytest.raises(ValueError, match="RESEARCHLENS_OCR"):
        RAGPipeline(ocr=False).add_pdf(str(scan))


def test_scanned_pdf_with_ocr_can_be_searched(tmp_path, monkeypatch):
    from src.pipeline.rag_pipeline import RAGPipeline
    monkeypatch.setattr(mm, "ocr_page", fake_ocr("Scanned paper. The Zebra method reaches 91.5 accuracy."))
    scan = scanned_pdf(tmp_path / "s.pdf")
    pipeline = RAGPipeline(ocr=True)
    pipeline.add_pdf(str(scan))
    assert all(c.get("ocr") for c in pipeline.store.chunks)
    found = pipeline.retrieve_context("What accuracy does the Zebra method reach?")
    assert found["chunks"] and found["chunks"][0]["source"] == "s.pdf"


def test_ocr_model_missing_still_indexes_text_pdfs(mm_papers, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("OCR needs the rapidocr_onnxruntime package")

    monkeypatch.setattr(mm, "get_ocr_engine", broken)
    # The figure is vector graphics here, but a scanned page would need the engine;
    # force the OCR path by making every page look scanned
    monkeypatch.setattr(mm, "needs_ocr", lambda page, text: True)
    pipeline = build(mm_papers, tables=True, ocr=True)
    assert pipeline.store.chunks       # indexed without OCR instead of failing
