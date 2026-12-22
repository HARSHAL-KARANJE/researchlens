# PDF loading, cleaning, section splitting and chunking

import pymupdf
import pytest

from src.ingestion.chunking import chunk_pages, chunk_parent_child, search_text
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.preprocessing import clean_text
from src.ingestion.sections import split_sections
from tests.conftest import make_pdf


# --- pdf_loader ---

def test_load_pdf_pages_and_metadata(papers):
    pages = load_pdf(str(papers["alpha.pdf"]))
    assert [p["page"] for p in pages] == [1, 2]                  # 1-based
    assert {p["source"] for p in pages} == {"alpha.pdf"}         # file name only
    assert "six identical layers" in pages[0]["text"]


def test_corrupted_pdf_raises(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(Exception):
        load_pdf(str(bad))


def test_scanned_pdf_has_no_text(tmp_path):
    # A page with only a drawing: what a scanned page looks like without OCR
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 200, 200), fill=(0, 0, 0))
    path = tmp_path / "scan.pdf"
    doc.save(str(path))
    doc.close()
    assert all(not p["text"].strip() for p in load_pdf(str(path)))


# --- preprocessing ---

def test_clean_text_fixes_ligatures_and_whitespace():
    assert clean_text("   You give it\nPDF ﬁles,\t\t you ask  ") == "You give it PDF files, you ask"


def test_clean_text_empty():
    assert clean_text(" \n\t ") == ""


# --- sections ---

def test_split_sections_finds_headings_and_ignores_table_rows():
    pages = [
        {"text": "Title\nAbstract\nWe propose.\n1\nEncoder Stacks\nSix layers.", "page": 3, "source": "t.pdf"},
        {"text": "Continues.\n74.0 BiLSTM\n2 Attention\nMaps a query.", "page": 4, "source": "t.pdf"},
    ]
    segments = split_sections(pages)
    sections = [(s["page"], s["section"]) for s in segments]
    assert (3, "1 Encoder Stacks") in sections
    assert (4, "2 Attention") in sections
    # "74.0 BiLSTM" is a table row, not section 74: the page continues section 1
    assert (4, "1 Encoder Stacks") in sections
    assert not any(s.startswith("74") for _, s in sections)


def test_split_sections_text_before_first_heading_has_no_section():
    segments = split_sections([{"text": "Paper title\nAuthors", "page": 1, "source": "t.pdf"}])
    assert segments[0]["section"] == ""


# --- chunking ---

PAGE = {"text": " ".join(f"w{i}" for i in range(10)), "page": 1, "source": "t.pdf"}


def test_chunk_pages_overlap():
    chunks = chunk_pages([PAGE], size=4, overlap=1)
    assert [c["text"] for c in chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert all(c["page"] == 1 and c["source"] == "t.pdf" for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (3, 3), (3, -1)])
def test_chunk_pages_rejects_bad_sizes(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([PAGE], size=size, overlap=overlap)


def test_chunk_pages_empty_page():
    assert chunk_pages([{"text": "", "page": 1, "source": "t.pdf"}]) == []


def test_parent_child_children_stay_inside_their_parent():
    parents, children = chunk_parent_child([PAGE], parent_size=5, child_size=2, child_overlap=1)
    assert [p["text"] for p in parents] == ["w0 w1 w2 w3 w4", "w5 w6 w7 w8 w9"]
    for child in children:
        assert set(child["text"].split()) <= set(parents[child["parent_id"]]["text"].split())
    assert {c["parent_id"] for c in children} == {0, 1}


def test_search_text_adds_section_title():
    assert search_text({"text": "body", "section": "3 Attention"}) == "3 Attention: body"
    assert search_text({"text": "body"}) == "body"


def test_make_pdf_helper_roundtrip(tmp_path):
    path = make_pdf(tmp_path / "x.pdf", ["hello world"])
    assert "hello world" in load_pdf(str(path))[0]["text"]
