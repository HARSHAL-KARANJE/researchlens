# The research report as a PDF (ReportLab). Text is real text, so it can be selected,
# searched and copied. Tables repeat their header row on every page and split between
# rows; table cells and citations are wrapped paragraphs, so they stay readable across
# page breaks. Citations are [n] markers that point to the References section, where
# each entry names the file, the page and the exact quote.
#
# Every sentence in the report comes from the synthesis: verified findings carry their
# label, and the prose sections only restate those findings and counts. Nothing is added
# here that the evidence does not contain.

from datetime import datetime, timezone
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

SECTIONS = ("Abstract", "Introduction", "Objectives", "Methods", "Comparisons", "Findings",
            "Disagreements", "Gaps", "Conclusions", "References")
LABEL = {"supported": "verified", "unverified": "not verified", "unsupported": "UNSUPPORTED"}


def _p(text, style):
    return Paragraph(escape(str(text)), style)


def _marks(refs):
    return " " + "".join(f"[{n}]" for n in refs) if refs else ""


def _finding_line(f):
    return f"{f['text']}{_marks(f['refs'])} ({LABEL.get(f['verification'], f['verification'])})"


def build_pdf(data: dict, path: str) -> str:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=13)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#444444"))
    h1, h2 = styles["Title"], styles["Heading2"]

    findings = data["findings"]
    by_kind = lambda *kinds: [f for f in findings if f["kind"] in kinds]
    counts = {s: sum(1 for f in findings if f["verification"] == s) for s in LABEL}
    scope = ", ".join(data["scope"]) or "none"
    story = [_p(data.get("title") or "Research report", h1),
             _p(f"Question: {data['question']}", body),
             _p(f"Documents: {scope}. Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.", small),
             Spacer(1, 8)]

    def section(name, paragraphs):
        story.append(_p(name, h2))
        for para in paragraphs or ["None in the selected documents."]:
            story.append(para if not isinstance(para, str) else _p(para, body))
            story.append(Spacer(1, 3))

    key = [f for f in by_kind("bridge", "result", "comparison", "conflict") if f["verification"] == "supported"]
    section("Abstract", [
        f"This report answers the question above from {len(data['scope'])} selected document(s) only. "
        f"It states {len(findings)} finding(s): {counts['supported']} verified against their sources, "
        f"{counts['unverified']} not verified, {counts['unsupported']} unsupported.",
        *([" ".join(_finding_line(f) for f in key[:3])] if key else []),
        *([data["uncertainty"]] if data.get("uncertainty") else []),
    ])
    section("Introduction", [
        "The documents and their titles, as read from their first page:",
        *[f"{d['source']}: {d.get('title') or '(no title found)'}" for d in data["documents"]],
    ])
    section("Objectives", [f"To answer: {data['question']}",
                           "To compare only results reported under compatible conditions, to separate conflicting "
                           "reports from different experiments, and to list what the documents leave open."])
    caps = data.get("capabilities", {})
    section("Methods", [
        f"Retrieval: {data.get('searcher', 'hybrid')} search (BM25 + vectors + RRF, cross-encoder reranking)"
        + (f", graph traversal ({caps.get('graph_backend')})" if caps.get("graph") else ", no graph traversal")
        + f". Plan: {data.get('plan', {}).get('kind', 'single')} ({len(data.get('hops', []))} search hop(s)).",
        f"Extraction: {caps.get('extractor', '?')} extractor; every fact keeps the exact quote it rests on.",
        "Numbers: changes are computed in code (percentage points and relative change); the language model "
        "does not compute them.",
        f"Verification: {caps.get('verifier', 'checks')}. "
        + ("A semantic grounding model is not available, so meaning is not verified; a valid page number is "
           "not treated as proof." if not caps.get("semantic") else ""),
        *([f"Missing capabilities: {', '.join(caps['missing'])}."] if caps.get("missing") else []),
    ])

    # Comparisons: the evidence matrix
    rows = data.get("matrix") or []
    section("Comparisons", ["Every reported result in the selected documents, with its setting and source:"]
            if len(rows) > 1 else None)
    if len(rows) > 1:
        widths = [2.6 * cm, 1.5 * cm, 6.4 * cm, 3.6 * cm, 2.6 * cm]
        table = Table([[Paragraph(escape(str(c)), cell) for c in r] for r in rows], colWidths=widths,
                      repeatRows=1, splitByRow=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde3ea")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(table)
        story.append(Spacer(1, 4))
    for f in by_kind("comparison"):
        story.append(_p(_finding_line(f), body))

    section("Findings", [_finding_line(f) for f in by_kind("bridge", "result")]
            + [f"Answer written by the local model (each sentence checked):"] * bool(data.get("prose"))
            + [f"{s['text']} ({LABEL.get(s['verification'], s['verification'])})" for s in (data.get("prose") or [])])
    section("Disagreements", [_finding_line(f) for f in by_kind("conflict", "distinction")])
    section("Gaps", [_finding_line(f) for f in by_kind("gap")]
            + ([data["uncertainty"]] if data.get("uncertainty") else []))
    section("Conclusions", [
        *([_finding_line(f) for f in key] or ["No verified finding answers the question from these documents."]),
        "Conclusions are limited to the selected documents.",
    ])

    story.append(_p("References", h2))
    for r in data["references"]:
        story.append(_p(f"[{r['n']}] {r['source']}, page {r['page']}: \u201c{r['quote']}\u201d", small))
        story.append(Spacer(1, 2))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title=data.get("title") or "Research report",
                            author="ResearchLens")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return path
