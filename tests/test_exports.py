"""Tests for src.export: report content, Markdown blocks, PDF (fpdf2) and Word (python-docx) reports."""

from __future__ import annotations

import io
import re
from types import SimpleNamespace

import pandas as pd
import pytest
from docx import Document

from src.data.loader import load_dataset
from src.export.docx_report import build_docx
from src.export.pdf_report import build_pdf, build_pdf_with_outline
from src.export.report_content import (
    ReportContent, build_report_content, dataset_metadata, filters_summary, markdown_to_blocks,
)
from src.llm.memory import Turn
from src.viz.auto_chart import choose_chart

SETTINGS = SimpleNamespace(provider="fake", model="fake-model")
FILTERS = "Region: Europe · realised orders"
ANSWER = ("**North America has the highest realised revenue.**\n"
          "- North America: **981,620.66** USD\n- Middle East: 972,000.10 USD\n- Gap: 0.99%\n\n"
          "**Why it matters:** the lead is small.")


def _turn(i: int, question: str = "Which region has the highest realised revenue?", caption: str = "NA leads.",
          rows: int = 4) -> Turn:
    """A stored turn with a region-revenue result."""
    result = pd.DataFrame({"Region": [f"Region {j}" for j in range(rows)],
                           "Revenue": [1000.0 * (rows - j) + i for j in range(rows)]})
    return Turn(question=f"{question} ({i})", code="result = ...", result_preview="", answer=ANSWER,
                filters_text=FILTERS, caption=caption, caption_source="llm", chart_spec=choose_chart(result),
                result=result, n_rows_in_scope=2000)


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    """The real dataset (10,000 rows)."""
    return load_dataset()


@pytest.fixture(scope="module")
def content(raw: pd.DataFrame) -> ReportContent:
    """Report content from 2 mocked turns."""
    turns = [_turn(1), _turn(2, rows=20)]
    return build_report_content(turns, None, raw, filters_summary(turns, len(raw)), SETTINGS)


def test_metadata_from_data(raw: pd.DataFrame) -> None:
    """Metadata is computed from the dataset, not typed in."""
    meta = dataset_metadata(raw)
    assert (meta.rows, meta.columns, meta.countries) == (10_000, 26, 18)
    assert meta.date_range.startswith("2021-") and "2024-" in meta.date_range
    assert ("Rows", "10,000") in meta.as_rows()


def test_content_sections(content: ReportContent) -> None:
    """Each turn becomes a section with a PNG chart, its caption, filters and at most 15 table rows."""
    assert len(content.sections) == 2
    first, second = content.sections
    assert first.chart_png.startswith(b"\x89PNG") and first.caption == "NA leads."
    assert first.filters_text == FILTERS and len(second.table) == 15 and second.total_rows == 20
    assert "2,000 of 10,000 orders" in content.filters_text
    assert "fake/fake-model" in content.method_note and "numbers come from the code" in content.method_note


def test_markdown_to_blocks() -> None:
    """Headings, bullets, numbered items, bold spans and paragraphs are parsed; other text stays plain."""
    blocks = markdown_to_blocks("# Title\n## Sub\nSome **bold** text\nmore\n\n- one\n* two\n1. first\n| a | b |")
    kinds = [(b.kind, b.level) for b in blocks]
    assert kinds == [("heading", 1), ("heading", 2), ("paragraph", 0), ("bullet", 0), ("bullet", 0),
                     ("numbered", 0), ("paragraph", 0)]
    assert blocks[2].spans == [("Some ", False), ("bold", True), (" text more", False)]
    assert blocks[5].number == 1 and blocks[6].text == "| a | b |"


def test_pdf_structure(content: ReportContent) -> None:
    """The PDF starts with %PDF, is > 10 KB and contains metadata, filters, narrative and a chart image."""
    data, outline = build_pdf_with_outline(content)
    assert data.startswith(b"%PDF") and len(data) > 10_000
    for part in ("1. Dataset metadata", "2. Applied filters", "narrative 1", "chart image 1", "caption 1",
                 "result table 1", "4. Method"):
        assert part in outline
    assert outline.index("1. Dataset metadata") < outline.index("2. Applied filters") < outline.index("narrative 1")
    assert b"/Subtype /Image" in data


def test_pdf_text_if_pypdf_available(content: ReportContent) -> None:
    """With pypdf installed (not required), the PDF text holds the filters and the row count."""
    pypdf = pytest.importorskip("pypdf")
    text = "".join(page.extract_text() for page in pypdf.PdfReader(io.BytesIO(build_pdf(content))).pages)
    assert "Region: Europe" in text and "10,000" in text


def test_pdf_unicode(raw: pd.DataFrame) -> None:
    """Unicode text ("−0.83 · €") does not crash the PDF (DejaVu Sans from Matplotlib)."""
    turn = _turn(1, question="Margin −0.83 · € check", caption="Correlation −0.83 · € …")
    data = build_pdf(build_report_content([turn], None, raw, "Région: Europe · €", SETTINGS))
    assert data.startswith(b"%PDF")


def test_pdf_five_turns_paginate(raw: pd.DataFrame) -> None:
    """Five turns with 20-row results page-break cleanly onto several pages."""
    turns = [_turn(i, rows=20) for i in range(5)]
    data, outline = build_pdf_with_outline(build_report_content(turns, None, raw, FILTERS, SETTINGS))
    pages = len(re.findall(rb"/Type /Page\b(?!s)", data))
    assert pages >= 3
    assert sum(part.startswith("chart image") for part in outline) == 5


def test_docx_structure(content: ReportContent) -> None:
    """The Word file has Heading 1/2, a table with a bold header row, an inline image, filters and 10,000."""
    doc = Document(io.BytesIO(build_docx(content)))
    styles = {p.style.name for p in doc.paragraphs}
    assert {"Heading 1", "Heading 2"} <= styles
    headings = [p.text for p in doc.paragraphs if p.style.name == "Heading 1"]
    assert headings == ["1. Dataset metadata", "2. Applied filters", "3. Questions and answers", "4. Method"]
    assert doc.tables and all(run.bold for cell in doc.tables[0].rows[0].cells for run in cell.paragraphs[0].runs)
    assert len(doc.inline_shapes) >= 2
    text = "\n".join(p.text for p in doc.paragraphs)
    assert FILTERS in text and "fake/fake-model" in text
    cells = [cell.text for table in doc.tables for row in table.rows for cell in row.cells]
    assert "10,000" in cells
    assert any(p.style.name == "List Bullet" for p in doc.paragraphs)


def test_docx_numbers_right_aligned(content: ReportContent) -> None:
    """Numeric result columns are right-aligned in Word tables."""
    doc = Document(io.BytesIO(build_docx(content)))
    result_table = doc.tables[1]
    assert result_table.rows[1].cells[1].paragraphs[0].alignment == 2  # WD_ALIGN_PARAGRAPH.RIGHT
