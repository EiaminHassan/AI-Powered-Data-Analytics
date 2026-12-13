"""Word report (C4) with python-docx: the same sections as the PDF, as real Word structure.

Heading 1 for the four parts, Heading 2 per question, "List Bullet" / "List Number" for answer lists,
tables in a built-in grid style with a bold repeated header row and right-aligned numbers, the chart
at 16 cm width and the caption in italics. Header: title and date; footer: "Page X of Y" fields.
"""

from __future__ import annotations

import io

from docx import Document
from docx.document import Document as DocxDocument
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.table import _Row
from docx.text.paragraph import Paragraph

from src.export.report_content import ReportContent, ReportSection, markdown_to_blocks, table_cells
from src.viz.theme import MUTED_COLOR, rgb255

TABLE_STYLES = ("Light Grid Accent 1", "Table Grid")
CHART_WIDTH = Cm(16)
MARGIN = Cm(1.5)
MUTED = RGBColor(*rgb255(MUTED_COLOR))


def _add_field(paragraph: Paragraph, instruction: str) -> None:
    """Append a Word field (e.g. PAGE, NUMPAGES) that Word fills in when the document is opened."""
    run = paragraph.add_run()
    for tag, attrs in (("w:fldChar", {"w:fldCharType": "begin"}), ("w:instrText", None),
                       ("w:fldChar", {"w:fldCharType": "end"})):
        element = OxmlElement(tag)
        if attrs:
            for key, value in attrs.items():
                element.set(qn(key), value)
        else:
            element.set(qn("xml:space"), "preserve")
            element.text = instruction
        run._r.append(element)


def _page_setup(doc: DocxDocument, content: ReportContent) -> None:
    """Margins, header (title and date) and footer (Page X of Y)."""
    section = doc.sections[0]
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, MARGIN)
    header = section.header.paragraphs[0]
    header.text = f"{content.title}\t\t{content.generated_at}"
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Page ")
    _add_field(footer, "PAGE")
    footer.add_run(" of ")
    _add_field(footer, "NUMPAGES")
    for paragraph in (header, footer):
        for run in paragraph.runs:
            run.font.size = Pt(8)
            run.font.color.rgb = MUTED


def _repeat_header(row: _Row) -> None:
    """Mark a table row as a header row repeated on every page.

    Args:
        row: The first row of a python-docx table.
    """
    properties = row._tr.get_or_add_trPr()
    element = OxmlElement("w:tblHeader")
    element.set(qn("w:val"), "true")
    properties.append(element)


def _table(doc: DocxDocument, header: list[str], rows: list[list[str]], numeric: list[bool]) -> None:
    """A grid-styled table with a bold header row and right-aligned numeric columns."""
    table = doc.add_table(rows=1, cols=len(header))
    for style in TABLE_STYLES:
        try:
            table.style = doc.styles[style]
            break
        except KeyError:
            continue
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _repeat_header(table.rows[0])
    for row_index, values in enumerate([header, *rows]):
        cells = table.rows[0].cells if row_index == 0 else table.add_row().cells
        for cell, value, is_number in zip(cells, values, numeric, strict=True):
            paragraph = cell.paragraphs[0]
            run = paragraph.add_run(value)
            run.font.size = Pt(9)
            run.bold = row_index == 0
            if is_number:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    doc.add_paragraph()


def _markdown(doc: DocxDocument, md: str) -> None:
    """Answer Markdown as Word paragraphs: headings (level 3), bullets, numbered items, bold runs."""
    styles = {"bullet": "List Bullet", "numbered": "List Number", "paragraph": None}
    for block in markdown_to_blocks(md):
        if block.kind == "heading":
            doc.add_heading(block.text, level=3)
            continue
        paragraph = doc.add_paragraph(style=styles[block.kind])
        for text, bold in block.spans:
            paragraph.add_run(text).bold = bold


def _italic(doc: DocxDocument, text: str, size: int = 9, muted: bool = False) -> None:
    """A paragraph in italics (captions and filter notes)."""
    run = doc.add_paragraph().add_run(text)
    run.italic = True
    run.font.size = Pt(size)
    if muted:
        run.font.color.rgb = MUTED


def _section(doc: DocxDocument, heading: str, section: ReportSection) -> None:
    """One question: Heading 2, filters, narrative, chart, caption and result table."""
    doc.add_heading(heading, level=2)
    _italic(doc, f"Filters: {section.filters_text or 'none recorded'}", size=8, muted=True)
    _markdown(doc, section.answer_markdown)
    doc.add_picture(io.BytesIO(section.chart_png), width=CHART_WIDTH)
    if section.caption:
        _italic(doc, section.caption)
    if section.table.shape[1]:
        _table(doc, *table_cells(section.table))
        if section.total_rows > len(section.table):
            _italic(doc, f"Showing {len(section.table)} of {section.total_rows:,} rows.", size=8, muted=True)


def build_docx(content: ReportContent) -> bytes:
    """Render the report as a Word document.

    Args:
        content: Output of build_report_content.

    Returns:
        The .docx file content.
    """
    doc = Document()
    _page_setup(doc, content)
    doc.add_heading(content.title, level=0)
    doc.add_paragraph(f"Generated {content.generated_at} · LLM: {content.provider}/{content.model}")
    doc.add_heading("1. Dataset metadata", level=1)
    _table(doc, ["Item", "Value"], [list(row) for row in content.metadata.as_rows()], [False, False])
    doc.add_heading("2. Applied filters", level=1)
    doc.add_paragraph(content.filters_text)
    doc.add_heading(f"3. {content.sections_heading}", level=1)
    for number, section in enumerate(content.sections, start=1):
        _section(doc, content.section_heading(number, section), section)
    doc.add_heading("4. Method", level=1)
    doc.add_paragraph(content.method_note)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
