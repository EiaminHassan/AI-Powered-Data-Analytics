"""PDF report (C4) with fpdf2: A4, 15 mm margins, header with title and date, footer "Page X/Y".

Unicode text uses DejaVu Sans taken from Matplotlib's own font folder (no font files in the repo).
Order: 1. Dataset metadata, 2. Applied filters, 3. one part per question (question, narrative, chart image,
italic caption, result table), 4. Method note. build_pdf_with_outline() also returns the list of parts it
wrote, so tests can check the structure without a PDF text extractor.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
from fpdf import FPDF
from fpdf.fonts import FontFace

from src.export.report_content import Block, ReportContent, ReportSection, markdown_to_blocks, table_cells
from src.viz.theme import MUTED_COLOR, QUALITATIVE, rgb255

FONT = "DejaVu"
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT_FILES = {"": "DejaVuSans.ttf", "B": "DejaVuSans-Bold.ttf", "I": "DejaVuSans-Oblique.ttf",
              "BI": "DejaVuSans-BoldOblique.ttf"}
MARGIN_MM = 15
BODY_SIZE = 10
LINE_H = 5.2
HEADER_FILL = rgb255(QUALITATIVE[0])
MUTED = rgb255(MUTED_COLOR)


class _ReportPDF(FPDF):
    """FPDF with the report header and page-number footer."""

    def __init__(self, title: str, generated_at: str) -> None:
        """Set up A4 pages, margins, fonts and automatic page breaks.

        Args:
            title: Shown in the header of every page.
            generated_at: Date/time shown in the header.
        """
        super().__init__(orientation="portrait", unit="mm", format="A4")
        self.report_title, self.generated_at = title, generated_at
        self.set_margins(MARGIN_MM, MARGIN_MM, MARGIN_MM)
        self.set_auto_page_break(auto=True, margin=MARGIN_MM + 3)
        for style, file_name in FONT_FILES.items():
            self.add_font(FONT, style, str(FONT_DIR / file_name))
        self.set_title(title)

    def header(self) -> None:
        """Title on the left, date on the right, thin rule underneath."""
        self.set_font(FONT, "", 8)
        self.set_text_color(*MUTED)
        self.cell(self.epw * 0.75, 5, self.report_title)
        self.cell(self.epw * 0.25, 5, self.generated_at, align="R", new_x="LMARGIN", new_y="NEXT")
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.ln(5)
        self.set_text_color(0, 0, 0)

    def footer(self) -> None:
        """Page X/Y centred at the bottom."""
        self.set_y(-12)
        self.set_font(FONT, "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 6, f"Page {self.page_no()}/{{nb}}", align="C")
        self.set_text_color(0, 0, 0)


def _heading(pdf: _ReportPDF, text: str, size: int, outline: list[str]) -> None:
    """Bold heading; starts a new page when fewer than 30 mm are left so it is not orphaned."""
    if pdf.get_y() > pdf.page_break_trigger - 30:
        pdf.add_page()
    pdf.ln(2)
    pdf.set_font(FONT, "B", size)
    pdf.multi_cell(0, size * 0.5, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)
    outline.append(text)


def _write_spans(pdf: _ReportPDF, block: Block, size: float = BODY_SIZE) -> None:
    """Write (text, bold) spans inline; lines wrap to the current left margin."""
    for text, bold in block.spans:
        pdf.set_font(FONT, "B" if bold else "", size)
        pdf.write(LINE_H, text)
    pdf.ln(LINE_H)


def _markdown(pdf: _ReportPDF, md: str) -> None:
    """Render answer Markdown: headings, bullets (hanging indent), numbered items and paragraphs."""
    for block in markdown_to_blocks(md):
        if block.kind == "heading":
            pdf.set_font(FONT, "B", BODY_SIZE + 1)
            pdf.multi_cell(0, LINE_H + 0.5, block.text, new_x="LMARGIN", new_y="NEXT")
            continue
        if block.kind in ("bullet", "numbered"):
            marker = "•" if block.kind == "bullet" else f"{block.number}."
            pdf.set_font(FONT, "", BODY_SIZE)
            pdf.set_x(MARGIN_MM + 2)
            pdf.write(LINE_H, marker)
            pdf.set_left_margin(MARGIN_MM + 8)
            pdf.set_x(MARGIN_MM + 8)
            _write_spans(pdf, block)
            pdf.set_left_margin(MARGIN_MM)
        else:
            _write_spans(pdf, block)
        pdf.ln(1)


def _table(pdf: _ReportPDF, header: list[str], rows: list[list[str]], numeric: list[bool], size: int = 8) -> None:
    """A table with a filled, repeated header row; numeric columns right-aligned."""
    pdf.set_font(FONT, "", size)
    align = tuple("RIGHT" if flag else "LEFT" for flag in numeric)
    style = FontFace(emphasis="BOLD", fill_color=HEADER_FILL)
    with pdf.table(text_align=align, headings_style=style, line_height=size * 0.55, repeat_headings=1,
                   borders_layout="HORIZONTAL_LINES") as table:
        for values in [header, *rows]:
            row = table.row()
            for value in values:
                row.cell(value)
    pdf.ln(2)


def _section(pdf: _ReportPDF, number: int, heading: str, section: ReportSection, outline: list[str]) -> None:
    """One question: heading, filters, narrative, chart, caption, table and optional code."""
    _heading(pdf, heading, 12, outline)
    pdf.set_font(FONT, "I", 8)
    pdf.set_text_color(*MUTED)
    pdf.multi_cell(0, 4, f"Filters: {section.filters_text or 'none recorded'}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(1)
    _markdown(pdf, section.answer_markdown)
    outline.append(f"narrative {number}")
    pdf.image(io.BytesIO(section.chart_png), w=pdf.epw)
    outline.append(f"chart image {number}")
    if section.caption:
        pdf.set_font(FONT, "I", 9)
        pdf.multi_cell(0, 4.5, section.caption, new_x="LMARGIN", new_y="NEXT")
        outline.append(f"caption {number}")
    pdf.ln(2)
    if section.table.shape[1]:
        header, rows, numeric = table_cells(section.table)
        _table(pdf, header, rows, numeric)
        if section.total_rows > len(section.table):
            pdf.set_font(FONT, "I", 8)
            pdf.cell(0, 4, f"Showing {len(section.table)} of {section.total_rows:,} rows.",
                     new_x="LMARGIN", new_y="NEXT")
        outline.append(f"result table {number}")


def build_pdf_with_outline(content: ReportContent) -> tuple[bytes, list[str]]:
    """Render the report and list the parts written, in order.

    Args:
        content: Output of build_report_content.

    Returns:
        (PDF bytes, outline such as ["1. Dataset metadata", "2. Applied filters", "Q1. ...", "narrative 1",
        "chart image 1", ..., "4. Method"]).
    """
    pdf = _ReportPDF(content.title, content.generated_at)
    outline: list[str] = []
    pdf.add_page()
    pdf.set_font(FONT, "B", 16)
    pdf.multi_cell(0, 8, content.title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(FONT, "", 9)
    pdf.cell(0, 5, f"Generated {content.generated_at} · LLM: {content.provider}/{content.model}",
             new_x="LMARGIN", new_y="NEXT")
    _heading(pdf, "1. Dataset metadata", 13, outline)
    _table(pdf, ["Item", "Value"], [list(row) for row in content.metadata.as_rows()], [False, False], size=9)
    _heading(pdf, "2. Applied filters", 13, outline)
    pdf.set_font(FONT, "", BODY_SIZE)
    pdf.multi_cell(0, LINE_H, content.filters_text, new_x="LMARGIN", new_y="NEXT")
    _heading(pdf, f"3. {content.sections_heading}", 13, outline)
    for number, section in enumerate(content.sections, start=1):
        _section(pdf, number, content.section_heading(number, section), section, outline)
    _heading(pdf, "4. Method", 13, outline)
    pdf.set_font(FONT, "", BODY_SIZE)
    pdf.multi_cell(0, LINE_H, content.method_note, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output()), outline


def build_pdf(content: ReportContent) -> bytes:
    """Render the report as PDF bytes.

    Args:
        content: Output of build_report_content.

    Returns:
        The PDF file content (starts with "%PDF").
    """
    return build_pdf_with_outline(content)[0]
