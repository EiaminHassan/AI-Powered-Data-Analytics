"""PDF/Word content for the Advanced tab: a D5 comparison report and a D6 story report.

Both builders return the same ReportContent the assistant exports use, so build_pdf / build_docx render them with
the same fonts, metadata table, filters, chart images, tables and number formats (Year without a thousands
separator). Kept apart from src.export.report_content only to respect the ~300-line file limit.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from src.export.report_content import TABLE_ROWS, ModelInfo, ReportContent, ReportSection, dataset_metadata
from src.features.comparison import ComparisonResult, kpi_display_table, mix_display_table
from src.features.storytelling import StoryResult
from src.viz.compare_charts import chart_title, static_chart_png

CHECK_LEGEND = ("verified = every number and name matched the computed facts; corrected = passed after one "
                "re-ask; trimmed = statements that could not be checked were removed; fallback = the facts are "
                "shown as bullets because no usable narrative came back")


def slug(text: str) -> str:
    """A file-name-safe version of a slice value ("Home & Kitchen" -> "Home_Kitchen").

    Args:
        text: Any label.

    Returns:
        Letters, digits, "-" and "_" only.
    """
    return re.sub(r"[^A-Za-z0-9-]+", "_", text).strip("_") or "slice"


def comparison_file_stem(result: ComparisonResult, stamp: str) -> str:
    """File name without extension: compare_<A>_vs_<B>_<time>.

    Args:
        result: The comparison.
        stamp: Time stamp such as "20261207-1432".

    Returns:
        E.g. "compare_2023_vs_2024_20261207-1432".
    """
    return f"compare_{slug(result.a.value)}_vs_{slug(result.b.value)}_{stamp}"


def _section(title: str, markdown: str, png: bytes, chart: str, table: pd.DataFrame, filters_text: str,
             caption: str = "", status: str = "") -> ReportSection:
    """One report section with its first TABLE_ROWS table rows."""
    return ReportSection(question=title, answer_markdown=markdown, caption=caption, caption_source="",
                         chart_title=chart, chart_png=png, table=table.head(TABLE_ROWS), total_rows=len(table),
                         filters_text=filters_text, check_status=status)


def _narrative_text(result: ComparisonResult) -> str:
    """The narrative (or why it is missing) followed by any small-sample warnings."""
    narrative = result.narrative
    text = (narrative.markdown if narrative and narrative.markdown
            else (narrative.error if narrative and narrative.error else "Narrative not generated."))
    warnings = "\n".join(f"- {w}" for w in result.warnings)
    return f"{text}\n\n**Warnings:**\n{warnings}" if warnings else text


def build_comparison_report(result: ComparisonResult, raw_df: pd.DataFrame, filters_text: str,
                            settings: ModelInfo) -> ReportContent:
    """Report content for a D5 comparison: narrative + KPI charts and tables, mix and trend.

    Args:
        result: A successful ComparisonResult (with .narrative when it was generated).
        raw_df: The full dataset (metadata).
        filters_text: The sidebar filters plus the note on the ignored filter.
        settings: Provider/model names.

    Returns:
        A ReportContent with four sections.
    """
    a, b = result.a.value, result.b.value
    trend = result.trend.rename(columns={"A": a, "B": b})
    status = result.narrative.check_status if result.narrative else ""
    charts = {cid: (chart_title(result, cid), static_chart_png(result, cid))
              for cid in ("kpi_money", "kpi_pct", "mix", "trend")}
    sections = [
        _section("Summary and money KPIs", _narrative_text(result), charts["kpi_money"][1], charts["kpi_money"][0],
                 kpi_display_table(result), filters_text, status=status),
        _section("Percentage KPIs", "", charts["kpi_pct"][1], charts["kpi_pct"][0], pd.DataFrame(), filters_text),
        _section(f"Revenue mix by {result.mix_dimension}", "", charts["mix"][1], charts["mix"][0],
                 mix_display_table(result), filters_text),
        _section("Monthly revenue trend", "", charts["trend"][1], charts["trend"][0], trend, filters_text),
    ]
    method = (f"KPIs, revenue mix and trend computed with pandas; revenue KPIs use {result.basis_text}, the return "
              f"rate uses all order statuses and the % difference is relative to {b}. Narrative written by "
              f"{settings.provider}/{settings.model} from the listed facts only. Narrative check: "
              f"{status or 'not run'} ({CHECK_LEGEND}).")
    return ReportContent(title=f"Comparison: {result.a.label()} vs {result.b.label()}",
                         generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"), metadata=dataset_metadata(raw_df),
                         filters_text=filters_text, sections=sections, provider=settings.provider,
                         model=settings.model, sections_heading="Comparison", section_prefix="", method_text=method)


def build_story_report(story: StoryResult, raw_df: pd.DataFrame, settings: ModelInfo) -> ReportContent:
    """Report content for a D6 data story: four sections, each with its chart image and italic caption.

    Args:
        story: A StoryResult with four sections.
        raw_df: The full dataset (metadata).
        settings: Provider/model names.

    Returns:
        A ReportContent with one section per story section.
    """
    sections = [_section(s.title, s.markdown, s.png, s.chart_id, pd.DataFrame(), story.filters_text, s.caption,
                         s.check_status) for s in story.sections]
    if story.note and sections:
        sections[0].answer_markdown = f"{story.note}\n\n{sections[0].answer_markdown}"
    statuses = ", ".join(f"{s.title} {s.check_status}" for s in story.sections)
    method = (f"Facts and charts computed with pandas from the filtered data; story written by "
              f"{settings.provider}/{settings.model} from those facts only. Check per section: {statuses} "
              f"({CHECK_LEGEND}).")
    return ReportContent(title=story.title, generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
                         metadata=dataset_metadata(raw_df), filters_text=story.filters_text, sections=sections,
                         provider=settings.provider, model=settings.model, sections_heading="Data story",
                         section_prefix="", method_text=method)
