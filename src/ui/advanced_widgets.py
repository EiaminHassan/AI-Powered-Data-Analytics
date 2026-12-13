"""Advanced tab widgets: draw a D5 comparison or a D6 story, with their PDF / Word downloads.

Downloads follow the assistant pattern (src.ui.assistant_widgets): a zero-argument callable built once per
result and cached in the session, so a click or a rerun never rebuilds the file and the callables never call
Streamlit (Streamlit runs them in another thread).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.export.docx_report import build_docx
from src.export.feature_reports import build_comparison_report, build_story_report, comparison_file_stem
from src.export.pdf_report import build_pdf
from src.export.report_content import ModelInfo
from src.features.comparison import ComparisonResult, kpi_display_table, mix_display_table
from src.features.storytelling import StoryResult
from src.llm.answer_step import calls_summary, fallback_note
from src.ui.assistant_widgets import DOCX_MIME, PDF_MIME, _cache, _cached, timestamp
from src.viz.compare_charts import FIGURES

GOOD_WHEN_UP = frozenset({"revenue", "profit", "margin_pct"})
GOOD_WHEN_DOWN = frozenset({"return_rate_pct"})
GOOD_CSS, BAD_CSS = "color: #15803D; font-weight: 600", "color: #B91C1C; font-weight: 600"
DIFF_COLUMNS = ("Difference (A - B)", "% difference vs B")


def kpi_styles(result: ComparisonResult, shown: pd.DataFrame) -> pd.DataFrame:
    """CSS per cell: green/red on the difference columns only where "higher is better" is unambiguous.

    Revenue, profit and margin up = good; return rate up = bad; every other KPI (discount, AOV, counts) stays neutral.

    Args:
        result: The comparison (numeric differences).
        shown: kpi_display_table(result), same row order.

    Returns:
        A DataFrame of CSS strings shaped like `shown`.
    """
    css = pd.DataFrame("", index=shown.index, columns=shown.columns)
    for i, (key, diff) in enumerate(zip(result.kpi_table["Key"], result.kpi_table["Difference"], strict=True)):
        if diff == 0 or key not in GOOD_WHEN_UP | GOOD_WHEN_DOWN:
            continue
        good = (diff > 0) == (key in GOOD_WHEN_UP)
        for column in DIFF_COLUMNS:
            css.iat[i, shown.columns.get_loc(column)] = GOOD_CSS if good else BAD_CSS
    return css


def _downloads(stem: str, cache_key: tuple, build: Any) -> None:
    """A PDF and a Word download button for one report-content builder.

    Args:
        stem: File name without extension.
        cache_key: Unique key of the result (also the widget key suffix).
        build: Zero-argument callable returning the ReportContent (never calls Streamlit).
    """
    cache = _cache()
    left, right = st.columns(2)
    for column, fmt, mime, text, render in ((left, "pdf", PDF_MIME, "Download PDF", build_pdf),
                                            (right, "docx", DOCX_MIME, "Download Word", build_docx)):
        data = _cached(cache, (*cache_key, fmt), lambda render=render: render(build()))
        column.download_button(text, data=data, file_name=f"{stem}.{fmt}", mime=mime, on_click="ignore",
                               key=f"download_{fmt}_{hash(cache_key)}", width="stretch")


def render_comparison(result: ComparisonResult, cache_key: tuple, filters_text: str, raw: pd.DataFrame,
                      settings: ModelInfo, elapsed: float | None) -> None:
    """Draw a comparison: KPI table, four charts, narrative with its check status, and downloads.

    Args:
        result: A successful ComparisonResult.
        cache_key: Key of this result in the session cache.
        filters_text: Sidebar filters plus the ignored-filter note.
        raw: The full dataset (report metadata).
        settings: Provider/model names.
        elapsed: Seconds the narrative took, or None.
    """
    st.subheader(f"{result.a.label()} vs {result.b.label()}")
    for warning in result.warnings:
        st.warning(warning)
    shown = kpi_display_table(result)
    st.dataframe(shown.style.apply(lambda _: kpi_styles(result, shown), axis=None), hide_index=True)
    st.caption(f"A = {result.a.value}, B = {result.b.value}. Revenue KPIs use {result.basis_text}; the return rate "
               "uses all statuses; the % difference is relative to B. Green/red only where higher is clearly "
               "better (revenue, profit, margin) or worse (return rate).")
    for pair in (("kpi_money", "kpi_pct"), ("mix", "trend")):
        for column, chart_id in zip(st.columns(2), pair, strict=True):
            column.plotly_chart(FIGURES[chart_id](result), width="stretch", key=f"cmp_{chart_id}_{hash(cache_key)}")
    with st.expander(f"Revenue mix table ({result.mix_dimension})"):
        st.dataframe(mix_display_table(result), hide_index=True)
    narrative = result.narrative
    if narrative is not None and narrative.markdown:
        st.markdown(narrative.markdown)
        issues = f" (first draft had unsupported: {', '.join(narrative.issues)})" if narrative.issues else ""
        st.caption(f"Narrative check: {narrative.check_status}{issues}")
    elif narrative is not None:
        st.warning(narrative.error or "Narrative unavailable.")
    if narrative is not None and fallback_note(narrative.llm_calls):
        st.caption(fallback_note(narrative.llm_calls))
    if narrative is not None and narrative.llm_calls:
        took = f" · {elapsed:.1f} s in total" if elapsed is not None else ""
        st.caption(f"LLM calls: {calls_summary(narrative.llm_calls)}{took}")
    _downloads(comparison_file_stem(result, timestamp()), cache_key,
               lambda: build_comparison_report(result, raw, filters_text, settings))


def render_story(story: StoryResult, cache_key: tuple, raw: pd.DataFrame, settings: ModelInfo) -> None:
    """Draw a story: title, four sections (text, chart, italic caption, check status) and downloads.

    Args:
        story: A StoryResult with sections.
        cache_key: Key of this story in the session cache.
        raw: The full dataset (report metadata).
        settings: Provider/model names.
    """
    st.subheader(story.title)
    if story.note:
        st.info(story.note)
    for section in story.sections:
        st.markdown(f"#### {section.title}")
        st.markdown(section.markdown)
        st.plotly_chart(section.figure, width="stretch", key=f"story_{section.key}_{hash(cache_key)}")
        st.markdown(f"*{section.caption}*")
        st.caption(f"Chart: {section.chart_id} · check: {section.check_status}")
    calls = f" · LLM calls: {calls_summary(story.llm_calls)}" if story.llm_calls else ""
    if fallback_note(story.llm_calls):
        st.caption(fallback_note(story.llm_calls))
    st.caption(f"Story check: {story.check_status} · {story.elapsed_s:.1f} s{calls}")
    _downloads(f"story_{timestamp()}", cache_key, lambda: build_story_report(story, raw, settings))
