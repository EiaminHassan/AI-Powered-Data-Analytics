"""AI Assistant widgets for Phase 7: the per-answer chart area (auto chart, override, caption) and exports.

Downloads are deferred: st.download_button gets a zero-argument callable that Streamlit runs on click in a
separate thread, so the callables never call Streamlit. They capture everything they need (turn, raw data,
LLM names) and keep built bytes in a plain dict cache stored once in st.session_state, so a second click or
a rerun does not rebuild the file.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from src.export.docx_report import build_docx
from src.export.pdf_report import build_pdf
from src.export.report_content import ModelInfo, build_report_content, filters_summary
from src.llm.formatting import streamlit_number_formats
from src.llm.memory import Turn
from src.ui.state import load_raw_data
from src.viz.auto_chart import allowed_overrides, build_figure, normalise_result, scalar_value, spec_for
from src.viz.chart_text import chart_title, format_number
from src.viz.static_charts import render_static, to_png_bytes, to_svg_bytes
from src.viz.theme import label

EXPORT_CACHE_KEY = "export_cache"
PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
KIND_LABELS = {"metric": "Metric", "bar": "Bar", "line": "Line", "scatter": "Scatter", "table": "Table"}


def timestamp() -> str:
    """Local time as yyyymmdd-hhmm for file names.

    Returns:
        E.g. "20261207-1432".
    """
    return datetime.now().strftime("%Y%m%d-%H%M")


def _cache() -> dict[tuple, bytes]:
    """This session's export cache (a plain dict, safe to use from the download thread)."""
    return st.session_state.setdefault(EXPORT_CACHE_KEY, {})


def _cached(cache: dict[tuple, bytes], key: tuple, build: Callable[[], bytes]) -> Callable[[], bytes]:
    """A zero-argument callable that builds the bytes once and then serves them from the cache."""
    def make() -> bytes:
        """Build on first use, then reuse."""
        if key not in cache:
            cache[key] = build()
        return cache[key]
    return make


def _report_bytes(turns: Sequence[Turn], kinds: dict[int, str], settings: ModelInfo, fmt: str, title: str,
                  raw: pd.DataFrame) -> bytes:
    """Build a PDF or Word report of the given turns with each turn's own filters.

    Args:
        turns: Turns to include.
        kinds: Chart kind per turn index (the user's override).
        settings: Provider/model names.
        fmt: "pdf" or "docx".
        title: Report title.
        raw: The full dataset (for the metadata), loaded in the script thread.

    Returns:
        The file bytes.
    """
    content = build_report_content(turns, None, raw, filters_summary(turns, len(raw)), settings, title=title,
                                   chart_kinds=kinds)
    return build_pdf(content) if fmt == "pdf" else build_docx(content)


def dataframe_column_config(df: pd.DataFrame) -> dict[str, Any]:
    """st.dataframe column_config so in-app tables match the reports (Year "2024", money "981,620.66").

    Args:
        df: The table to show.

    Returns:
        {column: st.column_config.NumberColumn(format=...)} for every numeric column.
    """
    return {name: st.column_config.NumberColumn(format=fmt) for name, fmt in streamlit_number_formats(df).items()}


def show_dataframe(df: pd.DataFrame) -> None:
    """Show a result table with the shared number formats and no index.

    Args:
        df: The table to show.
    """
    st.dataframe(df, hide_index=True, column_config=dataframe_column_config(df))


def _chart_bytes(turn: Turn, kind: str, fmt: str) -> bytes:
    """Static PNG or SVG of a turn's chart in the chosen kind, with its caption."""
    spec = spec_for(turn.result, kind)
    figure = render_static(turn.result, spec, chart_title(spec), turn.caption or None)
    return to_png_bytes(figure) if fmt == "png" else to_svg_bytes(figure)


def render_chart_area(entry: dict[str, Any]) -> str:
    """Draw the chart for one answer: type selector, chart / metric / table, caption and the auto reason.

    Args:
        entry: A question entry with "id", "turn" (its result, auto spec and caption).

    Returns:
        The chart kind shown (the auto kind unless the user picked another).
    """
    turn: Turn = entry["turn"]
    auto = turn.chart_spec
    options = allowed_overrides(turn.result)
    kind = st.selectbox("Chart type", options, index=options.index(auto.kind) if auto.kind in options else 0,
                        key=f"chart_kind_{entry['id']}", format_func=KIND_LABELS.get, width=200)
    spec = spec_for(turn.result, kind)
    if kind == "metric":
        column = spec.y[0] if spec.y and spec.y[0] != "value" else None
        st.metric(label(column) if column else "Result",
                  format_number(scalar_value(normalise_result(turn.result)), column))
    elif kind == "table":
        show_dataframe(turn.result)
    else:
        st.plotly_chart(build_figure(turn.result, spec), width="stretch", key=f"chart_{entry['id']}_{kind}")
    if turn.caption:
        st.markdown(f"*{turn.caption}*")
    note = f" · {spec.note}" if spec.note else ""
    st.caption(f"Auto: {auto.reason}{note}")
    return kind


def render_export_buttons(entry: dict[str, Any], kind: str, settings: ModelInfo) -> None:
    """One row of downloads for an answer: PDF, Word, chart PNG and chart SVG (PNG/SVG follow the override).

    Args:
        entry: A question entry with "id", "number", "answered_at" and "turn".
        kind: The chart kind currently shown.
        settings: Provider/model names for the report.
    """
    turn, cache, raw = entry["turn"], _cache(), load_raw_data()
    stem = f"answer_{entry['number']}_{entry['answered_at']}"
    title = f"AI-Powered E-Commerce Analytics: answer {entry['number']}"
    builds = (
        ("Download PDF", "pdf", PDF_MIME, lambda: _report_bytes([turn], {0: kind}, settings, "pdf", title, raw)),
        ("Download Word", "docx", DOCX_MIME, lambda: _report_bytes([turn], {0: kind}, settings, "docx", title, raw)),
        ("Chart PNG", "png", "image/png", lambda: _chart_bytes(turn, kind, "png")),
        ("Chart SVG", "svg", "image/svg+xml", lambda: _chart_bytes(turn, kind, "svg")),
    )
    for column, (text, fmt, mime, build) in zip(st.columns(4), builds, strict=True):
        column.download_button(text, data=_cached(cache, (entry["id"], fmt, kind), build),
                               file_name=f"{stem}.{fmt}", mime=mime, on_click="ignore",
                               key=f"download_{fmt}_{entry['id']}", width="stretch")


def render_conversation_export(turns: Sequence[Turn], settings: ModelInfo) -> None:
    """Downloads for the whole conversation still in memory (max 5 turns), each answer with its own filters.

    Args:
        turns: The memory's turns, oldest first.
        settings: Provider/model names for the report.
    """
    if not turns:
        return
    turns = tuple(turns)
    cache, stamp, raw = _cache(), timestamp(), load_raw_data()
    key = tuple(id(turn) for turn in turns)
    title = "AI-Powered E-Commerce Analytics: conversation report"
    with st.expander(f"Export whole conversation ({len(turns)} answers, PDF / Word)"):
        left, right = st.columns(2)
        for column, fmt, mime, text in ((left, "pdf", PDF_MIME, "Conversation PDF"),
                                        (right, "docx", DOCX_MIME, "Conversation Word")):
            build = _cached(cache, ("conversation", fmt, key),
                            lambda fmt=fmt: _report_bytes(turns, {}, settings, fmt, title, raw))
            column.download_button(text, data=build, file_name=f"conversation_{stamp}.{fmt}", mime=mime,
                                   on_click="ignore", key=f"download_conversation_{fmt}", width="stretch")
