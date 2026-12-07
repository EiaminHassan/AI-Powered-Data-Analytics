"""Markdown and number helpers: render a result DataFrame as a table (no tabulate), tidy LLM Markdown,
split off the caption, and decide how each result column is displayed (column_kind) so the PDF, Word
and in-app tables show "2024" for a year, "981,620.66" for money and "40.1%" for a percentage.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.viz.units import unit_of

DEFAULT_MAX_ROWS = 50
PLAIN_NAMES = frozenset({"year", "month", "quarter", "week", "day"})
STREAMLIT_FORMATS = {"plain": "%d", "money": "%,.2f", "percent": "%.1f%%", "count": "%,d", "number": "%,.2f"}


def _is_number_series(series: pd.Series) -> bool:
    """True for numeric, non-boolean columns."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _looks_like_year_or_month(series: pd.Series) -> bool:
    """True for integer columns whose values are all years (1900-2100) or all months (1-12)."""
    if not pd.api.types.is_integer_dtype(series):
        return False
    values = series.dropna()
    return not values.empty and (bool(values.between(1900, 2100).all()) or bool(values.between(1, 12).all()))


def column_kind(name: str, series: pd.Series) -> str:
    """Decide how a result column is displayed.

    Args:
        name: Column name.
        series: Column values.

    Returns:
        "plain" (Year, Month, Quarter, Week, Day, *_ID, or integers that are all years / months: no thousands
        separators), "money" (2 dp with separators), "percent" (1 dp with "%"), "count" (integer with separators),
        "number" (other floats: 2 dp with separators) or "text".
    """
    if not _is_number_series(series):
        return "text"
    lowered = str(name).lower()
    if lowered in PLAIN_NAMES or lowered.endswith("_id") or _looks_like_year_or_month(series):
        return "plain"
    unit = unit_of(str(name))
    if unit in ("money", "percent"):
        return unit
    return "count" if pd.api.types.is_integer_dtype(series) else "number"


def format_cell(value: Any, kind: str) -> str:
    """Format one cell for a report or table image according to its column kind.

    Args:
        value: The cell value.
        kind: Output of column_kind.

    Returns:
        Display text ("2024", "981,620.66", "40.1%", "1,234"); non-numbers fall back to format_value.
    """
    if kind == "text" or value is None or isinstance(value, (str, bool, np.bool_)) or pd.isna(value):
        return format_value(value)
    number = float(value)
    if kind == "plain":
        return f"{int(number)}" if number.is_integer() else f"{number}"
    if kind == "percent":
        return f"{number:,.1f}%"
    if kind == "count" and number.is_integer():
        return f"{int(number):,}"
    return f"{number:,.2f}"


def format_table(df: pd.DataFrame) -> list[list[str]]:
    """Format every cell of a table with its column's kind.

    Args:
        df: The rows to show.

    Returns:
        Rows of display strings.
    """
    kinds = [column_kind(str(c), df[c]) for c in df.columns]
    return [[format_cell(v, k) for v, k in zip(row, kinds, strict=True)] for row in df.itertuples(index=False)]


def streamlit_number_formats(df: pd.DataFrame) -> dict[str, str]:
    """printf formats for st.column_config.NumberColumn, one per numeric column.

    Args:
        df: The table shown with st.dataframe.

    Returns:
        {column name: format}, e.g. {"Year": "%d", "Revenue": "%,.2f", "Profit_Margin_%": "%.1f%%"}.
    """
    kinds = {str(c): column_kind(str(c), df[c]) for c in df.columns}
    return {name: STREAMLIT_FORMATS[kind] for name, kind in kinds.items() if kind in STREAMLIT_FORMATS}


def format_value(value: Any) -> str:
    """Format one cell: integers and floats with thousands separators (floats to 2 dp).

    Args:
        value: Any scalar from a DataFrame cell.

    Returns:
        Display text; "|" is escaped so it cannot break the table.
    """
    if value is None or (not isinstance(value, (str, bytes)) and pd.isna(value)):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.2f}"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d") if value == value.normalize() else str(value)
    return str(value).replace("|", "\\|").replace("\n", " ")


def dataframe_to_markdown(df: pd.DataFrame, max_rows: int = DEFAULT_MAX_ROWS) -> str:
    """Convert a DataFrame to a GitHub-flavoured Markdown table.

    Args:
        df: The table to render (the index is not shown).
        max_rows: Maximum rows to include.

    Returns:
        Markdown text, followed by "(showing max_rows of N rows)" when rows were cut. Year-like columns
        ("plain" kind) have no thousands separators; other cells keep format_value's full precision.
    """
    if df.shape[1] == 0:
        return "(empty result)"
    header = "| " + " | ".join(format_value(str(c)) for c in df.columns) + " |"
    divider = "| " + " | ".join("---" for _ in df.columns) + " |"
    shown = df.head(max_rows)
    plain = [column_kind(str(c), shown[c]) == "plain" for c in shown.columns]
    rows = ["| " + " | ".join(format_cell(v, "plain") if is_plain else format_value(v)
                              for v, is_plain in zip(row, plain, strict=True)) + " |"
            for row in shown.itertuples(index=False)]
    lines = [header, divider, *rows]
    if not rows:
        lines.append("(no rows)")
    if len(df) > max_rows:
        lines.append(f"\n(showing {max_rows} of {len(df):,} rows)")
    return "\n".join(lines)


LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def normalize_markdown(text: str) -> str:
    """Insert a blank line between a list item and a following non-list line.

    Without it Markdown treats the next line (e.g. "**Why it matters:** ...") as a lazy continuation
    of the last bullet. Indented continuation lines, list items and fenced code blocks are left alone.

    Args:
        text: Markdown written by the LLM.

    Returns:
        The same text with the missing blank lines added.
    """
    out: list[str] = []
    in_fence = previous_is_item = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        starts_paragraph = line.strip() != "" and not line[:1].isspace() and not LIST_ITEM_RE.match(line)
        if not in_fence and previous_is_item and starts_paragraph:
            out.append("")
        out.append(line)
        if line.strip():
            previous_is_item = not in_fence and (bool(LIST_ITEM_RE.match(line))
                                                 or (previous_is_item and line[:1].isspace()))
        else:
            previous_is_item = False
    return "\n".join(out)


CAPTION_RE = re.compile(r"^\s*[*_>]*\s*caption\s*[*_]*\s*:\s*[*_]*\s*(?P<text>.+?)\s*[*_]*\s*$", re.IGNORECASE)


def parse_caption(text: str) -> tuple[str, str | None]:
    """Split the final "Caption: ..." line off an LLM answer.

    The last line that starts with "Caption:" (bold/italic markers and a leading ">" allowed) is removed.

    Args:
        text: Markdown answer written by the LLM.

    Returns:
        (answer without the caption line, caption text or None when there is no caption line).
    """
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        match = CAPTION_RE.match(lines[i])
        if match:
            caption = match.group("text").strip().strip('"').strip()
            body = "\n".join(lines[:i] + lines[i + 1:]).strip()
            return body, caption or None
    return text.strip(), None


NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def caption_matches_result(caption: str, result: pd.DataFrame) -> bool:
    """True when the caption contains at least one number that appears in the result table.

    Numbers match after removing thousands separators, within 0.01 of a value or of that value rounded
    to 0, 1 or 2 decimals (so "981,620.66", "40.1%" and "1,200" all match their cells).

    Args:
        caption: Caption text from the LLM.
        result: The sandbox result.

    Returns:
        Whether the caption quotes a number from the result (a caption without numbers is not grounded).
    """
    numbers = [float(n.replace(",", "")) for n in NUMBER_RE.findall(caption)]
    values = pd.to_numeric(pd.Series(result.to_numpy().ravel()), errors="coerce").dropna()
    targets = {round(float(v), d) for v in values for d in (0, 1, 2)} | {float(v) for v in values}
    return any(abs(n - t) <= 0.01 for n in numbers for t in targets)
