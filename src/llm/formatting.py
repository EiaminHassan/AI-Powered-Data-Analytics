"""Markdown helpers: render a result DataFrame as a table (no tabulate), tidy LLM Markdown, split off the caption."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_MAX_ROWS = 50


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
        Markdown text, followed by "(showing max_rows of N rows)" when rows were cut.
    """
    if df.shape[1] == 0:
        return "(empty result)"
    header = "| " + " | ".join(format_value(str(c)) for c in df.columns) + " |"
    divider = "| " + " | ".join("---" for _ in df.columns) + " |"
    shown = df.head(max_rows)
    rows = ["| " + " | ".join(format_value(v) for v in row) + " |" for row in shown.itertuples(index=False)]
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
