"""Render a result DataFrame as a Markdown table with plain string building (no tabulate)."""

from __future__ import annotations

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
