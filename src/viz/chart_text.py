"""Short texts about a chart: number formatting, the chart description for the answer prompt,
the deterministic fallback caption and the chart title. Pure functions (no Streamlit, no LLM).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.viz.auto_chart import ChartSpec, chart_frame, normalise_result, plural, scalar_value, unit_of
from src.viz.theme import short_label


def format_number(value: Any, column: str | None) -> str:
    """Format a number for a sentence: money "1,234.56 USD", percent "12.34%", counts "1,234".

    Args:
        value: The number.
        column: Its column (decides the unit).

    Returns:
        Display text.
    """
    if not isinstance(value, (int, float)) and not pd.api.types.is_number(value):
        return str(value)
    unit, number = unit_of(column), float(value)
    if unit == "money":
        return f"{number:,.2f} USD"
    if unit == "percent":
        return f"{number:,.2f}%"
    return f"{number:,.0f}" if number.is_integer() else f"{number:,.2f}"


def describe_chart(result: Any, spec: ChartSpec) -> str:
    """One short phrase for the answer prompt, e.g. "bar chart of Revenue by Region, 4 bars".

    Args:
        result: DataFrame, Series or scalar.
        spec: The chosen spec.

    Returns:
        The description.
    """
    data = normalise_result(result)
    if spec.kind == "metric":
        named = spec.y and spec.y[0] != "value"
        return f"a single number ({short_label(spec.y[0])})" if named else "a single number"
    if spec.kind == "table":
        return f"a table with {len(data):,} rows and {data.shape[1]} columns"
    frame = chart_frame(result, spec)
    measures = " and ".join(short_label(y) for y in spec.y)
    if spec.kind == "bar":
        return f"bar chart of {measures} by {short_label(spec.x)}, {len(frame)} bars"
    if spec.kind == "line":
        return f"line chart of {measures} by {short_label(spec.x)}, {frame[spec.x].nunique()} points"
    return f"scatter plot of {measures} vs {short_label(spec.x)}, {len(frame):,} points"


def fallback_caption(result: Any, spec: ChartSpec) -> str:
    """A deterministic one-sentence caption computed from the data (used when the LLM gives none).

    Args:
        result: DataFrame, Series or scalar.
        spec: The auto-chosen spec.

    Returns:
        E.g. "North America has the highest Revenue (981,620.66 USD) of 4 regions."
    """
    data = normalise_result(result)
    if spec.kind == "metric":
        name = spec.y[0] if spec.y and spec.y[0] != "value" else None
        value = format_number(scalar_value(data), name)
        return f"{short_label(name)} is {value}." if name else f"The answer is {value}."
    if spec.kind == "table":
        return f"The result table has {len(data):,} rows and {data.shape[1]} columns."
    y = spec.y[0]
    if spec.kind == "bar":
        top = data.sort_values(y, ascending=False).iloc[0]
        return (f"{top[spec.x]} has the highest {short_label(y)} ({format_number(top[y], y)}) "
                f"of {plural(spec.x, data[spec.x].nunique())}.")
    if spec.kind == "line":
        frame = chart_frame(result, spec)
        peak = frame.loc[frame[y].idxmax()]
        where = f"{peak[spec.x]} ({peak[spec.color]})" if spec.color else f"{peak[spec.x]}"
        return (f"{short_label(y)} peaks at {format_number(peak[y], y)} in {where} "
                f"across {frame[spec.x].nunique()} {short_label(spec.x).lower()} values.")
    corr = data[spec.x].corr(data[y])
    strength = "no clear" if pd.isna(corr) or abs(corr) < 0.3 else "a weak" if abs(corr) < 0.5 else "a strong"
    shown = "n/a" if pd.isna(corr) else f"{corr:.2f}"
    return (f"{short_label(y)} and {short_label(spec.x)} show {strength} relationship "
            f"(correlation {shown}) across {len(data):,} points.")


def chart_title(spec: ChartSpec) -> str:
    """The title build_figure gives a spec (also used for static images and reports).

    Args:
        spec: Any spec.

    Returns:
        E.g. "Revenue by Region", "Profit margin vs Discount"; "Result" for metric/table.
    """
    measures = " and ".join(short_label(y) for y in spec.y if y)
    if spec.kind in ("bar", "line"):
        return f"{measures} by {short_label(spec.x)}"
    if spec.kind == "scatter":
        return f"{measures} vs {short_label(spec.x)}"
    return measures if spec.kind == "metric" and measures and spec.y[0] != "value" else "Result"
