"""AI-driven chart selection (C3): pick a chart for any pipeline result and draw it with Plotly.

Pure functions: no Streamlit and no LLM. choose_chart() applies fixed rules in order (metric, line, scatter,
bar, grouped bar, table); allowed_overrides() lists the kinds that can really be drawn for a result; spec_for()
builds the spec for a user override; build_figure() draws it (Plotly traces live in src.viz.auto_figures).
Texts (chart description, fallback caption, title) are in src.viz.chart_text; the Matplotlib twin for
exports is src.viz.static_charts. Both use chart_frame() so every drawing shows the same rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.viz.theme import color_map_for, short_label

KINDS: tuple[str, ...] = ("metric", "bar", "line", "scatter", "table")
TOP_N = 15
LONG_LABEL_CHARS = 12
MAX_COLOR_GROUPS = 10
SCATTER_MIN_ROWS = 20
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
TIME_NAMES = frozenset({"year", "month", "order_date", "date", "quarter", "year_month", "year_quarter",
                        "week", "month_name", "period"})
MONEY_WORDS = frozenset({"revenue", "profit", "cost", "price", "sales", "usd", "spend"})
PERCENT_WORDS = frozenset({"%", "margin", "pct", "percent", "percentage", "rate", "share"})
COUNT_WORDS = frozenset({"orders", "count", "quantity", "qty", "number", "n"})


@dataclass
class ChartSpec:
    """What to draw: kind, x column, y column(s), optional colour column and a one-line reason."""

    kind: str
    x: str | None = None
    y: list[str] = field(default_factory=list)
    color: str | None = None
    reason: str = ""
    note: str | None = None
    horizontal: bool = False
    hover: str | None = None


def unit_of(column: str | None) -> str:
    """Classify a column by unit from its name.

    Args:
        column: Column name (e.g. "Revenue", "Profit_Margin_%", "Orders").

    Returns:
        "percent", "money", "count" or "other" (percent wins: "Profit_Margin_%" is not money).
    """
    name = (column or "").lower()
    tokens = set(re.split(r"[_\s()]+", name.replace("%", "_%_")))
    if tokens & PERCENT_WORDS:
        return "percent"
    if tokens & MONEY_WORDS:
        return "money"
    if tokens & COUNT_WORDS:
        return "count"
    return "other"


def _is_time(series: pd.Series, name: str) -> bool:
    """True for datetime / Period columns and columns named like a time unit (Year, Month, Order_Date...)."""
    if pd.api.types.is_datetime64_any_dtype(series) or isinstance(series.dtype, pd.PeriodDtype):
        return True
    lowered = name.lower()
    return lowered in TIME_NAMES or lowered.endswith("_date")


def _is_numeric(series: pd.Series) -> bool:
    """True for numeric, non-boolean columns."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _combine_year_parts(frame: pd.DataFrame) -> pd.DataFrame:
    """Merge integer Year + Month (or Quarter) columns into one ordered "Year_Month" ("2024-01") column."""
    for part, new, pattern in (("Month", "Year_Month", "{y}-{p:02d}"), ("Quarter", "Year_Quarter", "{y}-Q{p}")):
        if {"Year", part} <= set(frame.columns) and all(
                pd.api.types.is_integer_dtype(frame[c]) for c in ("Year", part)):
            merged = [pattern.format(y=int(y), p=int(p)) for y, p in zip(frame["Year"], frame[part], strict=True)]
            rest = frame.drop(columns=["Year", part])
            rest.insert(0, new, merged)
            return rest
    return frame


def normalise_result(result: Any) -> pd.DataFrame | Any:
    """Turn a pipeline result into a chartable DataFrame; scalars are returned unchanged.

    Args:
        result: DataFrame, Series or scalar.

    Returns:
        A Series becomes a 2-column frame (index name or "Item", value name or "Value"); a meaningful index
        is reset into columns; integer Year + Month/Quarter columns are merged into one ordered column.
    """
    if isinstance(result, pd.Series):
        result = result.rename_axis(result.index.name or "Item").rename(result.name or "Value").reset_index()
    if not isinstance(result, pd.DataFrame):
        return result
    frame = result.copy()
    frame.columns = [str(c) for c in frame.columns]
    index = frame.index
    if any(name is not None for name in index.names):
        frame = frame.reset_index()
    elif not pd.api.types.is_integer_dtype(index.dtype):
        frame = frame.rename_axis("Item").reset_index()
    else:
        frame = frame.reset_index(drop=True)
    frame.columns = [str(c) for c in frame.columns]
    return _combine_year_parts(frame)


def _roles(frame: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Split columns into (time, category, numeric) lists, in column order."""
    time, category, numeric = [], [], []
    for name in frame.columns:
        series = frame[name]
        (time if _is_time(series, name) else numeric if _is_numeric(series) else category).append(name)
    return time, category, numeric


def scalar_value(data: Any) -> Any | None:
    """The single value of a scalar or a 1x1 frame.

    Args:
        data: Output of normalise_result.

    Returns:
        The value, or None for any larger table.
    """
    if not isinstance(data, pd.DataFrame):
        return data
    return data.iat[0, 0] if data.shape == (1, 1) else None


def plural(column: str, n: int) -> str:
    """Count with a plural noun from a column name: "1 region", "4 regions", "18 countries".

    Args:
        column: Column name, e.g. "Region".
        n: The count.

    Returns:
        The phrase.
    """
    word = short_label(column).lower()
    if n != 1:
        word = word[:-1] + "ies" if word.endswith("y") and word[-2:-1] not in "aeiou" else word + "s"
    return f"{n:,} {word}"


def _bar_spec(data: pd.DataFrame, x: str, ys: list[str]) -> ChartSpec:
    """Bar (or grouped bar) spec with the top-N note and horizontal layout for long labels."""
    n = len(data)
    labels = data[x].astype(str)
    horizontal = bool(labels.str.len().mean() > LONG_LABEL_CHARS)
    note = f"Showing the top {TOP_N} of {n:,} by {short_label(ys[0])}." if n > TOP_N else None
    what = f"top {TOP_N} of {plural(x, n)}" if note else plural(x, n)
    grouped = f" on {len(ys)} measures" if len(ys) > 1 else ""
    color = x if color_map_for(x) and len(ys) == 1 else None
    return ChartSpec("bar", x, list(ys), color, f"Bar: compares {what}{grouped}", note, horizontal)


def _line_spec(data: pd.DataFrame, x: str, ys: list[str], color: str | None) -> ChartSpec:
    """Line spec over an ordered x column."""
    points = data[x].nunique()
    split = f", one line per {short_label(color).lower()}" if color else ""
    reason = f"Line: {short_label(ys[0])} over {points} {short_label(x).lower()} values{split}"
    return ChartSpec("line", x, list(ys), color, reason)


def _scatter_spec(data: pd.DataFrame, numeric: list[str], category: list[str]) -> ChartSpec:
    """Scatter spec of the first two numeric columns, labelled by the first category column."""
    hover = category[0] if category else None
    return ChartSpec("scatter", numeric[0], [numeric[1]], None,
                     f"Scatter: relates two measures over {len(data):,} points", hover=hover)


def _same_unit(columns: list[str]) -> bool:
    """True when every column has the same known unit."""
    units = {unit_of(c) for c in columns}
    return len(units) == 1 and "other" not in units


def choose_chart(result: Any) -> ChartSpec:
    """Pick the chart for a result with fixed rules (metric, line, scatter, bar, grouped bar, table).

    Args:
        result: DataFrame, Series or scalar produced by the sandbox.

    Returns:
        The ChartSpec, including a short human reason such as "Bar: compares 4 regions".
    """
    data = normalise_result(result)
    if scalar_value(data) is not None:
        column = data.columns[0] if isinstance(data, pd.DataFrame) else None
        return ChartSpec("metric", None, [column] if column else [], reason="Metric: the answer is a single number")
    if data.empty:
        return ChartSpec("table", reason="Table: the result has no rows")
    time, category, numeric = _roles(data)
    if time and 1 <= len(numeric) <= 3 and len(data) >= 2 and len(category) <= 1:
        color = category[0] if category and len(numeric) == 1 else None
        if not category or (color and data[color].nunique() <= MAX_COLOR_GROUPS):
            return _line_spec(data, time[0], numeric, color)
    if not time and len(numeric) == 2 and (not category or (len(category) == 1 and len(data) >= SCATTER_MIN_ROWS)):
        return _scatter_spec(data, numeric, category)
    if not time and len(category) == 1 and len(numeric) == 1:
        return _bar_spec(data, category[0], numeric)
    if not time and len(category) == 1 and len(numeric) in (2, 3) and _same_unit(numeric):
        return _bar_spec(data, category[0], numeric)
    return ChartSpec("table", reason=f"Table: {data.shape[1]} mixed columns are clearer as a table")


def allowed_overrides(result: Any) -> list[str]:
    """Chart kinds that can actually be drawn for this result (the auto kind first, "table" always last).

    Args:
        result: DataFrame, Series or scalar.

    Returns:
        Kinds from KINDS; "line" only with an ordered (time) x, "scatter" only with 2+ numeric columns.
    """
    auto = choose_chart(result).kind
    data = normalise_result(result)
    allowed = {auto, "table"}
    if scalar_value(data) is not None:
        allowed.add("metric")
    elif not data.empty:
        time, category, numeric = _roles(data)
        if numeric and (category or time):
            allowed.add("bar")
        if numeric and time and len(data) >= 2:
            allowed.add("line")
        if len(numeric) >= 2 and len(data) >= 3:
            allowed.add("scatter")
    return [auto] + [kind for kind in KINDS if kind in allowed and kind != auto]


def spec_for(result: Any, kind: str) -> ChartSpec:
    """The spec for a chart kind chosen by the user (the auto spec when it is the auto kind).

    Args:
        result: DataFrame, Series or scalar.
        kind: One of allowed_overrides(result).

    Returns:
        A ChartSpec of that kind.

    Raises:
        ValueError: When the kind cannot be drawn for this result.
    """
    if kind not in allowed_overrides(result):
        raise ValueError(f"A {kind} chart cannot be drawn for this result.")
    auto = choose_chart(result)
    if kind == auto.kind:
        return auto
    if kind == "table":
        return ChartSpec("table", reason="Table: chosen by you")
    data = normalise_result(result)
    time, category, numeric = _roles(data)
    if kind == "bar":
        ys = numeric[:3] if _same_unit(numeric[:3]) else numeric[:1]
        return _bar_spec(data, (category or time)[0], ys)
    if kind == "line":
        return _line_spec(data, time[0], numeric[:3], None)
    return _scatter_spec(data, numeric, category)


def chart_frame(result: Any, spec: ChartSpec) -> pd.DataFrame:
    """The rows to draw for a bar/line/scatter spec (shared by the Plotly and Matplotlib builders).

    Args:
        result: DataFrame, Series or scalar.
        spec: A bar, line or scatter spec.

    Returns:
        Bars: top TOP_N rows by the first y when there are more; lines: sorted by an orderable x;
        the x column of bars and lines is text so axes keep the data order.
    """
    data = normalise_result(result)
    if spec.kind == "bar":
        if len(data) > TOP_N:
            data = data.sort_values(spec.y[0], ascending=False).head(TOP_N)
    elif spec.kind == "line":
        x = data[spec.x]
        text = x.dtype == object or pd.api.types.is_string_dtype(x)
        if not text or x.astype(str).str.match(r"^\d{4}").all():
            data = data.sort_values(spec.x, kind="stable")
        if spec.x == "Month" and _is_numeric(x) and x.between(1, 12).all():
            data = data.assign(Month=[MONTH_NAMES[int(m) - 1] for m in data["Month"]])
    if spec.kind in ("bar", "line") and not pd.api.types.is_datetime64_any_dtype(data[spec.x]):
        data = data.assign(**{spec.x: data[spec.x].astype(str)})
    return data.reset_index(drop=True)


def build_figure(result: Any, spec: ChartSpec) -> go.Figure | None:
    """Draw a spec with Plotly in the shared theme.

    Args:
        result: DataFrame, Series or scalar.
        spec: The spec (auto or override).

    Returns:
        A styled Figure for bar/line/scatter; None for "metric" and "table" (the UI shows st.metric / st.dataframe).
    """
    from src.viz.auto_figures import BUILDERS  # local import: auto_figures imports this module

    if spec.kind not in BUILDERS:
        return None
    return BUILDERS[spec.kind](chart_frame(result, spec), spec)
