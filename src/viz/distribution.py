"""Distribution chart (box plot or histogram) of one numeric measure, optionally split by a category.

Pure functions (no Streamlit). Re-exported by src.viz.charts. Money measures are heavily
right-skewed, so a box plot of them defaults to a log y-axis (the caller can switch it off);
a measure with values <= 0 (Profit) always stays on a linear axis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.viz.theme import ACCENT, QUALITATIVE, color_map_for, empty_figure, label, short_label, style_figure

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Unit_Price", "Quantity", "Discount", "Revenue", "Cost", "Profit", "Profit_Margin_%", "Shipping_Cost",
    "Shipping_Days",
)
DISTRIBUTION_KINDS: tuple[str, ...] = ("box", "histogram")
# Right-skewed money measures whose box plot defaults to a log y-axis. Profit is left out on purpose:
# it has negative values, which a log axis cannot show.
LOG_DEFAULT_COLUMNS: tuple[str, ...] = ("Revenue", "Cost", "Shipping_Cost", "Unit_Price")
HIST_BINS: int = 50
HIST_OPACITY: float = 0.55
CLIP_QUANTILE: float = 0.99
NOTE_FONT: dict = {"size": 11, "color": "#6B7280"}


def default_log_scale(column: str, kind: str = "box") -> bool:
    """Whether the chart starts on a log scale for this column and chart kind.

    Args:
        column: Numeric column.
        kind: "box" or "histogram".

    Returns:
        True for a box plot of a right-skewed money measure (LOG_DEFAULT_COLUMNS), otherwise False.
    """
    return kind == "box" and column in LOG_DEFAULT_COLUMNS


def can_use_log(df: pd.DataFrame, column: str) -> bool:
    """Whether every value of the column is > 0, so it can be drawn on a log axis without losing rows.

    Args:
        df: Rows to draw.
        column: Numeric column.

    Returns:
        True if the column is non-empty and strictly positive.
    """
    return not df.empty and bool((df[column] > 0).all())


def _clip_note(beyond: int, non_positive: int = 0) -> str:
    """Text of the note shown under a clipped histogram.

    Args:
        beyond: Rows above the 99th percentile (not drawn).
        non_positive: Rows <= 0 left out of a log-scale histogram.

    Returns:
        The note, e.g. "x-axis cut at the 99th percentile (100 rows beyond)".
    """
    note = f"x-axis cut at the 99th percentile ({beyond:,} {'row' if beyond == 1 else 'rows'} beyond)"
    if non_positive:
        note += f"; {non_positive:,} {'row' if non_positive == 1 else 'rows'} <= 0 not shown on the log scale"
    return note


def _log_histogram(data: pd.DataFrame, column: str, by: str | None, colors: dict) -> go.Figure:
    """Overlaid histogram with 50 log-spaced bins (Plotly bins linearly even on a log axis).

    Args:
        data: Rows to draw; every value of `column` must be > 0.
        column: Numeric column.
        by: Optional split column (string values).
        colors: Colour mapping: {"map": value -> colour or None, "sequence": fallback colours}.

    Returns:
        A Figure of overlaid bar traces on a log x-axis.
    """
    values = data[column].to_numpy(float)
    edges = np.geomspace(values.min(), values.max() * (1 + 1e-9), HIST_BINS + 1)
    groups = sorted(data[by].unique()) if by else [None]
    fig = go.Figure()
    for i, group in enumerate(groups):
        part = data[column] if group is None else data.loc[data[by] == group, column]
        counts, _ = np.histogram(part.to_numpy(float), bins=edges)
        color = (colors["map"] or {}).get(group, colors["sequence"][i % len(colors["sequence"])])
        fig.add_trace(go.Bar(
            x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges), name=group or label(column),
            marker_color=color, opacity=HIST_OPACITY, showlegend=group is not None,
            customdata=np.column_stack([edges[:-1], edges[1:]]),
            hovertemplate=f"{label(column)}: %{{customdata[0]:,.2f}} to %{{customdata[1]:,.2f}}<br>"
                          "Orders: %{y:,}<extra>" + (str(group) if group else "") + "</extra>",
        ))
    fig.update_layout(barmode="overlay", bargap=0)
    fig.update_xaxes(type="log")
    return fig


def _histogram(data: pd.DataFrame, column: str, by: str | None, title: str, log_x: bool) -> go.Figure:
    """Overlaid histogram with the x-axis cut at the 99th percentile and a note saying so.

    Args:
        data: Filtered rows (split column already converted to string).
        column: Numeric column.
        by: Optional split column.
        title: Chart title.
        log_x: Use a log x-axis (only values > 0 are drawn).

    Returns:
        A styled Figure with the clipping note as an annotation.
    """
    cut = float(data[column].quantile(CLIP_QUANTILE))
    shown = data[data[column] <= cut]
    beyond = len(data) - len(shown)
    non_positive = int((shown[column] <= 0).sum()) if log_x else 0
    if log_x:
        shown = shown[shown[column] > 0]
    if shown.empty:
        return empty_figure(title, "No positive values to draw on a log scale")
    color_map = color_map_for(by)
    sequence = QUALITATIVE if by else [ACCENT]
    if log_x:
        fig = _log_histogram(shown, column, by, {"map": color_map, "sequence": sequence})
    else:
        order = {by: sorted(shown[by].unique())} if by else None
        fig = px.histogram(shown, x=column, color=by, barmode="overlay", opacity=HIST_OPACITY, nbins=HIST_BINS,
                           category_orders=order, color_discrete_map=color_map, color_discrete_sequence=sequence,
                           labels={column: label(column), **({by: label(by)} if by else {})})
        fig.update_traces(hovertemplate=f"{label(column)}: %{{x}}<br>Orders: %{{y:,}}"
                                        + ("<extra>%{fullData.name}</extra>" if by else "<extra></extra>"))
    style_figure(fig, title, label(column) + (" (log scale)" if log_x else ""), "Number of orders")
    if column == "Discount":
        fig.update_xaxes(tickformat=".0%")
    fig.update_layout(meta={"clip_at": cut, "rows_beyond": beyond})
    fig.add_annotation(text=_clip_note(beyond, non_positive), x=1.0, y=-0.18, xref="paper", yref="paper",
                       xanchor="right", showarrow=False, font=NOTE_FONT)
    fig.update_layout(margin={"b": 80})
    return fig


def _box(data: pd.DataFrame, column: str, by: str | None, title: str, log_y: bool) -> go.Figure:
    """Box plot of a column, optionally one box per group, on a linear or log y-axis.

    Args:
        data: Filtered rows (split column already converted to string).
        column: Numeric column.
        by: Optional split column.
        title: Chart title.
        log_y: Use a log y-axis; ignored (linear axis) when the column has values <= 0.

    Returns:
        A styled Figure; layout.meta["log_y"] records the scale used. A log axis carries the
        caption "Log scale: <measure> is right-skewed".
    """
    colors = {"color": by, "color_discrete_map": color_map_for(by), "color_discrete_sequence": QUALITATIVE}
    if not by:
        colors = {"color_discrete_sequence": [ACCENT]}
    order = {by: sorted(data[by].unique())} if by else None
    labels = {column: label(column), **({by: label(by)} if by else {})}
    fig = px.box(data, x=by, y=column, category_orders=order, points=False, labels=labels, **colors)
    log_y = log_y and can_use_log(data, column)
    style_figure(fig, title, label(by), label(column) + (" (log scale)" if log_y else ""))
    fig.update_layout(meta={"log_y": log_y})
    if column == "Discount":
        fig.update_yaxes(tickformat=".0%")
    if log_y:
        fig.update_yaxes(type="log", tickformat=",.0f")
        fig.add_annotation(text=f"Log scale: {short_label(column).lower()} is right-skewed", x=1.0, y=1.02,
                           xref="paper", yref="paper", xanchor="right", yanchor="bottom", showarrow=False,
                           font=NOTE_FONT)
    return fig


def distribution(df: pd.DataFrame, column: str, by: str | None = None, kind: str = "box",
                 log_x: bool = False, log_y: bool | None = None) -> go.Figure:
    """Distribution of one numeric column as a box plot or histogram, optionally split by a category.

    The histogram overlays the groups (opacity 0.55, 50 bins) and cuts the x-axis at the 99th
    percentile, with a note giving the number of rows beyond the cut. The box plot of a skewed
    money measure defaults to a log y-axis.

    Args:
        df: Filtered rows.
        column: Numeric column, one of NUMERIC_COLUMNS.
        by: Optional category column to split by (e.g. "Region").
        kind: "box" (default) or "histogram".
        log_x: Histogram only: use a log x-axis (rows <= 0 are left out and counted in the note).
        log_y: Box only: use a log y-axis; None means default_log_scale(column). Columns with
            values <= 0 (Profit) always stay linear.

    Returns:
        A Figure.

    Raises:
        ValueError: On an unknown column, split column or kind.
    """
    if column not in NUMERIC_COLUMNS:
        raise ValueError(f"column must be one of {NUMERIC_COLUMNS}, got {column!r}")
    if kind not in DISTRIBUTION_KINDS:
        raise ValueError(f"kind must be one of {DISTRIBUTION_KINDS}, got {kind!r}")
    if by is not None and by not in df.columns:
        raise ValueError(f"Unknown split column: {by!r}")
    title = f"Distribution of {short_label(column).lower()}" + (f" by {short_label(by).lower()}" if by else "")
    if df.empty:
        return empty_figure(title)
    data = df.assign(**{by: df[by].astype("str")}) if by else df
    if kind == "histogram":
        return _histogram(data, column, by, title, log_x)
    return _box(data, column, by, title, default_log_scale(column) if log_y is None else log_y)
