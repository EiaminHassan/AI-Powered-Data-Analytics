"""Plotly drawing for auto-chosen charts: bar / grouped bar, line and scatter in the shared theme.

Called through src.viz.auto_chart.build_figure(); money hovers use 2 dp with separators, percent hovers 1 dp
with "%", and Region / Category bars keep their fixed colours.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.viz.auto_chart import ChartSpec, unit_of
from src.viz.theme import ACCENT, COUNT_FMT, MONEY_FMT, color_map_for, label, short_label, style_figure


def hover_format(column: str | None) -> str:
    """d3 hover format for a column: money and other floats 2 dp with separators, percent 1 dp + "%".

    Args:
        column: Column name (its unit decides the format), or None.

    Returns:
        The format suffix for a hovertemplate value, e.g. ":,.2f}" or ":.1f}%".
    """
    unit = unit_of(column)
    return {"percent": ":.1f}%", "count": COUNT_FMT + "}"}.get(unit, MONEY_FMT + "}")


def _hover(axis_value: str, column: str) -> str:
    """Hover line such as "Revenue (USD): %{y:,.2f}"."""
    return f"{label(column)}: %{{{axis_value}{hover_format(column)}"


def _axis_style(fig: go.Figure, axis: str, column: str | None) -> None:
    """Thousands separators on money/count axes, a "%" suffix on percent axes."""
    unit = unit_of(column)
    update = fig.update_xaxes if axis == "x" else fig.update_yaxes
    if unit == "percent":
        update(ticksuffix="%")
    elif unit in ("money", "count"):
        update(tickformat=",")


def _bar_figure(frame: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    """Plotly bar or grouped bar, horizontal for long labels, fixed Region/Category colours."""
    x, value_axis = spec.x, "x" if spec.horizontal else "y"
    long = frame.melt(id_vars=[x], value_vars=spec.y, var_name="Measure", value_name="Value")
    long["Measure"] = long["Measure"].map(label)
    if len(spec.y) == 1:
        long = long.rename(columns={"Value": spec.y[0]})
    value_col = spec.y[0] if len(spec.y) == 1 else "Value"
    cmap = color_map_for(spec.color)
    color = spec.color if cmap else (None if len(spec.y) == 1 else "Measure")
    axes = {"x": value_col, "y": x} if spec.horizontal else {"x": x, "y": value_col}
    fig = px.bar(long, **axes, color=color, color_discrete_map=cmap or {}, barmode="group",
                 orientation="h" if spec.horizontal else "v")
    if color is None:
        fig.update_traces(marker_color=ACCENT)
    for trace in fig.data:
        column = spec.y[0] if len(spec.y) == 1 else next(c for c in spec.y if label(c) == trace.name)
        category_axis = "y" if spec.horizontal else "x"
        trace.hovertemplate = f"%{{{category_axis}}}<br>{_hover(value_axis, column)}<extra></extra>"
    fig.update_layout(showlegend=len(spec.y) > 1)
    if spec.horizontal:
        fig.update_yaxes(autorange="reversed")
    _axis_style(fig, value_axis, spec.y[0])
    unit_title = {"money": "USD", "percent": "%"}.get(unit_of(spec.y[0]), "Value")
    value_title = label(spec.y[0]) if len(spec.y) == 1 else unit_title
    titles = (value_title, label(x)) if spec.horizontal else (label(x), value_title)
    measures = " and ".join(short_label(y) for y in spec.y)
    return style_figure(fig, f"{measures} by {short_label(x)}", *titles)


def _line_figure(frame: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    """Plotly line chart with markers; one line per colour group or per measure."""
    if spec.color:
        fig = px.line(frame, x=spec.x, y=spec.y[0], color=spec.color, markers=True,
                      color_discrete_map=color_map_for(spec.color) or {})
    else:
        fig = px.line(frame, x=spec.x, y=spec.y, markers=True)
    for trace in fig.data:
        column = spec.y[0] if spec.color or len(spec.y) == 1 else trace.name
        trace.hovertemplate = f"{_hover('y', column)}<extra>{trace.name if len(fig.data) > 1 else ''}</extra>"
        if not spec.color:
            trace.name = label(trace.name)
    if len(fig.data) == 1:
        fig.update_traces(line_color=ACCENT)
    fig.update_layout(showlegend=len(fig.data) > 1)
    _axis_style(fig, "y", spec.y[0])
    y_title = label(spec.y[0]) if len(spec.y) == 1 else "Value"
    title = " and ".join(short_label(y) for y in spec.y)
    return style_figure(fig, f"{title} by {short_label(spec.x)}", label(spec.x), y_title, hovermode="x unified")


def _scatter_figure(frame: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    """Plotly scatter of y vs x, hover named by the label column when there is one."""
    y = spec.y[0]
    fig = px.scatter(frame, x=spec.x, y=y, hover_name=spec.hover)
    name = "%{hovertext}<br>" if spec.hover else ""
    fig.update_traces(marker={"color": ACCENT, "opacity": 0.75, "size": 8},
                      hovertemplate=f"{name}{_hover('x', spec.x)}<br>{_hover('y', y)}<extra></extra>")
    _axis_style(fig, "x", spec.x)
    _axis_style(fig, "y", y)
    return style_figure(fig, f"{short_label(y)} vs {short_label(spec.x)}", label(spec.x), label(y))


BUILDERS = {"bar": _bar_figure, "line": _line_figure, "scatter": _scatter_figure}
