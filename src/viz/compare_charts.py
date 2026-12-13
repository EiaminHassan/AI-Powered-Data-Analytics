"""Side-by-side charts for D5 comparisons, in Plotly (app) and Matplotlib (PDF/Word/PNG exports).

Four charts: money KPIs (revenue, profit, AOV; one panel each so the scales do not mix), percentage KPIs (margin,
discount, return rate), revenue-mix shares and the monthly revenue trend overlay. Slice A is always palette[0]
and slice B palette[1], in every chart and in the static versions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import plotly.graph_objects as go
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from plotly.subplots import make_subplots

from src.viz.static_charts import CHART_SIZE, DPI, to_png_bytes
from src.viz.theme import MONEY_FMT, MUTED_COLOR, QUALITATIVE, TEXT_COLOR, label, mpl_color, style_figure

if TYPE_CHECKING:
    from src.features.comparison import ComparisonResult

COLOR_A: str = QUALITATIVE[0]
COLOR_B: str = QUALITATIVE[1]
MONEY_KPIS: tuple[str, ...] = ("revenue", "profit", "aov")
PCT_KPIS: tuple[str, ...] = ("margin_pct", "avg_discount_pct", "return_rate_pct")
CHART_IDS: tuple[str, ...] = ("kpi_money", "kpi_pct", "mix", "trend")


def _kpi_rows(result: ComparisonResult, keys: tuple[str, ...]) -> tuple[list[str], list[float], list[float]]:
    """KPI labels and the A and B values for the given KPI keys."""
    table = result.kpi_table.set_index("Key").loc[list(keys)]
    return table["KPI"].tolist(), table["A"].astype(float).tolist(), table["B"].astype(float).tolist()


def chart_title(result: ComparisonResult, chart_id: str) -> str:
    """Title of a comparison chart.

    Args:
        result: The comparison.
        chart_id: One of CHART_IDS.

    Returns:
        E.g. "Revenue share by Category: 2023 vs 2024".
    """
    pair = f"{result.a.value} vs {result.b.value}"
    return {"kpi_money": f"Revenue, profit and average order value: {pair}",
            "kpi_pct": f"Margin, discount and return rate (%): {pair}",
            "mix": f"Revenue share by {label(result.mix_dimension)}: {pair}",
            "trend": f"Monthly revenue by {result.trend_axis.lower()}: {pair}"}[chart_id]


def _bars(fig: go.Figure, x: list[str], ya: list[float], yb: list[float], names: tuple[str, str], fmt: str,
          suffix: str = "", show_legend: bool = True, **where: int) -> None:
    """Add the A and B bar traces (fixed colours) to a figure or subplot."""
    for values, name, color in ((ya, names[0], COLOR_A), (yb, names[1], COLOR_B)):
        fig.add_trace(go.Bar(x=x, y=values, name=name, marker_color=color, legendgroup=name, showlegend=show_legend,
                             hovertemplate=f"{name}<br>%{{x}}: %{{y{fmt}}}{suffix}<extra></extra>"), **where)


def kpi_money_figure(result: ComparisonResult) -> go.Figure:
    """Revenue, profit and AOV of A and B, one panel per KPI (each with its own scale).

    Args:
        result: A successful comparison.

    Returns:
        A Plotly figure with three grouped-bar panels.
    """
    names, ya, yb = _kpi_rows(result, MONEY_KPIS)
    fig = make_subplots(rows=1, cols=3, subplot_titles=names)
    for i, name in enumerate(names):
        _bars(fig, [name], [ya[i]], [yb[i]], (result.a.value, result.b.value), MONEY_FMT, show_legend=i == 0,
              row=1, col=i + 1)
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(tickformat=",.0f")
    style_figure(fig, chart_title(result, "kpi_money"), y_title="USD")
    return fig.update_layout(barmode="group")


def kpi_pct_figure(result: ComparisonResult) -> go.Figure:
    """Margin %, average discount % and return rate % of A and B on one percent axis.

    Args:
        result: A successful comparison.

    Returns:
        A grouped-bar Plotly figure.
    """
    names, ya, yb = _kpi_rows(result, PCT_KPIS)
    fig = go.Figure()
    _bars(fig, names, ya, yb, (result.a.value, result.b.value), ":.1f", "%")
    fig.update_yaxes(ticksuffix="%")
    style_figure(fig, chart_title(result, "kpi_pct"), "KPI", "Percent")
    return fig.update_layout(barmode="group")


def mix_figure(result: ComparisonResult) -> go.Figure:
    """Revenue share % per group, A vs B.

    Args:
        result: A successful comparison.

    Returns:
        A grouped-bar Plotly figure.
    """
    table = result.mix_table
    fig = go.Figure()
    _bars(fig, table[result.mix_dimension].tolist(), table["A_share_%"].tolist(), table["B_share_%"].tolist(),
          (result.a.value, result.b.value), ":.1f", "%")
    fig.update_yaxes(ticksuffix="%")
    style_figure(fig, chart_title(result, "mix"), label(result.mix_dimension), "Revenue share (%)")
    return fig.update_layout(barmode="group")


def trend_figure(result: ComparisonResult) -> go.Figure:
    """Monthly revenue of A and B as two lines (periods aligned by month of year or quarter).

    Args:
        result: A successful comparison.

    Returns:
        A two-line Plotly figure.
    """
    trend = result.trend
    fig = go.Figure()
    for column, name, color in (("A", result.a.value, COLOR_A), ("B", result.b.value, COLOR_B)):
        fig.add_trace(go.Scatter(x=trend["Period"].astype(str), y=trend[column], name=name, mode="lines+markers",
                                 line={"color": color, "width": 2},
                                 hovertemplate=f"{name}: %{{y{MONEY_FMT}}}<extra></extra>"))
    fig.update_yaxes(tickformat=",.0f")
    return style_figure(fig, chart_title(result, "trend"), result.trend_axis, label("Revenue"), hovermode="x unified")


FIGURES = {"kpi_money": kpi_money_figure, "kpi_pct": kpi_pct_figure, "mix": mix_figure, "trend": trend_figure}


# ---------------------------------------------------------------- static (Matplotlib) versions


def _style(ax: Axes, y_fmt: str) -> None:
    """Light grid, no top/right frame, thousands or % tick labels."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}%" if y_fmt == "pct" else f"{v:,.0f}"))
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)


def _static_bars(ax: Axes, x: list[str], ya: list[float], yb: list[float], names: tuple[str, str]) -> None:
    """Grouped A/B bars with the fixed colours."""
    positions = range(len(x))
    ax.bar([p - 0.2 for p in positions], ya, 0.4, color=mpl_color(COLOR_A), label=names[0])
    ax.bar([p + 0.2 for p in positions], yb, 0.4, color=mpl_color(COLOR_B), label=names[1])
    ax.set_xticks(list(positions), x, rotation=30 if len(x) > 4 else 0, ha="right" if len(x) > 4 else "center")


def static_chart_png(result: ComparisonResult, chart_id: str) -> bytes:
    """A comparison chart as a PNG for PDF/Word reports (same data, titles and colours as on screen).

    Args:
        result: A successful comparison.
        chart_id: One of CHART_IDS.

    Returns:
        PNG bytes (150 dpi).
    """
    names = (result.a.value, result.b.value)
    fig = Figure(figsize=CHART_SIZE, dpi=DPI)
    if chart_id == "kpi_money":
        labels, ya, yb = _kpi_rows(result, MONEY_KPIS)
        for i, kpi in enumerate(labels):
            ax = fig.add_subplot(1, 3, i + 1)
            _static_bars(ax, [""], [ya[i]], [yb[i]], names)
            ax.set_title(kpi, fontsize=8, color=TEXT_COLOR)
            _style(ax, "money")
        fig.axes[0].legend(frameon=False, fontsize=8)
    elif chart_id == "trend":
        ax = fig.add_subplot()
        trend = result.trend
        for column, name, color in (("A", names[0], COLOR_A), ("B", names[1], COLOR_B)):
            ax.plot(trend["Period"].astype(str), trend[column], marker="o", markersize=3, color=mpl_color(color),
                    label=name)
        if len(trend) > 12:
            ax.set_xticks(range(0, len(trend), max(1, len(trend) // 12)))
            ax.tick_params(axis="x", labelrotation=45)
        _style(ax, "money")
        ax.set_xlabel(result.trend_axis, fontsize=9)
        ax.set_ylabel(label("Revenue"), fontsize=9)
        ax.legend(frameon=False, fontsize=8)
    else:
        ax = fig.add_subplot()
        if chart_id == "kpi_pct":
            labels, ya, yb = _kpi_rows(result, PCT_KPIS)
        else:
            table = result.mix_table
            labels = table[result.mix_dimension].tolist()
            ya, yb = table["A_share_%"].tolist(), table["B_share_%"].tolist()
        _static_bars(ax, labels, ya, yb, names)
        _style(ax, "pct")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(chart_title(result, chart_id), x=0.01, ha="left", fontsize=11, fontweight="bold", color=TEXT_COLOR)
    fig.text(0.99, 0.01, f"A = {names[0]}, B = {names[1]}", ha="right", fontsize=7, color=MUTED_COLOR)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    return to_png_bytes(fig)
