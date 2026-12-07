"""Static Matplotlib images of auto-chosen charts for PNG/SVG downloads and PDF/Word reports (C4).

Plotly image export needs Chrome on the server, so exports are drawn with Matplotlib (Agg backend). The
same rows (auto_chart.chart_frame), titles, friendly labels and theme colours as the on-screen chart are used.
A "table" spec becomes a table image and a "metric" spec a big-number card, so every report has an image.
Figures are built with the object API (thread-safe, not registered with pyplot) and closed after export.
"""

from __future__ import annotations

import io
import textwrap
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - the backend must be chosen first
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from src.llm.formatting import format_value  # noqa: E402
from src.viz.auto_chart import ChartSpec, chart_frame, normalise_result, scalar_value, unit_of  # noqa: E402
from src.viz.chart_text import format_number  # noqa: E402
from src.viz.theme import (  # noqa: E402
    ACCENT, MUTED_COLOR, QUALITATIVE, TEXT_COLOR, color_map_for, label, mpl_color,
)

DPI = 150
CHART_SIZE = (8.0, 4.5)
TABLE_ROWS = 15
MAX_X_TICKS = 12
CAPTION_WIDTH = 110


def _value_formatter(column: str | None) -> FuncFormatter | None:
    """Tick formatter for a value axis: thousands separators for money/counts, "%" for percentages."""
    unit = unit_of(column)
    if unit == "percent":
        return FuncFormatter(lambda v, _: f"{v:,.0f}%")
    if unit in ("money", "count"):
        return FuncFormatter(lambda v, _: f"{v:,.0f}")
    return None


def _style_axes(ax: Axes, value_axis: str, column: str | None) -> None:
    """Light grid on the value axis, no top/right frame, number formatting on the value axis."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=value_axis, color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    formatter = _value_formatter(column)
    if formatter is not None:
        (ax.xaxis if value_axis == "x" else ax.yaxis).set_major_formatter(formatter)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)


def _bar(ax: Axes, frame: pd.DataFrame, spec: ChartSpec) -> None:
    """Bars (grouped for several measures), horizontal for long labels, fixed Region/Category colours."""
    labels = frame[spec.x].astype(str).tolist()
    positions = range(len(labels))
    width = 0.8 / len(spec.y)
    cmap = color_map_for(spec.color)
    for i, column in enumerate(spec.y):
        if cmap:
            colors: Any = [mpl_color(cmap.get(name, ACCENT)) for name in labels]
        else:
            colors = mpl_color(ACCENT if len(spec.y) == 1 else QUALITATIVE[i % len(QUALITATIVE)])
        offsets = [p - 0.4 + width * (i + 0.5) for p in positions]
        draw = ax.barh if spec.horizontal else ax.bar
        draw(offsets, frame[column], width, color=colors, label=label(column))
    if spec.horizontal:
        ax.set_yticks(list(positions), labels)
        ax.invert_yaxis()
    else:
        ax.set_xticks(list(positions), labels, rotation=45 if len(labels) > 6 else 0,
                      ha="right" if len(labels) > 6 else "center")
    value_axis = "x" if spec.horizontal else "y"
    _style_axes(ax, value_axis, spec.y[0])
    value_title = label(spec.y[0]) if len(spec.y) == 1 else "Value"
    ax.set_xlabel(value_title if spec.horizontal else label(spec.x))
    ax.set_ylabel(label(spec.x) if spec.horizontal else value_title)
    if len(spec.y) > 1:
        ax.legend(frameon=False, fontsize=8)


def _line(ax: Axes, frame: pd.DataFrame, spec: ChartSpec) -> None:
    """One line per colour group or per measure, with markers."""
    if spec.color:
        cmap = color_map_for(spec.color) or {}
        for i, (name, group) in enumerate(frame.groupby(spec.color, observed=True, sort=False)):
            color = cmap.get(str(name), QUALITATIVE[i % len(QUALITATIVE)])
            ax.plot(group[spec.x], group[spec.y[0]], marker="o", markersize=3, color=mpl_color(color), label=str(name))
    else:
        for i, column in enumerate(spec.y):
            ax.plot(frame[spec.x], frame[column], marker="o", markersize=3,
                    color=mpl_color(QUALITATIVE[i % len(QUALITATIVE)]), label=label(column))
    if spec.color or len(spec.y) > 1:
        ax.legend(frameon=False, fontsize=8)
    if frame[spec.x].nunique() > MAX_X_TICKS:
        ax.xaxis.set_major_locator(MaxNLocator(MAX_X_TICKS))
        ax.tick_params(axis="x", labelrotation=45)
    _style_axes(ax, "y", spec.y[0])
    ax.set_xlabel(label(spec.x))
    ax.set_ylabel(label(spec.y[0]) if len(spec.y) == 1 else "Value")


def _scatter(ax: Axes, frame: pd.DataFrame, spec: ChartSpec) -> None:
    """Scatter of y against x in the accent colour."""
    y = spec.y[0]
    ax.scatter(frame[spec.x], frame[y], s=14, alpha=0.7, color=mpl_color(ACCENT), edgecolors="none")
    _style_axes(ax, "y", y)
    formatter = _value_formatter(spec.x)
    if formatter is not None:
        ax.xaxis.set_major_formatter(formatter)
    ax.set_xlabel(label(spec.x))
    ax.set_ylabel(label(y))


def _table(fig: Figure, result: Any) -> None:
    """The first TABLE_ROWS rows as a Matplotlib table with a coloured header row."""
    data = normalise_result(result)
    data = data if isinstance(data, pd.DataFrame) else pd.DataFrame({"Value": [data]})
    shown = data.head(TABLE_ROWS)
    fig.set_size_inches(CHART_SIZE[0], 0.9 + 0.28 * (len(shown) + 1))
    ax = fig.add_subplot()
    ax.axis("off")
    cells = [[format_value(v) for v in row] for row in shown.itertuples(index=False)]
    cells = cells or [["(no rows)"] * shown.shape[1]]
    cut = len(data) > TABLE_ROWS
    table = ax.table(cellText=cells, colLabels=[label(str(c)) for c in shown.columns], cellLoc="left",
                     bbox=[0, 0.1 if cut else 0, 1, 0.9 if cut else 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        if row == 0:
            cell.set_facecolor(mpl_color(QUALITATIVE[0]))
            cell.set_text_props(weight="bold", color=TEXT_COLOR)
    if cut:
        ax.text(0, 0, f"Showing {TABLE_ROWS} of {len(data):,} rows", transform=ax.transAxes, fontsize=7,
                color=MUTED_COLOR)


def _metric(fig: Figure, result: Any, spec: ChartSpec) -> None:
    """A big-number card: the value large, its friendly name underneath."""
    fig.set_size_inches(6.0, 2.6)
    ax = fig.add_subplot()
    ax.axis("off")
    column = spec.y[0] if spec.y and spec.y[0] != "value" else None
    ax.text(0.5, 0.55, format_number(scalar_value(normalise_result(result)), column), ha="center", va="center",
            fontsize=30, fontweight="bold", color=mpl_color(QUALITATIVE[4]), transform=ax.transAxes)
    if column:
        ax.text(0.5, 0.2, label(column), ha="center", va="center", fontsize=12, color=MUTED_COLOR,
                transform=ax.transAxes)


def render_static(result: Any, spec: ChartSpec, title: str, caption: str | None = None) -> Figure:
    """Draw a spec as a Matplotlib figure (150 dpi, tight layout) for exports.

    Args:
        result: DataFrame, Series or scalar (the pipeline result).
        spec: bar, line, scatter, table or metric spec (auto or user override).
        title: Title above the chart.
        caption: Optional one-sentence caption printed in italics under the chart.

    Returns:
        The Figure; pass it to to_png_bytes or to_svg_bytes, which close it.
    """
    fig = Figure(figsize=CHART_SIZE, dpi=DPI)
    if spec.kind in ("bar", "line", "scatter"):
        ax = fig.add_subplot()
        drawer = {"bar": _bar, "line": _line, "scatter": _scatter}[spec.kind]
        drawer(ax, chart_frame(result, spec), spec)
        for axis_label in (ax.xaxis.label, ax.yaxis.label):
            axis_label.set_color(TEXT_COLOR)
            axis_label.set_fontsize(9)
    elif spec.kind == "metric":
        _metric(fig, result, spec)
    else:
        _table(fig, result)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT_COLOR)
    bottom = 0.0
    if caption:
        text = textwrap.fill(caption, CAPTION_WIDTH)
        fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=8, style="italic", color=MUTED_COLOR)
        bottom = 0.05 + 0.03 * text.count("\n")
    fig.tight_layout(rect=(0, bottom, 1, 0.97))
    return fig


def _save(fig: Figure, fmt: str) -> bytes:
    """Save the figure to bytes in the given format and close it."""
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format=fmt, dpi=DPI, bbox_inches="tight", facecolor="white",
                    metadata={"Date": None} if fmt == "svg" else None)
    finally:
        plt.close(fig)
    return buffer.getvalue()


def to_png_bytes(fig: Figure) -> bytes:
    """Encode a figure as PNG and close it.

    Args:
        fig: Figure from render_static.

    Returns:
        PNG bytes (150 dpi).
    """
    return _save(fig, "png")


def to_svg_bytes(fig: Figure) -> bytes:
    """Encode a figure as SVG and close it.

    Args:
        fig: Figure from render_static.

    Returns:
        SVG bytes (UTF-8 XML).
    """
    return _save(fig, "svg")
