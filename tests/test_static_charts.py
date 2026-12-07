"""Tests for src.viz.static_charts: Matplotlib PNG/SVG exports for every chart kind."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.viz.auto_chart import ChartSpec, choose_chart
from src.viz.static_charts import render_static, to_png_bytes, to_svg_bytes
from src.viz.theme import REGION_COLORS, mpl_color

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
REGIONS = pd.DataFrame({"Region": ["North America", "Asia"], "Revenue": [981620.66, 950000.0]})
RESULTS = {
    "bar": REGIONS,
    "line": pd.DataFrame({"Month": range(1, 13), "Revenue": np.arange(12) * 1000.0}),
    "scatter": pd.DataFrame({"Discount": np.linspace(0, 0.5, 30), "Profit_Margin_%": np.linspace(40, -40, 30)}),
    "table": pd.DataFrame({"Order_ID": [f"o{i}" for i in range(20)], "Region": ["Asia"] * 20,
                           "Revenue": range(20), "Profit": range(20), "Cost": range(20), "Quantity": range(20)}),
    "metric": pd.DataFrame({"value": [3845611.08]}),
}


@pytest.mark.parametrize("kind", list(RESULTS))
def test_every_kind_renders_png(kind: str) -> None:
    """Each kind (bar, line, scatter, table image, metric card) renders to PNG bytes."""
    result = RESULTS[kind]
    spec = choose_chart(result)
    assert spec.kind == kind
    fig = render_static(result, spec, "Title", caption="A caption with −0.83 · €")
    assert isinstance(fig, Figure)
    assert to_png_bytes(fig).startswith(PNG_SIGNATURE)


def test_svg_bytes() -> None:
    """SVG export contains an <svg> element."""
    fig = render_static(REGIONS, choose_chart(REGIONS), "Revenue by Region")
    assert b"<svg" in to_svg_bytes(fig)


def test_figures_closed_after_export() -> None:
    """Exports leave no open pyplot figures behind (no memory leak)."""
    before = set(plt.get_fignums())
    for _ in range(3):
        to_png_bytes(render_static(REGIONS, choose_chart(REGIONS), "t"))
        to_svg_bytes(render_static(REGIONS, ChartSpec("table"), "t"))
    assert set(plt.get_fignums()) == before


def test_theme_colours_and_money_axis() -> None:
    """Region bars use the theme colour for that region and the value axis has thousands separators."""
    fig = render_static(REGIONS, choose_chart(REGIONS), "t")
    ax = fig.axes[0]
    asia = ax.patches[1].get_facecolor()[:3]
    assert np.allclose(asia, mpl_color(REGION_COLORS["Asia"]))
    labels = [ax.yaxis.get_major_formatter()(v, 0) for v in (1_000_000,)]
    assert labels == ["1,000,000"]
    assert fig.dpi == 150


def test_percent_axis_suffix() -> None:
    """A percent measure on the value axis is shown with a % suffix."""
    result = pd.DataFrame({"Category": ["A", "B"], "Profit_Margin_%": [12.0, 30.0]})
    ax = render_static(result, choose_chart(result), "t").axes[0]
    assert ax.yaxis.get_major_formatter()(30, 0) == "30%"
