"""Tests for src.viz.charts: every chart returns a styled Figure and survives an empty DataFrame."""

from __future__ import annotations

from collections.abc import Callable

import plotly.graph_objects as go
import pytest

from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.viz import charts
from src.viz.stats import fit_ols, margin_pct
from src.viz.theme import CATEGORY_COLORS, EMPTY_MESSAGE, LABELS, REGION_COLORS, label


@pytest.fixture(scope="module")
def df():
    """The full cleaned dataset (10,000 rows)."""
    clean, _ = clean_dataset(load_dataset())
    return clean


CHARTS: dict[str, Callable] = {
    "trend": charts.trend_dual_axis,
    "map": charts.country_map,
    "heatmap": charts.correlation_heatmap,
    "box": lambda d: charts.distribution(d, "Revenue", "Region", "box"),
    "histogram": lambda d: charts.distribution(d, "Profit", None, "histogram"),
    "sunburst_geo": lambda d: charts.sunburst(d, ["Region", "Country"]),
    "sunburst_product": lambda d: charts.sunburst(d, ["Category", "Sub_Category", "Product_Name"]),
    "scatter": charts.scatter_regression,
    "drill_category": charts.drilldown_bar,
    "drill_sub": lambda d: charts.drilldown_bar(d, "Sub_Category", "Electronics", mode="stack"),
    "drill_product": lambda d: charts.drilldown_bar(d, "Product_Name", "Laptops", split=None),
    "animated": charts.animated_region_bar,
}
HAS_AXES = {"trend", "heatmap", "box", "histogram", "scatter", "drill_category", "drill_sub", "drill_product",
            "animated"}


@pytest.mark.parametrize("name", sorted(CHARTS))
def test_chart_has_title_traces_and_axes(df, name: str) -> None:
    """Each chart has a non-empty title, at least one trace and axis titles where it has axes."""
    fig = CHARTS[name](df)
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text
    assert len(fig.data) >= 1
    if name in HAS_AXES:
        assert fig.layout.xaxis.title.text
        assert fig.layout.yaxis.title.text


@pytest.mark.parametrize("name", sorted(CHARTS))
def test_chart_handles_empty_dataframe(df, name: str) -> None:
    """An empty DataFrame gives a titled figure with the 'No data' annotation, not an error."""
    fig = CHARTS[name](df.iloc[0:0])
    assert fig.layout.title.text
    assert fig.layout.annotations[0].text == EMPTY_MESSAGE


def test_scatter_regression_full_data(df) -> None:
    """Discount vs margin on all rows: negative slope, r about -0.83, n = 10,000, line and band drawn."""
    fig = charts.scatter_regression(df)
    meta = fig.layout.meta
    assert meta["slope"] < 0
    assert -0.85 < meta["r"] < -0.81
    assert meta["n"] == 10_000
    assert len(fig.data) == 3
    assert "r = -0.83" in fig.layout.title.text


def test_scatter_points_are_sampled(df) -> None:
    """At most `sample` points are drawn while the fit still uses every row."""
    fig = charts.scatter_regression(df, sample=500)
    assert len(fig.data[0].x) == 500
    assert fig.layout.meta["n"] == 10_000


def test_trend_has_secondary_axis(df) -> None:
    """The dual-axis chart puts the margin line on a second y-axis."""
    fig = charts.trend_dual_axis(df)
    assert fig.layout.yaxis2.overlaying == "y"
    assert fig.data[1].yaxis == "y2"
    assert fig.layout.yaxis2.title.text == "Profit margin (%)"
    assert len(fig.data[0].x) == 48  # 4 years x 12 months


def test_animated_chart_has_16_ordered_frames(df) -> None:
    """The animation has one frame per quarter, 2021-Q1 to 2024-Q4, and a fixed y-range."""
    fig = charts.animated_region_bar(df)
    names = [f.name for f in fig.frames]
    assert len(names) == 16
    assert names[0] == "2021-Q1" and names[-1] == "2024-Q4"
    assert names == sorted(names)
    assert fig.layout.yaxis.range is not None


def test_map_has_choropleth_and_bubbles(df) -> None:
    """The map has a choropleth for all 18 countries plus a bubble layer."""
    fig = charts.country_map(df, "Profit")
    assert {t.type for t in fig.data} == {"choropleth", "scattergeo"}
    assert len(fig.data[0].locations) == 18


def test_heatmap_values_range(df) -> None:
    """The heatmap is 9 x 9, diverging, centred on 0 with a -1..1 range."""
    fig = charts.correlation_heatmap(df)
    assert len(fig.data[0].z) == 9
    assert fig.layout.coloraxis.cmin == -1 and fig.layout.coloraxis.cmax == 1
    assert fig.layout.coloraxis.cmid == 0


def test_drilldown_products_top_15(df) -> None:
    """Product level shows at most 15 products of the chosen sub-category."""
    fig = charts.drilldown_bar(df, "Product_Name", "Laptops", split=None)
    assert len(fig.data[0].x) <= 15


def test_region_colours_are_fixed(df) -> None:
    """Region bars use the theme's fixed Region colours."""
    fig = charts.drilldown_bar(df, split="Region")
    for trace in fig.data:
        assert trace.marker.color == REGION_COLORS[trace.name]
    assert len(set(CATEGORY_COLORS.values()) | set(REGION_COLORS.values())) == 9


@pytest.mark.parametrize("call", [
    lambda d: charts.distribution(d, "Region"),
    lambda d: charts.distribution(d, "Revenue", kind="violin"),
    lambda d: charts.sunburst(d, ["Country", "Region"]),
    lambda d: charts.drilldown_bar(d, "Sub_Category"),
    lambda d: charts.drilldown_bar(d, mode="overlay"),
    lambda d: charts.country_map(d, "Cost"),
    lambda d: charts.scatter_regression(d, "Region", "Profit"),
])
def test_invalid_arguments_raise(df, call: Callable) -> None:
    """Unsupported columns, kinds, paths, levels, modes and metrics raise ValueError."""
    with pytest.raises(ValueError):
        call(df)


def test_fit_ols_needs_variation(df) -> None:
    """fit_ols returns None for fewer than 3 rows or a constant x."""
    assert fit_ols(df["Discount"].head(2), df["Profit"].head(2)) is None
    assert fit_ols(df["Discount"] * 0, df["Profit"]) is None


def test_margin_pct_handles_zero_revenue() -> None:
    """Margin is 0 when revenue is 0, otherwise profit / revenue * 100."""
    assert margin_pct(10.0, 0.0) == 0.0
    assert margin_pct(25.0, 100.0) == 25.0


@pytest.mark.parametrize(("column", "expected"), [
    ("Profit_Margin_%", "Profit margin (%)"),
    ("Unit_Price", "Unit price (USD)"),
    ("Shipping_Days", "Shipping days"),
    ("Shipping_Cost", "Shipping cost (USD)"),
    ("Customer_Segment", "Customer segment"),
    ("Sub_Category", "Sub-category"),
    ("Product_Name", "Product"),
    ("Order_Status", "Order status"),
    ("Revenue", "Revenue (USD)"),
    ("Profit", "Profit (USD)"),
    ("Discount", "Discount"),
])
def test_label_returns_friendly_names(column: str, expected: str) -> None:
    """label() maps raw CSV headers to friendly display names."""
    assert label(column) == expected


def test_label_covers_chart_columns_and_falls_back() -> None:
    """Every numeric chart column has a label; unknown names lose their underscores; None gives ''."""
    assert set(charts.NUMERIC_COLUMNS) <= set(LABELS)
    assert label("Some_New_Column") == "Some New Column"
    assert label(None) == ""


def test_heatmap_uses_friendly_tick_labels(df) -> None:
    """Heatmap rows and columns show friendly names, not raw headers."""
    fig = charts.correlation_heatmap(df)
    assert "Profit margin (%)" in list(fig.data[0].x)
    assert "Profit_Margin_%" not in list(fig.data[0].y)


def test_distribution_defaults_to_box(df) -> None:
    """The default distribution kind is a box plot with friendly axis titles and no legend title."""
    fig = charts.distribution(df, "Revenue", "Region")
    assert fig.data[0].type == "box"
    assert fig.layout.yaxis.title.text == "Revenue (USD) (log scale)"
    assert not fig.layout.legend.title.text


@pytest.mark.parametrize("column", ["Revenue", "Cost", "Shipping_Cost", "Unit_Price"])
def test_box_money_measures_default_to_log(df, column: str) -> None:
    """Box plots of right-skewed money measures start on a log y-axis with a caption saying why."""
    assert charts.default_log_scale(column, "box")
    fig = charts.distribution(df, column, "Region")
    assert fig.layout.yaxis.type == "log"
    assert fig.layout.meta["log_y"] is True
    notes = [a.text for a in fig.layout.annotations]
    assert f"Log scale: {label(column).removesuffix(' (USD)').lower()} is right-skewed" in notes


def test_box_log_caption_for_revenue(df) -> None:
    """The Revenue caption reads exactly as specified."""
    fig = charts.distribution(df, "Revenue", "Region")
    assert "Log scale: revenue is right-skewed" in [a.text for a in fig.layout.annotations]


def test_box_log_can_be_switched_off(df) -> None:
    """log_y=False keeps a linear axis and no caption (the Explore toggle)."""
    fig = charts.distribution(df, "Revenue", "Region", log_y=False)
    assert fig.layout.yaxis.type != "log"
    assert fig.layout.meta["log_y"] is False
    assert not fig.layout.annotations


def test_box_profit_stays_linear(df) -> None:
    """Profit has negative values: no log default, and forcing log_y still gives a linear axis."""
    assert not charts.default_log_scale("Profit", "box")
    assert (df["Profit"] < 0).any()
    for log_y in (None, True):
        fig = charts.distribution(df, "Profit", "Region", log_y=log_y)
        assert fig.layout.yaxis.type != "log"
        assert fig.layout.meta["log_y"] is False


def test_histogram_has_no_log_default() -> None:
    """Histograms keep a linear axis unless the user asks for log."""
    assert not charts.default_log_scale("Revenue", "histogram")


@pytest.mark.parametrize("name", ["box", "histogram", "drill_category", "drill_sub", "trend", "scatter"])
def test_legends_have_no_title(df, name: str) -> None:
    """No chart shows a legend title (it collided with the chart title above a horizontal legend)."""
    assert not CHARTS[name](df).layout.legend.title.text


def test_histogram_clipping_note(df) -> None:
    """The histogram is cut at the 99th percentile and says how many rows lie beyond."""
    fig = charts.distribution(df, "Revenue", "Region", "histogram")
    cut = df["Revenue"].quantile(0.99)
    beyond = int((df["Revenue"] > cut).sum())
    notes = [a.text for a in fig.layout.annotations]
    assert f"x-axis cut at the 99th percentile ({beyond:,} rows beyond)" in notes
    assert fig.layout.barmode == "overlay"
    assert all(t.marker.opacity == 0.55 and t.nbinsx == 50 for t in fig.data)
    assert max(max(t.x) for t in fig.data) <= cut
    assert fig.layout.xaxis.title.text == "Revenue (USD)"


def test_trend_hover_shows_order_count(df) -> None:
    """Each monthly bar carries that month's order count in customdata and in the hover text."""
    fig = charts.trend_dual_axis(df)
    bars = fig.data[0]
    expected = df.groupby(df["Order_Date"].dt.to_period("M"))["Order_ID"].count()
    assert list(bars.customdata) == expected.tolist()
    assert "Orders: %{customdata:,}" in bars.hovertemplate


def test_trend_low_order_note_from_data(df) -> None:
    """Realised orders: the note names the latest month under 30 orders, with its count from the data."""
    realised = df[df["Order_Status"].isin(["Delivered", "Processing"])]
    counts = realised.groupby(realised["Order_Date"].dt.to_period("M"))["Order_ID"].count()
    low = counts[counts < 30]
    month, count = low.index[-1], int(low.iloc[-1])
    expected = f"Months with fewer than 30 orders have noisy margins (e.g. {month:%b %Y}: {count} orders)"
    fig = charts.trend_dual_axis(realised)
    assert expected in [a.text for a in fig.layout.annotations]
    assert expected.endswith("(e.g. Dec 2024: 9 orders)")  # the case the owner reported
    assert fig.layout.meta["low_order_months"] == len(low)


def test_low_order_note_none_and_singular() -> None:
    """No note when every month has enough orders; "1 order" is singular."""
    import pandas as pd

    months = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"])
    assert charts.low_order_note(pd.Series([30, 45, 60], index=months)) is None
    note = charts.low_order_note(pd.Series([1, 45, 60], index=months))
    assert note == "Months with fewer than 30 orders have noisy margins (e.g. Jan 2024: 1 order)"


def test_histogram_log_scale(df) -> None:
    """log_x gives a log x-axis and leaves out rows <= 0, noting how many."""
    fig = charts.distribution(df, "Profit", None, "histogram", log_x=True)
    assert fig.layout.xaxis.type == "log"
    assert len(fig.data[0].y) == 50
    note = fig.layout.annotations[0].text
    assert "99th percentile" in note and "rows <= 0 not shown on the log scale" in note


def test_dual_axis_formats(df) -> None:
    """Margin axis: % suffix, from zero, steps of 10; revenue axis has separators; x-range spans the data."""
    fig = charts.trend_dual_axis(df)
    assert fig.layout.yaxis2.ticksuffix == "%"
    assert fig.layout.yaxis2.rangemode == "tozero"
    assert fig.layout.yaxis2.dtick == 10
    assert fig.layout.yaxis2.tickformat == ".0f"
    assert fig.layout.yaxis.tickformat == ",.0f"
    first, last = fig.layout.xaxis.range
    assert str(first) < "2021-01-01" < "2024-12-01" < str(last) < "2025-01-01"


def test_scatter_legend_below_and_discount_percent(df) -> None:
    """Scatter legend is horizontal below the plot, Discount axis is a percentage, equation is 2 dp."""
    fig = charts.scatter_regression(df)
    assert fig.layout.legend.orientation == "h" and fig.layout.legend.y < 0
    assert fig.layout.xaxis.tickformat == ".0%"
    assert fig.layout.xaxis.title.text == "Discount"
    assert fig.layout.yaxis.title.text == "Profit margin (%)"
    equation = fig.data[2].name
    assert equation.startswith("OLS: y = ") and "r = -0.83" in equation and "n = 10,000" in equation
    intercept = f"{fig.layout.meta['intercept']:,.2f}"
    assert intercept in equation


def test_scatter_margin_axis_has_percent_suffix(df) -> None:
    """Profit margin (already in percent points) gets a "%" tick suffix and hover suffix; Discount does not."""
    fig = charts.scatter_regression(df, "Discount", "Profit_Margin_%")
    assert fig.layout.yaxis.ticksuffix == "%"
    assert not fig.layout.xaxis.ticksuffix
    assert fig.data[0].hovertemplate.endswith("%{y:,.2f}%<extra></extra>")
    swapped = charts.scatter_regression(df, "Profit_Margin_%", "Revenue")
    assert swapped.layout.xaxis.ticksuffix == "%" and not swapped.layout.yaxis.ticksuffix
