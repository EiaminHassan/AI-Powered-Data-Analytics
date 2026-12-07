"""Tests for src.viz.auto_chart and src.viz.chart_text: chart rules a-f, overrides, figures and texts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from src.viz.auto_chart import (
    TOP_N, ChartSpec, allowed_overrides, build_figure, chart_frame, choose_chart, normalise_result, spec_for, unit_of,
)
from src.viz.chart_text import chart_title, describe_chart, fallback_caption, format_number
from src.viz.theme import REGION_COLORS

REGIONS = pd.DataFrame({"Region": ["North America", "Middle East", "Asia", "Europe"],
                        "Revenue": [981620.66, 972000.10, 950000.00, 938000.00]})


def _monthly() -> pd.DataFrame:
    """Monthly revenue for 2024 with Month as 1-12."""
    return pd.DataFrame({"Month": range(1, 13), "Revenue": np.linspace(1000, 12000, 12)})


def _scatter(rows: int = 200) -> pd.DataFrame:
    """Discount vs margin for `rows` orders."""
    rng = np.random.default_rng(0)
    discount = rng.choice([0.0, 0.1, 0.2, 0.3], rows)
    return pd.DataFrame({"Discount": discount, "Profit_Margin_%": 40 - 80 * discount + rng.normal(0, 5, rows)})


def test_scalar_is_metric() -> None:
    """Rule a: a scalar and a 1x1 frame are metrics."""
    assert choose_chart(42.5).kind == "metric"
    assert choose_chart(pd.DataFrame({"value": [3845611.08]})).kind == "metric"


def test_monthly_revenue_is_line() -> None:
    """Rule b: a Month column + one numeric column is a line chart."""
    spec = choose_chart(_monthly())
    assert (spec.kind, spec.x, spec.y) == ("line", "Month", ["Revenue"])
    assert chart_frame(_monthly(), spec)["Month"].tolist()[:2] == ["Jan", "Feb"]


def test_datetime_and_year_month_are_line() -> None:
    """Rule b: datetime columns and integer Year + Month (merged into Year_Month) are lines."""
    dates = pd.DataFrame({"Order_Date": pd.date_range("2024-01-01", periods=5), "Revenue": range(5)})
    assert choose_chart(dates).kind == "line"
    ym = pd.DataFrame({"Year": [2023, 2023, 2024], "Month": [11, 12, 1], "Revenue": [1.0, 2.0, 3.0]})
    spec = choose_chart(ym)
    assert (spec.kind, spec.x) == ("line", "Year_Month")
    assert chart_frame(ym, spec)["Year_Month"].tolist() == ["2023-11", "2023-12", "2024-01"]


def test_year_by_region_is_line_with_colour() -> None:
    """Rule b: time + one category + one measure draws one line per category."""
    frame = pd.DataFrame({"Year": [2023, 2023, 2024, 2024], "Region": ["Asia", "Europe"] * 2, "Revenue": [1, 2, 3, 4]})
    spec = choose_chart(frame)
    assert (spec.kind, spec.color) == ("line", "Region")


def test_discount_vs_margin_is_scatter() -> None:
    """Rule c: two numeric columns (200 rows) are a scatter."""
    spec = choose_chart(_scatter())
    assert (spec.kind, spec.x, spec.y) == ("scatter", "Discount", ["Profit_Margin_%"])


def test_labelled_pairs_with_many_rows_are_scatter() -> None:
    """Rule c: >= 20 rows of a label + 2 numeric columns are a scatter labelled by the category."""
    frame = pd.DataFrame({"Product_Name": [f"P{i}" for i in range(25)], "Revenue": range(25), "Orders": range(25)})
    spec = choose_chart(frame)
    assert (spec.kind, spec.hover) == ("scatter", "Product_Name")


def test_region_totals_are_bar() -> None:
    """Rule d: one category + one measure is a bar with a reason naming the count."""
    spec = choose_chart(REGIONS)
    assert (spec.kind, spec.x, spec.y, spec.color) == ("bar", "Region", ["Revenue"], "Region")
    assert spec.reason == "Bar: compares 4 regions"
    assert not spec.horizontal


def test_bar_top_15_cap_and_horizontal_labels() -> None:
    """Rule d: more than 15 rows keep the top 15 by value with a note; long labels go horizontal."""
    frame = pd.DataFrame({"Product_Name": [f"Product number {i:02d}" for i in range(70)], "Revenue": range(70)})
    spec = choose_chart(frame)
    assert spec.kind == "bar" and spec.horizontal
    assert spec.note == f"Showing the top {TOP_N} of 70 by Revenue."
    drawn = chart_frame(frame, spec)
    assert len(drawn) == TOP_N and drawn["Revenue"].iloc[0] == 69


def test_grouped_bar_same_unit() -> None:
    """Rule e: one category + 2 money measures is a grouped bar; mixed units fall back to a table."""
    frame = pd.DataFrame({"Category": ["A", "B", "C"], "Revenue": [3.0, 2.0, 1.0], "Profit": [1.0, 0.5, 0.2]})
    assert choose_chart(frame).kind == "bar" and choose_chart(frame).y == ["Revenue", "Profit"]
    mixed = frame.assign(Profit=[10.0, 20.0, 30.0]).rename(columns={"Profit": "Profit_Margin_%"})
    assert choose_chart(mixed).kind == "table"


def test_six_columns_is_table() -> None:
    """Rule f: a 6-column mixed frame is a table."""
    frame = pd.DataFrame({"Order_ID": ["a", "b"], "Region": ["Asia", "Europe"], "Revenue": [1.0, 2.0],
                          "Profit": [0.5, 1.0], "Cost": [0.5, 1.0], "Quantity": [1, 2]})
    assert choose_chart(frame).kind == "table"


def test_series_is_normalised() -> None:
    """A Series becomes index name + value name columns; unnamed ones use Item / Value."""
    named = pd.Series([1.0, 2.0], index=pd.Index(["Asia", "Europe"], name="Region"), name="Revenue")
    assert list(normalise_result(named).columns) == ["Region", "Revenue"]
    unnamed = pd.Series([1.0, 2.0], index=["a", "b"])
    assert list(normalise_result(unnamed).columns) == ["Item", "Value"]
    assert normalise_result(7) == 7
    assert choose_chart(named).kind == "bar"


def test_allowed_overrides_never_line_without_ordered_x() -> None:
    """Line is offered only with a time-like x; table is always offered; the auto kind comes first."""
    assert "line" not in allowed_overrides(REGIONS)
    assert "line" not in allowed_overrides(_scatter())
    assert allowed_overrides(REGIONS)[0] == "bar" and "table" in allowed_overrides(REGIONS)
    assert "line" in allowed_overrides(_monthly()) and "bar" in allowed_overrides(_monthly())
    assert allowed_overrides(5.0) == ["metric", "table"]
    with pytest.raises(ValueError):
        spec_for(REGIONS, "line")


def test_spec_for_override() -> None:
    """A bar override of a monthly line keeps the same x and y."""
    spec = spec_for(_monthly(), "bar")
    assert (spec.kind, spec.x, spec.y) == ("bar", "Month", ["Revenue"])


@pytest.mark.parametrize("result", [REGIONS, _monthly(), _scatter()])
def test_build_figure_has_titles(result: pd.DataFrame) -> None:
    """build_figure returns a Figure with a title and both axis titles."""
    spec = choose_chart(result)
    fig = build_figure(result, spec)
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == chart_title(spec)
    assert fig.layout.xaxis.title.text and fig.layout.yaxis.title.text


def test_build_figure_colours_and_hover() -> None:
    """Region bars use the fixed Region colours and a money hover format."""
    fig = build_figure(REGIONS, choose_chart(REGIONS))
    colours = {trace.name: trace.marker.color for trace in fig.data}
    assert colours["Asia"] == REGION_COLORS["Asia"]
    assert ":,.2f" in fig.data[0].hovertemplate


def test_metric_and_table_have_no_figure() -> None:
    """metric and table specs return None (the UI shows st.metric / st.dataframe)."""
    assert build_figure(5.0, ChartSpec("metric", y=["value"])) is None
    assert build_figure(REGIONS, ChartSpec("table")) is None


def test_describe_and_fallback_caption() -> None:
    """The chart description and the deterministic caption are built from the data."""
    spec = choose_chart(REGIONS)
    assert describe_chart(REGIONS, spec) == "bar chart of Revenue by Region, 4 bars"
    assert fallback_caption(REGIONS, spec) == "North America has the highest Revenue (981,620.66 USD) of 4 regions."
    assert "correlation" in fallback_caption(_scatter(), choose_chart(_scatter()))
    assert "peaks at 12,000.00 USD in Dec" in fallback_caption(_monthly(), choose_chart(_monthly()))


def test_units_and_number_format() -> None:
    """Units come from name tokens ("Discount" is not a count); numbers get the unit."""
    assert [unit_of(c) for c in ("Revenue", "Profit_Margin_%", "Discount", "Orders")] == [
        "money", "percent", "other", "count"]
    assert format_number(1234.5, "Revenue") == "1,234.50 USD"
    assert format_number(12.345, "Profit_Margin_%") == "12.35%"
    assert format_number(1200, "Orders") == "1,200"
