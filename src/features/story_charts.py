"""Chart menu for D6 data stories: chart id -> a Plotly figure for the app and a Matplotlib PNG for exports.

Every chart is built from the filtered data by our code (the LLM only picks an id from each section's allowed
list). Dashboard charts are reused where they exist (trend_dual_axis, country_map, scatter_regression); the
others are small aggregated tables drawn with the auto-chart builders, and every static image goes through
src.viz.static_charts.render_static so exports match the rest of the app.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

from src.llm.insight_tables import _discount_table
from src.viz.auto_chart import ChartSpec, build_figure
from src.viz.charts import country_map, scatter_regression, trend_dual_axis
from src.viz.static_charts import render_static, to_png_bytes
from src.viz.stats import margin_pct
from src.viz.theme import empty_figure

# Section key -> allowed chart ids; the first id is the section's default.
SECTION_CHARTS: dict[str, tuple[str, ...]] = {
    "context": ("monthly_trend", "revenue_by_region", "country_map", "revenue_by_category"),
    "key_findings": ("revenue_by_category", "revenue_by_region", "margin_by_category", "monthly_trend"),
    "deeper_analysis": ("discount_vs_margin", "discount_band_loss_rate", "returns_by_category",
                        "shipping_cost_vs_days", "margin_by_category"),
    "recommendations": ("discount_band_loss_rate", "returns_by_category", "margin_by_category",
                        "shipping_cost_vs_days"),
}

Frame = pd.DataFrame
DataBuilder = Callable[[Frame, Frame], tuple[Frame, ChartSpec]]


@dataclass
class StoryChart:
    """One built story chart."""

    chart_id: str
    title: str
    figure: go.Figure
    png: bytes


def _by(df: Frame, column: str) -> Frame:
    """Revenue and Profit per group, largest revenue first."""
    g = df.groupby(column, observed=True)[["Revenue", "Profit"]].sum().reset_index()
    g[column] = g[column].astype(str)
    return g.sort_values("Revenue", ascending=False, ignore_index=True)


def _monthly(df: Frame, _: Frame) -> tuple[Frame, ChartSpec]:
    """Monthly revenue as a line (static stand-in for the dual-axis dashboard chart)."""
    data = df.groupby(df["Order_Date"].dt.strftime("%Y-%m"))["Revenue"].sum().round(2)
    return data.rename_axis("Year_Month").reset_index(), ChartSpec("line", "Year_Month", ["Revenue"])


def _revenue_by(column: str, horizontal: bool = False) -> DataBuilder:
    """Builder of revenue per Region / Category / Country (fixed Region and Category colours)."""
    def build(df: Frame, _: Frame) -> tuple[Frame, ChartSpec]:
        """Revenue per group."""
        data = _by(df, column)[[column, "Revenue"]]
        color = column if column in ("Region", "Category") else None
        return data, ChartSpec("bar", column, ["Revenue"], color=color, horizontal=horizontal)
    return build


def _margin_by_category(df: Frame, _: Frame) -> tuple[Frame, ChartSpec]:
    """Margin % (total profit / total revenue) per Category."""
    g = _by(df, "Category")
    g["Margin_%"] = margin_pct(g["Profit"], g["Revenue"]).round(2)
    data = g[["Category", "Margin_%"]].sort_values("Margin_%", ascending=False, ignore_index=True)
    return data, ChartSpec("bar", "Category", ["Margin_%"], color="Category")


def _discount_scatter(df: Frame, _: Frame) -> tuple[Frame, ChartSpec]:
    """Per-order Discount vs Profit margin % (static stand-in for the regression scatter)."""
    return df[["Discount", "Profit_Margin_%"]].reset_index(drop=True), ChartSpec("scatter", "Discount",
                                                                                  ["Profit_Margin_%"])


def _band_loss(df: Frame, _: Frame) -> tuple[Frame, ChartSpec]:
    """Share of loss-making orders per discount band (bands from insight_tables)."""
    data = _discount_table(df)[["Discount_band", "Loss_rate_%"]]
    return data, ChartSpec("bar", "Discount_band", ["Loss_rate_%"])


def _returns_by_category(_: Frame, all_df: Frame) -> tuple[Frame, ChartSpec]:
    """Return rate % (Returned / all orders) per Category, from the all-status frame."""
    rate = all_df.assign(R=all_df["Order_Status"] == "Returned").groupby("Category", observed=True)["R"].mean()
    data = (rate * 100).round(2).rename("Return_rate_%").rename_axis("Category").reset_index()
    data["Category"] = data["Category"].astype(str)
    data = data.sort_values("Return_rate_%", ascending=False, ignore_index=True)
    return data, ChartSpec("bar", "Category", ["Return_rate_%"], color="Category")


def _shipping(df: Frame, _: Frame) -> tuple[Frame, ChartSpec]:
    """Mean shipping cost per Shipping_Method, labelled with its mean shipping days (fastest first)."""
    g = df.groupby("Shipping_Method", observed=True).agg(Cost=("Shipping_Cost", "mean"), Days=("Shipping_Days", "mean"))
    g = g.sort_values("Days")
    data = pd.DataFrame({"Shipping_Method": [f"{m} ({d:.1f} days)" for m, d in zip(g.index, g["Days"], strict=True)],
                         "Shipping_Cost": g["Cost"].round(2).to_numpy()})
    return data, ChartSpec("bar", "Shipping_Method", ["Shipping_Cost"])


# id -> (title, static data builder, optional dedicated Plotly builder)
CHART_MENU: dict[str, tuple[str, DataBuilder, Callable[[Frame], go.Figure] | None]] = {
    "monthly_trend": ("Monthly revenue", _monthly, trend_dual_axis),
    "revenue_by_region": ("Revenue by region", _revenue_by("Region"), None),
    "revenue_by_category": ("Revenue by category", _revenue_by("Category"), None),
    "margin_by_category": ("Profit margin by category (%)", _margin_by_category, None),
    "discount_vs_margin": ("Discount vs profit margin per order", _discount_scatter, scatter_regression),
    "discount_band_loss_rate": ("Share of loss-making orders by discount band (%)", _band_loss, None),
    "returns_by_category": ("Return rate by category (%, all order statuses)", _returns_by_category, None),
    "shipping_cost_vs_days": ("Mean shipping cost by method (mean days in brackets)", _shipping, None),
    "country_map": ("Revenue by country", _revenue_by("Country", horizontal=True), country_map),
}


def build_story_chart(chart_id: str, df: Frame, all_df: Frame, caption: str | None = None) -> StoryChart:
    """Build one menu chart for the app (Plotly) and for exports (PNG).

    Args:
        chart_id: A CHART_MENU id.
        df: The filtered data (status policy applied).
        all_df: The same filters with all order statuses (for return rates).
        caption: Optional caption printed under the static image.

    Returns:
        The StoryChart.

    Raises:
        KeyError: For an unknown chart id.
    """
    title, data_builder, plotly_builder = CHART_MENU[chart_id]
    if df.empty:
        return StoryChart(chart_id, title, empty_figure(title), to_png_bytes(render_static(pd.DataFrame(),
                                                                                           ChartSpec("table"), title)))
    data, spec = data_builder(df, all_df)
    figure = plotly_builder(df) if plotly_builder else build_figure(data, spec)
    figure.update_layout(title_text=title)
    png = to_png_bytes(render_static(data, spec, title, caption))
    return StoryChart(chart_id, title, figure, png)
