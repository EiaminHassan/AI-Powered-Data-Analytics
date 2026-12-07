"""Dashboard chart functions: each takes a (filtered) DataFrame and returns a styled Plotly Figure.

Pure functions: no Streamlit calls. An empty DataFrame gives a placeholder figure with a
"No data for these filters" message instead of an error. The distribution chart (d) lives in
distribution and charts f-h in charts_extra; both are re-exported here so callers import every chart from one place.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.viz.charts_extra import animated_region_bar, drilldown_bar, scatter_regression
from src.viz.distribution import NUMERIC_COLUMNS, default_log_scale, distribution
from src.viz.geo import to_iso3
from src.viz.stats import margin_pct
from src.viz.theme import (
    ACCENT, DIVERGING, MONEY_FMT, PCT_FMT, QUALITATIVE, SECONDARY, SEQUENTIAL, color_map_for, empty_figure,
    label, short_label, style_figure,
)

__all__ = [
    "CORRELATION_COLUMNS", "NUMERIC_COLUMNS", "SUNBURST_PATHS", "animated_region_bar", "correlation_heatmap",
    "country_map", "default_log_scale", "distribution", "drilldown_bar", "low_order_note", "scatter_regression",
    "sunburst", "trend_dual_axis",
]

CORRELATION_COLUMNS: tuple[str, ...] = NUMERIC_COLUMNS
SUNBURST_PATHS: tuple[tuple[str, ...], ...] = (
    ("Region", "Country"),
    ("Category", "Sub_Category", "Product_Name"),
)
MAP_METRICS: tuple[str, ...] = ("Revenue", "Profit", "Orders")
LOW_ORDER_THRESHOLD: int = 30  # months with fewer realised/filtered orders than this have noisy margins


def _country_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue, profit, order count and margin per country, with ISO-3 codes.

    Args:
        df: Filtered rows (not empty).

    Returns:
        One row per country present in df.
    """
    out = df.groupby("Country", observed=True).agg(
        Revenue=("Revenue", "sum"), Profit=("Profit", "sum"), Orders=("Order_ID", "count")
    ).reset_index()
    out["Country"] = out["Country"].astype("str")
    out["Margin_%"] = margin_pct(out["Profit"], out["Revenue"])
    out["ISO3"] = to_iso3(out["Country"])
    return out


def low_order_note(orders: pd.Series, threshold: int = LOW_ORDER_THRESHOLD) -> str | None:
    """Warning text for months with too few orders for a stable margin, computed from the data.

    Args:
        orders: Order count per month, indexed by month start (Timestamp).
        threshold: Months with fewer orders than this are called noisy.

    Returns:
        E.g. "Months with fewer than 30 orders have noisy margins (e.g. Dec 2024: 9 orders)", naming the
        most recent such month (the edge of the chart, where a dip looks most alarming); None when no
        month is below the threshold.
    """
    low = orders[orders < threshold].sort_index()
    if low.empty:
        return None
    month, count = low.index[-1], int(low.iloc[-1])
    return (f"Months with fewer than {threshold} orders have noisy margins "
            f"(e.g. {month:%b %Y}: {count:,} {'order' if count == 1 else 'orders'})")


def trend_dual_axis(df: pd.DataFrame) -> go.Figure:
    """Monthly Revenue (bars, left axis) and margin % = total Profit / total Revenue (line, right axis).

    The hover shows each month's order count, and a note under the chart flags months with fewer
    than LOW_ORDER_THRESHOLD orders, whose margins are noisy.

    Args:
        df: Filtered rows with Order_Date, Order_ID, Revenue and Profit.

    Returns:
        A Figure with a secondary y-axis; layout.meta["low_order_months"] counts the flagged months.
    """
    title = "Monthly revenue and profit margin"
    if df.empty:
        return empty_figure(title)
    month = df["Order_Date"].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby(month).agg(Revenue=("Revenue", "sum"), Profit=("Profit", "sum"),
                                    Orders=("Order_ID", "count")).sort_index()
    monthly["Margin_%"] = margin_pct(monthly["Profit"], monthly["Revenue"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    revenue, margin = label("Revenue"), label("Margin_%")
    orders = monthly["Orders"].to_numpy()
    fig.add_trace(go.Bar(x=monthly.index, y=monthly["Revenue"], name=revenue, marker_color=ACCENT,
                         customdata=orders,
                         hovertemplate=f"{revenue}: %{{y{MONEY_FMT}}}<br>Orders: %{{customdata:,}}<extra></extra>"),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=monthly.index, y=monthly["Margin_%"], name=margin, mode="lines+markers",
                             line={"color": SECONDARY, "width": 2},
                             hovertemplate=f"{margin}: %{{y{PCT_FMT}}}%<extra></extra>"), secondary_y=True)
    style_figure(fig, title, label("Month"), revenue, hovermode="x unified")
    fig.update_yaxes(tickformat=",.0f", secondary_y=False)
    fig.update_yaxes(title_text=margin, secondary_y=True, showgrid=False, rangemode="tozero", dtick=10,
                     ticksuffix="%", tickformat=".0f")
    half_month = pd.Timedelta(days=15)  # bars are centred on the 1st, so pad half a month on each side
    fig.update_xaxes(hoverformat="%b %Y", range=[monthly.index.min() - half_month, monthly.index.max() + half_month])
    note = low_order_note(monthly["Orders"])
    fig.update_layout(meta={"low_order_months": int((monthly["Orders"] < LOW_ORDER_THRESHOLD).sum())})
    if note:
        fig.add_annotation(text=note, x=1.0, y=-0.2, xref="paper", yref="paper", xanchor="right", showarrow=False,
                           font={"size": 11, "color": "#6B7280"})
        fig.update_layout(margin={"b": 85})
    return fig


def country_map(df: pd.DataFrame, metric: str = "Revenue") -> go.Figure:
    """Choropleth of a metric by country, with a bubble layer so small countries stay visible.

    Args:
        df: Filtered rows.
        metric: "Revenue", "Profit" or "Orders".

    Returns:
        A Figure with a choropleth trace and a scatter_geo bubble trace.

    Raises:
        ValueError: If metric is not supported.
    """
    if metric not in MAP_METRICS:
        raise ValueError(f"metric must be one of {MAP_METRICS}, got {metric!r}")
    title = f"{short_label(metric)} by country"
    if df.empty:
        return empty_figure(title)
    data = _country_summary(df)
    hover = {"ISO3": False, "Revenue": MONEY_FMT, "Profit": MONEY_FMT, "Orders": True, "Margin_%": PCT_FMT}
    labels = {name: label(name) for name in ("Revenue", "Profit", "Orders", "Margin_%", "Country")}
    fig = px.choropleth(data, locations="ISO3", color=metric, hover_name="Country", hover_data=hover,
                        labels=labels, color_continuous_scale=SEQUENTIAL)
    bubbles = px.scatter_geo(data.assign(Size=data[metric].clip(lower=0)), locations="ISO3", size="Size",
                             hover_name="Country", hover_data={**hover, "Size": False}, labels=labels, size_max=28)
    bubbles.update_traces(marker={"color": SECONDARY, "opacity": 0.6, "line": {"width": 0.5, "color": "white"}},
                          name="Bubble size = " + label(metric), showlegend=True)
    fig.add_traces(list(bubbles.data))
    fig.update_geos(projection_type="natural earth", showcountries=True, countrycolor="#D1D5DB",
                    showframe=False, showcoastlines=False)
    fig.update_layout(coloraxis_colorbar={"title": label(metric)})
    style_figure(fig, title)
    fig.add_annotation(text="Bubbles mark every country, so small ones (Singapore, Kuwait) stay visible.",
                       x=0, y=-0.05, xref="paper", yref="paper", showarrow=False, font={"size": 11})
    return fig


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Pearson correlations of the numeric measures, diverging scale centred on 0.

    Args:
        df: Filtered rows.

    Returns:
        A heatmap Figure with correlations printed in the cells (2 dp).
    """
    title = "Correlation between numeric measures (Pearson r)"
    if len(df) < 2:
        return empty_figure(title)
    corr = df[list(CORRELATION_COLUMNS)].corr(method="pearson").round(2)
    corr = corr.rename(index=label, columns=label)
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=DIVERGING,
                    color_continuous_midpoint=0, aspect="auto")
    fig.update_traces(hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>")
    fig.update_layout(coloraxis_colorbar={"title": "r"})
    return style_figure(fig, title, "Measure", "Measure")


def sunburst(df: pd.DataFrame, path: list[str] | tuple[str, ...]) -> go.Figure:
    """Revenue hierarchy as a sunburst, coloured by profit margin %.

    Args:
        df: Filtered rows.
        path: ["Region", "Country"] or ["Category", "Sub_Category", "Product_Name"].

    Returns:
        A sunburst Figure (segment size = Revenue, colour = margin %).

    Raises:
        ValueError: If path is not one of SUNBURST_PATHS.
    """
    path = tuple(path)
    if path not in SUNBURST_PATHS:
        raise ValueError(f"path must be one of {SUNBURST_PATHS}, got {list(path)}")
    title = "Revenue by " + " > ".join(label(p) for p in path) + " (colour = profit margin %)"
    if df.empty:
        return empty_figure(title)
    data = df.groupby(list(path), observed=True)[["Revenue", "Profit"]].sum().reset_index()
    data = data[data["Revenue"] > 0]
    if data.empty:
        return empty_figure(title)
    for name in path:
        data[name] = data[name].astype("str")
    data["Margin_%"] = margin_pct(data["Profit"], data["Revenue"])
    fig = px.sunburst(data, path=list(path), values="Revenue", color="Margin_%",
                      color_continuous_scale=SEQUENTIAL, branchvalues="total")
    fig.update_traces(hovertemplate=f"<b>%{{label}}</b><br>{label('Revenue')}: %{{value:,.2f}}<br>"
                                    f"{label('Margin_%')}: %{{color:.1f}}%<extra></extra>")
    fig.update_layout(coloraxis_colorbar={"title": label("Margin_%")})
    return style_figure(fig, title)
