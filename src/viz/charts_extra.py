"""Analytical dashboard charts: scatter with regression, drill-down bars and an animated region race.

Pure functions (no Streamlit). Re-exported by src.viz.charts; an empty DataFrame gives a
placeholder figure instead of an error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.viz.stats import fit_ols
from src.viz.theme import (
    ACCENT, MONEY_FMT, QUALITATIVE, SECONDARY, color_map_for, empty_figure, label, short_label, style_figure,
)

DRILL_LEVELS: tuple[str, ...] = ("Category", "Sub_Category", "Product_Name")
BAR_MODES: tuple[str, ...] = ("group", "stack")
TOP_PRODUCTS: int = 15
SCATTER_SEED: int = 42
BAND_POINTS: int = 100
PERCENT_COLUMNS: tuple[str, ...] = ("Discount",)  # stored as fractions 0-0.5, shown as percentages
PERCENT_POINT_COLUMNS: tuple[str, ...] = ("Profit_Margin_%",)  # already in percent points; shown with a "%" suffix


def _hover_value(axis: str, column: str) -> str:
    """Hover placeholder for one scatter axis: percent for fractions, "%" suffix for percent points.

    Args:
        axis: "x" or "y".
        column: Column name on that axis.

    Returns:
        A Plotly hovertemplate fragment such as "%{x:.0%}", "%{y:,.2f}%" or "%{y:,.2f}".
    """
    if column in PERCENT_COLUMNS:
        return f"%{{{axis}:.0%}}"
    return f"%{{{axis}:,.2f}}" + ("%" if column in PERCENT_POINT_COLUMNS else "")


def _check_numeric(df: pd.DataFrame, *columns: str) -> None:
    """Raise ValueError unless every column exists and is numeric (not boolean).

    Args:
        df: The DataFrame.
        columns: Column names to check.

    Returns:
        None.
    """
    for name in columns:
        if name not in df.columns or not pd.api.types.is_numeric_dtype(df[name]) or df[name].dtype == bool:
            raise ValueError(f"{name!r} is not a numeric column")


def scatter_regression(df: pd.DataFrame, x: str = "Discount", y: str = "Profit_Margin_%",
                       sample: int = 2000) -> go.Figure:
    """Scatter of y against x with an OLS line and its 95% confidence band.

    The line and band are fitted on ALL filtered rows; only the plotted points are sampled
    (random_state=42) when there are more than `sample` rows.

    Args:
        df: Filtered rows.
        x: Numeric predictor column.
        y: Numeric response column.
        sample: Maximum number of points drawn.

    Returns:
        A Figure with points, the fitted line and the band; the OLS equation, r and n (2 dp) are in
        the legend, which sits below the plot. A Discount axis is formatted as a percentage.
    """
    _check_numeric(df, x, y)
    x_name, y_name = label(x), label(y)
    title = f"{short_label(y)} vs {short_label(x).lower()}"
    if df.empty:
        return empty_figure(title)
    points = df.sample(n=sample, random_state=SCATTER_SEED) if len(df) > sample else df
    hover = f"{x_name}: {_hover_value('x', x)}<br>{y_name}: {_hover_value('y', y)}<extra></extra>"
    fig = go.Figure(go.Scatter(
        x=points[x], y=points[y], mode="markers", name=f"Orders (showing {len(points):,} of {len(df):,})",
        marker={"color": ACCENT, "opacity": 0.35, "size": 6}, hovertemplate=hover,
    ))
    fit = fit_ols(df[x], df[y])
    if fit is None:
        style_figure(fig, title + " (not enough variation for a regression line)", x_name, y_name)
        return _scatter_axes(fig, x, y)
    grid = np.linspace(float(df[x].min()), float(df[x].max()), BAND_POINTS)
    lower, upper = fit.band(grid)
    fig.add_trace(go.Scatter(x=np.concatenate([grid, grid[::-1]]), y=np.concatenate([upper, lower[::-1]]),
                             fill="toself", fillcolor="rgba(136, 34, 85, 0.18)", line={"width": 0},
                             name="95% confidence band", hoverinfo="skip"))
    sign = "-" if fit.slope < 0 else "+"
    equation = (f"OLS: y = {fit.intercept:,.2f} {sign} {abs(fit.slope):,.2f}·x · r = {fit.r:.2f} · "
                f"n = {fit.n:,}")
    fig.add_trace(go.Scatter(x=grid, y=fit.predict(grid), mode="lines", name=equation,
                             line={"color": SECONDARY, "width": 3},
                             hovertemplate=f"{x_name}: {_hover_value('x', x)}<br>fitted {y_name}: "
                                           f"{_hover_value('y', y)}<extra></extra>"))
    fig.update_layout(meta={"slope": fit.slope, "intercept": fit.intercept, "r": fit.r, "n": fit.n})
    style_figure(fig, f"{title} (r = {fit.r:.2f}, n = {fit.n:,})", x_name, y_name)
    fig.update_layout(legend={"orientation": "h", "y": -0.18, "yanchor": "top", "x": 0.0, "xanchor": "left"},
                      margin={"b": 110})
    return _scatter_axes(fig, x, y)


def _scatter_axes(fig: go.Figure, x: str, y: str) -> go.Figure:
    """Format scatter axes as percentages: fractions (Discount) via tickformat, percent points via a "%" suffix.

    Args:
        fig: The scatter figure.
        x: X column.
        y: Y column.

    Returns:
        The same figure.
    """
    if x in PERCENT_COLUMNS:
        fig.update_xaxes(tickformat=".0%")
    if y in PERCENT_COLUMNS:
        fig.update_yaxes(tickformat=".0%")
    if x in PERCENT_POINT_COLUMNS:
        fig.update_xaxes(ticksuffix="%")
    if y in PERCENT_POINT_COLUMNS:
        fig.update_yaxes(ticksuffix="%")
    return fig


def _drill_rows(df: pd.DataFrame, level: str, parent: str | None) -> pd.DataFrame:
    """Select the rows shown at one drill-down level.

    Args:
        df: Filtered rows.
        level: Column whose values become bars.
        parent: Value of the level above (None at the top level).

    Returns:
        The rows under the parent; at product level only the top 15 products by revenue.
    """
    index = DRILL_LEVELS.index(level)
    if index == 0:
        return df
    if parent is None:
        raise ValueError(f"parent is required for level {level!r}")
    rows = df[df[DRILL_LEVELS[index - 1]].astype("str") == parent]
    if level == "Product_Name":
        totals = rows.groupby("Product_Name", observed=True)["Revenue"].sum()
        top = totals.sort_values(ascending=False).head(TOP_PRODUCTS).index
        rows = rows[rows["Product_Name"].isin(top)]
    return rows


def drilldown_bar(df: pd.DataFrame, level: str = "Category", parent: str | None = None,
                  split: str | None = "Region", mode: str = "group") -> go.Figure:
    """Revenue bars at one level of Category > Sub_Category > Product_Name, split by another column.

    Args:
        df: Filtered rows.
        level: "Category" (all categories), "Sub_Category" (those of `parent` category) or
            "Product_Name" (top 15 products of `parent` sub-category).
        parent: Category or Sub_Category value to drill into; None at the Category level.
        split: Category column used for the bar colours (e.g. "Region"), or None.
        mode: "group" (side by side) or "stack".

    Returns:
        A bar Figure, bars sorted by total revenue.

    Raises:
        ValueError: On an unknown level, mode or split column, or a missing parent.
    """
    if level not in DRILL_LEVELS:
        raise ValueError(f"level must be one of {DRILL_LEVELS}, got {level!r}")
    if mode not in BAR_MODES:
        raise ValueError(f"mode must be one of {BAR_MODES}, got {mode!r}")
    if split is not None and split not in df.columns:
        raise ValueError(f"Unknown split column: {split!r}")
    nice = label(level)
    title = (f"Revenue by {nice.lower()}" + (f" in {parent}" if parent else "")
             + (f", split by {label(split).lower()}" if split else ""))
    rows = _drill_rows(df, level, parent)
    if rows.empty:
        return empty_figure(title)
    keys = [level] + ([split] if split else [])
    data = rows.groupby(keys, observed=True)["Revenue"].sum().reset_index()
    for name in keys:
        data[name] = data[name].astype("str")
    order = data.groupby(level)["Revenue"].sum().sort_values(ascending=False).index.tolist()
    orders = {level: order, **({split: sorted(data[split].unique())} if split else {})}
    fig = px.bar(data, x=level, y="Revenue", color=split, barmode=mode, category_orders=orders,
                 color_discrete_map=color_map_for(split), color_discrete_sequence=QUALITATIVE,
                 hover_data={"Revenue": MONEY_FMT}, labels={name: label(name) for name in [*keys, "Revenue"]})
    if level == "Product_Name":
        fig.update_xaxes(tickangle=-35)
    return style_figure(fig, title, nice, label("Revenue"))


def animated_region_bar(df: pd.DataFrame) -> go.Figure:
    """Revenue by Region for each Year-Quarter, animated from the first to the last quarter.

    Every frame has every Region (missing combinations count as 0) and the y-range is fixed,
    so bar heights are comparable across frames.

    Args:
        df: Filtered rows with Year, Quarter, Region and Revenue.

    Returns:
        A bar Figure with one animation frame per Year-Quarter present (16 for the full data).
    """
    title = "Revenue by region, quarter by quarter (press play)"
    if df.empty:
        return empty_figure(title)
    period = df["Year"].astype("str") + "-" + df["Quarter"].astype("str")
    data = pd.DataFrame({"Year_Quarter": period, "Region": df["Region"].astype("str"), "Revenue": df["Revenue"]})
    totals = data.groupby(["Year_Quarter", "Region"])["Revenue"].sum()
    periods, regions = sorted(data["Year_Quarter"].unique()), sorted(data["Region"].unique())
    full = pd.MultiIndex.from_product([periods, regions], names=["Year_Quarter", "Region"])
    data = totals.reindex(full, fill_value=0.0).reset_index()
    y_max = float(data["Revenue"].max()) * 1.1 or 1.0
    fig = px.bar(data, x="Region", y="Revenue", color="Region", animation_frame="Year_Quarter",
                 animation_group="Region", range_y=[0, y_max],
                 category_orders={"Year_Quarter": periods, "Region": regions},
                 color_discrete_map=color_map_for("Region"), hover_data={"Revenue": MONEY_FMT},
                 labels={name: label(name) for name in ("Region", "Revenue", "Year_Quarter")})
    style_figure(fig, title, label("Region"), label("Revenue"))
    fig.update_layout(showlegend=False)
    return fig
