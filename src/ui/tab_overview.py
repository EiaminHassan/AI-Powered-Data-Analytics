"""Overview tab: KPI row for the filtered data, the data quality card, the monthly trend and the country map."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.filters import FilterState, describe_filters, show_empty_state
from src.ui.quality_card import render_quality_card
from src.ui.state import get_quality_card
from src.viz.charts import MAP_METRICS, country_map, trend_dual_axis
from src.viz.stats import margin_pct


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Headline numbers for the KPI row.

    Args:
        df: Filtered rows.

    Returns:
        Dict with orders, revenue, profit, margin_pct, avg_order_value and customers (zeros when empty).
    """
    orders = len(df)
    revenue, profit = float(df["Revenue"].sum()), float(df["Profit"].sum())
    return {
        "orders": orders,
        "revenue": revenue,
        "profit": profit,
        "margin_pct": margin_pct(profit, revenue),
        "avg_order_value": revenue / orders if orders else 0.0,
        "customers": int(df["Customer_ID"].nunique()),
    }


def _render_kpis(df: pd.DataFrame, state: FilterState) -> None:
    """Draw the six KPI metrics, labelled "realised" or "all orders".

    Args:
        df: Filtered rows.
        state: Active filters (for the label and caption).

    Returns:
        None.
    """
    k = compute_kpis(df)
    scope = "all orders" if state.include_all_statuses else "realised"
    cols = st.columns(6)
    cols[0].metric(f"Orders ({scope})", f"{k['orders']:,}")
    cols[1].metric(f"Revenue ({scope})", f"{k['revenue']:,.2f}")
    cols[2].metric(f"Profit ({scope})", f"{k['profit']:,.2f}")
    cols[3].metric("Profit margin", f"{k['margin_pct']:.2f}%", help="Total Profit / total Revenue")
    cols[4].metric("Avg order value", f"{k['avg_order_value']:,.2f}")
    cols[5].metric("Customers", f"{k['customers']:,}")
    st.caption(f"Filters: {describe_filters(state)}. Profit = Revenue - Cost (shipping not included).")


def render_overview_tab(df: pd.DataFrame, state: FilterState) -> None:
    """Draw the Overview tab.

    Args:
        df: Rows after the global filters.
        state: Active filters.

    Returns:
        None.
    """
    if show_empty_state(df):
        return
    _render_kpis(df, state)
    render_quality_card(get_quality_card())
    st.plotly_chart(trend_dual_axis(df), width="stretch")
    metric = st.radio("Map metric", MAP_METRICS, horizontal=True, key="overview_map_metric")
    st.plotly_chart(country_map(df, metric), width="stretch")
