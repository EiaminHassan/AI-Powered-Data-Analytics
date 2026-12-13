"""Explore tab: correlation heatmap, distributions, sunburst, scatter with regression, drill-down and animation."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from src.viz.charts import (
    NUMERIC_COLUMNS, SUNBURST_PATHS, animated_region_bar, correlation_heatmap, default_log_scale, distribution,
    drilldown_bar, scatter_regression, sunburst,
)
from src.ui.filters import show_empty_state
from src.viz.distribution import can_use_log

SPLIT_COLUMNS: tuple[str, ...] = ("Region", "Category", "Customer_Segment", "Order_Status", "Shipping_Method")
NO_SPLIT = "(none)"


def _split_choice(label: str, key: str, default: str = NO_SPLIT) -> str | None:
    """Selectbox of split columns with a "(none)" option.

    Args:
        label: Widget label.
        key: Session key.
        default: Initially selected option.

    Returns:
        The chosen column, or None for "(none)".
    """
    options = [NO_SPLIT, *SPLIT_COLUMNS]
    choice = st.selectbox(label, options, index=options.index(default), key=key)
    return None if choice == NO_SPLIT else choice


def _safe_select(container: DeltaGenerator, label: str, options: list[str], key: str) -> str:
    """Selectbox whose stored value is reset to the first option when filters removed it.

    Args:
        container: Streamlit container (e.g. a column) to draw in.
        label: Widget label.
        options: Allowed values; the first is the default.
        key: Session key.

    Returns:
        The selected option.
    """
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    return container.selectbox(label, options, key=key)


def _distribution_section(df: pd.DataFrame) -> None:
    """Controls and chart for the distribution plot.

    Args:
        df: Filtered rows.

    Returns:
        None.
    """
    c1, c2, c3, c4 = st.columns(4)
    column = c1.selectbox("Column", NUMERIC_COLUMNS, index=NUMERIC_COLUMNS.index("Revenue"), key="dist_column")
    with c2:
        by = _split_choice("Split by", "dist_by", "Region")
    kind = c3.radio("Chart", ("box", "histogram"), index=0, horizontal=True, key="dist_kind")
    if kind == "box":
        # One key per column, so each measure starts at its own default (log for skewed money measures).
        # Streamlit drops the state of an undrawn widget, so changing column resets the toggle to that default.
        log = c4.checkbox("Log scale", value=default_log_scale(column, kind), key=f"dist_log_box_{column}",
                          disabled=not can_use_log(df, column),
                          help="Log y-axis; not available when the column has values <= 0 (e.g. Profit).")
        fig = distribution(df, column, by, kind, log_y=log)
    else:
        log = c4.checkbox("Log scale", key="dist_log",
                          help="Log x-axis; rows with values <= 0 are left out and counted in the note.")
        fig = distribution(df, column, by, kind, log_x=log)
    st.plotly_chart(fig, width="stretch")


def _scatter_section(df: pd.DataFrame) -> None:
    """Controls and chart for the scatter with regression line.

    Args:
        df: Filtered rows.

    Returns:
        None.
    """
    c1, c2 = st.columns(2)
    x = c1.selectbox("X axis", NUMERIC_COLUMNS, index=NUMERIC_COLUMNS.index("Discount"), key="scatter_x")
    y = c2.selectbox("Y axis", NUMERIC_COLUMNS, index=NUMERIC_COLUMNS.index("Profit_Margin_%"), key="scatter_y")
    st.plotly_chart(scatter_regression(df, x, y), width="stretch")
    st.caption("Line and 95% band are fitted on all filtered orders; at most 2,000 points are drawn.")


def _drilldown_section(df: pd.DataFrame) -> None:
    """Category -> Sub_Category -> Product drill-down controls and bar chart.

    Args:
        df: Filtered rows.

    Returns:
        None.
    """
    c1, c2, c3, c4 = st.columns(4)
    categories = sorted(df["Category"].astype("str").unique())
    category = _safe_select(c1, "Category", ["(all)", *categories], "drill_category")
    level, parent = "Category", None
    if category != "(all)":
        level, parent = "Sub_Category", category
        subs = sorted(df.loc[df["Category"] == category, "Sub_Category"].astype("str").unique())
        sub = _safe_select(c2, "Sub-category", ["(all)", *subs], "drill_sub")
        if sub != "(all)":
            level, parent = "Product_Name", sub
    with c3:
        split = _split_choice("Split bars by", "drill_split", "Region")
    mode = c4.radio("Bars", ("group", "stack"), horizontal=True, key="drill_mode")
    st.plotly_chart(drilldown_bar(df, level, parent, split, mode), width="stretch")


def render_explore_tab(df: pd.DataFrame) -> None:
    """Draw the Explore tab (charts c-h of the chart suite).

    Args:
        df: Rows after the global filters.

    Returns:
        None.
    """
    if show_empty_state(df):
        return
    st.plotly_chart(correlation_heatmap(df), width="stretch")
    st.divider()
    _distribution_section(df)
    st.divider()
    labels = [" > ".join(p) for p in SUNBURST_PATHS]
    choice = st.radio("Sunburst hierarchy", labels, horizontal=True, key="sunburst_path")
    st.plotly_chart(sunburst(df, SUNBURST_PATHS[labels.index(choice)]), width="stretch")
    st.divider()
    _scatter_section(df)
    st.divider()
    _drilldown_section(df)
    st.divider()
    st.plotly_chart(animated_region_bar(df), width="stretch")
