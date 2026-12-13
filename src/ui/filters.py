"""Global sidebar filters shared by the Overview and Explore tabs.

FilterState holds the selections; apply_filters and describe_filters are pure pandas / text
functions (testable without Streamlit). An empty selection list means "all values".
Widget values live in st.session_state, so they persist across tabs and reruns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import streamlit as st

from src.data.query_engine import apply_filters as query_filters

KEY_PREFIX = "filter_"
LIST_FIELDS: dict[str, str] = {  # FilterState field -> dataset column
    "years": "Year",
    "regions": "Region",
    "countries": "Country",
    "categories": "Category",
    "segments": "Customer_Segment",
}
LABELS: dict[str, tuple[str, str]] = {  # field -> (singular, plural) label used in describe_filters
    "regions": ("Region", "Regions"),
    "countries": ("Country", "Countries"),
    "categories": ("Category", "Categories"),
    "segments": ("Segment", "Segments"),
}
STATUS_KEY = KEY_PREFIX + "include_all_statuses"


@dataclass
class FilterState:
    """Selected global filters; an empty list means no filter on that column."""

    years: list[int] = field(default_factory=list)
    regions: list[str] = field(default_factory=list)
    countries: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    segments: list[str] = field(default_factory=list)
    include_all_statuses: bool = False


def apply_filters(df: pd.DataFrame, state: FilterState) -> pd.DataFrame:
    """Keep the rows matching the selections; without include_all_statuses keep only realised orders.

    Args:
        df: Cleaned dataset (with Order_Status).
        state: The selections.

    Returns:
        The filtered rows (a new DataFrame; df is not modified).
    """
    selections = {column: getattr(state, name) for name, column in LIST_FIELDS.items() if getattr(state, name)}
    return query_filters(df, filters=selections, realised_only=not state.include_all_statuses)


def _years_text(years: list[int]) -> str:
    """Format years as a range when consecutive ("2023-2024"), otherwise as a list.

    Args:
        years: Selected years (non-empty).

    Returns:
        Short text such as "2023", "2022-2024" or "2021, 2023".
    """
    ordered = sorted(int(y) for y in years)
    if len(ordered) > 1 and ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"{ordered[0]}-{ordered[-1]}"
    return ", ".join(str(y) for y in ordered)


def describe_filters(state: FilterState) -> str:
    """Describe the active filters in one short line.

    Args:
        state: The selections.

    Returns:
        Text such as "Years: 2023-2024 · Region: Europe · realised orders" or "All data · all orders".
    """
    parts: list[str] = []
    if state.years:
        parts.append(f"{'Year' if len(state.years) == 1 else 'Years'}: {_years_text(state.years)}")
    for name, (one, many) in LABELS.items():
        values = getattr(state, name)
        if values:
            parts.append(f"{one if len(values) == 1 else many}: {', '.join(str(v) for v in values)}")
    parts = parts or ["All data"]
    parts.append("all orders" if state.include_all_statuses else "realised orders")
    return " · ".join(parts)


def _options(df: pd.DataFrame, column: str) -> list:
    """Sorted distinct values of a column (ints for Year, strings otherwise).

    Args:
        df: The dataset.
        column: Column name.

    Returns:
        The sorted options.
    """
    values = df[column].dropna().unique()
    return sorted(int(v) for v in values) if column == "Year" else sorted(str(v) for v in values)


def reset_filters() -> None:
    """Reset every filter widget to its default: all values selected, realised orders only.

    Used as the on_click callback of the "Reset filters" button, so it runs before the widgets are
    drawn on the next rerun and the new values show up straight away.

    Args:
        None.

    Returns:
        None. Writes the default values into st.session_state.
    """
    for name in LIST_FIELDS:
        st.session_state[KEY_PREFIX + name] = []
    st.session_state[STATUS_KEY] = False


def _multiselect(label: str, name: str, options: list) -> list:
    """Render one multiselect bound to session_state, dropping stale selections first.

    Args:
        label: Widget label.
        name: FilterState field name (also the session key suffix).
        options: Allowed values.

    Returns:
        The selected values (empty = all).
    """
    key = KEY_PREFIX + name
    current = st.session_state.get(key, [])
    st.session_state[key] = [v for v in current if v in options]
    return st.multiselect(label, options, key=key, placeholder=f"All {label.lower()}")


def render_sidebar_filters(df: pd.DataFrame) -> FilterState:
    """Draw the global filters in the sidebar and return the current selections.

    Country options are limited to the selected regions. Call inside `with st.sidebar:`.

    Args:
        df: Cleaned dataset used for the option lists.

    Returns:
        The FilterState for this rerun.
    """
    st.header("Filters")
    years = _multiselect("Years", "years", _options(df, "Year"))
    regions = _multiselect("Regions", "regions", _options(df, "Region"))
    in_regions = df[df["Region"].isin(regions)] if regions else df
    countries = _multiselect("Countries", "countries", _options(in_regions, "Country"))
    categories = _multiselect("Categories", "categories", _options(df, "Category"))
    segments = _multiselect("Customer segments", "segments", _options(df, "Customer_Segment"))
    st.session_state.setdefault(STATUS_KEY, False)
    include_all = st.toggle("Include cancelled & returned orders", key=STATUS_KEY,
                            help="Off: only Delivered and Processing orders (realised revenue policy).")
    st.button("Reset filters", on_click=reset_filters, width="stretch")
    return FilterState(years, regions, countries, categories, segments, include_all)


EMPTY_STATE_MESSAGE = ("No orders match the current filters. Widen the sidebar filters (for example add a year, "
                       "remove a country, or include cancelled & returned orders) or press Reset filters.")


def show_empty_state(df: pd.DataFrame) -> bool:
    """Show the friendly empty-state message when the filtered data has no rows.

    Args:
        df: The filtered rows.

    Returns:
        True when the message was shown (the caller then draws nothing else).
    """
    if not df.empty:
        return False
    st.info(EMPTY_STATE_MESSAGE, icon=":material/filter_alt_off:")
    return True


def render_filter_summary(shown: int, total: int, state: FilterState) -> None:
    """Show the row count and the active-filter description in the sidebar.

    Args:
        shown: Rows after filtering.
        total: Rows in the full dataset.
        state: The selections.

    Returns:
        None.
    """
    st.markdown(f"**Showing {shown:,} of {total:,} orders**")
    st.caption(describe_filters(state))
