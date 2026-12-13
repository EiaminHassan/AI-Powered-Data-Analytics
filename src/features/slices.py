"""Data slices for D5 comparisons: which rows a slice holds and the KPIs of a slice (pure pandas, no Streamlit).

A SliceSpec is one value of one dimension ("Region: Europe"). Comparisons run on the sidebar-filtered ALL-STATUS
frame with the compared dimension's own sidebar filter ignored (comparison_frame), so "2023 vs 2024" works even
when the sidebar has Year = 2024. kpis() follows the revenue policy: revenue-based KPIs use realised orders
(Delivered + Processing) unless "include cancelled & returned" is on; the return rate always uses all statuses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.config import REALISED_STATUSES
from src.data.query_engine import apply_filters as query_filters
from src.llm.formatting import format_cell

DIMENSIONS: tuple[str, ...] = ("Year", "Year-Quarter", "Region", "Country", "Category", "Sub_Category",
                               "Customer_Segment", "Customer_Gender", "Shipping_Method", "Payment_Method")
PERIOD_DIMENSIONS = frozenset({"Year", "Year-Quarter"})
DIMENSION_LABELS: dict[str, str] = {
    "Year": "Year", "Year-Quarter": "Year-Quarter", "Region": "Region", "Country": "Country",
    "Category": "Category", "Sub_Category": "Sub-category", "Customer_Segment": "Customer segment",
    "Customer_Gender": "Customer gender", "Shipping_Method": "Shipping method", "Payment_Method": "Payment method",
}
# Sidebar filter columns ignored when comparing on a dimension (a nested level is ignored with its parent,
# otherwise "Europe vs North America" would be empty with a European country selected in the sidebar).
IGNORED_FILTERS: dict[str, tuple[str, ...]] = {
    "Year": ("Year",), "Year-Quarter": ("Year",), "Region": ("Region", "Country"),
    "Country": ("Country", "Region"), "Category": ("Category",), "Sub_Category": ("Sub_Category", "Category"),
    "Customer_Segment": ("Customer_Segment",),
}
SMALL_SAMPLE = 30

# KPI key -> (display name, display kind for format_cell, revenue-based: follows the status toggle)
KPI_SPECS: dict[str, tuple[str, str, bool]] = {
    "realised_orders": ("Realised orders", "count", False),
    "revenue": ("Revenue", "money", True),
    "profit": ("Profit", "money", True),
    "margin_pct": ("Margin %", "percent", True),
    "aov": ("Average order value", "money", True),
    "avg_discount_pct": ("Average discount %", "percent", True),
    "return_rate_pct": ("Return rate % (all statuses)", "percent", False),
    "avg_shipping_days": ("Average shipping days", "number", True),
    "unique_customers": ("Unique customers", "count", True),
    "all_orders": ("All orders", "count", False),
}


@dataclass(frozen=True)
class SliceSpec:
    """One side of a comparison: a dimension (one of DIMENSIONS) and one of its values."""

    dimension: str
    value: str

    def __post_init__(self) -> None:
        """Reject unknown dimensions and store the value as text ("2023", "2024-Q1", "Europe")."""
        if self.dimension not in DIMENSIONS:
            raise ValueError(f"Unknown dimension {self.dimension!r}; use one of {DIMENSIONS}.")
        object.__setattr__(self, "value", str(self.value))

    def label(self) -> str:
        """Readable label.

        Returns:
            E.g. "Region: Europe" or "Year: 2023".
        """
        return f"{DIMENSION_LABELS[self.dimension]}: {self.value}"


def dimension_series(df: pd.DataFrame, dimension: str) -> pd.Series:
    """The values of a dimension for every row, as text ("2023", "2023-Q1", "Europe").

    Args:
        df: Orders with the dataset columns.
        dimension: One of DIMENSIONS.

    Returns:
        A string Series aligned with df.
    """
    if dimension == "Year-Quarter":
        return df["Year"].astype(int).astype(str) + "-" + df["Quarter"].astype(str)
    if dimension == "Year":
        return df["Year"].astype(int).astype(str)
    return df[dimension].astype(str)


def dimension_values(df: pd.DataFrame, dimension: str) -> list[str]:
    """Sorted distinct values of a dimension in the data.

    Args:
        df: Orders.
        dimension: One of DIMENSIONS.

    Returns:
        The values as text, sorted (periods chronologically, others alphabetically).
    """
    return sorted(dimension_series(df, dimension).unique().tolist())


def apply_slice(df: pd.DataFrame, spec: SliceSpec) -> pd.DataFrame:
    """Keep the rows of one slice.

    Args:
        df: Orders (usually the comparison frame).
        spec: The slice.

    Returns:
        The matching rows (a new DataFrame).
    """
    return df.loc[dimension_series(df, spec.dimension) == spec.value]


def comparison_frame(data: pd.DataFrame, selections: dict[str, list[Any]], dimension: str) -> pd.DataFrame:
    """The sidebar-filtered ALL-STATUS frame with the compared dimension's own sidebar filter ignored.

    Args:
        data: The cleaned dataset (all rows, all statuses).
        selections: Sidebar selections as column -> values (empty lists mean no filter).
        dimension: The compared dimension.

    Returns:
        The rows to compare (status policy is applied later, in kpis()).
    """
    ignored = IGNORED_FILTERS.get(dimension, ())
    kept = {column: values for column, values in selections.items() if values and column not in ignored}
    return query_filters(data, filters=kept, realised_only=False)


def ignored_filters_note(dimension: str, selections: dict[str, list[Any]]) -> str:
    """The UI sentence that says which sidebar filters the comparison ignores.

    Args:
        dimension: The compared dimension.
        selections: Sidebar selections as column -> values.

    Returns:
        E.g. "Sidebar filters apply, except Region (and Country)." or "Sidebar filters apply."
    """
    ignored = IGNORED_FILTERS.get(dimension, (dimension,))
    names = [DIMENSION_LABELS.get(c, c) for c in ignored]
    active = [DIMENSION_LABELS.get(c, c) for c in ignored if selections.get(c)]
    extra = f" (and {', '.join(names[1:])})" if len(names) > 1 else ""
    note = f"Sidebar filters apply, except {names[0]}{extra}."
    return f"{note} Ignored here: {', '.join(active)}." if active else note


def kpis(slice_df: pd.DataFrame, include_all_statuses: bool = False) -> dict[str, float]:
    """Headline KPIs of one slice of the all-status frame.

    Args:
        slice_df: The slice's rows, ALL order statuses.
        include_all_statuses: When True revenue-based KPIs use all orders; otherwise realised orders only.

    Returns:
        {key: value} for every key of KPI_SPECS. Margin = total profit / total revenue * 100; return rate =
        Returned / all orders * 100; averages are 0.0 when there are no orders.
    """
    realised_mask = slice_df["Order_Status"].isin(REALISED_STATUSES)
    basis = slice_df if include_all_statuses else slice_df.loc[realised_mask]
    n_basis, n_all = len(basis), len(slice_df)
    revenue, profit = float(basis["Revenue"].sum()), float(basis["Profit"].sum())
    returned = int((slice_df["Order_Status"] == "Returned").sum())
    return {
        "realised_orders": int(realised_mask.sum()),
        "revenue": round(revenue, 2),
        "profit": round(profit, 2),
        "margin_pct": profit / revenue * 100 if revenue else 0.0,
        "aov": revenue / n_basis if n_basis else 0.0,
        "avg_discount_pct": float(basis["Discount"].mean()) * 100 if n_basis else 0.0,
        "return_rate_pct": returned / n_all * 100 if n_all else 0.0,
        "avg_shipping_days": float(basis["Shipping_Days"].mean()) if n_basis else 0.0,
        "unique_customers": int(basis["Customer_ID"].nunique()),
        "all_orders": n_all,
    }


def kpi_label(key: str, include_all_statuses: bool) -> str:
    """Display name of a KPI; revenue-based KPIs say which orders they use.

    Args:
        key: A KPI_SPECS key.
        include_all_statuses: The sidebar status toggle.

    Returns:
        E.g. "Revenue (realised)" or "Revenue (all orders)"; other KPIs keep their plain name.
    """
    name, _, revenue_based = KPI_SPECS[key]
    if not revenue_based:
        return name
    return f"{name} ({'all orders' if include_all_statuses else 'realised'})"


def format_kpi(key: str, value: float) -> str:
    """Format one KPI value like the assistant (money 2 dp with separators, % 1 dp, counts with separators).

    Args:
        key: A KPI_SPECS key.
        value: The value.

    Returns:
        Display text such as "1,641,073.51", "27.8%" or "3,201".
    """
    return format_cell(value, KPI_SPECS[key][1])
