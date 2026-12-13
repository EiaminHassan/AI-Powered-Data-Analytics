"""Inspect the raw dataset and write verified facts to docs/data_facts.md.

Run from the project root: python -m scripts.inspect_dataset
The output is overwritten on each run and depends only on the data (no run date),
so reruns are byte-identical.
"""

from __future__ import annotations

import pandas as pd

from scripts.dataset_checks import (  # noqa: F401 - re-exported for callers of this script
    MONTH_NAMES, TOLERANCE, calendar_mismatches, counts, fmt_int, fmt_num, formula_violations, hierarchy, md_table,
    month_season, season_summary,
)
from src.config import DOCS_DIR
from src.data.loader import load_dataset

OUTPUT_PATH = DOCS_DIR / "data_facts.md"
VALUE_COUNT_COLUMNS = ("Customer_Gender", "Customer_Segment", "Shipping_Method", "Payment_Method", "Order_Status")


def _section_overview(df: pd.DataFrame) -> str:
    """Section a-b: shape, headers, dtypes, nulls and duplicates."""
    rows = [(i + 1, f"`{c}`", str(df[c].dtype), fmt_int(df[c].isna().sum())) for i, c in enumerate(df.columns)]
    dup_rows = int(df.duplicated().sum())
    dup_ids = int(df["Order_ID"].duplicated().sum())
    return (
        f"## 1. Shape, columns and dtypes\n\nRows: **{len(df):,}**; columns: **{df.shape[1]}**.\n\n"
        + md_table(("#", "Column", "dtype after load", "Nulls"), rows)
        + f"\n\n## 2. Nulls and duplicates\n\n- Total null cells: {fmt_int(df.isna().sum().sum())}\n"
        f"- Duplicate full rows: {fmt_int(dup_rows)}\n- Duplicate Order_IDs: {fmt_int(dup_ids)}\n"
    )


def _section_time(df: pd.DataFrame) -> str:
    """Section c: date range and orders per year."""
    years = df["Year"].value_counts().sort_index()
    return (
        f"## 3. Time range\n\n- Order_Date min: {df['Order_Date'].min():%Y-%m-%d}\n"
        f"- Order_Date max: {df['Order_Date'].max():%Y-%m-%d}\n\n"
        + md_table(("Year", "Orders"), ((int(y), fmt_int(n)) for y, n in years.items()))
        + "\n"
    )


def _section_customers(df: pd.DataFrame) -> str:
    """Section d: unique customers and orders per customer."""
    per_customer = df.groupby("Customer_ID").size()
    return (
        f"## 4. Customers\n\n- Unique Customer_IDs: {df['Customer_ID'].nunique():,}\n"
        f"- Orders per customer: min {int(per_customer.min())}, median {per_customer.median():g}, "
        f"max {int(per_customer.max())}\n"
    )


def _section_geography(df: pd.DataFrame) -> str:
    """Section e: Region -> Countries."""
    rows = [
        (region, len(children), ", ".join(f"{c} ({fmt_int(n)})" for c, n in children))
        for region, children in hierarchy(df, "Region", "Country")
    ]
    return (
        "## 5. Regions and countries\n\n"
        + md_table(("Region", "Countries", "Country (orders)"), rows)
        + f"\n\nTotal unique countries: **{df['Country'].nunique()}**\n"
    )


def _section_products(df: pd.DataFrame) -> str:
    """Section f: Category -> Sub_Categories and product counts."""
    products = df.groupby("Category", observed=True)["Product_Name"].nunique()
    rows = [
        (cat, len(subs), int(products[cat]), ", ".join(s for s, _ in subs))
        for cat, subs in hierarchy(df, "Category", "Sub_Category")
    ]
    return (
        "## 6. Categories, sub-categories and products\n\n"
        + md_table(("Category", "Sub-categories", "Products", "Sub_Category list"), rows)
        + f"\n\nTotal categories: **{df['Category'].nunique()}**; sub-categories: "
        f"**{df['Sub_Category'].nunique()}**; products: **{df['Product_Name'].nunique()}**\n"
    )


def _section_value_counts(df: pd.DataFrame) -> str:
    """Section g: value counts for selected categorical columns."""
    parts = ["## 7. Value counts\n"]
    for col in VALUE_COUNT_COLUMNS:
        parts.append(f"### {col}\n\n" + md_table(("Value", "Orders"), counts(df[col])) + "\n")
    return "\n".join(parts)


def _section_status(df: pd.DataFrame) -> str:
    """Section h: orders, Revenue and Profit per Order_Status."""
    g = df.groupby("Order_Status", observed=True).agg(
        orders=("Order_ID", "size"), revenue=("Revenue", "sum"), profit=("Profit", "sum")
    )
    rows = [(s, fmt_int(r.orders), fmt_num(r.revenue), fmt_num(r.profit)) for s, r in g.sort_index().iterrows()]
    rows.append(("**Total**", fmt_int(g.orders.sum()), fmt_num(g.revenue.sum()), fmt_num(g.profit.sum())))
    return "## 8. Order status totals\n\n" + md_table(("Order_Status", "Orders", "Revenue", "Profit"), rows) + "\n"


def _section_formulas(violations: dict[str, int], n_rows: int) -> str:
    """Section i: formula checks."""
    rows = [(f"`{name}`", f"{n:,} / {n_rows:,}") for name, n in violations.items()]
    return (
        f"## 9. Formula checks (tolerance {TOLERANCE})\n\n"
        + md_table(("Formula", "Rows violating"), rows)
        + "\n"
    )


def _section_calendar(mismatches: dict[str, int], season_rows: list[tuple[int, str, str]], n_rows: int) -> str:
    """Section j: calendar consistency and Month -> Season table."""
    rows = [(name, f"{n:,} / {n_rows:,}") for name, n in mismatches.items()]
    return (
        "## 10. Calendar consistency\n\n"
        + md_table(("Check", "Rows mismatching"), rows)
        + "\n\n### Month -> Season\n\n"
        + md_table(("Month", "Name", "Season (orders)"), season_rows)
        + "\n"
    )


def _section_describe(df: pd.DataFrame) -> str:
    """Section k: describe() for numeric columns; count as an integer, other stats 2 dp with separators."""
    desc = df.select_dtypes("number").describe().T.round(2)
    stats = ("mean", "std", "min", "25%", "50%", "75%", "max")

    def cell(col: str, value: float) -> str:
        """Year values are labels, not amounts, so they get no thousands separator."""
        return f"{value:.2f}" if col == "Year" else fmt_num(value)

    rows = [(f"`{col}`", fmt_int(desc.loc[col, "count"]), *(cell(col, desc.loc[col, s]) for s in stats))
            for col in desc.index]
    return "## 11. Numeric summary (describe)\n\n" + md_table(("Column", "count", *stats), rows) + "\n"


def _section_answers(df: pd.DataFrame, violations: dict[str, int], mismatches: dict[str, int],
                    season_rows: list[tuple[int, str, str]]) -> str:
    """Section l: answers to the open questions, derived from the numbers above."""
    n = len(df)
    inactive = df[df["Order_Status"].isin(["Cancelled", "Returned"])]
    carries = bool((inactive["Revenue"] > 0).all()) and len(inactive) > 0
    ship_in_profit = violations["Profit = Revenue - Cost - Shipping_Cost"] == 0
    quarter_ok = mismatches["Quarter vs calendar quarter of Order_Date"] == 0
    return (
        "## 12. Answers to open questions\n\n"
        f"- Countries: **{df['Country'].nunique()}**.\n"
        f"- Sub-categories: **{df['Sub_Category'].nunique()}**.\n"
        f"- Products: **{df['Product_Name'].nunique()}**.\n"
        f"- Cancelled/Returned orders carry revenue: **{'Yes' if carries else 'No'}** "
        f"({fmt_int(len(inactive))} such orders, revenue {fmt_num(inactive['Revenue'].sum())}, "
        f"profit {fmt_num(inactive['Profit'].sum())}).\n"
        f"- Shipping_Cost inside Profit: **{'Yes' if ship_in_profit else 'No'}** "
        f"(Profit = Revenue - Cost fails on {violations['Profit = Revenue - Cost']:,} / {n:,} rows; "
        f"with Shipping_Cost subtracted it fails on "
        f"{violations['Profit = Revenue - Cost - Shipping_Cost']:,} / {n:,}).\n"
        f"- Quarter is calendar-based: **{'Yes' if quarter_ok else 'No'}** "
        f"({mismatches['Quarter vs calendar quarter of Order_Date']:,} mismatches).\n"
        f"- Season by month: {season_summary(season_rows)}.\n"
    )


def build_report(df: pd.DataFrame) -> str:
    """Assemble the full Markdown report (no run date, so output depends only on the data).

    Args:
        df: The loaded dataset.

    Returns:
        The report text.
    """
    violations = formula_violations(df)
    mismatches = calendar_mismatches(df)
    season_rows = month_season(df)
    sections = [
        "# Data facts: Global E-Commerce Sales dataset\n\n"
        "Generated by `python -m scripts.inspect_dataset` from "
        "`data/raw/ecommerce_sales_dataset.csv`. Do not edit by hand.\n",
        _section_overview(df),
        _section_time(df),
        _section_customers(df),
        _section_geography(df),
        _section_products(df),
        _section_value_counts(df),
        _section_status(df),
        _section_formulas(violations, len(df)),
        _section_calendar(mismatches, season_rows, len(df)),
        _section_describe(df),
        _section_answers(df, violations, mismatches, season_rows),
    ]
    return "\n".join(sections)


def main() -> None:
    """Load the dataset and write docs/data_facts.md.

    Returns:
        None.
    """
    report = build_report(load_dataset())
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(f"Data facts written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
