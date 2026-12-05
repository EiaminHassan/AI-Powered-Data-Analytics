"""Inspect the raw dataset and write verified facts to docs/data_facts.md.

Run from the project root: python -m scripts.inspect_dataset
The output is overwritten on each run and depends only on the data (no run date),
so reruns are byte-identical.
"""

from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from src.config import DOCS_DIR
from src.data.loader import load_dataset

OUTPUT_PATH = DOCS_DIR / "data_facts.md"
TOLERANCE = 0.02
VALUE_COUNT_COLUMNS = ("Customer_Gender", "Customer_Segment", "Shipping_Method", "Payment_Method", "Order_Status")
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def md_table(headers: Iterable[Any], rows: Iterable[Iterable[Any]]) -> str:
    """Render a Markdown table with plain string formatting.

    Args:
        headers: Column titles.
        rows: Table rows, one iterable of cells per row.

    Returns:
        The Markdown table as text.
    """
    head = [str(h) for h in headers]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def fmt_num(value: float) -> str:
    """Format a number with thousands separators and 2 decimals.

    Args:
        value: Number to format.

    Returns:
        Formatted text.
    """
    return f"{value:,.2f}"


def fmt_int(value: int) -> str:
    """Format an integer count with thousands separators, e.g. 2,687.

    Args:
        value: Count to format.

    Returns:
        Formatted text.
    """
    return f"{int(value):,}"


def counts(series: pd.Series) -> list[tuple[str, str]]:
    """Value counts sorted by count descending, then value ascending (deterministic).

    Args:
        series: Values to count.

    Returns:
        List of (value, formatted count) pairs.
    """
    vc = series.astype(str).value_counts()
    ordered = sorted(((str(k), int(v)) for k, v in vc.items()), key=lambda kv: (-kv[1], kv[0]))
    return [(value, fmt_int(n)) for value, n in ordered]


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


def hierarchy(df: pd.DataFrame, parent: str, child: str) -> list[tuple[str, list[tuple[str, int]]]]:
    """Group child values (with order counts) under each parent value.

    Args:
        df: The dataset.
        parent: Parent column, e.g. Region.
        child: Child column, e.g. Country.

    Returns:
        List of (parent value, [(child value, count), ...]) sorted by name.
    """
    grouped = df.groupby([parent, child], observed=True).size()
    result: dict[str, list[tuple[str, int]]] = {}
    for (p, c), n in grouped.items():
        result.setdefault(str(p), []).append((str(c), int(n)))
    return [(p, sorted(children)) for p, children in sorted(result.items())]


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


def formula_violations(df: pd.DataFrame) -> dict[str, int]:
    """Count rows where each formula differs by more than TOLERANCE.

    Args:
        df: The dataset.

    Returns:
        Mapping of formula text to number of violating rows.
    """
    revenue = df["Unit_Price"] * df["Quantity"] * (1 - df["Discount"])
    margin = df["Profit"] / df["Revenue"] * 100
    checks = {
        "Revenue = Unit_Price * Quantity * (1 - Discount)": revenue - df["Revenue"],
        "Profit = Revenue - Cost": df["Revenue"] - df["Cost"] - df["Profit"],
        "Profit_Margin_% = Profit / Revenue * 100": margin - df["Profit_Margin_%"],
        "Profit = Revenue - Cost - Shipping_Cost": df["Revenue"] - df["Cost"] - df["Shipping_Cost"] - df["Profit"],
    }
    return {name: int((diff.abs() > TOLERANCE).sum()) for name, diff in checks.items()}


def _section_formulas(violations: dict[str, int], n_rows: int) -> str:
    """Section i: formula checks."""
    rows = [(f"`{name}`", f"{n:,} / {n_rows:,}") for name, n in violations.items()]
    return (
        f"## 9. Formula checks (tolerance {TOLERANCE})\n\n"
        + md_table(("Formula", "Rows violating"), rows)
        + "\n"
    )


def calendar_mismatches(df: pd.DataFrame) -> dict[str, int]:
    """Count Year, Month and Quarter values that disagree with Order_Date.

    Args:
        df: The dataset.

    Returns:
        Mapping of check name to mismatch count.
    """
    dates = df["Order_Date"]
    quarter = "Q" + dates.dt.quarter.astype(str)
    return {
        "Year vs Order_Date year": int((df["Year"] != dates.dt.year).sum()),
        "Month vs Order_Date month": int((df["Month"] != dates.dt.month).sum()),
        "Quarter vs calendar quarter of Order_Date": int((df["Quarter"].astype(str) != quarter).sum()),
    }


def month_season(df: pd.DataFrame) -> list[tuple[int, str, str]]:
    """List the Season values observed for each Month.

    Args:
        df: The dataset.

    Returns:
        Rows of (month number, month name, "Season (count), ...").
    """
    grouped = df.groupby(["Month", "Season"], observed=True).size()
    rows = []
    for month in sorted(df["Month"].unique()):
        seasons = sorted((str(s), int(n)) for (m, s), n in grouped.items() if m == month)
        rows.append((int(month), MONTH_NAMES[month - 1], ", ".join(f"{s} ({fmt_int(n)})" for s, n in seasons)))
    return rows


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


def season_summary(season_rows: list[tuple[int, str, str]]) -> str:
    """Summarise which months map to each season, in calendar order from December.

    Seasons come out as Winter, Spring, Summer, Fall, each listing its months from the
    season's first month, e.g. "Winter: Dec, Jan, Feb".

    Args:
        season_rows: Output of month_season.

    Returns:
        One-line summary text.
    """
    by_season: dict[str, list[str]] = {}
    for _, name, seasons in sorted(season_rows, key=lambda row: row[0] % 12):  # Dec, Jan, ..., Nov
        for part in seasons.split(", "):
            by_season.setdefault(part.split(" (")[0], []).append(name)
    return "; ".join(f"{s}: {', '.join(months)}" for s, months in by_season.items())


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
