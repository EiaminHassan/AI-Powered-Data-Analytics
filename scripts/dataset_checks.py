"""Formatting helpers and data checks for scripts.inspect_dataset (split out to keep that script under 300 lines).

Pure functions on a DataFrame: Markdown table/number formatting, value counts, the parent/child hierarchy,
Revenue/Profit formula violations, calendar (Year/Month/Quarter/Season) mismatches and the month-season map.
"""

from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

TOLERANCE = 0.02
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
