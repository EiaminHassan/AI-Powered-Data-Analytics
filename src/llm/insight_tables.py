"""Curated tables for the preset insight reports (B3): small DataFrames (at most 15 rows each).

Our code computes every number here; src.llm.insights only asks the LLM to narrate them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import REALISED_STATUSES
from src.data.quality import profile_dataset

MAX_TABLE_ROWS = 15
Z_THRESHOLD = 2.0
DISCOUNT_BINS: tuple[float, ...] = (-0.001, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
DISCOUNT_LABELS: tuple[str, ...] = ("0", "0-10%", "10-20%", "20-30%", "30-40%", "40-50%")
ORDER_COLUMNS: list[str] = ["Order_ID", "Product_Name", "Country", "Revenue", "Profit"]


def _margin(profit: pd.Series | float, revenue: pd.Series | float) -> pd.Series | float:
    """Total profit / total revenue * 100 (0 where revenue is 0).

    Args:
        profit: Profit total(s).
        revenue: Revenue total(s).

    Returns:
        Margin percentage(s).
    """
    if isinstance(revenue, pd.Series):
        return (profit / revenue.replace(0, np.nan) * 100).fillna(0.0)
    return float(profit) / float(revenue) * 100 if revenue else 0.0


def _group_totals(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Revenue, Profit, Margin % and Orders per group, largest revenue first.

    Args:
        df: Orders.
        by: Column to group by.

    Returns:
        One row per group.
    """
    g = df.groupby(by, observed=True).agg(Revenue=("Revenue", "sum"), Profit=("Profit", "sum"),
                                          Orders=("Order_ID", "count"))
    g["Margin_%"] = _margin(g["Profit"], g["Revenue"])
    return g.sort_values("Revenue", ascending=False).reset_index().round(2)


# ---------------------------------------------------------------- overview


def _kpi_table(df: pd.DataFrame) -> pd.DataFrame:
    """Headline KPIs as Metric / Value rows.

    Args:
        df: Orders.

    Returns:
        Seven KPI rows.
    """
    revenue, profit, orders = float(df["Revenue"].sum()), float(df["Profit"].sum()), len(df)
    realised = float(df.loc[df["Order_Status"].isin(REALISED_STATUSES), "Revenue"].sum())
    rows = [
        ("Orders", orders),
        ("Customers", int(df["Customer_ID"].nunique())),
        ("Total revenue (all orders)", revenue),
        ("Realised revenue (Delivered + Processing)", realised),
        ("Total profit (all orders)", profit),
        ("Overall margin % (total profit / total revenue)", _margin(profit, revenue)),
        ("Average order value", revenue / orders if orders else 0.0),
    ]
    values = [v if isinstance(v, int) else round(v, 2) for _, v in rows]
    return pd.DataFrame({"Metric": [m for m, _ in rows], "Value": pd.Series(values, dtype=object)})


def _share_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Revenue and order counts with their % shares per group.

    Args:
        df: Orders.
        by: Column to group by.

    Returns:
        One row per group, largest revenue first.
    """
    g = _group_totals(df, by)[[by, "Revenue", "Orders"]]
    g["Revenue_share_%"] = g["Revenue"] / max(g["Revenue"].sum(), 1e-9) * 100
    g["Order_share_%"] = g["Orders"] / max(g["Orders"].sum(), 1) * 100
    return g.round(2)


def build_overview_context(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tables for the "Dataset overview" preset.

    Args:
        df: Prepared orders DataFrame.

    Returns:
        KPIs, category share, order status mix, top 5 and bottom 5 products by revenue.
    """
    products = df.groupby("Product_Name", observed=True)["Revenue"].sum().round(2).sort_values(ascending=False)
    return {
        "Key figures": _kpi_table(df),
        "Revenue and order share by Category": _share_table(df, "Category"),
        "Order_Status mix": _share_table(df, "Order_Status"),
        "Top 5 products by revenue": products.head(5).reset_index(),
        "Bottom 5 products by revenue": products.tail(5).sort_values().reset_index(),
    }


# ---------------------------------------------------------------- trend


def reference_year(df: pd.DataFrame) -> int:
    """Latest full year: the latest year that has a later year after it (else the only year).

    Args:
        df: Orders with a Year column.

    Returns:
        The year used for the monthly table (2023 for the full dataset, whose 2024 ends on Dec 24).
    """
    years = sorted(int(y) for y in df["Year"].unique())
    return years[-2] if len(years) > 1 else years[-1]


def _year_table(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue, profit and orders by Year with year-over-year % change.

    Args:
        df: Orders.

    Returns:
        One row per year, oldest first.
    """
    g = _group_totals(df, "Year").sort_values("Year")[["Year", "Revenue", "Profit", "Orders"]]
    for col in ("Revenue", "Profit", "Orders"):
        g[f"{col}_YoY_%"] = g[col].pct_change() * 100
    g = g.reset_index(drop=True).round(2)
    g["Year"] = g["Year"].astype(int).astype(str)  # shown as 2023, not 2,023
    return g


def _month_tables(df: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly revenue for one year, plus its best and worst month.

    Args:
        df: Orders.
        year: Year to show.

    Returns:
        (monthly table, best/worst table).
    """
    months = df[df["Year"] == year].groupby("Month")["Revenue"].sum().round(2).reset_index()
    best, worst = months.loc[months["Revenue"].idxmax()], months.loc[months["Revenue"].idxmin()]
    extremes = pd.DataFrame({"Which": ["Best month", "Worst month"],
                             "Month": [int(best["Month"]), int(worst["Month"])],
                             "Revenue": [best["Revenue"], worst["Revenue"]]})
    return months, extremes


def build_trend_context(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tables for the "Trends & comparisons" preset.

    Args:
        df: Prepared orders DataFrame.

    Returns:
        Yearly trend, monthly revenue for the reference year, best/worst month, Region and
        Customer_Segment comparisons.
    """
    year = reference_year(df)
    months, extremes = _month_tables(df, year)
    segments = _group_totals(df, "Customer_Segment")
    segments["Avg_order_value"] = (segments["Revenue"] / segments["Orders"]).round(2)
    return {
        "Revenue, profit and orders by Year (YoY % change)": _year_table(df),
        f"Revenue by Month in {year} (latest full year)": months,
        f"Best and worst month of {year}": extremes,
        "Region comparison": _group_totals(df, "Region"),
        "Customer_Segment comparison": segments,
    }


# ---------------------------------------------------------------- anomaly


def _outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    """IQR (1.5 x IQR) outlier counts per numeric measure, from src.data.quality.

    Args:
        df: Orders.

    Returns:
        One row per measure with count, % and fences.
    """
    outliers = profile_dataset(df).outliers
    rows = [(name, int(v["count"]), v["pct"], v["lower"], v["upper"]) for name, v in outliers.items()]
    return pd.DataFrame(rows, columns=["Column", "Outliers", "Outlier_%", "Lower_fence", "Upper_fence"])


def _discount_table(df: pd.DataFrame) -> pd.DataFrame:
    """Orders, loss rate and margin per Discount band.

    Args:
        df: Orders.

    Returns:
        One row per band (0, 0-10%, ..., 40-50%); bands are right-closed (0.1 is in 0-10%).
    """
    band = pd.cut(df["Discount"], bins=list(DISCOUNT_BINS), labels=list(DISCOUNT_LABELS))
    g = df.assign(Discount_band=band, Loss=df["Profit"] < 0).groupby("Discount_band", observed=True).agg(
        Orders=("Order_ID", "count"), Loss_rate_pct=("Loss", "mean"),
        Revenue=("Revenue", "sum"), Profit=("Profit", "sum"))
    g["Loss_rate_pct"] *= 100
    g["Margin_%"] = _margin(g["Profit"], g["Revenue"])
    g = g.rename(columns={"Loss_rate_pct": "Loss_rate_%"}).reset_index()
    g["Discount_band"] = g["Discount_band"].astype(str)
    return g[["Discount_band", "Orders", "Loss_rate_%", "Margin_%"]].round(2)


def _monthly_zscores(df: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Monthly revenue z-scores: the `top` months furthest from the mean, flagged when |z| > 2.

    Args:
        df: Orders with Order_Date.
        top: Months to keep.

    Returns:
        Month (YYYY-MM), Revenue, z_score, Unusual ("yes" when |z| > Z_THRESHOLD).
    """
    monthly = df.groupby(df["Order_Date"].dt.to_period("M"))["Revenue"].sum()
    std = monthly.std(ddof=0)
    z = (monthly - monthly.mean()) / std if std else monthly * 0.0
    order = z.abs().sort_values(ascending=False).index[:top]
    return pd.DataFrame({
        "Month": [str(p) for p in order],
        "Revenue": monthly[order].round(2).to_numpy(),
        "z_score": z[order].round(2).to_numpy(),
        "Unusual": np.where(z[order].abs() > Z_THRESHOLD, "yes", "no"),
    })


def build_anomaly_context(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tables for the "Anomalies & outliers" preset.

    Args:
        df: Prepared orders DataFrame.

    Returns:
        IQR outliers, 5 largest orders, 5 largest losses, discount bands, monthly z-scores and
        shipping method cost vs days.
    """
    shipping = df.groupby("Shipping_Method", observed=True).agg(
        Orders=("Order_ID", "count"), Mean_shipping_cost=("Shipping_Cost", "mean"),
        Mean_shipping_days=("Shipping_Days", "mean")).sort_values("Mean_shipping_cost").reset_index().round(2)
    return {
        "IQR outliers per numeric column (1.5 x IQR rule)": _outlier_table(df),
        "5 largest orders by Revenue": df.nlargest(5, "Revenue")[ORDER_COLUMNS].round(2).reset_index(drop=True),
        "5 largest losses by Profit": df.nsmallest(5, "Profit")[ORDER_COLUMNS].round(2).reset_index(drop=True),
        "Loss rate and margin by Discount band": _discount_table(df),
        f"Monthly revenue z-scores (5 most extreme months; unusual when |z| > {Z_THRESHOLD:g})": _monthly_zscores(df),
        "Shipping_Method: mean cost vs mean days": shipping,
    }
