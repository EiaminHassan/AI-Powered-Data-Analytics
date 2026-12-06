"""Profile a DataFrame for data quality: missing values, duplicates, outliers and summary stats.

The QualityReport feeds the data-quality card in the UI (Phase 6) and the project report.
Outliers use the 1.5 x IQR rule with pandas default quantiles on a fixed list of
business measures (calendar fields such as Year and Month are excluded).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from src.data.cleaning import CleaningReport, iqr_bounds

OUTLIER_COLUMNS: tuple[str, ...] = (
    "Unit_Price",
    "Quantity",
    "Discount",
    "Revenue",
    "Cost",
    "Profit",
    "Profit_Margin_%",
    "Shipping_Cost",
    "Shipping_Days",
)
STAT_KEYS: tuple[str, ...] = ("count", "mean", "std", "min", "25%", "50%", "75%", "max")


@dataclass
class QualityReport:
    """Data-quality profile of one DataFrame."""

    n_rows: int
    n_columns: int
    missing_pct: dict[str, float]
    duplicate_rows: int
    duplicate_order_ids: int
    outliers: dict[str, dict[str, float]]
    numeric_stats: dict[str, dict[str, float]]
    categorical_stats: dict[str, dict[str, Any]]
    cleaning: dict[str, Any] | None = None


def _missing_pct(df: pd.DataFrame) -> dict[str, float]:
    """Percentage of missing values per column.

    Args:
        df: DataFrame to profile.

    Returns:
        Column name -> missing percentage rounded to 2 dp.
    """
    if len(df) == 0:
        return {name: 0.0 for name in df.columns}
    return {name: round(float(df[name].isna().mean() * 100), 2) for name in df.columns}


def _outliers(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """IQR outlier count, percentage and fences for each OUTLIER_COLUMNS column present.

    Args:
        df: DataFrame to profile.

    Returns:
        Column name -> {count, pct, lower, upper}.
    """
    result: dict[str, dict[str, float]] = {}
    for name in OUTLIER_COLUMNS:
        if name not in df.columns:
            continue
        values = df[name].dropna()
        lower, upper = iqr_bounds(values)
        count = int(((values < lower) | (values > upper)).sum())
        pct = round(count / len(values) * 100, 2) if len(values) else 0.0
        result[name] = {"count": count, "pct": pct, "lower": round(lower, 2), "upper": round(upper, 2)}
    return result


def _numeric_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """describe() statistics for numeric (non-boolean) columns, rounded to 2 dp.

    Args:
        df: DataFrame to profile.

    Returns:
        Column name -> {count, mean, std, min, 25%, 50%, 75%, max}.
    """
    numeric = df.select_dtypes(include="number").select_dtypes(exclude="bool")
    if numeric.empty:
        return {}
    described = numeric.describe()
    return {
        name: {key: round(float(described.at[key, name]), 2) for key in STAT_KEYS}
        for name in numeric.columns
    }


def _categorical_stats(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Unique count and most frequent value for text and category columns.

    Args:
        df: DataFrame to profile.

    Returns:
        Column name -> {n_unique, top, top_count}; ties are broken by sorted value.
    """
    result: dict[str, dict[str, Any]] = {}
    for name in df.columns:
        series = df[name]
        is_text = isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(series)
        if not is_text:
            continue
        counts = series.astype("str").value_counts(dropna=True)
        if counts.empty:
            result[name] = {"n_unique": 0, "top": None, "top_count": 0}
            continue
        top_count = int(counts.max())
        top = sorted(counts[counts == top_count].index)[0]
        result[name] = {"n_unique": int(series.nunique(dropna=True)), "top": str(top), "top_count": top_count}
    return result


def profile_dataset(df: pd.DataFrame, cleaning_report: CleaningReport | None = None) -> QualityReport:
    """Build a QualityReport for a DataFrame.

    Args:
        df: The dataset to profile (raw or cleaned).
        cleaning_report: Optional report from clean_dataset to attach.

    Returns:
        The QualityReport.
    """
    dup_ids = int(df["Order_ID"].duplicated().sum()) if "Order_ID" in df.columns else 0
    return QualityReport(
        n_rows=len(df),
        n_columns=df.shape[1],
        missing_pct=_missing_pct(df),
        duplicate_rows=int(df.duplicated().sum()),
        duplicate_order_ids=dup_ids,
        outliers=_outliers(df),
        numeric_stats=_numeric_stats(df),
        categorical_stats=_categorical_stats(df),
        cleaning=cleaning_report.to_dict() if cleaning_report is not None else None,
    )


def quality_summary(report: QualityReport) -> dict[str, Any]:
    """Headline numbers for the data-quality card.

    Args:
        report: A QualityReport from profile_dataset.

    Returns:
        Dict with rows, columns, missing_pct_total, duplicate_rows, columns_with_outliers,
        total_outlier_flags and cleaning_steps_applied.
    """
    cells = report.n_rows * report.n_columns
    missing_cells = sum(pct / 100 * report.n_rows for pct in report.missing_pct.values())
    return {
        "rows": report.n_rows,
        "columns": report.n_columns,
        "missing_pct_total": round(missing_cells / cells * 100, 2) if cells else 0.0,
        "duplicate_rows": report.duplicate_rows,
        "columns_with_outliers": sum(1 for v in report.outliers.values() if v["count"] > 0),
        "total_outlier_flags": sum(int(v["count"]) for v in report.outliers.values()),
        "cleaning_steps_applied": len(report.cleaning["steps"]) if report.cleaning else 0,
    }


def report_to_dict(report: QualityReport) -> dict[str, Any]:
    """Convert a QualityReport to plain Python types for JSON output.

    Args:
        report: The report to convert.

    Returns:
        A JSON-serialisable dict.
    """
    return asdict(report)
