"""Clean and validate the sales DataFrame, recording every step in a CleaningReport.

Cleaning never drops rows and never overwrites recorded money values. Text is
standardised, calendar fields are re-derived from Order_Date when they disagree,
formula and outlier problems are flagged in new boolean columns, and the revenue
policy flag Is_Realised is added. The input DataFrame is never mutated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import FORMULA_TOLERANCE, IQR_MULTIPLIER, REALISED_STATUSES

SEASON_BY_MONTH: dict[int, str] = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}
OUTLIER_FLAG_COLUMNS: tuple[str, ...] = ("Revenue", "Profit")


@dataclass
class CleaningStep:
    """One cleaning step and what it found or changed."""

    name: str
    description: str
    rows_checked: int
    rows_changed: int
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class CleaningReport:
    """Ordered list of the cleaning steps applied to a DataFrame."""

    steps: list[CleaningStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the report to plain Python types for JSON output.

        Returns:
            {"steps": [ {name, description, rows_checked, rows_changed, details}, ... ]}.
        """
        return {"steps": [asdict(step) for step in self.steps]}


def iqr_bounds(series: pd.Series, multiplier: float = IQR_MULTIPLIER) -> tuple[float, float]:
    """Compute Tukey IQR fences with pandas default (linear) quantiles.

    Args:
        series: Numeric values.
        multiplier: Fence width in IQRs (1.5 by default).

    Returns:
        (lower, upper) bounds; values strictly outside them are outliers.
    """
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - multiplier * iqr), float(q3 + multiplier * iqr)


def iqr_outlier_mask(series: pd.Series, multiplier: float = IQR_MULTIPLIER) -> pd.Series:
    """Mark values outside the IQR fences.

    Args:
        series: Numeric values.
        multiplier: Fence width in IQRs.

    Returns:
        Boolean Series, True where the value is an outlier.
    """
    lower, upper = iqr_bounds(series, multiplier)
    return (series < lower) | (series > upper)


def _text_columns(df: pd.DataFrame) -> list[str]:
    """List the text and category columns of a DataFrame.

    Args:
        df: Any DataFrame.

    Returns:
        Column names whose dtype is string, object or category.
    """
    return [
        name for name in df.columns
        if isinstance(df[name].dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(df[name])
        or df[name].dtype == object
    ]


def standardise_text(df: pd.DataFrame) -> CleaningStep:
    """Strip whitespace and collapse repeated spaces in text columns (in place on df).

    Category dtypes are restored afterwards, so categories are rebuilt from the cleaned text.

    Args:
        df: The working copy to clean.

    Returns:
        The CleaningStep with rows changed and per-column change counts.
    """
    changed_rows = pd.Series(False, index=df.index)
    per_column: dict[str, int] = {}
    for name in _text_columns(df):
        was_category = isinstance(df[name].dtype, pd.CategoricalDtype)
        original = df[name].astype("str")
        cleaned = original.str.strip().str.replace(r"\s+", " ", regex=True)
        diff = original.ne(cleaned) & original.notna()
        if diff.any():
            per_column[name] = int(diff.sum())
            changed_rows |= diff
            df[name] = cleaned.astype("category") if was_category else cleaned
    return CleaningStep(
        name="standardise_text",
        description="Strip leading/trailing whitespace and collapse repeated spaces in text columns.",
        rows_checked=len(df),
        rows_changed=int(changed_rows.sum()),
        details={"columns_changed": per_column},
    )


def _expected_calendar(dates: pd.Series) -> dict[str, pd.Series]:
    """Derive Year, Month, calendar Quarter and northern-hemisphere Season from dates.

    Args:
        dates: datetime64 Series.

    Returns:
        Mapping of column name to the expected values.
    """
    return {
        "Year": dates.dt.year,
        "Month": dates.dt.month,
        "Quarter": "Q" + dates.dt.quarter.astype("str"),
        "Season": dates.dt.month.map(SEASON_BY_MONTH),
    }


def validate_dates(df: pd.DataFrame) -> CleaningStep:
    """Check Year, Month, Quarter and Season against Order_Date and correct mismatches (in place).

    Args:
        df: The working copy to clean.

    Returns:
        The CleaningStep with the number of rows corrected and per-column counts.
    """
    if not pd.api.types.is_datetime64_any_dtype(df["Order_Date"]):
        df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="raise")
    changed_rows = pd.Series(False, index=df.index)
    per_column: dict[str, int] = {}
    for name, expected in _expected_calendar(df["Order_Date"]).items():
        if name not in df.columns:
            continue
        actual = df[name].astype("str") if name in ("Quarter", "Season") else df[name]
        diff = actual.ne(expected)
        per_column[name] = int(diff.sum())
        if diff.any():
            changed_rows |= diff
            if isinstance(df[name].dtype, pd.CategoricalDtype):
                df[name] = expected.astype("category")
            else:
                df[name] = expected.astype(df[name].dtype)
    return CleaningStep(
        name="validate_dates",
        description="Year, Month, calendar Quarter and Season must agree with Order_Date; mismatches are corrected.",
        rows_checked=len(df),
        rows_changed=int(changed_rows.sum()),
        details={"mismatches_by_column": per_column},
    )


def validate_formulas(df: pd.DataFrame, tolerance: float = FORMULA_TOLERANCE) -> CleaningStep:
    """Recompute Revenue, Profit and Profit_Margin_% and add the Formula_OK flag (in place).

    Recorded values are never overwritten.

    Args:
        df: The working copy to check.
        tolerance: Allowed absolute difference.

    Returns:
        The CleaningStep; rows_changed is the number of rows failing any formula.
    """
    revenue = df["Unit_Price"] * df["Quantity"] * (1 - df["Discount"])
    profit = df["Revenue"] - df["Cost"]
    margin = pd.Series(
        np.where(df["Revenue"] != 0, df["Profit"] / df["Revenue"].replace(0, np.nan) * 100, 0.0),
        index=df.index,
    )
    failures = {
        "Revenue": (df["Revenue"] - revenue).abs() > tolerance,
        "Profit": (df["Profit"] - profit).abs() > tolerance,
        "Profit_Margin_%": (df["Profit_Margin_%"] - margin).abs() > tolerance,
    }
    any_fail = failures["Revenue"] | failures["Profit"] | failures["Profit_Margin_%"]
    df["Formula_OK"] = ~any_fail
    return CleaningStep(
        name="validate_formulas",
        description=(
            "Revenue = Unit_Price * Quantity * (1 - Discount); Profit = Revenue - Cost; "
            f"Profit_Margin_% = Profit / Revenue * 100 (tolerance {tolerance}). Failures flagged in Formula_OK."
        ),
        rows_checked=len(df),
        rows_changed=int(any_fail.sum()),
        details={"failures_by_formula": {k: int(v.sum()) for k, v in failures.items()}},
    )


def flag_outliers(df: pd.DataFrame) -> CleaningStep:
    """Add Is_Outlier: True when Revenue or Profit is outside the 1.5 x IQR fences (in place).

    Args:
        df: The working copy to flag.

    Returns:
        The CleaningStep; rows_changed is the number of rows flagged (no rows are dropped).
    """
    masks = {name: iqr_outlier_mask(df[name]) for name in OUTLIER_FLAG_COLUMNS}
    flagged = masks["Revenue"] | masks["Profit"]
    df["Is_Outlier"] = flagged
    return CleaningStep(
        name="flag_outliers",
        description=f"Flag rows whose Revenue or Profit is an IQR outlier ({IQR_MULTIPLIER} x IQR); rows are kept.",
        rows_checked=len(df),
        rows_changed=int(flagged.sum()),
        details={"outliers_by_column": {k: int(v.sum()) for k, v in masks.items()}},
    )


def add_policy_flag(df: pd.DataFrame) -> CleaningStep:
    """Add Is_Realised = Order_Status in config.REALISED_STATUSES (in place).

    Args:
        df: The working copy to flag.

    Returns:
        The CleaningStep; rows_changed is the number of realised rows.
    """
    realised = df["Order_Status"].astype("str").isin(REALISED_STATUSES)
    df["Is_Realised"] = realised
    return CleaningStep(
        name="add_policy_flag",
        description=f"Is_Realised is True for Order_Status in {list(REALISED_STATUSES)}.",
        rows_checked=len(df),
        rows_changed=int(realised.sum()),
        details={"realised_statuses": list(REALISED_STATUSES), "not_realised": int((~realised).sum())},
    )


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Run all cleaning steps on a copy of the DataFrame.

    Args:
        df: The loaded dataset (not modified).

    Returns:
        (cleaned copy with Formula_OK, Is_Outlier and Is_Realised columns, CleaningReport).
    """
    work = df.copy(deep=True)
    steps = [
        standardise_text(work),
        validate_dates(work),
        validate_formulas(work),
        flag_outliers(work),
        add_policy_flag(work),
    ]
    return work, CleaningReport(steps=steps)
