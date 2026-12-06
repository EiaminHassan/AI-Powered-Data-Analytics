"""Tests for src.data.quality: real-file profile, exact IQR outlier counts and a dirty fixture."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.data.quality import QualityReport, profile_dataset, quality_summary, report_to_dict

EXPECTED_OUTLIERS = {
    "Unit_Price": 1_327,
    "Quantity": 223,
    "Discount": 0,
    "Revenue": 1_177,
    "Cost": 1_213,
    "Profit": 1_351,
    "Profit_Margin_%": 395,
    "Shipping_Cost": 0,
    "Shipping_Days": 0,
}


@pytest.fixture(scope="module")
def report() -> QualityReport:
    """Profile the real dataset once for this module."""
    return profile_dataset(load_dataset())


def test_no_missing_or_duplicates(report: QualityReport) -> None:
    """The real file has 0 missing values, 0 duplicate rows and 0 duplicate Order_IDs."""
    assert report.n_rows == 10_000 and report.n_columns == 26
    assert all(pct == 0.0 for pct in report.missing_pct.values())
    assert report.duplicate_rows == 0
    assert report.duplicate_order_ids == 0


def test_outlier_counts_exact(report: QualityReport) -> None:
    """IQR outlier counts equal the hand-checked values for all nine measures."""
    assert {name: v["count"] for name, v in report.outliers.items()} == EXPECTED_OUTLIERS


def test_outliers_exclude_calendar_columns(report: QualityReport) -> None:
    """Year and Month are not checked for outliers."""
    assert "Year" not in report.outliers and "Month" not in report.outliers


def test_numeric_and_categorical_stats(report: QualityReport) -> None:
    """numeric_stats has describe keys and categorical_stats has 18 countries."""
    assert set(report.numeric_stats["Revenue"]) == {"count", "mean", "std", "min", "25%", "50%", "75%", "max"}
    assert report.numeric_stats["Revenue"]["count"] == 10_000
    assert report.categorical_stats["Country"]["n_unique"] == 18


def test_summary_and_json_with_cleaning() -> None:
    """With a cleaning report the summary shows 5 steps and the report serialises to JSON."""
    df, cleaning = clean_dataset(load_dataset())
    rep = profile_dataset(df, cleaning)
    summary = quality_summary(rep)
    assert summary["rows"] == 10_000
    assert summary["missing_pct_total"] == 0.0
    assert summary["duplicate_rows"] == 0
    assert summary["columns_with_outliers"] == 6
    assert summary["total_outlier_flags"] == sum(EXPECTED_OUTLIERS.values())
    assert summary["cleaning_steps_applied"] == 5
    json.dumps(report_to_dict(rep))


def test_tiny_fixture_null_and_duplicate() -> None:
    """A null and a duplicated row in a tiny frame are detected."""
    df = pd.DataFrame(
        {
            "Order_ID": ["A", "B", "B", "C"],
            "Revenue": [10.0, 20.0, 20.0, np.nan],
            "Region": pd.Categorical(["Asia", "Europe", "Europe", "Asia"]),
        }
    )
    rep = profile_dataset(df)
    assert rep.missing_pct["Revenue"] == 25.0
    assert rep.missing_pct["Order_ID"] == 0.0
    assert rep.duplicate_rows == 1
    assert rep.duplicate_order_ids == 1
    assert rep.cleaning is None
    assert quality_summary(rep)["missing_pct_total"] == round(1 / 12 * 100, 2)
