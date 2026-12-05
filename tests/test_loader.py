"""Tests for src.data.loader: real-file load, dtypes and header validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import DATASET_PATH
from src.data.loader import CATEGORICAL_COLUMNS, EXPECTED_COLUMNS, load_dataset


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    """Load the real dataset once for this module."""
    return load_dataset()


def test_real_file_shape_and_columns(df: pd.DataFrame) -> None:
    """The real CSV loads as 10,000 x 26 with columns in EXPECTED_COLUMNS order."""
    assert df.shape == (10_000, 26)
    assert tuple(df.columns) == EXPECTED_COLUMNS


def test_order_date_is_datetime(df: pd.DataFrame) -> None:
    """Order_Date is parsed to a datetime64 dtype."""
    assert pd.api.types.is_datetime64_any_dtype(df["Order_Date"])


def test_categorical_columns_are_category(df: pd.DataFrame) -> None:
    """Every CATEGORICAL_COLUMNS entry has the pandas category dtype."""
    for name in CATEGORICAL_COLUMNS:
        assert isinstance(df[name].dtype, pd.CategoricalDtype), name


def test_order_id_unique(df: pd.DataFrame) -> None:
    """Order_ID values are unique (one row per order)."""
    assert df["Order_ID"].is_unique


def test_numeric_dtypes(df: pd.DataFrame) -> None:
    """Integer columns load as small integers and money columns as float64."""
    for name in ("Year", "Month", "Quantity", "Shipping_Days"):
        assert pd.api.types.is_integer_dtype(df[name]) and df[name].dtype.itemsize <= 2, name
    for name in ("Unit_Price", "Revenue", "Cost", "Profit", "Shipping_Cost"):
        assert df[name].dtype == "float64", name


def test_missing_file_raises(tmp_path: Path) -> None:
    """A missing file raises FileNotFoundError naming the path."""
    missing = tmp_path / "nope.csv"
    with pytest.raises(FileNotFoundError, match="nope.csv"):
        load_dataset(missing)


def test_missing_column_raises(tmp_path: Path) -> None:
    """A CSV without one expected column raises ValueError naming that column."""
    columns = [c for c in EXPECTED_COLUMNS if c != "Profit"]
    path = tmp_path / "tiny.csv"
    path.write_text(",".join(columns) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Profit"):
        load_dataset(path)


def test_wrong_column_order_raises(tmp_path: Path) -> None:
    """A CSV with all expected columns but two swapped raises ValueError about the order."""
    columns = list(EXPECTED_COLUMNS)
    columns[0], columns[1] = columns[1], columns[0]
    path = tmp_path / "swapped.csv"
    path.write_text(",".join(columns) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected order"):
        load_dataset(path)


def test_values_unchanged(df: pd.DataFrame) -> None:
    """Revenue, Profit and Quantity sums equal those from a plain pd.read_csv of the same file."""
    raw = pd.read_csv(DATASET_PATH)
    for name in ("Revenue", "Profit", "Quantity"):
        assert df[name].sum() == pytest.approx(raw[name].sum(), abs=1e-6), name
