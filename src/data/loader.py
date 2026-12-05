"""Load the Global E-Commerce Sales CSV with explicit dtypes and header validation.

The loader only reads and types the data. It does not modify, drop or clean any
values; cleaning belongs to a later phase.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from src.config import DATASET_PATH

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "Order_Date",
    "Year",
    "Month",
    "Quarter",
    "Season",
    "Customer_ID",
    "Customer_Gender",
    "Customer_Segment",
    "Region",
    "Country",
    "Category",
    "Sub_Category",
    "Product_Name",
    "Unit_Price",
    "Quantity",
    "Discount",
    "Revenue",
    "Cost",
    "Profit",
    "Profit_Margin_%",
    "Shipping_Cost",
    "Shipping_Method",
    "Shipping_Days",
    "Payment_Method",
    "Order_Status",
)

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "Quarter",
    "Season",
    "Customer_Gender",
    "Customer_Segment",
    "Region",
    "Country",
    "Category",
    "Sub_Category",
    "Product_Name",
    "Shipping_Method",
    "Payment_Method",
    "Order_Status",
)

DATE_COLUMNS: tuple[str, ...] = ("Order_Date",)

# dtypes passed to read_csv; categoricals are read as text first, then converted.
READ_DTYPES: dict[str, str] = {
    "Order_ID": "str",
    "Customer_ID": "str",
    "Year": "int16",
    "Month": "int8",
    "Quantity": "int8",
    "Shipping_Days": "int8",
    "Unit_Price": "float64",
    "Discount": "float64",
    "Revenue": "float64",
    "Cost": "float64",
    "Profit": "float64",
    "Profit_Margin_%": "float64",
    "Shipping_Cost": "float64",
    **{name: "str" for name in CATEGORICAL_COLUMNS},
}


def _validate_columns(actual: list[str]) -> None:
    """Check that the CSV header matches EXPECTED_COLUMNS exactly and in order.

    Args:
        actual: Column names read from the file header.

    Returns:
        None.

    Raises:
        ValueError: If columns are missing, unexpected or out of order.
    """
    if tuple(actual) == EXPECTED_COLUMNS:
        return
    missing = [c for c in EXPECTED_COLUMNS if c not in actual]
    unexpected = [c for c in actual if c not in EXPECTED_COLUMNS]
    if not missing and not unexpected:
        raise ValueError(f"Dataset columns are in an unexpected order: {actual}")
    raise ValueError(
        f"Dataset header does not match the expected schema. "
        f"Missing columns: {missing or 'none'}; unexpected columns: {unexpected or 'none'}."
    )


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Read the sales CSV with explicit dtypes, a parsed date and category columns.

    Args:
        path: Location of the CSV file. Defaults to config.DATASET_PATH.

    Returns:
        The DataFrame with 26 columns in file order; values are not altered.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the header differs from EXPECTED_COLUMNS.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}. Place the CSV at this location.")

    start = time.perf_counter()
    header = pd.read_csv(path, nrows=0).columns.tolist()
    _validate_columns(header)

    df = pd.read_csv(path, dtype=READ_DTYPES, parse_dates=list(DATE_COLUMNS), date_format="%Y-%m-%d")
    for name in CATEGORICAL_COLUMNS:
        df[name] = df[name].astype("category")

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("Loaded %s: %d rows x %d columns in %.1f ms", path.name, len(df), df.shape[1], elapsed_ms)
    return df
