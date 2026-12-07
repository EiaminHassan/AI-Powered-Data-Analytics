"""Describe the dataset as a machine-readable schema for prompts and documentation.

The schema lists every column with its dtype, role, plain-English description,
cardinality, null count, deterministic sample values and (for numeric and datetime
columns) the observed range, the full value list of low-cardinality categorical columns (used to
check entity names in answers), plus the business rules the LLM must follow.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import SCHEMA_PATH
from src.data.loader import CATEGORICAL_COLUMNS, DATE_COLUMNS

DATASET_NAME = "Global E-Commerce Sales"
IDENTIFIER_COLUMNS: tuple[str, ...] = ("Order_ID", "Customer_ID")
MAX_SAMPLES = 5
MAX_LISTED_VALUES = 20  # categorical columns with at most this many values list all of them (entity checks)

COLUMN_DESCRIPTIONS: dict[str, str] = {
    "Order_ID": "Unique order identifier, e.g. ORD-000001. One row per order.",
    "Order_Date": "Date the order was placed (YYYY-MM-DD), 2021-01-05 to 2024-12-24.",
    "Year": "Year of Order_Date.",
    "Month": "Month number of Order_Date, 1-12.",
    "Quarter": "Calendar quarter of Order_Date, Q1-Q4.",
    "Season": (
        "Season of the order month (northern hemisphere): Winter Dec-Feb, Spring Mar-May, "
        "Summer Jun-Aug, Fall Sep-Nov."
    ),
    "Customer_ID": "Customer identifier; one customer can place several orders.",
    "Customer_Gender": "Customer gender, Male or Female.",
    "Customer_Segment": "Customer tier: New, Regular, Premium or VIP.",
    "Region": "Global region: North America, Europe, Middle East or Asia.",
    "Country": "Customer country (18 countries), each belonging to one Region.",
    "Category": "Main product category (5 categories).",
    "Sub_Category": "Product sub-category (14), each belonging to one Category.",
    "Product_Name": "Specific product name (70 products).",
    "Unit_Price": "Price per unit in USD before discount.",
    "Quantity": "Units ordered, 1-10.",
    "Discount": "Discount rate applied to the order, 0.0-0.5 (0.2 means 20%).",
    "Revenue": "Order revenue in USD after discount = Unit_Price x Quantity x (1 - Discount).",
    "Cost": "Total cost of goods sold for the order in USD.",
    "Profit": "Net profit in USD = Revenue - Cost (shipping cost not included). Can be negative.",
    "Profit_Margin_%": "Profit as a percentage of Revenue = Profit / Revenue x 100.",
    "Shipping_Cost": "Shipping cost in USD, recorded separately from Cost and Profit.",
    "Shipping_Method": "Shipping service: Standard, Express, Overnight or Economy.",
    "Shipping_Days": "Days taken to deliver the order.",
    "Payment_Method": (
        "Payment method used (7 methods, e.g. Credit Card, PayPal, Apple Pay, Cash on Delivery)."
    ),
    "Order_Status": "Order outcome: Delivered, Returned, Cancelled or Processing.",
}

BUSINESS_RULES: list[str] = [
    "Revenue = Unit_Price * Quantity * (1 - Discount).",
    "Profit = Revenue - Cost. Shipping_Cost is NOT included in Profit or Cost.",
    "Profit_Margin_% = Profit / Revenue * 100. Average margins with care; prefer total Profit / "
    "total Revenue for group margins.",
    "Cancelled and Returned orders still carry Revenue and Profit values in the data.",
    'Default revenue policy: "realised" figures use only orders with Order_Status in '
    "(Delivered, Processing); state when all orders are used instead.",
    "Quarter is the calendar quarter; Season follows northern-hemisphere months.",
    "The data is synthetic (fictional store, no real customers).",
]


@dataclass
class ColumnInfo:
    """Description of one dataset column."""

    name: str
    dtype: str
    role: str
    description: str
    n_unique: int
    n_null: int
    samples: list[str] = field(default_factory=list)
    min: str | None = None
    max: str | None = None
    values: list[str] = field(default_factory=list)


@dataclass
class DatasetSchema:
    """Description of the whole dataset: shape, columns and business rules."""

    dataset_name: str
    n_rows: int
    n_columns: int
    columns: list[ColumnInfo]
    business_rules: list[str]


def column_role(name: str) -> str:
    """Classify a column as identifier, datetime, categorical or numeric.

    Args:
        name: Column name.

    Returns:
        One of "identifier", "datetime", "categorical", "numeric".
    """
    if name in IDENTIFIER_COLUMNS:
        return "identifier"
    if name in DATE_COLUMNS:
        return "datetime"
    if name in CATEGORICAL_COLUMNS:
        return "categorical"
    return "numeric"


def _to_text(value: Any) -> str:
    """Format a scalar as stable text (dates as YYYY-MM-DD, numpy scalars as Python values).

    Args:
        value: A scalar from a pandas Series.

    Returns:
        The value as a string.
    """
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if hasattr(value, "item"):
        value = value.item()
    return str(value)


def _samples(series: pd.Series) -> list[str]:
    """Pick up to MAX_SAMPLES distinct values, most frequent first, ties broken by text order.

    Args:
        series: The column values.

    Returns:
        Deterministic list of sample values as strings.
    """
    counts = series.dropna().map(_to_text).value_counts()
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [value for value, _ in ordered[:MAX_SAMPLES]]


def _all_values(series: pd.Series) -> list[str]:
    """Every distinct value, sorted, when there are at most MAX_LISTED_VALUES (else an empty list).

    Args:
        series: A categorical column.

    Returns:
        The sorted distinct values as text, or [] for high-cardinality columns.
    """
    values = sorted({_to_text(v) for v in series.dropna().unique()})
    return values if len(values) <= MAX_LISTED_VALUES else []


def build_column_info(df: pd.DataFrame, name: str) -> ColumnInfo:
    """Summarise a single column.

    Args:
        df: The loaded dataset.
        name: Column to describe.

    Returns:
        A ColumnInfo for the column.
    """
    series = df[name]
    role = column_role(name)
    has_range = role in ("numeric", "datetime")
    return ColumnInfo(
        name=name,
        dtype=str(series.dtype),
        role=role,
        description=COLUMN_DESCRIPTIONS.get(name, ""),
        n_unique=int(series.nunique(dropna=True)),
        n_null=int(series.isna().sum()),
        samples=_samples(series),
        min=_to_text(series.min()) if has_range else None,
        max=_to_text(series.max()) if has_range else None,
        values=_all_values(series) if role == "categorical" else [],
    )


def build_schema(df: pd.DataFrame) -> DatasetSchema:
    """Build the full dataset schema.

    Args:
        df: The loaded dataset (see src.data.loader.load_dataset).

    Returns:
        A DatasetSchema with one ColumnInfo per column, in column order.
    """
    return DatasetSchema(
        dataset_name=DATASET_NAME,
        n_rows=int(len(df)),
        n_columns=int(df.shape[1]),
        columns=[build_column_info(df, name) for name in df.columns],
        business_rules=list(BUSINESS_RULES),
    )


def schema_to_dict(schema: DatasetSchema) -> dict[str, Any]:
    """Convert a schema to plain JSON-serialisable types.

    Args:
        schema: The schema to convert.

    Returns:
        A nested dict of the schema.
    """
    return asdict(schema)


def save_schema(schema: DatasetSchema, path: Path = SCHEMA_PATH) -> Path:
    """Write the schema as pretty UTF-8 JSON (indent=2).

    Args:
        schema: The schema to save.
        path: Destination file. Defaults to config.SCHEMA_PATH.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(schema_to_dict(schema), indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def load_schema(path: Path = SCHEMA_PATH) -> DatasetSchema:
    """Read a schema previously written by save_schema.

    Args:
        path: Schema JSON file. Defaults to config.SCHEMA_PATH.

    Returns:
        The reconstructed DatasetSchema.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    columns = [ColumnInfo(**column) for column in data["columns"]]
    return DatasetSchema(
        dataset_name=data["dataset_name"],
        n_rows=data["n_rows"],
        n_columns=data["n_columns"],
        columns=columns,
        business_rules=list(data["business_rules"]),
    )
