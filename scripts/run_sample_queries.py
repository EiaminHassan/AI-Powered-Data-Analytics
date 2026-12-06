"""Run the five M2 sample queries with the query engine and write docs/sample_queries.md.

Run from the project root: python -m scripts.run_sample_queries
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.config import DATASET_PATH, DOCS_DIR, PROJECT_ROOT
from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.data.query_engine import aggregate, filtered_aggregate

OUTPUT_PATH = DOCS_DIR / "sample_queries.md"


@dataclass(frozen=True)
class SampleQuery:
    """One sample query: an id, a plain-English question, the engine mode and its keyword arguments."""

    qid: str
    question: str
    mode: str  # "aggregate" or "filtered"
    kwargs: dict[str, Any]


SAMPLE_QUERIES: tuple[SampleQuery, ...] = (
    SampleQuery(
        "Q1", "Order count and total, average, smallest and largest revenue by region (all orders).", "aggregate",
        {"group_by": ["Region"], "metrics": {"Revenue": ["count", "sum", "mean", "min", "max"]}},
    ),
    SampleQuery(
        "Q2", "Realised profit (Delivered + Processing) by category in 2023: orders, total and average.", "filtered",
        {"group_by": ["Category"], "metrics": {"Profit": ["count", "sum", "mean"]},
         "filters": {"Year": [2023]}, "realised_only": True},
    ),
    SampleQuery(
        "Q3", "Europe orders with a 30-50% discount: orders, total profit and average margin by category.", "filtered",
        {"group_by": ["Category"],
         "metrics": {"Order_ID": ["count"], "Profit": ["sum"], "Profit_Margin_%": ["mean"]},
         "filters": {"Region": ["Europe"]}, "ranges": {"Discount": (0.3, 0.5)}},
    ),
    SampleQuery(
        "Q4", "Average, minimum and maximum shipping cost and shipping days by shipping method.", "aggregate",
        {"group_by": ["Shipping_Method"],
         "metrics": {"Shipping_Cost": ["mean", "min", "max"], "Shipping_Days": ["mean", "min", "max"]}},
    ),
    SampleQuery(
        "Q5", "VIP and Premium revenue by year and segment for orders dated 2022-01-01 to 2023-12-31.", "filtered",
        {"group_by": ["Year", "Customer_Segment"], "metrics": {"Revenue": ["count", "sum"]},
         "filters": {"Customer_Segment": ["VIP", "Premium"]},
         "ranges": {"Order_Date": ("2022-01-01", "2023-12-31")}},
    ),
)


def run_query(df: pd.DataFrame, query: SampleQuery) -> pd.DataFrame:
    """Execute one sample query with the engine.

    Args:
        df: Cleaned dataset.
        query: The query to run.

    Returns:
        The engine result (with attrs["elapsed_ms"]).
    """
    func = aggregate if query.mode == "aggregate" else filtered_aggregate
    return func(df, **query.kwargs)


def engine_call(query: SampleQuery) -> str:
    """Render the engine call as Python source text.

    Args:
        query: The query to render.

    Returns:
        e.g. 'aggregate(df, group_by=[...], metrics={...})'.
    """
    func = "aggregate" if query.mode == "aggregate" else "filtered_aggregate"
    args = ",\n    ".join(f"{key}={value!r}" for key, value in query.kwargs.items())
    return f"{func}(\n    df,\n    {args},\n)"


def _format_cell(value: Any) -> str:
    """Format a table cell: thousands separators, floats to 2 dp.

    Args:
        value: Cell value.

    Returns:
        Display text.
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int) or (hasattr(value, "dtype") and pd.api.types.is_integer_dtype(value.dtype)):
        return f"{int(value):,}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def to_markdown(result: pd.DataFrame, key_columns: list[str]) -> str:
    """Render a result as a Markdown table (no tabulate dependency).

    Args:
        result: Engine output.
        key_columns: Group keys; shown as plain text (so Year is not written as 2,023).

    Returns:
        Markdown table text.
    """
    header = "| " + " | ".join(result.columns) + " |"
    align = "|" + "|".join("---" if c in key_columns else "---:" for c in result.columns) + "|"
    rows = [
        "| " + " | ".join(str(v) if c in key_columns else _format_cell(v) for c, v in row.items()) + " |"
        for row in result.astype(object).to_dict("records")
    ]
    return "\n".join([header, align, *rows])


def query_section(query: SampleQuery, result: pd.DataFrame) -> str:
    """Markdown section for one query.

    Args:
        query: The sample query.
        result: Its engine output.

    Returns:
        Markdown text.
    """
    return "\n".join([
        f"## {query.qid}. {query.question}",
        "",
        f"Mode: **{query.mode}**. Rows returned: {len(result):,}. Elapsed: **{result.attrs['elapsed_ms']:.2f} ms**.",
        "",
        "```python",
        engine_call(query),
        "```",
        "",
        to_markdown(result, query.kwargs["group_by"]),
        "",
    ])


def build_document(sections: list[str], n_rows: int) -> str:
    """Assemble the whole Markdown document.

    Args:
        sections: One section per query.
        n_rows: Rows in the cleaned dataset.

    Returns:
        Markdown text (no run date, so reruns differ only in timings).
    """
    intro = [
        "# Sample queries (M2): query engine results",
        "",
        f"Generated by `python -m scripts.run_sample_queries` from "
        f"`{DATASET_PATH.relative_to(PROJECT_ROOT)}` ({n_rows:,} rows after cleaning). Do not edit by hand.",
        "",
        "Engine: `src/data/query_engine.py` (pure pandas, in memory). Metrics: count, sum, mean, min, max. "
        "Floats are rounded to 2 dp. Filters and ranges are applied before aggregation; ranges are inclusive. "
        "`realised_only=True` keeps Delivered and Processing orders only. "
        "Elapsed times are single runs on the machine that generated this file and vary between runs.",
        "",
    ]
    return "\n".join(intro + sections)


def main() -> None:
    """Load, clean, run the five queries, print them and write docs/sample_queries.md.

    Returns:
        None.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    df, _ = clean_dataset(load_dataset())
    sections = []
    for query in SAMPLE_QUERIES:
        result = run_query(df, query)
        print(f"\n{query.qid}: {query.question}")
        print(result.to_string(index=False))
        print(f"elapsed_ms={result.attrs['elapsed_ms']:.2f}")
        sections.append(query_section(query, result))
    OUTPUT_PATH.write_text(build_document(sections, len(df)), encoding="utf-8")
    print(f"\nSample queries written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
