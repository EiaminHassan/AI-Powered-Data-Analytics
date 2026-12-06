"""In-memory pandas query engine: validated group-by aggregations with optional filters.

Two modes:
    (a) aggregate: group by one or more columns and compute several metrics per column.
    (b) filtered_aggregate: apply category filters, inclusive ranges and the revenue
        policy first, then aggregate.
Every call is timed with time.perf_counter, logged as one INFO line and the time is
stored in result.attrs["elapsed_ms"]. No database is used.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd

from src.config import REALISED_STATUSES

logger = logging.getLogger(__name__)

ALLOWED_METRICS: tuple[str, ...] = ("count", "sum", "mean", "min", "max")
NUMERIC_ONLY_METRICS: tuple[str, ...] = ("sum", "mean")


def _check_columns(df: pd.DataFrame, columns: list[str], role: str) -> None:
    """Raise ValueError if any column is not in the DataFrame.

    Args:
        df: Source DataFrame.
        columns: Column names to check.
        role: Where the names came from (used in the message), e.g. "group_by".

    Returns:
        None.

    Raises:
        ValueError: If a column is unknown.
    """
    unknown = [c for c in columns if c not in df.columns]
    if unknown:
        raise ValueError(f"Unknown column(s) in {role}: {unknown}. Available columns: {list(df.columns)}")


def _validate(df: pd.DataFrame, group_by: list[str], metrics: dict[str, list[str]]) -> None:
    """Validate group_by and metrics before running a query.

    Args:
        df: Source DataFrame.
        group_by: Columns to group by (must be a non-empty list).
        metrics: Column -> list of metric names.

    Returns:
        None.

    Raises:
        ValueError: On empty group_by or metrics, unknown columns or metrics, or sum/mean on a non-numeric column.
    """
    if not isinstance(group_by, list) or not group_by:
        raise ValueError("group_by must be a non-empty list of column names.")
    if not metrics:
        raise ValueError("metrics must name at least one column and metric.")
    _check_columns(df, group_by, "group_by")
    _check_columns(df, list(metrics), "metrics")
    for column, names in metrics.items():
        if not names:
            raise ValueError(f"No metrics given for column {column!r}.")
        bad = [m for m in names if m not in ALLOWED_METRICS]
        if bad:
            raise ValueError(f"Unknown metric(s) {bad} for {column!r}. Allowed metrics: {list(ALLOWED_METRICS)}")
        numeric = pd.api.types.is_numeric_dtype(df[column]) and not isinstance(df[column].dtype, pd.CategoricalDtype)
        needs_numeric = [m for m in names if m in NUMERIC_ONLY_METRICS]
        if needs_numeric and not numeric:
            raise ValueError(f"Metric(s) {needs_numeric} need a numeric column; {column!r} is {df[column].dtype}.")


def _output_columns(group_by: list[str], metrics: dict[str, list[str]]) -> list[str]:
    """Names of the result columns in output order.

    Args:
        group_by: Group key columns.
        metrics: Column -> metric names.

    Returns:
        group_by followed by "<Column>_<metric>" names.
    """
    return group_by + [f"{column}_{metric}" for column, names in metrics.items() for metric in names]


def _run_aggregation(df: pd.DataFrame, group_by: list[str], metrics: dict[str, list[str]]) -> pd.DataFrame:
    """Group, aggregate, flatten, round and sort (no validation or timing).

    Args:
        df: Rows to aggregate (may be empty).
        group_by: Group key columns.
        metrics: Column -> metric names.

    Returns:
        Flat DataFrame with one row per group.
    """
    columns = _output_columns(group_by, metrics)
    if df.empty:
        return pd.DataFrame(columns=columns)
    grouped = df.groupby(group_by, observed=True, sort=True).agg(metrics)
    grouped.columns = [f"{column}_{metric}" for column, metric in grouped.columns]
    result = grouped.reset_index()[columns]
    float_cols = result.select_dtypes(include="float").columns
    result[float_cols] = result[float_cols].round(2)
    return result.sort_values(group_by, ignore_index=True)


def _finish(result: pd.DataFrame, mode: str, rows_in: int, start: float) -> pd.DataFrame:
    """Record and log the elapsed time of a query.

    Args:
        result: Query output.
        mode: "aggregate" or "filtered".
        rows_in: Rows in the input DataFrame.
        start: time.perf_counter() value taken at the start of the call.

    Returns:
        The same DataFrame with attrs["elapsed_ms"] set.
    """
    elapsed_ms = (time.perf_counter() - start) * 1000
    result.attrs["elapsed_ms"] = round(elapsed_ms, 2)
    logger.info("query=%s rows_in=%d rows_out=%d elapsed_ms=%.2f", mode, rows_in, len(result), elapsed_ms)
    return result


def aggregate(df: pd.DataFrame, group_by: list[str], metrics: dict[str, list[str]]) -> pd.DataFrame:
    """Mode (a): group by columns and compute several metrics.

    Args:
        df: Source DataFrame (not modified).
        group_by: Non-empty list of columns to group by.
        metrics: Column -> metrics from ALLOWED_METRICS, e.g. {"Revenue": ["sum", "mean"]}.

    Returns:
        Flat DataFrame: group keys then "<Column>_<metric>" columns, floats rounded to 2 dp,
        sorted by the group keys, with attrs["elapsed_ms"].

    Raises:
        ValueError: On invalid columns or metrics.
    """
    start = time.perf_counter()
    _validate(df, group_by, metrics)
    return _finish(_run_aggregation(df, group_by, metrics), "aggregate", len(df), start)


def _range_mask(series: pd.Series, bounds: tuple[Any, Any]) -> pd.Series:
    """Inclusive range mask; either bound may be None for an open end.

    Args:
        series: Numeric or datetime column.
        bounds: (low, high); for datetime columns the bounds may be date strings.

    Returns:
        Boolean mask of rows within the bounds.

    Raises:
        ValueError: If bounds is not a pair.
    """
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(f"Range bounds must be a (low, high) pair, got {bounds!r}.")
    low, high = bounds
    if pd.api.types.is_datetime64_any_dtype(series):
        low = pd.Timestamp(low) if low is not None else None
        high = pd.Timestamp(high) if high is not None else None
    mask = pd.Series(True, index=series.index)
    if low is not None:
        mask &= series >= low
    if high is not None:
        mask &= series <= high
    return mask


def apply_filters(
    df: pd.DataFrame,
    filters: dict[str, list] | None = None,
    ranges: dict[str, tuple] | None = None,
    realised_only: bool = False,
) -> pd.DataFrame:
    """Keep rows matching category filters, inclusive ranges and the revenue policy.

    Args:
        df: Source DataFrame (not modified).
        filters: Column -> allowed values (isin).
        ranges: Column -> (low, high), inclusive; dates allowed for datetime columns.
        realised_only: Keep only Order_Status in config.REALISED_STATUSES.

    Returns:
        The filtered rows (a new DataFrame).

    Raises:
        ValueError: On unknown columns or malformed ranges.
    """
    filters, ranges = filters or {}, ranges or {}
    _check_columns(df, list(filters), "filters")
    _check_columns(df, list(ranges), "ranges")
    mask = pd.Series(True, index=df.index)
    for column, values in filters.items():
        mask &= df[column].isin(list(values))
    for column, bounds in ranges.items():
        mask &= _range_mask(df[column], bounds)
    if realised_only:
        _check_columns(df, ["Order_Status"], "realised_only")
        mask &= df["Order_Status"].isin(REALISED_STATUSES)
    return df.loc[mask]


def filtered_aggregate(
    df: pd.DataFrame,
    group_by: list[str],
    metrics: dict[str, list[str]],
    filters: dict[str, list] | None = None,
    ranges: dict[str, tuple] | None = None,
    realised_only: bool = False,
) -> pd.DataFrame:
    """Mode (b): filter first, then aggregate.

    Args:
        df: Source DataFrame (not modified).
        group_by: Non-empty list of columns to group by.
        metrics: Column -> metrics from ALLOWED_METRICS.
        filters: Column -> allowed values.
        ranges: Column -> inclusive (low, high).
        realised_only: Keep only realised orders (Delivered, Processing).

    Returns:
        Same shape as aggregate(); an empty DataFrame with the right columns if no rows match.

    Raises:
        ValueError: On invalid columns, metrics or ranges.
    """
    start = time.perf_counter()
    _validate(df, group_by, metrics)
    subset = apply_filters(df, filters, ranges, realised_only)
    return _finish(_run_aggregation(subset, group_by, metrics), "filtered", len(df), start)
