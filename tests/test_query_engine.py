"""Tests for src.data.query_engine (Q1-Q5 hand-checked values, validation) and the chunked loader path."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.cleaning import clean_dataset
from src.data.loader import count_data_rows, load_dataset
from src.config import DATASET_PATH
from src.data.query_engine import aggregate, filtered_aggregate


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    """Load and clean the real dataset once for this module."""
    return clean_dataset(load_dataset())[0]


def _value(result: pd.DataFrame, keys: dict, column: str):
    """Return one cell of a result selected by group-key values."""
    mask = pd.Series(True, index=result.index)
    for name, value in keys.items():
        mask &= result[name] == value
    assert mask.sum() == 1, keys
    return result.loc[mask, column].iloc[0]


def test_q1_revenue_by_region(df: pd.DataFrame) -> None:
    """Q1: Revenue sums by Region equal the hand-checked values."""
    result = aggregate(df, ["Region"], {"Revenue": ["count", "sum", "mean", "min", "max"]})
    expected = {"Asia": 1_330_007.18, "Europe": 1_274_657.55, "Middle East": 1_348_593.22, "North America": 1_331_129.75}
    assert dict(zip(result["Region"], result["Revenue_sum"])) == pytest.approx(expected, abs=0.005)
    assert list(result.columns) == ["Region"] + [f"Revenue_{m}" for m in ("count", "sum", "mean", "min", "max")]


def test_q2_realised_2023_profit_by_category(df: pd.DataFrame) -> None:
    """Q2: realised 2023 orders total 3,201 with hand-checked category profits."""
    result = filtered_aggregate(
        df, ["Category"], {"Profit": ["count", "sum", "mean"]}, filters={"Year": [2023]}, realised_only=True
    )
    assert result["Profit_count"].sum() == 3_201
    assert _value(result, {"Category": "Electronics"}, "Profit_sum") == pytest.approx(288_419.68, abs=0.005)
    assert _value(result, {"Category": "Beauty & Health"}, "Profit_sum") == pytest.approx(18_533.84, abs=0.005)


def test_q3_europe_high_discount(df: pd.DataFrame) -> None:
    """Q3: Europe with Discount 0.3-0.5 has 696 orders and the hand-checked profits."""
    result = filtered_aggregate(
        df,
        ["Category"],
        {"Order_ID": ["count"], "Profit": ["sum"], "Profit_Margin_%": ["mean"]},
        filters={"Region": ["Europe"]},
        ranges={"Discount": (0.3, 0.5)},
    )
    assert result["Order_ID_count"].sum() == 696
    assert _value(result, {"Category": "Home & Kitchen"}, "Profit_sum") == pytest.approx(-885.00, abs=0.005)
    assert _value(result, {"Category": "Electronics"}, "Profit_sum") == pytest.approx(1_542.16, abs=0.005)


def test_q4_shipping_by_method(df: pd.DataFrame) -> None:
    """Q4: Shipping cost means by method and Shipping_Days means within 11.3-11.6."""
    result = aggregate(
        df, ["Shipping_Method"], {"Shipping_Cost": ["mean", "min", "max"], "Shipping_Days": ["mean", "min", "max"]}
    )
    assert _value(result, {"Shipping_Method": "Overnight"}, "Shipping_Cost_mean") == pytest.approx(75.07, abs=0.005)
    assert _value(result, {"Shipping_Method": "Economy"}, "Shipping_Cost_mean") == pytest.approx(6.09, abs=0.005)
    assert result["Shipping_Days_mean"].between(11.3, 11.6).all()


def test_q5_segments_by_year(df: pd.DataFrame) -> None:
    """Q5: VIP/Premium revenue by Year for 2022-2023 equals the hand-checked values."""
    result = filtered_aggregate(
        df,
        ["Year", "Customer_Segment"],
        {"Revenue": ["count", "sum"]},
        filters={"Customer_Segment": ["VIP", "Premium"]},
        ranges={"Order_Date": ("2022-01-01", "2023-12-31")},
    )
    premium_2023 = {"Year": 2023, "Customer_Segment": "Premium"}
    assert _value(result, premium_2023, "Revenue_count") == 843
    assert _value(result, premium_2023, "Revenue_sum") == pytest.approx(385_254.28, abs=0.005)
    assert _value(result, {"Year": 2022, "Customer_Segment": "VIP"}, "Revenue_sum") == pytest.approx(146_060.77, abs=0.005)
    assert set(result["Year"]) == {2022, 2023}


def test_unknown_column_raises(df: pd.DataFrame) -> None:
    """Unknown group_by, metric or filter columns raise ValueError naming the column."""
    with pytest.raises(ValueError, match="Continent"):
        aggregate(df, ["Continent"], {"Revenue": ["sum"]})
    with pytest.raises(ValueError, match="Sales"):
        aggregate(df, ["Region"], {"Sales": ["sum"]})
    with pytest.raises(ValueError, match="Planet"):
        filtered_aggregate(df, ["Region"], {"Revenue": ["sum"]}, filters={"Planet": ["Earth"]})


def test_unknown_metric_raises(df: pd.DataFrame) -> None:
    """An unknown metric name raises ValueError listing the allowed metrics."""
    with pytest.raises(ValueError, match="median"):
        aggregate(df, ["Region"], {"Revenue": ["median"]})


def test_empty_group_by_raises(df: pd.DataFrame) -> None:
    """An empty group_by list raises ValueError."""
    with pytest.raises(ValueError, match="group_by"):
        aggregate(df, [], {"Revenue": ["sum"]})


def test_sum_on_text_raises(df: pd.DataFrame) -> None:
    """sum on a categorical column raises ValueError."""
    with pytest.raises(ValueError, match="numeric"):
        aggregate(df, ["Region"], {"Country": ["sum"]})


def test_empty_filter_result(df: pd.DataFrame) -> None:
    """A filter matching no rows returns an empty DataFrame with the right columns."""
    result = filtered_aggregate(df, ["Region"], {"Revenue": ["sum", "mean"]}, filters={"Year": [1999]})
    assert result.empty
    assert list(result.columns) == ["Region", "Revenue_sum", "Revenue_mean"]
    assert "elapsed_ms" in result.attrs


def test_elapsed_ms_and_log(df: pd.DataFrame, caplog: pytest.LogCaptureFixture) -> None:
    """Results carry attrs['elapsed_ms'] and one INFO log line is written."""
    with caplog.at_level("INFO", logger="src.data.query_engine"):
        result = aggregate(df, ["Region"], {"Revenue": ["sum"]})
    assert result.attrs["elapsed_ms"] >= 0
    lines = [r.getMessage() for r in caplog.records if r.name == "src.data.query_engine"]
    assert len(lines) == 1
    assert lines[0].startswith("query=aggregate rows_in=10000 rows_out=4 elapsed_ms=")


def test_input_not_mutated(df: pd.DataFrame) -> None:
    """Queries leave the source DataFrame unchanged."""
    before = df.copy(deep=True)
    filtered_aggregate(df, ["Region"], {"Revenue": ["sum"]}, filters={"Region": ["Asia"]}, realised_only=True)
    pd.testing.assert_frame_equal(df, before)


def test_count_data_rows() -> None:
    """The cheap line count finds the 10,000 data rows."""
    assert count_data_rows(DATASET_PATH) == 10_000


def test_chunked_load_matches_normal() -> None:
    """A tiny threshold forces chunked reading (several chunks) and gives the same frame."""
    normal = load_dataset()
    chunked = load_dataset(large_threshold=10, chunk_size=1_500)
    pd.testing.assert_frame_equal(chunked, normal)
