"""Tests for src.ui.filters (apply_filters, describe_filters) and the Overview KPIs."""

from __future__ import annotations

import pytest

from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.ui.filters import FilterState, apply_filters, describe_filters
from src.ui.tab_overview import compute_kpis


@pytest.fixture(scope="module")
def df():
    """The full cleaned dataset (10,000 rows)."""
    clean, _ = clean_dataset(load_dataset())
    return clean


def test_defaults_keep_realised_rows(df) -> None:
    """Default filters keep the 7,235 realised orders."""
    out = apply_filters(df, FilterState())
    assert len(out) == 7_235
    assert out["Is_Realised"].all()


def test_all_statuses_keep_everything(df) -> None:
    """With include_all_statuses every one of the 10,000 rows is kept."""
    assert len(apply_filters(df, FilterState(include_all_statuses=True))) == 10_000


def test_region_filter(df) -> None:
    """Region = Europe with all statuses keeps 2,446 rows."""
    assert len(apply_filters(df, FilterState(regions=["Europe"], include_all_statuses=True))) == 2_446


def test_year_filter(df) -> None:
    """Year 2023 with all statuses keeps 4,375 rows."""
    assert len(apply_filters(df, FilterState(years=[2023], include_all_statuses=True))) == 4_375


def test_combined_filters_and_no_mutation(df) -> None:
    """Several filters combine with AND and the input frame is unchanged."""
    state = FilterState(years=[2024], regions=["Asia"], countries=["Japan"], categories=["Electronics"],
                        segments=["VIP"])
    out = apply_filters(df, state)
    assert len(df) == 10_000
    assert set(out["Country"].astype("str")) <= {"Japan"}
    assert set(out["Customer_Segment"].astype("str")) <= {"VIP"}
    assert out["Is_Realised"].all()


def test_describe_filters() -> None:
    """describe_filters names years as a range, regions and the status scope."""
    state = FilterState(years=[2024, 2023], regions=["Europe"])
    assert describe_filters(state) == "Years: 2023-2024 · Region: Europe · realised orders"


def test_describe_filters_defaults_and_lists() -> None:
    """No selection reads 'All data'; gaps in years and several values are listed."""
    assert describe_filters(FilterState(include_all_statuses=True)) == "All data · all orders"
    state = FilterState(years=[2021, 2023], categories=["Clothing", "Electronics"], segments=["VIP"])
    assert describe_filters(state) == (
        "Years: 2021, 2023 · Categories: Clothing, Electronics · Segment: VIP · realised orders"
    )


def test_kpis(df) -> None:
    """KPIs on all orders: 10,000 orders, margin = profit / revenue, AOV = revenue / orders."""
    k = compute_kpis(apply_filters(df, FilterState(include_all_statuses=True)))
    assert k["orders"] == 10_000
    assert k["margin_pct"] == pytest.approx(k["profit"] / k["revenue"] * 100)
    assert k["avg_order_value"] == pytest.approx(k["revenue"] / 10_000)
    assert 0 < k["customers"] <= 10_000


def test_kpis_empty(df) -> None:
    """KPIs of an empty frame are zeros, not errors."""
    k = compute_kpis(df.iloc[0:0])
    assert k["orders"] == 0 and k["margin_pct"] == 0.0 and k["avg_order_value"] == 0.0
