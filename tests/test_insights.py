"""Tests for src.llm.insights (preset reports) on the real dataset with a FakeClient."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.ask import load_inputs
from src.llm.insights import (
    BUILDERS, MAX_TABLE_ROWS, OUTLINES, build_anomaly_context, build_insight_messages, section_for_tables, build_overview_context, build_trend_context, reference_year, run_insight,
)
from src.llm.llm_client import LLMTimeoutError
from tests.test_pipeline import FakeClient


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    """The real prepared dataset."""
    return load_inputs()[0]


def _all_small(tables: dict[str, pd.DataFrame]) -> bool:
    """True when every table is non-empty and has at most MAX_TABLE_ROWS rows."""
    return all(0 < len(t) <= MAX_TABLE_ROWS for t in tables.values())


def test_overview_tables(df: pd.DataFrame) -> None:
    """Overview: 5 small tables; KPI total revenue 5,284,387.70 and realised 3,845,611.08."""
    tables = build_overview_context(df)
    assert len(tables) == 5 and _all_small(tables)
    kpi = dict(zip(tables["Key figures"]["Metric"], tables["Key figures"]["Value"], strict=True))
    assert kpi["Total revenue (all orders)"] == pytest.approx(5_284_387.70)
    assert kpi["Realised revenue (Delivered + Processing)"] == pytest.approx(3_845_611.08)
    assert kpi["Orders"] == 10_000
    share = tables["Revenue and order share by Category"]
    assert list(share.columns) == ["Category", "Revenue", "Orders", "Revenue_share_%", "Order_share_%"]
    assert share["Revenue_share_%"].sum() == pytest.approx(100, abs=0.05)
    assert len(tables["Top 5 products by revenue"]) == 5


def test_trend_tables(df: pd.DataFrame) -> None:
    """Trend: yearly YoY table, 2023 monthly table with October best, region margins."""
    tables = build_trend_context(df)
    assert _all_small(tables) and reference_year(df) == 2023
    years = tables["Revenue, profit and orders by Year (YoY % change)"]
    assert {"Year", "Revenue", "Profit", "Orders", "Revenue_YoY_%"} <= set(years.columns) and len(years) == 4
    best = tables["Best and worst month of 2023"].iloc[0]
    assert best["Month"] == 10 and best["Revenue"] == pytest.approx(243_996.98)
    regions = tables["Region comparison"]
    assert list(regions.columns) == ["Region", "Revenue", "Profit", "Orders", "Margin_%"]
    assert "Avg_order_value" in tables["Customer_Segment comparison"].columns


def test_anomaly_tables(df: pd.DataFrame) -> None:
    """Anomaly: 6 small tables; 40-50% discount band loss rate ~85.5%; largest loss is negative."""
    tables = build_anomaly_context(df)
    assert len(tables) == 6 and _all_small(tables)
    bands = tables["Loss rate and margin by Discount band"].set_index("Discount_band")
    assert list(bands.columns) == ["Orders", "Loss_rate_%", "Margin_%"]
    assert bands.loc["40-50%", "Loss_rate_%"] == pytest.approx(85.48, abs=0.05)
    assert bands.loc["0", "Loss_rate_%"] == 0
    assert tables["5 largest losses by Profit"]["Profit"].iloc[0] < 0
    outliers = tables["IQR outliers per numeric column (1.5 x IQR rule)"].set_index("Column")
    assert outliers.loc["Revenue", "Outliers"] == 1_177


def test_run_insight_returns_markdown(df: pd.DataFrame) -> None:
    """run_insight sends the tables and returns the LLM markdown."""
    client = FakeClient(["## Dataset overview\n### Sales\nText."])
    out = run_insight("overview", df, client)
    assert out.error is None and out.markdown.startswith("## Dataset overview")
    assert out.title == "Dataset overview" and len(out.tables) == 5
    user = client.calls[0]["messages"][1]["content"]
    assert "5,284,387.70" in user


def test_run_insight_friendly_error(df: pd.DataFrame) -> None:
    """An LLM timeout gives a friendly error and keeps the tables (no exception)."""
    client = FakeClient([LLMTimeoutError("The language model did not answer in time.")])
    out = run_insight("trend", df, client)
    assert out.markdown is None and out.error == "The language model did not answer in time."
    assert out.tables


def test_run_insight_unknown_kind(df: pd.DataFrame) -> None:
    """An unknown preset name raises ValueError."""
    with pytest.raises(ValueError):
        run_insight("nope", df, FakeClient([]))  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", sorted(BUILDERS))
def test_outline_covers_every_table(df: pd.DataFrame, kind: str) -> None:
    """Each preset outline covers exactly the tables its builder returns."""
    tables = BUILDERS[kind][1](df)
    assert len(section_for_tables(OUTLINES[kind], len(tables))) == len(tables)


def test_anomaly_prompt_lists_sections_in_order(df: pd.DataFrame) -> None:
    """The anomaly prompt names the 5 fixed sections in table order and forbids extra sections."""
    tables = build_anomaly_context(df)
    system, user = (m["content"] for m in build_insight_messages("Anomalies & outliers", tables, OUTLINES["anomaly"]))
    titles = ["Outlier counts", "Largest orders and losses", "Discounts and losses", "Unusual months",
              "Shipping cost vs speed"]
    positions = [system.index(f"### {t}") for t in titles]
    assert positions == sorted(positions)
    assert "write every section, no extra sections" in system.lower()
    assert "250-450 words" in system and "Use ONLY numbers that appear in the tables" in system
    assert user.count('Table for section "Largest orders and losses"') == 2


def test_section_for_tables_mismatch() -> None:
    """An outline that does not match the table count raises ValueError."""
    with pytest.raises(ValueError):
        section_for_tables((("A", 1),), 2)


def test_run_insight_normalizes_markdown(df: pd.DataFrame) -> None:
    """The report is normalised: a paragraph after a bullet gets a blank line."""
    client = FakeClient(["## Anomalies & outliers\n### Outlier counts\n- Revenue 1,177\n**What this means:** x"])
    out = run_insight("anomaly", df, client)
    assert "- Revenue 1,177\n\n**What this means:** x" in out.markdown
