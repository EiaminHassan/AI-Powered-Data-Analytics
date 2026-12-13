"""Tests for D5 comparative analysis: slices, KPIs against a pandas truth table, comparison rules, facts,
the grounded narrative (mocked LLM), the comparison charts and the comparison report."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.export.feature_reports import build_comparison_report, comparison_file_stem
from src.export.pdf_report import build_pdf_with_outline
from src.features.comparison import (
    PRESETS, compare, comparison_facts, kpi_display_table, run_comparison_narrative,
)
from src.features.slices import SliceSpec, apply_slice, comparison_frame, ignored_filters_note, kpis
from src.llm.llm_client import LLMRateLimitError
from src.llm.narrative_trim import TRIM_NOTE
from src.ui.advanced_widgets import BAD_CSS, GOOD_CSS, kpi_styles
from src.viz.compare_charts import COLOR_A, COLOR_B, FIGURES, static_chart_png
from tests.test_pipeline import FakeClient

SETTINGS = SimpleNamespace(provider="fake", model="fake-model")

# Truth table: computed once with plain pandas on the CSV (realised = Delivered + Processing; margin = total
# profit / total revenue; return rate = Returned / all orders of the slice), independent of src.features.
TRUTH: dict[tuple[str, str], dict[str, float]] = {
    ("Year", "2023"): {"all_orders": 4375, "realised_orders": 3201, "revenue": 1641073.51, "profit": 455519.39,
                       "margin_pct": 27.7574, "aov": 512.6753, "avg_discount_pct": 17.5836,
                       "return_rate_pct": 17.8057, "avg_shipping_days": 11.3955, "unique_customers": 2553},
    ("Year", "2024"): {"all_orders": 2042, "realised_orders": 1468, "revenue": 849607.41, "profit": 222747.33,
                       "margin_pct": 26.2177, "aov": 578.7516, "avg_discount_pct": 17.9666,
                       "return_rate_pct": 19.2948, "avg_shipping_days": 11.5238, "unique_customers": 1342},
    ("Region", "Europe"): {"all_orders": 2446, "realised_orders": 1771, "revenue": 939584.46, "profit": 249353.36,
                           "margin_pct": 26.5387, "aov": 530.5389, "avg_discount_pct": 18.0915,
                           "return_rate_pct": 19.0924, "avg_shipping_days": 9.4585, "unique_customers": 1578},
    ("Region", "North America"): {"all_orders": 2602, "realised_orders": 1891, "revenue": 981620.66,
                                  "profit": 268759.13, "margin_pct": 27.3791, "aov": 519.1014,
                                  "avg_discount_pct": 17.5754, "return_rate_pct": 17.9477,
                                  "avg_shipping_days": 6.4669, "unique_customers": 1652},
    ("Category", "Electronics"): {"all_orders": 1977, "realised_orders": 1446, "revenue": 2473554.93,
                                  "profit": 686526.44, "margin_pct": 27.7546, "aov": 1710.6189,
                                  "avg_discount_pct": 17.6314, "return_rate_pct": 17.2484,
                                  "avg_shipping_days": 11.3603, "unique_customers": 1319},
    ("Category", "Home & Kitchen"): {"all_orders": 2008, "realised_orders": 1444, "revenue": 647606.13,
                                     "profit": 170740.73, "margin_pct": 26.3649, "aov": 448.4807,
                                     "avg_discount_pct": 18.1198, "return_rate_pct": 18.9243,
                                     "avg_shipping_days": 11.5118, "unique_customers": 1316},
}
ALL_ORDERS_REVENUE = {("Year", "2023"): 2308640.02, ("Year", "2024"): 1147842.31, ("Region", "Europe"): 1274657.55,
                      ("Region", "North America"): 1331129.75, ("Category", "Electronics"): 3382028.46,
                      ("Category", "Home & Kitchen"): 892842.02}
GOOD_NARRATIVE = """## Summary
Year 2023 had higher realised revenue than 2024. Margin was also higher in 2023.
## Key differences
- Revenue (realised): 2023 1,641,073.51 vs 2024 849,607.41.
- Profit (realised): 455,519.39 vs 222,747.33.
- Margin: 27.8% vs 26.2%.
## Likely drivers
- Consistent with a higher Electronics share in 2024 (67.9%).
## Recommendation
- Review the discount policy: the average discount was 18.0% in 2024."""


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    """The cleaned dataset (all statuses)."""
    return clean_dataset(load_dataset())[0]


@pytest.fixture(scope="module")
def years(data: pd.DataFrame):
    """The 2023 vs 2024 comparison on all data."""
    return compare(comparison_frame(data, {}, "Year"), *PRESETS["2023 vs 2024"])


@pytest.mark.parametrize("dim_value", list(TRUTH))
def test_kpis_match_truth_table(data: pd.DataFrame, dim_value: tuple[str, str]) -> None:
    """kpis() on realised data match the pandas truth table, including all-orders and realised counts."""
    got = kpis(apply_slice(data, SliceSpec(*dim_value)))
    for key, expected in TRUTH[dim_value].items():
        assert got[key] == pytest.approx(expected, abs=1e-4), key


@pytest.mark.parametrize("dim_value", list(ALL_ORDERS_REVENUE))
def test_kpis_all_statuses_toggle(data: pd.DataFrame, dim_value: tuple[str, str]) -> None:
    """With the toggle on, revenue uses all orders; the return rate and counts do not change."""
    sliced = apply_slice(data, SliceSpec(*dim_value))
    got = kpis(sliced, include_all_statuses=True)
    assert got["revenue"] == pytest.approx(ALL_ORDERS_REVENUE[dim_value], abs=0.01)
    assert got["return_rate_pct"] == pytest.approx(TRUTH[dim_value]["return_rate_pct"], abs=1e-4)
    assert got["all_orders"] == TRUTH[dim_value]["all_orders"]
    assert got["aov"] == pytest.approx(ALL_ORDERS_REVENUE[dim_value] / TRUTH[dim_value]["all_orders"])


def test_slice_label() -> None:
    """Slice labels read "Dimension: value" and values are stored as text."""
    assert SliceSpec("Region", "Europe").label() == "Region: Europe"
    assert SliceSpec("Year", 2023).value == "2023"
    with pytest.raises(ValueError):
        SliceSpec("Product_Name", "x")


def test_percent_difference_is_relative_to_b(years) -> None:
    """The % difference is (A - B) / B * 100 and the higher slice is named."""
    row = years.kpi_table.set_index("Key").loc["revenue"]
    assert row["Difference_%_vs_B"] == pytest.approx((1641073.51 - 849607.41) / 849607.41 * 100)
    assert row["Higher"] == "2023"
    assert kpi_display_table(years).set_index("KPI").loc["Revenue (realised)", "% difference vs B"] == "+93.2%"


def test_period_trend_aligns_twelve_months(years) -> None:
    """A Year comparison overlays 12 months (Jan..Dec) with both slices on the same rows."""
    assert years.trend["Period"].tolist()[:3] == ["Jan", "Feb", "Mar"] and len(years.trend) == 12
    assert years.trend["A"].sum() == pytest.approx(1641073.51, abs=0.01)
    assert years.trend_axis == "Month of year"


def test_quarter_trend_aligns_three_months(data: pd.DataFrame) -> None:
    """A Year-Quarter comparison overlays the 3 months of each quarter."""
    out = compare(comparison_frame(data, {}, "Year-Quarter"), SliceSpec("Year-Quarter", "2023-Q1"),
                  SliceSpec("Year-Quarter", "2024-Q1"))
    assert len(out.trend) == 3 and out.error is None


def test_sidebar_filter_on_compared_dimension_is_ignored(data: pd.DataFrame) -> None:
    """With Year = 2024 in the sidebar, 2023 vs 2024 still works; other sidebar filters still apply."""
    frame = comparison_frame(data, {"Year": [2024], "Region": ["Europe"]}, "Year")
    out = compare(frame, *PRESETS["2023 vs 2024"])
    assert out.error is None and out.kpis_a["all_orders"] > 0
    assert set(frame["Region"].astype(str)) == {"Europe"}
    assert ignored_filters_note("Year", {"Year": [2024]}) == "Sidebar filters apply, except Year."
    region_frame = comparison_frame(data, {"Country": ["France"]}, "Region")
    assert compare(region_frame, *PRESETS["Europe vs North America"]).error is None


def test_identical_and_empty_slices_are_refused(data: pd.DataFrame) -> None:
    """Identical slices and an empty slice are refused with a message, without tables."""
    frame = comparison_frame(data, {}, "Region")
    same = compare(frame, SliceSpec("Region", "Europe"), SliceSpec("Region", "Europe"))
    assert same.error and "identical" in same.error and same.kpi_table.empty
    empty = compare(frame, SliceSpec("Region", "Europe"), SliceSpec("Region", "Atlantis"))
    assert empty.error and "no orders" in empty.error
    assert comparison_facts(empty) == []


def test_small_sample_warning(data: pd.DataFrame) -> None:
    """A slice with fewer than 30 realised orders gets a small-sample warning."""
    frame = comparison_frame(data, {"Country": ["Singapore"], "Year": [2021]}, "Category")
    out = compare(frame, SliceSpec("Category", "Electronics"), SliceSpec("Category", "Clothing"))
    assert out.error is None and any("Small sample" in w for w in out.warnings)
    assert not compare(comparison_frame(data, {}, "Year"), *PRESETS["2023 vs 2024"]).warnings


def test_mix_uses_region_for_category_comparisons(data: pd.DataFrame) -> None:
    """Category comparisons show the Region mix; shares add up to 100 and movers are the 3 largest shifts."""
    out = compare(comparison_frame(data, {}, "Category"), *PRESETS["Electronics vs Home & Kitchen"])
    assert out.mix_dimension == "Region"
    assert out.mix_table["A_share_%"].sum() == pytest.approx(100.0)
    assert len(out.movers) == 3
    assert out.movers["Difference_pp"].abs().tolist() == sorted(out.movers["Difference_pp"].abs(), reverse=True)


def test_facts_contain_no_unformatted_floats(years) -> None:
    """Every fact number has at most 2 decimals, money has separators, and no NaN appears."""
    facts = comparison_facts(years)
    text = " ".join(facts)
    assert not re.search(r"\d\.\d{3,}", text) and "nan" not in text.lower()
    assert "1,641,073.51" in text and "27.8%" in text
    assert any(f.startswith("Revenue-mix shift #1") for f in facts)


def test_narrative_verified(years) -> None:
    """A narrative that only uses listed facts passes the check without a re-ask."""
    client = FakeClient([GOOD_NARRATIVE])
    out = run_comparison_narrative(years, client, "All data · realised orders")
    assert out.check_status == "verified" and len(client.calls) == 1
    assert "FACTS (computed by code" in client.calls[0]["messages"][1]["content"]


def test_narrative_with_made_up_percent_is_caught_and_trimmed(years) -> None:
    """A made-up % is caught, re-asked once, and trimmed with the existing note when it stays."""
    bad = GOOD_NARRATIVE.replace("- Margin: 27.8% vs 26.2%.", "- Margin fell by 12.3% in 2024.")
    client = FakeClient([bad, bad])
    out = run_comparison_narrative(years, client, "All data · realised orders")
    assert "12.3%" in out.issues and len(client.calls) == 2
    assert out.check_status == "trimmed" and "12.3%" not in out.markdown and TRIM_NOTE in out.markdown
    assert "12.3%" in client.calls[1]["messages"][-1]["content"]


def test_narrative_corrected_after_reask(years) -> None:
    """A second, grounded answer gives the status "corrected"."""
    bad = GOOD_NARRATIVE.replace("27.8%", "29.9%")
    out = run_comparison_narrative(years, FakeClient([bad, GOOD_NARRATIVE]), "All data · realised orders")
    assert out.check_status == "corrected" and "29.9%" not in out.markdown


def test_llm_failure_keeps_tables_and_charts(years) -> None:
    """An LLM error gives "Narrative unavailable: ..." while tables, charts and the report still build."""
    out = run_comparison_narrative(years, FakeClient([LLMRateLimitError("Rate limit reached.")]), "All data")
    assert out.markdown is None and out.error == "Narrative unavailable: Rate limit reached."
    assert not years.kpi_table.empty
    for chart_id, build in FIGURES.items():
        assert build(years).data, chart_id
    _, outline = build_pdf_with_outline(build_comparison_report(years, load_dataset(), "All data", SETTINGS))
    assert sum(1 for part in outline if part.startswith("chart image")) == 4


def test_chart_colours_fixed(years) -> None:
    """Slice A is palette[0] and slice B palette[1] in every comparison chart; static PNGs build."""
    for chart_id, build in FIGURES.items():
        colors = [getattr(t.marker, "color", None) if t.type == "bar" else t.line.color for t in build(years).data]
        assert colors[:2] == [COLOR_A, COLOR_B], chart_id
        assert static_chart_png(years, chart_id)[:4] == b"\x89PNG"


def test_kpi_styles_colour_only_unambiguous_rows(data: pd.DataFrame, years) -> None:
    """Revenue/profit/margin up are green, return rate down is green, discount and AOV stay neutral."""
    css = kpi_styles(years, kpi_display_table(years))
    rows = dict(zip(years.kpi_table["Key"], css["Difference (A - B)"], strict=True))
    assert rows["revenue"] == GOOD_CSS and rows["margin_pct"] == GOOD_CSS
    assert rows["return_rate_pct"] == GOOD_CSS  # 2023 returns are lower than 2024
    assert rows["avg_discount_pct"] == "" and rows["aov"] == ""
    a, b = PRESETS["2023 vs 2024"]
    reverse = compare(comparison_frame(data, {}, "Year"), b, a)
    rows = dict(zip(reverse.kpi_table["Key"], kpi_styles(reverse, kpi_display_table(reverse))["Difference (A - B)"],
                    strict=True))
    assert rows["revenue"] == BAD_CSS and rows["return_rate_pct"] == BAD_CSS


def test_comparison_file_stem(data: pd.DataFrame) -> None:
    """File names read compare_<A>_vs_<B>_<time> with safe characters."""
    out = compare(comparison_frame(data, {}, "Category"), *PRESETS["Electronics vs Home & Kitchen"])
    assert comparison_file_stem(out, "20261207-1432") == "compare_Electronics_vs_Home_Kitchen_20261207-1432"


def test_foreign_currency_triggers_reask_and_is_stripped(years) -> None:
    """A euro sign triggers the re-ask; if it stays, the symbol is removed and the checked number kept."""
    euro = GOOD_NARRATIVE.replace("2023 1,641,073.51", "2023 €1,641,073.51")
    client = FakeClient([euro, euro])
    out = run_comparison_narrative(years, client, "All data · realised orders")
    assert any("€" in issue for issue in out.issues) and len(client.calls) == 2
    assert "€" not in out.markdown and "1,641,073.51" in out.markdown and out.check_status == "corrected"


def test_filters_note_names_only_active_sidebar_filters() -> None:
    """"except X" appears only when X is set in the sidebar; otherwise the note is just "Sidebar filters apply."."""
    assert ignored_filters_note("Year", {}) == "Sidebar filters apply."
    assert ignored_filters_note("Region", {"Region": [], "Year": [2024]}) == "Sidebar filters apply."
    assert ignored_filters_note("Region", {"Country": ["France"]}) == "Sidebar filters apply, except Country."
    assert ignored_filters_note("Region", {"Region": ["Europe"], "Country": ["France"]}) == (
        "Sidebar filters apply, except Region and Country.")


def test_missing_heading_after_reask_is_not_verified(years) -> None:
    """A heading still missing after the re-ask gives "unverified", never "verified" or "corrected"."""
    no_heading = GOOD_NARRATIVE.replace("## Likely drivers\n", "")
    client = FakeClient([no_heading, no_heading])
    out = run_comparison_narrative(years, client, "All data · realised orders")
    assert len(client.calls) == 2 and "missing heading '## Likely drivers'" in out.issues
    assert out.check_status == "unverified"


def test_failed_reask_is_not_verified(years) -> None:
    """A first answer with a problem and a failed re-ask keeps the text but is not "verified"."""
    no_heading = GOOD_NARRATIVE.replace("## Recommendation\n", "")
    out = run_comparison_narrative(years, FakeClient([no_heading, LLMRateLimitError("Rate limit reached.")]),
                                   "All data · realised orders")
    assert out.markdown and out.check_status == "unverified"
