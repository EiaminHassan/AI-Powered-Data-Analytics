"""Tests for src.llm.facts (compute_facts, verify_narrative) and src.llm.narrative_trim on the real dataset."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.llm.facts import compute_facts, verify_narrative
from src.llm.grounding import grounding_context
from src.llm.narrative_trim import TRIM_NOTE, trim_narrative
from src.llm.sandbox import normalise_result
from src.ui.filters import FilterState, apply_filters

MONTHLY_Q = "Show monthly revenue for 2024"
EUROPE_Q = "Which country has the highest revenue?"
DEFAULT_FILTERS = "All data · realised orders"
EUROPE_FILTERS = "Region: Europe · realised orders"


@pytest.fixture(scope="module")
def realised() -> pd.DataFrame:
    """The cleaned dataset with the app's default filters (realised orders only)."""
    return apply_filters(clean_dataset(load_dataset())[0], FilterState())


@pytest.fixture(scope="module")
def europe(realised: pd.DataFrame) -> pd.DataFrame:
    """Realised revenue per European country, as the sandbox returns it."""
    d = realised[realised["Region"] == "Europe"]
    return normalise_result(d.groupby("Country", observed=True)["Revenue"].sum().round(2)
                            .sort_values(ascending=False))


@pytest.fixture(scope="module")
def monthly(realised: pd.DataFrame) -> pd.DataFrame:
    """Realised monthly revenue for 2024 with Month and Year columns (the reviewer's example)."""
    d = realised[realised["Year"] == 2024]
    return normalise_result(d.groupby(["Month", "Year"], observed=True)["Revenue"].sum().round(2))


def test_category_facts_europe(europe: pd.DataFrame) -> None:
    """Category table: top, runner-up, gap, bottom, total, shares and count, scoped to the result."""
    facts = compute_facts(europe, EUROPE_Q)
    assert "Number of countries in this result: 5" in facts
    assert "Top country: Italy with Revenue 213,350.05" in facts
    assert "Runner-up country: France with Revenue 198,277.57" in facts
    assert "Gap between Italy and France: 15,072.48, which is 7.6% of France's Revenue" in facts
    assert "Bottom country: Germany with Revenue 168,474.57" in facts
    assert "Total Revenue of the 5 countries in this result: 939,584.46" in facts
    assert "Italy's share of the total of the 5 countries in this result: 22.7%" in facts
    assert "Top-3 share (Italy, France, UK) of the total of the 5 countries in this result: 63.0%" in facts


def test_time_series_facts_monthly(monthly: pd.DataFrame) -> None:
    """Time series: first/last, highest/lowest, changes and count; the Jan->Feb 2024 drop is 43.1% of Jan."""
    facts = compute_facts(monthly, MONTHLY_Q)
    assert "Number of periods (month values) in this result: 12" in facts
    assert "First period Jan 2024: Revenue 177,286.44" in facts
    assert "Highest period: Jan 2024 with Revenue 177,286.44" in facts
    assert "Largest change between consecutive periods: Jan 2024 to Feb 2024, -76,469.36 (-43.1% of Jan 2024)" \
        in facts
    assert any(f.startswith("Change from Jan 2024 to Dec 2024: ") for f in facts)


def test_scalar_and_percent_facts() -> None:
    """A scalar gives its value; a percent measure gives a gap in points and no share of total."""
    assert compute_facts(normalise_result(3845611.084), "Total revenue?") == ["Result value (value): 3,845,611.08"]
    margins = pd.DataFrame({"Category": ["A", "B", "C"], "Profit_Margin_%": [41.234, 40.1, 12.0]})
    facts = compute_facts(margins)
    assert "Top category: A with Profit_Margin_% 41.2%" in facts
    assert "Gap between A and B: 1.1 percentage points" in facts
    assert not any("share" in f for f in facts)


def test_flags_region_on_monthly_table(monthly: pd.DataFrame) -> None:
    """The reviewer's monthly answer: North America and 10.4% are not supported by a Month/Year/Revenue table."""
    md = ("**Highest realised revenue:**\n- **Region:** North America\n- **Monthly revenue:** $177,286.44\n"
          "- **% gap compared to second highest:** 10.4%")
    check = verify_narrative(md, monthly, compute_facts(monthly), MONTHLY_Q, DEFAULT_FILTERS)
    assert check.entities == ["North America"] and check.numbers == ["10.4%"] and not check.ok


def test_flags_78_percent_on_europe(europe: pd.DataFrame) -> None:
    """The reviewer's Europe answer: 78% is not the top-3 share (63.0%)."""
    md = ("**Italy has the highest revenue in Europe.**\n- Italy: 213,350.05\n- France: 198,277.57\n"
          "**Why it matters:** The top three countries account for 78% of the total.")
    check = verify_narrative(md, europe, compute_facts(europe), EUROPE_Q, EUROPE_FILTERS)
    assert check.numbers == ["78%"] and check.entities == []


def test_accepts_correct_narratives(europe: pd.DataFrame, monthly: pd.DataFrame) -> None:
    """Numbers copied from the table or facts (with $, USD or %) and names from the result pass."""
    md = ("**Italy leads Europe with 213,350.05 USD of realised revenue.**\n"
          "- France follows with $198,277.57, a gap of 15,072.48 (7.6%).\n"
          "- The top three (Italy, France, UK) hold 63.0% of the 5 countries' total of 939,584.46.\n"
          "- Germany is lowest at 168,474.57.\n"
          "**Why it matters:** realised revenue in Europe is spread fairly evenly.")
    assert verify_narrative(md, europe, compute_facts(europe), EUROPE_Q, EUROPE_FILTERS).ok
    md2 = "**January 2024 was the strongest month at 177,286.44.**\n- February fell 43.1% to 100,817.08."
    assert verify_narrative(md2, monthly, compute_facts(monthly), MONTHLY_Q, DEFAULT_FILTERS).ok


def test_month_not_in_result_is_flagged(europe: pd.DataFrame) -> None:
    """A month name on a table without months is an unsupported entity; Delivered is fine for realised data."""
    md = "**Italy peaked in June.**\n- Only Delivered and Processing orders count."
    check = verify_narrative(md, europe, compute_facts(europe), EUROPE_Q, EUROPE_FILTERS)
    assert check.entities == ["June"]


def test_trim_keeps_headline_and_adds_note(europe: pd.DataFrame) -> None:
    """Trimming drops unsupported bullets/sentences, keeps a supported headline and appends the note."""
    facts = compute_facts(europe)
    ctx = grounding_context(europe, facts, EUROPE_Q, EUROPE_FILTERS)
    md = ("**Italy has the highest revenue at 213,350.05.**\n- France: 198,277.57\n- Germany grew 12.5% in Asia.\n"
          "\n**Why it matters:** Italy leads. The top three hold 78% of sales.")
    out = trim_narrative(md, ctx, "fallback headline")
    assert out.splitlines()[0] == "**Italy has the highest revenue at 213,350.05.**"
    assert "- France: 198,277.57" in out and "12.5%" not in out and "78%" not in out
    assert "**Why it matters:** Italy leads." in out and out.endswith(TRIM_NOTE)
    assert TRIM_NOTE.strip("_") == ("Some statements were removed because they could not be checked against "
                                    "the result table.")


def test_trim_replaces_unsupported_headline(europe: pd.DataFrame) -> None:
    """An unsupported headline is replaced with the data-built headline."""
    ctx = grounding_context(europe, compute_facts(europe), EUROPE_Q, EUROPE_FILTERS)
    out = trim_narrative("**North America leads.**\n- Italy: 213,350.05", ctx, "Italy has the highest Revenue.")
    assert out.splitlines()[0] == "**Italy has the highest Revenue.**"


def test_year_carried_over_from_earlier_turn_is_flagged(europe: pd.DataFrame) -> None:
    """The reported bug: Europe/all-years follow-up after "monthly revenue for 2024" must not mention 2024."""
    md = ("**Italy has the highest revenue in Europe at 213,350.05.**\n"
          "- The analysis considered all months of 2024.")
    check = verify_narrative(md, europe, compute_facts(europe), EUROPE_Q, EUROPE_FILTERS)
    assert check.numbers == ["2024"] and check.entities == []


def test_year_allowed_from_question_filters_result_or_facts(europe: pd.DataFrame, monthly: pd.DataFrame) -> None:
    """A year passes when the question, the active filters, the result or the facts contain it."""
    md = "**Italy led Europe in 2023 with 213,350.05.**"
    assert verify_narrative(md, europe, compute_facts(europe), "Top country in 2023?", EUROPE_FILTERS).ok
    assert verify_narrative(md, europe, compute_facts(europe), EUROPE_Q, "Region: Europe · Year: 2023").ok
    assert not verify_narrative(md, europe, compute_facts(europe), EUROPE_Q, EUROPE_FILTERS).ok
    md24 = "**Revenue in 2024 peaked in January at 177,286.44.**"
    facts = compute_facts(monthly)
    assert verify_narrative(md24, monthly, facts, MONTHLY_Q, DEFAULT_FILTERS).ok
    assert verify_narrative(md24, monthly, facts, "Show monthly revenue", DEFAULT_FILTERS).ok  # Year column
    yearly = pd.DataFrame({"Year": [2023, 2024], "Revenue": [1.5, 2.5]})
    assert verify_narrative("**2024 beat 2023: 2.5 vs 1.5.**", yearly, compute_facts(yearly), "Revenue by year?").ok
    assert verify_narrative("**2021 was weak.**", yearly, [], "Revenue by year?").numbers == ["2021"]
    dates = pd.DataFrame({"Order_Date": pd.to_datetime(["2022-03-01"]), "Revenue": [5.0]})
    assert verify_narrative("**March 2022 had 5.0.**", dates, [], "Latest order?").ok


def test_year_inside_a_revenue_value_does_not_count(europe: pd.DataFrame) -> None:
    """A revenue cell such as 2024.87 does not make the year 2024 allowed."""
    table = pd.DataFrame({"Country": ["Italy"], "Revenue": [2024.87]})
    check = verify_narrative("**Italy: 2024.87 in 2024.**", table, compute_facts(table), EUROPE_Q, EUROPE_FILTERS)
    assert check.numbers == ["2024"]
