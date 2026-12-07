"""Mocked pipeline tests for year scope in narratives: a year carried over from an earlier turn is corrected or
trimmed, and the year-based benchmark questions still pass the check with their own years."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.data.schema import DatasetSchema, load_schema
from src.llm.narrative_trim import TRIM_NOTE
from src.llm.pipeline import DataScope, prepare_dataframe_for_llm, run_question
from src.llm.prompts import build_answer_messages
from src.ui.filters import FilterState, apply_filters
from tests.test_pipeline import FakeClient, _code_json

EUROPE_Q = "Which country has the highest revenue?"
EUROPE_CODE = ("g = df.groupby('Country', observed=True)['Revenue'].sum().round(2)\n"
               "result = g[g > 0].sort_values(ascending=False)")
HEADLINE = "**Italy has the highest revenue in Europe at 213,350.05.**"
CARRIED = (f"{HEADLINE}\n- France follows with 198,277.57.\n- The analysis considered all months of 2024.\n\n"
           "**Why it matters:** Italy is the largest European market.")
CLEAN = (f"{HEADLINE}\n- France follows with 198,277.57.\n- The analysis covers every year in the data scope.\n\n"
         "**Why it matters:** Italy is the largest European market.")


@pytest.fixture(scope="module")
def schema() -> DatasetSchema:
    """The real schema from data/schema.json."""
    return load_schema()


@pytest.fixture(scope="module")
def clean() -> pd.DataFrame:
    """The cleaned real dataset."""
    return clean_dataset(load_dataset())[0]


def _europe(clean: pd.DataFrame, schema: DatasetSchema, *answers: str) -> tuple:
    """Run the reported Q3 (Region = Europe, all years, realised) with scripted answers."""
    state = FilterState(regions=("Europe",))
    df = prepare_dataframe_for_llm(apply_filters(clean, state))
    scope = DataScope("Region: Europe · realised orders", True, len(df))
    client = FakeClient([_code_json(EUROPE_CODE), *answers])
    return run_question(EUROPE_Q, df, schema, client, scope=scope), client


def test_carried_over_year_is_corrected(clean: pd.DataFrame, schema: DatasetSchema) -> None:
    """Q3 answer naming 2024 is flagged, re-asked once with "2024", and the clean reply is used."""
    out, client = _europe(clean, schema, CARRIED, CLEAN)
    assert out.check_issues == ["2024"] and out.check_status == "corrected"
    assert "2024" in client.calls[2]["messages"][-1]["content"] and "2024" not in out.answer_markdown


def test_carried_over_year_is_trimmed(clean: pd.DataFrame, schema: DatasetSchema) -> None:
    """If the re-ask repeats 2024, the sentence is trimmed and the headline kept."""
    out, _ = _europe(clean, schema, CARRIED, CARRIED)
    assert out.check_status == "trimmed" and "2024" not in out.answer_markdown
    assert out.answer_markdown.splitlines()[0] == HEADLINE and out.answer_markdown.endswith(TRIM_NOTE)


def test_answer_prompt_has_scope_rule() -> None:
    """The answer prompt forbids carrying earlier-turn conditions and labels the filters DATA SCOPE."""
    messages = build_answer_messages(EUROPE_Q, EUROPE_CODE, "| a |", 1, "Show monthly revenue for 2024",
                                     filters_text="Region: Europe · realised orders")
    assert ("Describe the scope only from DATA SCOPE and the code of THIS question; do not carry over years, "
            "regions\nor other conditions from earlier turns unless the code applies them.") in messages[0]["content"]
    assert "DATA SCOPE (filters already applied): Region: Europe · realised orders" in messages[1]["content"]


BENCHMARK_YEAR_CASES = [
    ("How many orders were cancelled in 2024?",
     "d = df[(df['Year'] == 2024) & (df['Order_Status'] == 'Cancelled')]\nresult = d.shape[0]",
     "**There were 180 orders cancelled in 2024.**\n- 180 orders in 2024 have the status Cancelled."),
    ("Which month of 2023 had the highest revenue?",
     "d = df[df['Year'] == 2023]\nresult = d.groupby('Month', observed=True)['Revenue'].sum().round(2)"
     ".sort_values(ascending=False)",
     "**October 2023 had the highest revenue, 243,996.98.**\n- February 2023 was lowest at 137,356.66."),
    ("And in 2024 only?",
     "d = df[df['Year'] == 2024]\nresult = d.groupby('Region', observed=True)['Profit'].sum().round(2)"
     ".sort_values(ascending=False)",
     "**Asia is the highest-profit region in 2024 with 90,236.94.**\n- Middle East follows with 84,675.82."),
]


@pytest.mark.parametrize(("question", "code", "answer"), BENCHMARK_YEAR_CASES)
def test_benchmark_year_questions_still_verified(clean: pd.DataFrame, schema: DatasetSchema, question: str,
                                                 code: str, answer: str) -> None:
    """Benchmark questions that name a year: an answer using that year passes without a re-ask."""
    client = FakeClient([_code_json(code), answer])
    out = run_question(question, prepare_dataframe_for_llm(clean), schema, client)
    assert out.error is None and out.check_status == "verified" and out.check_issues == [], out.check_issues
    assert len(client.calls) == 2
