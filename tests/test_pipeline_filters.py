"""Tests for Phase 7 pipeline changes: sidebar filters in the prompt, empty frames, captions and memory."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.data.schema import DatasetSchema, load_schema
from src.llm.memory import ConversationMemory, Turn, turn_from_result
from src.llm.pipeline import NO_MATCH_MESSAGE, DataScope, prepare_dataframe_for_llm, run_question
from src.llm.prompts import FILTERS_CHANGED_NOTE, REALISED_SCOPE_LINE, build_system_prompt, scope_text
from src.ui.filters import FilterState, apply_filters, describe_filters
from tests.test_pipeline import FakeClient, _code_json

REALISED_CODE = ("d = df[df['Is_Realised']]\n"
                 "result = d.groupby('Region', observed=True)['Revenue'].sum().round(2).sort_values(ascending=False)")
ANSWER = "**North America leads.**\n- North America: 981,620.66\n- Middle East: 1\n- Asia: 2"
QUESTION = "Which region has the highest realised revenue?"


@pytest.fixture(scope="module")
def schema() -> DatasetSchema:
    """The real schema from data/schema.json."""
    return load_schema()


@pytest.fixture(scope="module")
def clean() -> pd.DataFrame:
    """The cleaned real dataset."""
    return clean_dataset(load_dataset())[0]


def _scope(state: FilterState, df: pd.DataFrame) -> DataScope:
    """The scope the AI Assistant builds for these filters."""
    return DataScope(describe_filters(state), not state.include_all_statuses, len(df))


def test_prompt_contains_filter_description(clean: pd.DataFrame, schema: DatasetSchema) -> None:
    """The code-generation prompt names the filters, says not to re-apply them and says df is realised only."""
    state = FilterState(regions=["Europe"])
    df = prepare_dataframe_for_llm(apply_filters(clean, state))
    europe = "**Europe is the only region in scope.**\n- Europe: 939,584.46\nCaption: Europe only."
    client = FakeClient([_code_json(REALISED_CODE), europe])
    out = run_question("Which country has the highest revenue?", df, schema, client, scope=_scope(state, df))
    system = client.calls[0]["messages"][0]["content"]
    assert "The data you are given is already filtered to: Region: Europe · realised orders" in system
    assert "Do not re-apply these filters." in system and REALISED_SCOPE_LINE in system
    assert out.filters_text == "Region: Europe · realised orders" and out.n_rows_in_scope == len(df)
    assert "Region: Europe" in client.calls[1]["messages"][1]["content"]


def test_all_orders_scope_keeps_business_rule(schema: DatasetSchema) -> None:
    """With cancelled & returned included there is no realised-only line; the realised business rule stays."""
    scope = DataScope(describe_filters(FilterState(include_all_statuses=True)), False, 10_000)
    system = build_system_prompt(schema, scope=scope)
    assert "All data · all orders (10,000 orders)" in system and REALISED_SCOPE_LINE not in system
    assert 'Default revenue policy: "realised" figures' in system


def test_empty_frame_skips_llm(clean: pd.DataFrame, schema: DatasetSchema) -> None:
    """An empty filtered frame returns the No-orders message without calling the LLM."""
    client = FakeClient([])
    out = run_question("Anything?", clean.iloc[0:0], schema, client, scope=DataScope("Year: 2030", True, 0))
    assert out.error == NO_MATCH_MESSAGE == "No orders match the current filters."
    assert client.calls == [] and out.result is None


def test_default_filters_same_prompt_except_filter_line(clean: pd.DataFrame, schema: DatasetSchema) -> None:
    """Default filters change the system prompt only by the new DATA SCOPE block."""
    df = prepare_dataframe_for_llm(apply_filters(clean, FilterState()))
    scope = _scope(FilterState(), df)
    before, after = build_system_prompt(schema), build_system_prompt(schema, scope=scope)
    assert after.replace(scope_text(scope) + "\n\n", "") == before
    assert scope.description == "All data · realised orders"


def test_default_filters_same_answer(clean: pd.DataFrame, schema: DatasetSchema) -> None:
    """Default filters (all years/regions, realised) give the same result and answer as before Phase 7."""
    script = [_code_json(REALISED_CODE), ANSWER]
    before = run_question(QUESTION, prepare_dataframe_for_llm(clean), schema, FakeClient(list(script)))
    df = prepare_dataframe_for_llm(apply_filters(clean, FilterState()))
    after = run_question(QUESTION, df, schema, FakeClient(list(script)), scope=_scope(FilterState(), df))
    pd.testing.assert_frame_equal(before.result, after.result)
    assert before.answer_markdown == after.answer_markdown
    assert after.result.iloc[0].tolist() == ["North America", 981620.66]


def test_caption_parsed_and_stripped(clean: pd.DataFrame, schema: DatasetSchema) -> None:
    """A final "Caption:" line is split off the answer and kept as the LLM caption; the chart is described."""
    client = FakeClient([_code_json(REALISED_CODE), ANSWER + "\n\nCaption: North America leads with 981,620.66 USD."])
    out = run_question(QUESTION, prepare_dataframe_for_llm(clean), schema, client)
    assert out.caption == "North America leads with 981,620.66 USD." and out.caption_source == "llm"
    assert "Caption:" not in out.answer_markdown and out.answer_markdown.startswith("**North America leads.**")
    assert out.chart_spec.kind == "bar"
    answer_messages = client.calls[1]["messages"]
    assert "bar chart of Revenue by Region, 4 bars" in answer_messages[1]["content"]
    assert "Caption:" in answer_messages[0]["content"]


@pytest.mark.parametrize("reply", [ANSWER, ANSWER + "\nCaption: 981,620.66 " + "word " * 41,
                                   ANSWER + "\nCaption: June is highest with an 82.4% gap."])
def test_missing_long_or_ungrounded_caption_uses_fallback(clean: pd.DataFrame, schema: DatasetSchema,
                                                         reply: str) -> None:
    """No caption line, one over 40 words, or one quoting no result number gives the fallback caption."""
    client = FakeClient([_code_json(REALISED_CODE), reply])
    out = run_question(QUESTION, prepare_dataframe_for_llm(clean), schema, client)
    assert out.caption_source == "fallback"
    assert out.caption == "North America has the highest Revenue (981,620.66 USD) of 4 regions."


def test_memory_keeps_filters_chart_and_caption(clean: pd.DataFrame, schema: DatasetSchema) -> None:
    """A stored turn keeps its filters, result, chart spec and caption; history shows the filters."""
    df = prepare_dataframe_for_llm(apply_filters(clean, FilterState()))
    client = FakeClient([_code_json(REALISED_CODE), ANSWER + "\nCaption: NA leads with 981,620.66 USD."])
    turn = turn_from_result(run_question(QUESTION, df, schema, client, scope=_scope(FilterState(), df)))
    assert turn.filters_text == "All data · realised orders"
    assert (turn.caption, turn.caption_source) == ("NA leads with 981,620.66 USD.", "llm")
    assert turn.chart_spec.kind == "bar" and turn.result is not None and turn.n_rows_in_scope == len(df)
    memory = ConversationMemory()
    memory.add(turn)
    assert memory.last_filters == "All data · realised orders"
    assert "Filters: All data · realised orders" in memory.to_messages()[1]["content"]


@pytest.mark.parametrize(("new_filters", "noted"), [("Region: Europe · realised orders", True),
                                                     ("All data · realised orders", False)])
def test_filters_changed_note(schema: DatasetSchema, new_filters: str, noted: bool) -> None:
    """When filters changed since the previous turn the follow-up question carries a note."""
    memory = ConversationMemory()
    memory.add(Turn(QUESTION, REALISED_CODE, "| Region |", "**NA.**", filters_text="All data · realised orders"))
    df = pd.DataFrame({"Region": pd.Categorical(["Asia"]), "Revenue": [1.0], "Is_Realised": [True]})
    client = FakeClient([_code_json("result = df['Revenue'].sum()"), "**1.**"])
    run_question("And for Europe?", df, schema, client, history=memory, scope=DataScope(new_filters, True, 1))
    question = client.calls[0]["messages"][-1]["content"]
    assert (FILTERS_CHANGED_NOTE in question) is noted
