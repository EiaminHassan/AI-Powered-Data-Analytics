"""Tests for follow-up questions: conversation memory is sent to the code-generation call."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.schema import DatasetSchema, load_schema
from src.llm.memory import ConversationMemory, Turn
from src.llm.pipeline import run_question
from src.llm.prompts import FOLLOWUP_RULE
from tests.test_pipeline import FakeClient, _code_json

CODE = "result = df.groupby('Region', observed=True)['Profit'].sum().sort_values(ascending=False)"
FIRST = "Which region has the highest total profit?"


@pytest.fixture(scope="module")
def schema() -> DatasetSchema:
    """The real schema from data/schema.json."""
    return load_schema()


@pytest.fixture
def df() -> pd.DataFrame:
    """A small prepared DataFrame."""
    return pd.DataFrame({"Region": pd.Categorical(["Asia", "Europe"]), "Profit": [10.0, 30.0], "Year": [2024, 2023]})


def _memory() -> ConversationMemory:
    """Memory holding the first question."""
    memory = ConversationMemory()
    memory.add(Turn(question=FIRST, code=CODE, result_preview="| Region | Profit |", answer="**Europe.**"))
    return memory


def test_history_is_in_codegen_messages(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """With history: system, previous Q/A, new question; follow-up rule in the system prompt."""
    client = FakeClient([_code_json(CODE), "**Asia.**"])
    out = run_question("And in 2024 only?", df, schema, client, history=_memory())
    assert out.error is None
    messages = client.calls[0]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == f"Q: {FIRST}" and messages[-1]["content"] == "Q: And in 2024 only?"
    assert FOLLOWUP_RULE in messages[0]["content"]
    assert FIRST in client.calls[1]["messages"][1]["content"]  # answer phase gets the previous question


def test_no_history_no_previous_question(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """Without history (or with empty memory) only system + question are sent, no follow-up rule."""
    for history in (None, ConversationMemory()):
        client = FakeClient([_code_json(CODE), "**Europe.**"])
        run_question("And in 2024 only?", df, schema, client, history=history)
        messages = client.calls[0]["messages"]
        assert [m["role"] for m in messages] == ["system", "user"]
        assert FOLLOWUP_RULE not in messages[0]["content"]
        assert all(FIRST not in m["content"] for call in client.calls for m in call["messages"])


def test_retry_keeps_history(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """The retry call still contains the earlier turn."""
    client = FakeClient([_code_json("result = df['Nope'].sum()"), _code_json(CODE), "**Asia.**"])
    out = run_question("And in 2024 only?", df, schema, client, history=_memory())
    assert out.retried and out.error is None
    assert client.calls[1]["messages"][1]["content"] == f"Q: {FIRST}"
