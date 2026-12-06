"""Tests for src.llm.pipeline and src.llm.formatting with a scripted FakeClient (no network)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data.schema import DatasetSchema, load_schema
from src.llm.formatting import dataframe_to_markdown
from src.llm.llm_client import LLMError, LLMResponse, LLMTimeoutError
from src.llm.pipeline import parse_codegen_reply, prepare_dataframe_for_llm, run_question

GOOD_CODE = "result = df.groupby('Region', observed=True)['Profit'].sum().sort_values(ascending=False)"


class FakeClient:
    """Returns scripted replies in order; an LLMError in the script is raised instead."""

    provider = "fake"
    model = "fake-model"

    def __init__(self, script: list[str | LLMError]) -> None:
        """Store the script and record calls."""
        self.script = list(script)
        self.calls: list[dict] = []

    def chat(self, messages: list[dict[str, str]], max_tokens: int, temperature: float = 0.0,
             json_mode: bool = False) -> LLMResponse:
        """Pop the next scripted item."""
        self.calls.append({"messages": messages, "json_mode": json_mode})
        item = self.script.pop(0)
        if isinstance(item, LLMError):
            raise item
        return LLMResponse(item, "stop", self.model, 0.01, 10, 5)


def _code_json(code: str) -> str:
    """Wrap code in the expected JSON reply."""
    return json.dumps({"columns_used": ["Profit", "Region"], "code": code, "explanation": "All orders."})


@pytest.fixture(scope="module")
def schema() -> DatasetSchema:
    """The real schema from data/schema.json."""
    return load_schema()


@pytest.fixture
def df() -> pd.DataFrame:
    """A small prepared DataFrame."""
    return pd.DataFrame({
        "Region": pd.Categorical(["Asia", "Europe", "Asia"]),
        "Profit": [10.0, 30.0, 5.0],
        "Is_Realised": [True, False, True],
    })


def test_success_path(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """Valid code: all 3 phases run with 2 LLM calls (codegen in json_mode, answer), no retry."""
    client = FakeClient([_code_json(GOOD_CODE), "**Europe leads.**"])
    out = run_question("Top region by profit?", df, schema, client)
    assert out.error is None and out.attempts == 1 and not out.retried
    assert out.result is not None and out.result.iloc[0].tolist() == ["Europe", 30.0]
    assert out.answer_markdown == "**Europe leads.**" and out.columns_used == ["Profit", "Region"]
    assert len(client.calls) == 2 and client.calls[0]["json_mode"] and not client.calls[1]["json_mode"]
    assert {"codegen", "execute", "answer", "total"} <= set(out.timings)
    assert out.provider == "fake" and out.model == "fake-model"


def test_failed_code_then_fixed(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """First code raises, the retry fixes it: retried True, attempts 2, error sent back to the model."""
    client = FakeClient([_code_json("result = df['Nope'].sum()"), _code_json(GOOD_CODE), "answer"])
    out = run_question("q", df, schema, client)
    assert out.error is None and out.retried and out.attempts == 2
    retry_prompt = client.calls[1]["messages"][-1]["content"]
    assert "KeyError" in retry_prompt


def test_unsafe_twice(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """Unsafe code twice ends in an error, no result and no answer call."""
    client = FakeClient([_code_json("import os"), _code_json("df.to_csv('x.csv')")])
    out = run_question("q", df, schema, client)
    assert out.error is not None and "Unsafe code rejected" in out.error
    assert out.result is None and out.answer_markdown is None and out.attempts == 2
    assert len(client.calls) == 2


def test_bad_json_then_good(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """Invalid JSON triggers the retry, and a good second reply succeeds."""
    client = FakeClient(["not json at all", _code_json(GOOD_CODE), "answer"])
    out = run_question("q", df, schema, client)
    assert out.error is None and out.retried and out.result is not None


def test_timeout_in_answer_phase(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """LLMTimeoutError in phase 3 gives a friendly error but keeps code and result."""
    client = FakeClient([_code_json(GOOD_CODE), LLMTimeoutError("The model took too long.")])
    out = run_question("q", df, schema, client)
    assert out.error == "The model took too long."
    assert out.result is not None and out.code == GOOD_CODE and out.answer_markdown is None


def test_llm_error_in_codegen(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """An LLMError during code generation is reported, not raised."""
    out = run_question("q", df, schema, FakeClient([LLMError("Cannot reach the LLM.")]))
    assert out.error == "Cannot reach the LLM." and out.result is None


def test_parse_strips_fences() -> None:
    """A ```json fenced reply is parsed."""
    parsed = parse_codegen_reply("```json\n" + _code_json("result = 1") + "\n```")
    assert parsed.code == "result = 1" and parsed.columns_used == ["Profit", "Region"]


def test_parse_missing_code() -> None:
    """JSON without a code string is a parse error."""
    with pytest.raises(Exception, match="code"):
        parse_codegen_reply('{"columns_used": []}')


def test_prepare_dataframe_drops_flags() -> None:
    """Formula_OK and Is_Outlier are dropped; Is_Realised is kept."""
    frame = pd.DataFrame({"A": [1], "Formula_OK": [True], "Is_Outlier": [False], "Is_Realised": [True]})
    assert list(prepare_dataframe_for_llm(frame).columns) == ["A", "Is_Realised"]


def test_markdown_formatting() -> None:
    """Numbers get thousands separators and 2 dp; long tables note the cut."""
    frame = pd.DataFrame({"Region": ["Asia"] * 60, "Revenue": [1234567.891] * 60, "N": [1857] * 60})
    text = dataframe_to_markdown(frame, max_rows=50)
    assert "| Region | Revenue | N |" in text and "| Asia | 1,234,567.89 | 1,857 |" in text
    assert "(showing 50 of 60 rows)" in text
    assert text.count("| Asia |") == 50


def test_answer_is_normalized(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """The stored answer has a blank line between the last bullet and "**Why it matters:**"."""
    client = FakeClient([_code_json(GOOD_CODE), "**Europe leads.**\n- Europe 30\n**Why it matters:** focus."])
    out = run_question("Top region by profit?", df, schema, client)
    assert out.answer_markdown == "**Europe leads.**\n- Europe 30\n\n**Why it matters:** focus."
