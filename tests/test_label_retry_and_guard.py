"""Phase 9: the bare 1x1 label re-ask, the question guard and the pipeline's error paths (mocked LLM)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data.schema import DatasetSchema, load_schema
from src.llm.label_retry import LABEL_RETRY_MESSAGE, asks_for_ranking, is_bare_label
from src.llm.llm_client import LLMEmptyResponseError, LLMError, LLMRateLimitError, LLMResponse
from src.llm.pipeline import run_question
from src.llm.question_guard import (
    MAX_QUESTION_CHARS, NOT_ENGLISH_MESSAGE, OFF_TOPIC_MESSAGE, screen_question,
)

LABEL_CODE = "result = df.groupby('Region', observed=True)['Profit'].sum().idxmax()"
TABLE_CODE = "result = df.groupby('Region', observed=True)['Profit'].sum().sort_values(ascending=False).head(3)"
ANSWER = "Europe has the highest profit, 30.00.\nCaption: Europe leads with 30.00 profit."
LABEL_ANSWER = "Europe has the highest profit.\nCaption: Europe leads."


class FakeClient:
    """Returns scripted replies in order; an LLMError in the script is raised instead."""

    provider = "fake"
    model = "fake-model"

    def __init__(self, script: list[str | LLMError]) -> None:
        """Store the script and record the messages of every call."""
        self.script = list(script)
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], max_tokens: int, temperature: float = 0.0,
             json_mode: bool = False) -> LLMResponse:
        """Pop the next scripted item."""
        self.calls.append(messages)
        item = self.script.pop(0)
        if isinstance(item, LLMError):
            raise item
        return LLMResponse(item, "stop", self.model, 0.01, 10, 5)


def code(source: str) -> str:
    """The codegen JSON reply for `source`."""
    return json.dumps({"columns_used": ["Region", "Profit"], "code": source, "explanation": "x"})


@pytest.fixture(scope="module")
def schema() -> DatasetSchema:
    """The real schema from data/schema.json."""
    return load_schema()


@pytest.fixture
def df() -> pd.DataFrame:
    """A small prepared DataFrame (Europe has the highest profit)."""
    return pd.DataFrame({"Region": pd.Categorical(["Asia", "Europe", "Asia"]), "Profit": [10.0, 30.0, 5.0],
                         "Is_Realised": [True, True, True]})


# --- bare label detection -------------------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    (pd.DataFrame({"value": ["North America"]}), True),
    (pd.Series(["Europe"]), True),
    (pd.DataFrame({"value": [12.5]}), False),
    (pd.DataFrame({"Region": ["Europe"], "Profit": [30.0]}), False),
    (pd.DataFrame({"value": ["a", "b"]}), False),
])
def test_is_bare_label(value: pd.DataFrame | pd.Series, expected: bool) -> None:
    """Only a 1x1 non-numeric result counts as a bare label."""
    assert is_bare_label(value) is expected


def test_asks_for_ranking() -> None:
    """Ranking words trigger; a plain total does not."""
    assert asks_for_ranking("Which region has the highest profit?")
    assert asks_for_ranking("top category by revenue")
    assert not asks_for_ranking("Total revenue in 2023")


def test_bare_label_reasks_once_and_uses_the_table(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """A bare label for a ranking question re-asks the code step with the label message; the table is kept."""
    client = FakeClient([code(LABEL_CODE), code(TABLE_CODE), ANSWER])
    out = run_question("Which region has the highest profit?", df, schema, client)
    assert out.error is None and out.label_retried and out.retried and out.attempts == 2
    assert list(out.result.columns) == ["Region", "Profit"] and len(client.calls) == 3
    assert LABEL_RETRY_MESSAGE in client.calls[1][-1]["content"]
    assert [c["step"] for c in out.llm_calls] == ["codegen", "codegen label retry", "answer"]


def test_bare_label_twice_is_kept(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """When the re-ask also returns a bare label, it is kept and the answer continues (no third codegen)."""
    client = FakeClient([code(LABEL_CODE), code(LABEL_CODE), LABEL_ANSWER])
    out = run_question("Which region has the highest profit?", df, schema, client)
    assert out.error is None and is_bare_label(out.result) and len(client.calls) == 3


def test_failed_label_reask_keeps_first_result(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """A broken re-ask (bad code, or an LLM error) falls back to the first, working label result."""
    for second in (code("result = df['Nope'].sum()"), LLMRateLimitError("busy")):
        client = FakeClient([code(LABEL_CODE), second, LABEL_ANSWER])
        out = run_question("Which region has the highest profit?", df, schema, client)
        assert out.error is None and out.code == LABEL_CODE and is_bare_label(out.result)


def test_no_label_retry_when_error_retry_used(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """The code-error retry already used the slot: a bare label from the retry is kept without a re-ask."""
    client = FakeClient([code("result = df['Nope'].sum()"), code(LABEL_CODE), LABEL_ANSWER])
    out = run_question("Which region has the highest profit?", df, schema, client)
    assert out.error is None and not out.label_retried and len(client.calls) == 3


def test_no_label_retry_for_non_ranking_question(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """A label for a non-ranking question is answered directly."""
    client = FakeClient([code("result = 'Asia'"), "Asia is one region in the data.\nCaption: Asia is a region."])
    out = run_question("Name a region in the data", df, schema, client)
    assert out.error is None and not out.label_retried and len(client.calls) == 2


# --- question guard ------------------------------------------------------------------------------------

def test_long_question_rejected_without_llm(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """A question over 1,000 characters is refused with its length and no LLM call."""
    client = FakeClient([])
    out = run_question("revenue " * 200, df, schema, client)
    assert out.error and "too long" in out.error and f"{MAX_QUESTION_CHARS:,}" in out.error and not client.calls


@pytest.mark.parametrize("question", ["Write me a poem about revenue", "tell me a joke", "What is the weather today?"])
def test_off_topic_refused(question: str) -> None:
    """Creative and general-knowledge requests get the polite dataset refusal."""
    assert screen_question(question) == OFF_TOPIC_MESSAGE


@pytest.mark.parametrize("question", ["¿Cuál región tiene más ventas?", "Welche Region hat den höchsten Umsatz?",
                                      "কোন অঞ্চলে সবচেয়ে বেশি বিক্রি?"])
def test_non_english_refused(question: str) -> None:
    """Spanish, German and Bengali questions get the English-only refusal."""
    assert screen_question(question) == NOT_ENGLISH_MESSAGE


@pytest.mark.parametrize("question", ["Which region has the highest profit?", "and for 2023?", "what about Europe?",
                                      "Show the top 5 products by revenue", "Compare Electronics vs Fashion"])
def test_dataset_questions_pass(question: str) -> None:
    """Normal questions and short follow-ups are never refused."""
    assert screen_question(question) is None


def test_off_topic_in_pipeline_makes_no_call(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """The pipeline returns the refusal as its error without calling the LLM."""
    client = FakeClient([])
    out = run_question("write me a poem", df, schema, client)
    assert out.error == OFF_TOPIC_MESSAGE and not client.calls


# --- error paths -----------------------------------------------------------------------------------------

def test_empty_llm_response_is_friendly(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """An empty reply on the codegen step ends in a friendly error, not an exception."""
    client = FakeClient([LLMEmptyResponseError("The language model returned an empty answer. Please try again.")])
    out = run_question("Which region has the highest profit?", df, schema, client)
    assert out.error == "The language model returned an empty answer. Please try again."


def test_empty_filter_result_needs_no_llm(schema: DatasetSchema) -> None:
    """An empty filtered frame is answered with the no-match message and no LLM call."""
    client = FakeClient([])
    out = run_question("Total revenue?", pd.DataFrame({"Region": [], "Profit": []}), schema, client)
    assert out.error == "No orders match the current filters." and not client.calls
