"""Phase 9: rate limits, transient errors, fallback model, truncation, auth and the per-question call budget.

Every test uses a scripted fake openai client (no network) and a recording sleep (no real waiting).
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import httpx2 as httpx  # the HTTP library openai 3.x is built on (installed with openai)
import openai
import pandas as pd
import pytest

from src.config import LLMSettings
from src.data.schema import DatasetSchema, load_schema
from src.llm.answer_step import fallback_note
from src.llm.call_policy import MAX_CALLS_PER_QUESTION, call_budget, parse_retry_after, status_listener
from src.llm.llm_client import (
    AUTH_MESSAGE, GROQ_BUSY_MESSAGE, LLMAuthError, LLMClient, LLMConnectionError, LLMRateLimitError, LLMServerError,
    LLMTimeoutError, LLMTruncatedError,
)
from src.llm.pipeline import run_question

SECRET = "gsk-test-secret-value-0001"
GROQ = LLMSettings("groq", "https://api.groq.com/openai/v1", "primary-model", SECRET, 30.0)
OLLAMA = LLMSettings("ollama", "http://localhost:11434/v1", "qwen", "ollama", 30.0)
REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
GOOD_CODE = "result = df.groupby('Region', observed=True)['Profit'].sum().sort_values(ascending=False)"


def completion(content: str | None = "ok", finish_reason: str = "stop", model: str = "primary-model") -> Any:
    """A minimal ChatCompletion-like object."""
    choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                           model=model)


def rate_limit(retry_after: str | None = "3", message: str = "Rate limit reached") -> openai.RateLimitError:
    """A 429 with an optional Retry-After header."""
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    return openai.RateLimitError(message, response=httpx.Response(429, request=REQUEST, headers=headers), body=None)


def status_error(code: int) -> openai.APIStatusError:
    """An HTTP error of the given status (5xx -> InternalServerError, 401 -> AuthenticationError)."""
    cls = {401: openai.AuthenticationError, 500: openai.InternalServerError, 503: openai.InternalServerError}
    return cls.get(code, openai.APIStatusError)("err", response=httpx.Response(code, request=REQUEST), body=None)


class ScriptedOpenAI:
    """Stands in for openai.OpenAI: each create() pops the next outcome (an exception is raised)."""

    def __init__(self, script: list[Any]) -> None:
        """Store the script and record every call's kwargs."""
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: Any) -> Any:
        """Record the call and return or raise the next outcome."""
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make(script: list[Any], settings: LLMSettings = GROQ) -> tuple[LLMClient, ScriptedOpenAI, list[float]]:
    """An LLMClient wired to a ScriptedOpenAI and a sleep that records its waits."""
    fake, waits = ScriptedOpenAI(script), []
    return LLMClient(settings, client=fake, sleep=waits.append), fake, waits


def test_429_then_success_waits_and_reports_status() -> None:
    """A 429 with Retry-After 3 waits 3 s, tells the UI, retries once and returns the answer."""
    client, fake, waits = make([rate_limit("3"), completion("hello")])
    messages: list[str] = []
    with status_listener(messages.append):
        reply = client.chat([], max_tokens=10)
    assert reply.text == "hello" and not reply.fallback
    assert waits == [3.0] and len(fake.calls) == 2
    assert messages == ["Groq rate limit reached — retrying in 3 s…"]


def test_429_wait_from_message_when_header_missing() -> None:
    """Without Retry-After the "try again in 7.66s" text of the error gives the wait."""
    client, _, waits = make([rate_limit(None, "Please try again in 7.66s."), completion("ok")])
    client.chat([], max_tokens=10)
    assert waits == [pytest.approx(7.66)]


def test_429_twice_without_fallback_gives_friendly_message() -> None:
    """Two 429s and no fallback model: the free-tier message, after exactly 2 calls."""
    client, fake, _ = make([rate_limit("2"), rate_limit("2")])
    with pytest.raises(LLMRateLimitError) as info:
        client.chat([], max_tokens=10)
    assert info.value.user_message == GROQ_BUSY_MESSAGE and len(fake.calls) == 2


def test_429_twice_with_fallback_uses_fallback_once() -> None:
    """Two 429s then the fallback model answers; the reply is marked fallback and names that model."""
    settings = replace(GROQ, fallback_model="backup-model")
    client, fake, _ = make([rate_limit("1"), rate_limit("1"), completion("from backup", model="backup-model")],
                           settings)
    reply = client.chat([], max_tokens=10)
    assert reply.fallback and reply.model == "backup-model" and reply.text == "from backup"
    assert [c["model"] for c in fake.calls] == ["primary-model", "primary-model", "backup-model"]


def test_fallback_also_rate_limited_gives_friendly_message() -> None:
    """When the fallback is rate-limited too (long wait, no retry) the user gets the friendly message."""
    settings = replace(GROQ, fallback_model="backup-model")
    client, fake, _ = make([rate_limit("1"), rate_limit("1"), rate_limit("60")], settings)
    with pytest.raises(LLMRateLimitError) as info:
        client.chat([], max_tokens=10)
    assert info.value.user_message == GROQ_BUSY_MESSAGE and len(fake.calls) == 3


def test_long_retry_after_skips_the_wait() -> None:
    """A Retry-After above 20 s is not waited for: no sleep, straight to the friendly message."""
    client, fake, waits = make([rate_limit("45")])
    with pytest.raises(LLMRateLimitError):
        client.chat([], max_tokens=10)
    assert waits == [] and len(fake.calls) == 1


def test_connection_error_retries_once_after_2s() -> None:
    """A connection error is retried once after 2 s; a second one gives the Ollama hint with the URL."""
    client, fake, waits = make([openai.APIConnectionError(request=REQUEST)] * 2, OLLAMA)
    with pytest.raises(LLMConnectionError) as info:
        client.chat([], max_tokens=10)
    assert waits == [2.0] and len(fake.calls) == 2
    assert "Cannot reach the LLM at http://localhost:11434/v1. Is Ollama running?" in info.value.user_message


def test_connection_error_then_success() -> None:
    """One connection error followed by a reply returns the reply."""
    client, _, _ = make([openai.APIConnectionError(request=REQUEST), completion("back")])
    assert client.chat([], max_tokens=10).text == "back"


def test_server_error_retries_once_then_message() -> None:
    """HTTP 503 twice: one retry after 2 s, then a friendly message with the status code."""
    client, fake, waits = make([status_error(503), status_error(503)])
    with pytest.raises(LLMServerError) as info:
        client.chat([], max_tokens=10)
    assert waits == [2.0] and len(fake.calls) == 2 and "HTTP 503" in info.value.user_message


def test_invalid_key_401_is_not_retried() -> None:
    """HTTP 401 maps to the key message, with no retry."""
    client, fake, _ = make([status_error(401)])
    with pytest.raises(LLMAuthError) as info:
        client.chat([], max_tokens=10)
    assert info.value.user_message == AUTH_MESSAGE and len(fake.calls) == 1


def test_timeout_message_has_elapsed_time() -> None:
    """A timeout is not retried and its message states the limit and the elapsed time."""
    client, fake, _ = make([openai.APITimeoutError(request=REQUEST)])
    with pytest.raises(LLMTimeoutError) as info:
        client.chat([], max_tokens=10)
    assert "within 30 s (waited" in info.value.user_message and len(fake.calls) == 1


def test_truncated_reply_retries_with_double_tokens() -> None:
    """finish_reason "length" retries once with twice the max tokens."""
    client, fake, _ = make([completion("cut", finish_reason="length"), completion("full")])
    assert client.chat([], max_tokens=300).text == "full"
    assert [c["max_tokens"] for c in fake.calls] == [300, 600]


def test_truncated_twice_gives_message() -> None:
    """Two truncated replies raise LLMTruncatedError with a friendly message."""
    client, _, _ = make([completion("cut", finish_reason="length")] * 2)
    with pytest.raises(LLMTruncatedError) as info:
        client.chat([], max_tokens=300)
    assert "cut off" in info.value.user_message


def test_retry_after_parsing() -> None:
    """Header seconds win; Groq message formats (s, ms, 1m2s) are understood; nothing -> None."""
    assert parse_retry_after({"retry-after": "4"}, "try again in 9s") == 4.0
    assert parse_retry_after({}, "Please try again in 450ms.") == pytest.approx(0.45)
    assert parse_retry_after(None, "Please try again in 1m2.5s.") == pytest.approx(62.5)
    assert parse_retry_after({}, "no hint") is None


def test_retry_log_has_no_secret(caplog: pytest.LogCaptureFixture) -> None:
    """The retry log line names provider, model, status and wait, never the key."""
    client, _, _ = make([rate_limit("3"), completion("ok")])
    with caplog.at_level(logging.INFO, logger="src.llm.llm_client"):
        client.chat([], max_tokens=10)
    line = next(r.getMessage() for r in caplog.records if "retryable" in r.getMessage())
    assert "provider=groq" in line and "model=primary-model" in line and "status=429" in line and "wait_s=3.0" in line
    assert SECRET not in caplog.text


def test_budget_caps_calls_inside_one_chat() -> None:
    """With only one call left, a 429 is not retried (the budget is never exceeded)."""
    client, fake, waits = make([rate_limit("1"), completion("never sent")])
    with call_budget(1) as budget, pytest.raises(LLMRateLimitError):
        client.chat([], max_tokens=10)
    assert len(fake.calls) == 1 and budget.used == 1 and waits == []


# --- pipeline: the 4-call cap across retries -------------------------------------------------------------

@pytest.fixture(scope="module")
def schema() -> DatasetSchema:
    """The real schema from data/schema.json."""
    return load_schema()


@pytest.fixture
def df() -> pd.DataFrame:
    """A small prepared DataFrame."""
    return pd.DataFrame({"Region": pd.Categorical(["Asia", "Europe", "Asia"]), "Profit": [10.0, 30.0, 5.0],
                         "Is_Realised": [True, True, True]})


def code_reply(code: str, model: str = "primary-model") -> Any:
    """A codegen JSON completion (as reported by `model`)."""
    return completion(json.dumps({"columns_used": ["Region", "Profit"], "code": code, "explanation": "x"}), model=model)


def test_question_never_exceeds_four_calls(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """429 on codegen (wait + retry), a broken first code, its retry, then the answer: the cap stops the re-ask.

    Calls: 429, bad code, good code (retry), answer with an unsupported number -> no 5th call for the re-ask.
    """
    script = [rate_limit("1"), code_reply("result = df['Nope'].sum()"), code_reply(GOOD_CODE),
              completion("Europe leads with 999,999.00 profit.\nCaption: Europe has the most profit."),
              completion("must never be requested")]
    client, fake, _ = make(script)
    out = run_question("Which region has the highest profit?", df, schema, client)
    assert len(fake.calls) == MAX_CALLS_PER_QUESTION and out.error is None and out.check_status == "trimmed"


def test_fallback_label_and_reuse_in_pipeline(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """After the fallback answered the codegen, the answer step goes straight to the fallback model."""
    settings = replace(GROQ, fallback_model="backup-model")
    script = [rate_limit("1"), rate_limit("1"), code_reply(GOOD_CODE, "backup-model"),
              completion("Europe leads with 30.00 profit.\nCaption: Europe has the most profit, 30.00.",
                         model="backup-model")]
    client, fake, _ = make(script, settings)
    out = run_question("Which region has the highest profit?", df, schema, client)
    assert out.error is None and [c["model"] for c in fake.calls][-2:] == ["backup-model", "backup-model"]
    assert fallback_note(out.llm_calls) == "Answered by fallback model backup-model"


def test_rate_limit_in_pipeline_is_a_friendly_error(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """Rate-limited twice without a fallback: the pipeline returns the busy message, no exception."""
    client, _, _ = make([rate_limit("1"), rate_limit("1")])
    out = run_question("Which region has the highest profit?", df, schema, client)
    assert out.error == GROQ_BUSY_MESSAGE and out.answer_markdown is None
