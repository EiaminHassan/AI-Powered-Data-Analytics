"""Tests for src.llm.llm_client with a mocked openai client (no network)."""

from __future__ import annotations

import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import httpx2 as httpx  # the HTTP library openai 3.x is built on (installed with openai)
import openai
import pytest

from src.config import LLMSettings, get_groq_settings, get_llm_settings
from src.llm.llm_client import (
    LLMClient, LLMConnectionError, LLMEmptyResponseError, LLMRateLimitError, LLMTimeoutError, LLMTruncatedError,
)

SECRET = "sk-test-secret-123"
SETTINGS = LLMSettings("ollama", "http://localhost:11434/v1", "test-model", SECRET, 5.0)
REQUEST = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")


def _completion(content: str | None, finish_reason: str = "stop", prompt_tokens: int = 10) -> Any:
    """Build a minimal ChatCompletion-like object."""
    choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=5)
    return SimpleNamespace(choices=[choice], usage=usage, model="test-model")


class FakeOpenAI:
    """Stands in for openai.OpenAI: returns a scripted completion or raises an exception."""

    def __init__(self, outcome: Any) -> None:
        """Store the outcome and expose .chat.completions.create."""
        self.outcome = outcome
        self.kwargs: dict[str, Any] = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: Any) -> Any:
        """Record the call and return or raise the outcome."""
        self.kwargs = kwargs
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _client(outcome: Any) -> tuple[LLMClient, FakeOpenAI]:
    """Create an LLMClient wired to a FakeOpenAI."""
    fake = FakeOpenAI(outcome)
    return LLMClient(SETTINGS, client=fake, sleep=lambda _s: None), fake


def test_success_returns_response() -> None:
    """A normal reply becomes an LLMResponse with text and token counts."""
    client, _ = _client(_completion("hello"))
    resp = client.chat([{"role": "user", "content": "hi"}], max_tokens=10)
    assert resp.text == "hello" and resp.finish_reason == "stop" and resp.prompt_tokens == 10


def test_json_mode_sets_response_format() -> None:
    """json_mode=True sends response_format json_object; default sends none."""
    client, fake = _client(_completion("{}"))
    client.chat([], max_tokens=10, json_mode=True)
    assert fake.kwargs["response_format"] == {"type": "json_object"}
    client.chat([], max_tokens=10)
    assert "response_format" not in fake.kwargs


@pytest.mark.parametrize("content", ["", "   \n", None])
def test_empty_content(content: str | None) -> None:
    """Empty or whitespace content raises LLMEmptyResponseError."""
    client, _ = _client(_completion(content))
    with pytest.raises(LLMEmptyResponseError):
        client.chat([], max_tokens=10)


def test_truncated() -> None:
    """finish_reason 'length' raises LLMTruncatedError."""
    client, _ = _client(_completion("partial", finish_reason="length"))
    with pytest.raises(LLMTruncatedError):
        client.chat([], max_tokens=10)


@pytest.mark.parametrize("exc, expected", [
    (openai.APITimeoutError(request=REQUEST), LLMTimeoutError),
    (openai.APIConnectionError(request=REQUEST), LLMConnectionError),
    (openai.RateLimitError("slow down", response=httpx.Response(429, request=REQUEST), body=None),
     LLMRateLimitError),
])
def test_exceptions_mapped(exc: Exception, expected: type) -> None:
    """openai timeout/connection/rate-limit errors map to the matching LLMError subclass."""
    client, _ = _client(exc)
    with pytest.raises(expected) as info:
        client.chat([], max_tokens=10)
    assert info.value.user_message


def test_connection_message_mentions_ollama() -> None:
    """The connection error names the base URL and suggests ollama serve."""
    client, _ = _client(openai.APIConnectionError(request=REQUEST))
    with pytest.raises(LLMConnectionError) as info:
        client.chat([], max_tokens=10)
    assert "http://localhost:11434/v1" in info.value.user_message and "ollama serve" in info.value.user_message


def test_context_warning(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """A prompt above 85% of LLM_CONTEXT_TOKENS logs a WARNING."""
    monkeypatch.setenv("LLM_CONTEXT_TOKENS", "1000")
    client, _ = _client(_completion("ok", prompt_tokens=900))
    with caplog.at_level(logging.INFO, logger="src.llm.llm_client"):
        client.chat([], max_tokens=10)
    assert any(r.levelno == logging.WARNING and "context limit" in r.message for r in caplog.records)


def test_api_key_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    """The API key is absent from repr(settings) and from all log output."""
    assert SECRET not in repr(SETTINGS)
    client, _ = _client(_completion("ok"))
    with caplog.at_level(logging.DEBUG):
        client.chat([], max_tokens=10)
    assert caplog.records and SECRET not in caplog.text


def test_groq_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_groq_settings returns None without a key and Groq settings with one (key hidden in repr)."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)  # the .env may configure the app for Groq
    assert get_groq_settings() is None
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    monkeypatch.setenv("GROQ_MODEL", "m")
    s = get_groq_settings()
    assert s is not None and s.provider == "groq" and s.base_url == "https://api.groq.com/openai/v1"
    assert s.model == "m" and SECRET not in repr(s)
    assert s.reasoning_effort == "low" and s.min_max_tokens == 2000
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "medium")
    assert get_groq_settings().reasoning_effort == "medium"  # type: ignore[union-attr]


def test_groq_settings_fall_back_to_app_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM_PROVIDER=groq without GROQ_API_KEY: the app's LLM_API_KEY / LLM_MODEL are used; GROQ_* still win."""
    for name in ("GROQ_API_KEY", "GROQ_MODEL", "GROQ_REASONING_EFFORT", "LLM_REASONING_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "Groq")
    monkeypatch.setenv("LLM_API_KEY", SECRET)
    monkeypatch.setenv("LLM_MODEL", "app-model")
    s = get_groq_settings()
    assert s is not None and s.api_key == SECRET and s.model == "app-model"
    assert s.base_url == "https://api.groq.com/openai/v1" and s.reasoning_effort == "low" and SECRET not in repr(s)
    monkeypatch.setenv("LLM_REASONING_EFFORT", "medium")
    monkeypatch.setenv("GROQ_MODEL", "groq-model")
    s = get_groq_settings()
    assert s is not None and s.model == "groq-model" and s.reasoning_effort == "medium"
    monkeypatch.setenv("GROQ_API_KEY", "other-test-key")
    assert get_groq_settings().api_key == "other-test-key"  # type: ignore[union-attr]
    monkeypatch.setenv("LLM_PROVIDER", "ollama")  # an Ollama app key is never sent to Groq
    monkeypatch.delenv("GROQ_API_KEY")
    assert get_groq_settings() is None


def test_no_reasoning_options_by_default() -> None:
    """Without reasoning settings (Ollama), no extra_body is sent and max_tokens is unchanged."""
    client, fake = _client(_completion("ok"))
    client.chat([], max_tokens=700)
    assert "extra_body" not in fake.kwargs and fake.kwargs["max_tokens"] == 700


def test_reasoning_options_sent_when_configured() -> None:
    """reasoning_effort is sent as extra_body and max_tokens is raised to the floor."""
    settings = replace(SETTINGS, provider="groq", reasoning_effort="low", min_max_tokens=2000)
    fake = FakeOpenAI(_completion("ok"))
    LLMClient(settings, client=fake).chat([], max_tokens=700)
    assert fake.kwargs["extra_body"] == {"reasoning_effort": "low"} and fake.kwargs["max_tokens"] == 2000


def test_token_floor_keeps_larger_request() -> None:
    """A request above the floor keeps its own max_tokens; floor alone adds no extra_body."""
    fake = FakeOpenAI(_completion("ok"))
    LLMClient(replace(SETTINGS, min_max_tokens=2000), client=fake).chat([], max_tokens=3000)
    assert fake.kwargs["max_tokens"] == 3000 and "extra_body" not in fake.kwargs


def test_llm_reasoning_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM_REASONING_EFFORT / LLM_MIN_MAX_TOKENS are read when set and None when unset or invalid."""
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("LLM_MIN_MAX_TOKENS", raising=False)
    s = get_llm_settings()
    assert s.reasoning_effort is None and s.min_max_tokens is None
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    monkeypatch.setenv("LLM_MIN_MAX_TOKENS", "2000")
    s = get_llm_settings()
    assert s.reasoning_effort == "low" and s.min_max_tokens == 2000
    monkeypatch.setenv("LLM_MIN_MAX_TOKENS", "abc")
    assert get_llm_settings().min_max_tokens is None
