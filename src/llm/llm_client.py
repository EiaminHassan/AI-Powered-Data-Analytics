"""Thin wrapper around the `openai` client for any OpenAI-compatible endpoint (Ollama, Groq).

The wrapper turns transport problems and unusable replies into the LLMError family (src.llm.llm_errors), each
with a friendly `user_message`, and logs one INFO line per call (provider, model, seconds, tokens). The API key is
never logged and is masked in repr().

Resilience (every HTTP attempt counts in the per-question budget of src.llm.call_policy, at most 4 calls):
- HTTP 429: wait for Retry-After (or the "try again in N s" in the message) when it is <= 20 s, telling the UI
  "Groq rate limit reached — retrying in N s…", and retry ONCE. If it still fails and LLM_FALLBACK_MODEL is set,
  call that model once (the reply is marked `fallback=True` and later calls of the same question use it directly);
  otherwise raise LLMRateLimitError("The free Groq tier is busy ...").
- Connection errors and HTTP 5xx: one retry after 2 s, then a friendly message.
- finish_reason "length": one retry with twice the max tokens, then LLMTruncatedError.
- HTTP 401: LLMAuthError (no retry); timeout: LLMTimeoutError with the elapsed time (no retry).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import openai

from src.config import CONTEXT_WARNING_RATIO, LLMSettings, get_context_tokens, mask_secret
from src.llm.call_policy import (
    MAX_RATE_LIMIT_WAIT_S, TRANSIENT_RETRY_WAIT_S, can_afford, current_budget, parse_retry_after, report_status,
    response_headers, wait_label,
)
from src.llm.llm_errors import (  # noqa: F401 - re-exported: callers import the errors from here
    AUTH_MESSAGE, BUDGET_MESSAGE, GENERIC_BUSY_MESSAGE, GROQ_BUSY_MESSAGE, LLMAuthError, LLMBudgetError,
    LLMConnectionError, LLMEmptyResponseError, LLMError, LLMRateLimitError, LLMServerError, LLMTimeoutError,
    LLMTruncatedError, RetrySignal,
)

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """One chat completion reply (`fallback` is True when LLM_FALLBACK_MODEL answered)."""

    text: str
    finish_reason: str | None
    model: str
    elapsed_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    fallback: bool = False


class LLMClient:
    """Chat client for an OpenAI-compatible endpoint, configured by LLMSettings."""

    def __init__(self, settings: LLMSettings, client: Any | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        """Create the client.

        Args:
            settings: Endpoint, model, key, timeout and optional fallback model.
            client: Optional pre-built openai client (used by tests); built from settings when None.
            sleep: Wait function for retries (tests pass a no-op).
        """
        self.settings = settings
        self._sleep = sleep
        self._client = client or openai.OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.timeout_seconds,
            max_retries=0,
        )

    def __repr__(self) -> str:
        """Provider, model and a masked key (never the key itself)."""
        return (f"LLMClient(provider={self.provider!r}, model={self.model!r}, "
                f"api_key={mask_secret(self.settings.api_key)})")

    @property
    def provider(self) -> str:
        """Provider name from the settings (e.g. "ollama", "groq")."""
        return self.settings.provider

    @property
    def model(self) -> str:
        """Model name from the settings."""
        return self.settings.model

    def _effective_max_tokens(self, max_tokens: int) -> int:
        """Apply the optional min_max_tokens floor (for reasoning models).

        Args:
            max_tokens: Limit requested by the caller.

        Returns:
            max(max_tokens, settings.min_max_tokens) when a floor is set, else max_tokens.
        """
        floor = self.settings.min_max_tokens
        return max(max_tokens, floor) if floor else max_tokens

    def _busy_message(self) -> str:
        """The final rate-limit message for this provider."""
        return GROQ_BUSY_MESSAGE if self.provider == "groq" else GENERIC_BUSY_MESSAGE

    def _spend_call(self) -> None:
        """Count one HTTP attempt in the active budget, refusing when none is left."""
        budget = current_budget()
        if budget is None:
            return
        if budget.remaining < 1:
            raise LLMBudgetError(BUDGET_MESSAGE.format(n=budget.max_calls))
        budget.used += 1

    def _create(self, model: str, messages: list[dict[str, str]], max_tokens: int, temperature: float,
                json_mode: bool) -> Any:
        """One chat-completions HTTP attempt, mapping openai errors to LLMError subclasses or a retry signal.

        Args:
            model: Model id (primary or fallback).
            messages: Chat messages.
            max_tokens: Completion token limit (already floored).
            temperature: Sampling temperature.
            json_mode: Request a JSON object reply.

        Returns:
            The raw openai ChatCompletion.
        """
        self._spend_call()
        kwargs: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens,
                                  "temperature": temperature}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.settings.reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self.settings.reasoning_effort}
        start = time.perf_counter()
        try:
            return self._client.chat.completions.create(**kwargs)
        except openai.APITimeoutError as exc:  # subclass of APIConnectionError: check first
            raise LLMTimeoutError(
                f"The language model did not answer within {self.settings.timeout_seconds:.0f} s "
                f"(waited {time.perf_counter() - start:.1f} s). Try a simpler question or try again in a moment."
            ) from exc
        except openai.APIConnectionError as exc:
            hint = " Is Ollama running? Try: ollama serve" if self.provider == "ollama" else ""
            error = LLMConnectionError(f"Cannot reach the LLM at {self.settings.base_url}.{hint}")
            raise RetrySignal("connection", error, TRANSIENT_RETRY_WAIT_S, None) from exc
        except openai.RateLimitError as exc:
            wait = parse_retry_after(response_headers(exc), str(exc))
            raise RetrySignal("rate_limit", LLMRateLimitError(self._busy_message()), wait, 429) from exc
        except openai.AuthenticationError as exc:
            logger.warning("llm auth failed provider=%s model=%s status=401", self.provider, model)
            raise LLMAuthError(AUTH_MESSAGE) from exc
        except openai.APIStatusError as exc:
            error = LLMServerError(f"The language model service returned an error (HTTP {exc.status_code}). "
                                   "Please try again in a moment.")
            if exc.status_code >= 500:
                raise RetrySignal("server", error, TRANSIENT_RETRY_WAIT_S, exc.status_code) from exc
            raise LLMError(f"The language model service returned an error (HTTP {exc.status_code}). "
                           "Please try again.") from exc

    def _check_context(self, prompt_tokens: int | None) -> None:
        """Log a WARNING when the prompt uses more than 85% of the configured context window.

        Args:
            prompt_tokens: Prompt token count reported by the provider, if any.
        """
        limit = get_context_tokens()
        if prompt_tokens is not None and prompt_tokens > CONTEXT_WARNING_RATIO * limit:
            logger.warning("prompt is close to the context limit: %d of %d tokens", prompt_tokens, limit)

    def _complete(self, model: str, messages: list[dict[str, str]], max_tokens: int, temperature: float,
                  json_mode: bool) -> LLMResponse:
        """One attempt turned into an LLMResponse (truncation becomes a retry signal).

        Args:
            model: Model id.
            messages: Chat messages.
            max_tokens: Completion token limit (already floored).
            temperature: Sampling temperature.
            json_mode: Request a JSON object reply.

        Returns:
            The LLMResponse.
        """
        start = time.perf_counter()
        completion = self._create(model, messages, max_tokens, temperature, json_mode)
        elapsed = time.perf_counter() - start
        choice = completion.choices[0] if completion.choices else None
        text = (choice.message.content or "") if choice is not None else ""
        finish_reason = choice.finish_reason if choice is not None else None
        usage = getattr(completion, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        logger.info("llm provider=%s model=%s elapsed_s=%.2f prompt_tokens=%s completion_tokens=%s",
                    self.provider, model, elapsed, prompt_tokens, completion_tokens)
        self._check_context(prompt_tokens)
        if finish_reason == "length":
            error = LLMTruncatedError("The language model's answer was cut off because it was too long, "
                                      "even with a larger limit. Try a narrower question.")
            raise RetrySignal("truncated", error, 0.0, None)
        if not text.strip():
            raise LLMEmptyResponseError("The language model returned an empty answer. Please try again.")
        return LLMResponse(text=text, finish_reason=finish_reason, model=getattr(completion, "model", None) or model,
                           elapsed_s=elapsed, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)

    def _prepare_retry(self, signal: RetrySignal, model: str) -> bool:
        """Log the failure and, when a retry is allowed, tell the UI and wait. False = do not retry.

        Args:
            signal: The retryable failure.
            model: Model id of the failed attempt.

        Returns:
            True when the caller should retry once.
        """
        logger.warning("llm retryable failure provider=%s model=%s kind=%s status=%s wait_s=%s",
                       self.provider, model, signal.kind, signal.status,
                       None if signal.wait_s is None else round(signal.wait_s, 2))
        if not can_afford(1):
            return False
        if signal.kind == "rate_limit":
            if signal.wait_s is None or signal.wait_s > MAX_RATE_LIMIT_WAIT_S:
                return False
            report_status(f"{self.provider.title()} rate limit reached — retrying in {wait_label(signal.wait_s)} s…")
        elif signal.kind in ("connection", "server"):
            report_status(f"The language model did not respond — retrying in {wait_label(signal.wait_s or 0)} s…")
        if signal.wait_s:
            self._sleep(signal.wait_s)
        return True

    def _with_retry(self, model: str, messages: list[dict[str, str]], max_tokens: int, temperature: float,
                    json_mode: bool) -> LLMResponse:
        """Call `model` with at most one retry for a rate limit, a transient error or a truncated reply.

        Args:
            model: Model id.
            messages: Chat messages.
            max_tokens: Requested completion limit (the floor is applied here; doubled on a truncation retry).
            temperature: Sampling temperature.
            json_mode: Request a JSON object reply.

        Returns:
            The LLMResponse.

        Raises:
            LLMError: The friendly error of the last failure.
        """
        tokens = self._effective_max_tokens(max_tokens)
        for attempt in (1, 2):
            try:
                return self._complete(model, messages, tokens, temperature, json_mode)
            except RetrySignal as signal:
                if attempt == 2 or not self._prepare_retry(signal, model):
                    raise signal.error from signal
                if signal.kind == "truncated":
                    tokens *= 2
        raise AssertionError("unreachable")  # pragma: no cover

    def chat(self, messages: list[dict[str, str]], max_tokens: int, temperature: float = 0.0,
             json_mode: bool = False) -> LLMResponse:
        """Send a chat request and return the reply text with metadata.

        Args:
            messages: Chat messages as {"role", "content"} dicts.
            max_tokens: Maximum completion tokens.
            temperature: Sampling temperature (0.0 = deterministic as far as the provider allows).
            json_mode: When True, sends response_format={"type": "json_object"}.

        Returns:
            An LLMResponse (fallback=True when LLM_FALLBACK_MODEL answered).

        Raises:
            LLMError: Or a subclass, with a friendly user_message.
        """
        fallback, budget = self.settings.fallback_model, current_budget()
        if fallback and budget is not None and budget.use_fallback:  # an earlier call of this question switched
            response = self._with_retry(fallback, messages, max_tokens, temperature, json_mode)
            response.fallback = True
            return response
        try:
            return self._with_retry(self.settings.model, messages, max_tokens, temperature, json_mode)
        except LLMRateLimitError:
            if not fallback or fallback == self.settings.model or not can_afford(1):
                raise
        logger.warning("llm switching to fallback model provider=%s model=%s fallback=%s",
                       self.provider, self.settings.model, fallback)
        report_status(f"{self.provider.title()} rate limit reached — trying fallback model {fallback}…")
        response = self._with_retry(fallback, messages, max_tokens, temperature, json_mode)
        response.fallback = True
        if budget is not None:
            budget.use_fallback = True
        return response
