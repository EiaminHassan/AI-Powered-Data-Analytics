"""Thin wrapper around the `openai` client for any OpenAI-compatible endpoint (Ollama, Groq).

The wrapper turns transport problems and unusable replies into a small family of
LLMError exceptions that carry a friendly `user_message`, and logs one INFO line per
call (model, elapsed seconds, token counts). The API key is never logged.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import openai

from src.config import CONTEXT_WARNING_RATIO, LLMSettings, get_context_tokens

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base error for LLM calls; `user_message` is safe to show in the UI."""

    def __init__(self, user_message: str) -> None:
        """Store the friendly message.

        Args:
            user_message: Text suitable for end users.
        """
        super().__init__(user_message)
        self.user_message = user_message


class LLMEmptyResponseError(LLMError):
    """The model replied with no text."""


class LLMTruncatedError(LLMError):
    """The reply was cut off because it reached max_tokens."""


class LLMTimeoutError(LLMError):
    """The model did not answer within the timeout."""


class LLMConnectionError(LLMError):
    """The endpoint could not be reached."""


class LLMRateLimitError(LLMError):
    """The provider refused the call because of a rate limit."""


@dataclass
class LLMResponse:
    """One chat completion reply."""

    text: str
    finish_reason: str | None
    model: str
    elapsed_s: float
    prompt_tokens: int | None
    completion_tokens: int | None


class LLMClient:
    """Chat client for an OpenAI-compatible endpoint, configured by LLMSettings."""

    def __init__(self, settings: LLMSettings, client: Any | None = None) -> None:
        """Create the client.

        Args:
            settings: Endpoint, model, key and timeout.
            client: Optional pre-built openai client (used by tests); built from settings when None.
        """
        self.settings = settings
        self._client = client or openai.OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.timeout_seconds,
            max_retries=0,
        )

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

    def _create(self, messages: list[dict[str, str]], max_tokens: int, temperature: float,
                json_mode: bool) -> Any:
        """Call the chat completions API, mapping openai errors to LLMError subclasses.

        Args:
            messages: Chat messages.
            max_tokens: Completion token limit.
            temperature: Sampling temperature.
            json_mode: Request a JSON object reply.

        Returns:
            The raw openai ChatCompletion.
        """
        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "max_tokens": self._effective_max_tokens(max_tokens),
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.settings.reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self.settings.reasoning_effort}
        try:
            return self._client.chat.completions.create(**kwargs)
        except openai.APITimeoutError as exc:  # subclass of APIConnectionError: check first
            raise LLMTimeoutError(
                f"The language model did not answer within {self.settings.timeout_seconds:.0f} s. "
                "Try a simpler question or try again in a moment."
            ) from exc
        except openai.APIConnectionError as exc:
            hint = " Is Ollama running? Try: ollama serve" if self.provider == "ollama" else ""
            raise LLMConnectionError(f"Cannot reach the LLM at {self.settings.base_url}.{hint}") from exc
        except openai.RateLimitError as exc:
            raise LLMRateLimitError(
                "The language model service is busy (rate limit reached). Please wait a minute and try again."
            ) from exc
        except openai.APIStatusError as exc:
            raise LLMError(
                f"The language model service returned an error (HTTP {exc.status_code}). Please try again."
            ) from exc

    def _check_context(self, prompt_tokens: int | None) -> None:
        """Log a WARNING when the prompt uses more than 85% of the configured context window.

        Args:
            prompt_tokens: Prompt token count reported by the provider, if any.
        """
        limit = get_context_tokens()
        if prompt_tokens is not None and prompt_tokens > CONTEXT_WARNING_RATIO * limit:
            logger.warning("prompt is close to the context limit: %d of %d tokens", prompt_tokens, limit)

    def chat(self, messages: list[dict[str, str]], max_tokens: int, temperature: float = 0.0,
             json_mode: bool = False) -> LLMResponse:
        """Send a chat request and return the reply text with metadata.

        Args:
            messages: Chat messages as {"role", "content"} dicts.
            max_tokens: Maximum completion tokens.
            temperature: Sampling temperature (0.0 = deterministic as far as the provider allows).
            json_mode: When True, sends response_format={"type": "json_object"}.

        Returns:
            An LLMResponse.

        Raises:
            LLMError: Or a subclass, with a friendly user_message.
        """
        start = time.perf_counter()
        completion = self._create(messages, max_tokens, temperature, json_mode)
        elapsed = time.perf_counter() - start
        choice = completion.choices[0] if completion.choices else None
        text = (choice.message.content or "") if choice is not None else ""
        finish_reason = choice.finish_reason if choice is not None else None
        usage = getattr(completion, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        logger.info("llm model=%s elapsed_s=%.2f prompt_tokens=%s completion_tokens=%s",
                    self.settings.model, elapsed, prompt_tokens, completion_tokens)
        self._check_context(prompt_tokens)
        if finish_reason == "length":
            raise LLMTruncatedError(
                "The language model's answer was cut off because it was too long. Try a narrower question."
            )
        if not text.strip():
            raise LLMEmptyResponseError("The language model returned an empty answer. Please try again.")
        return LLMResponse(
            text=text,
            finish_reason=finish_reason,
            model=getattr(completion, "model", None) or self.settings.model,
            elapsed_s=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
