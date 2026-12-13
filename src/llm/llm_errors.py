"""LLM error types: each carries a friendly `user_message` that is safe to show in the UI (never a traceback)."""

from __future__ import annotations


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
    """The reply was cut off because it reached max_tokens (also after one retry with more tokens)."""


class LLMTimeoutError(LLMError):
    """The model did not answer within the timeout."""


class LLMConnectionError(LLMError):
    """The endpoint could not be reached (also after one retry)."""


class LLMRateLimitError(LLMError):
    """The provider refused the call because of a rate limit (after the allowed wait / fallback)."""


class LLMAuthError(LLMError):
    """The provider rejected the API key (HTTP 401)."""


class LLMServerError(LLMError):
    """The provider returned an HTTP 5xx error (also after one retry)."""


class LLMBudgetError(LLMError):
    """The user action already used its maximum number of LLM calls."""


class RetrySignal(Exception):
    """Internal to LLMClient: a retryable failure; `error` is raised to the caller when no retry is left."""

    def __init__(self, kind: str, error: LLMError, wait_s: float | None, status: int | None) -> None:
        """Store the failure kind ("rate_limit", "connection", "server", "truncated") and its details.

        Args:
            kind: Failure kind.
            error: The friendly error to raise when the retry is not made or fails.
            wait_s: Seconds to wait before the retry (None = unknown).
            status: HTTP status code, if any.
        """
        super().__init__(kind)
        self.kind, self.error, self.wait_s, self.status = kind, error, wait_s, status


AUTH_MESSAGE = "The LLM key is missing or invalid — check LLM_API_KEY in .env or Streamlit secrets."
GROQ_BUSY_MESSAGE = "The free Groq tier is busy (rate limit). Wait about a minute and ask again."
GENERIC_BUSY_MESSAGE = "The language model service is busy (rate limit). Wait about a minute and ask again."
BUDGET_MESSAGE = ("This request reached the limit of {n} language model calls (retries included). "
                  "Please wait a moment and ask again.")
