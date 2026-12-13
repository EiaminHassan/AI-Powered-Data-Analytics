"""Per-question LLM call budget, a status hook for the UI and Retry-After parsing.

One user action (a question, a preset report, a comparison narrative or a story) may make at most
MAX_CALLS_PER_QUESTION LLM calls in total, counting every HTTP attempt: code generation, its retry, the answer,
its re-ask, and the client's own rate-limit / transient-error retries and fallback-model call. The budget lives in a
ContextVar, so it follows the thread that runs the work and needs no Streamlit; `with_call_budget` opens a fresh
budget around an entry-point function.

The status hook lets the client report "Groq rate limit reached — retrying in 7 s…" to whoever is waiting (the
Streamlit elapsed-time indicator); without a listener the message is only logged.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar

MAX_CALLS_PER_QUESTION = 4
MAX_RATE_LIMIT_WAIT_S = 20.0  # longer waits are not worth it: go to the fallback model or the friendly message
TRANSIENT_RETRY_WAIT_S = 2.0

_P = ParamSpec("_P")
_R = TypeVar("_R")
_WAIT_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_TRY_AGAIN_RE = re.compile(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", re.IGNORECASE)


@dataclass
class CallBudget:
    """How many LLM calls one user action may still make, and whether it switched to the fallback model."""

    max_calls: int = MAX_CALLS_PER_QUESTION
    used: int = 0
    use_fallback: bool = False

    @property
    def remaining(self) -> int:
        """Calls left in this budget (never negative)."""
        return max(self.max_calls - self.used, 0)


_BUDGET: ContextVar[CallBudget | None] = ContextVar("llm_call_budget", default=None)
_STATUS: ContextVar[Callable[[str], None] | None] = ContextVar("llm_status_listener", default=None)


@contextmanager
def call_budget(max_calls: int = MAX_CALLS_PER_QUESTION) -> Iterator[CallBudget]:
    """Open a fresh call budget for the code inside the `with` block (in this thread / context).

    Args:
        max_calls: Total LLM calls allowed inside the block.

    Yields:
        The CallBudget (its .used count can be read afterwards).
    """
    budget = CallBudget(max_calls)
    token = _BUDGET.set(budget)
    try:
        yield budget
    finally:
        _BUDGET.reset(token)


def with_call_budget(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Decorator: run `func` inside a fresh call_budget(MAX_CALLS_PER_QUESTION).

    Args:
        func: An entry point such as run_question.

    Returns:
        The wrapped function.
    """
    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        """Call func with a fresh budget."""
        with call_budget():
            return func(*args, **kwargs)
    return wrapper


def current_budget() -> CallBudget | None:
    """The active budget, or None when no budget was opened (calls are then unlimited).

    Returns:
        The CallBudget of the running user action, or None.
    """
    return _BUDGET.get()


def can_afford(calls: int) -> bool:
    """Whether `calls` more LLM calls fit in the active budget (always True without a budget).

    Args:
        calls: Number of further calls planned (e.g. 2 = a retry plus the answer that must follow it).

    Returns:
        True when they fit.
    """
    budget = current_budget()
    return budget is None or budget.remaining >= calls


@contextmanager
def status_listener(callback: Callable[[str], None]) -> Iterator[None]:
    """Send client status messages (rate-limit waits, fallback model) to `callback` inside the block.

    Args:
        callback: Receives one short text per event; must be thread-safe and must not raise.

    Yields:
        Nothing.
    """
    token = _STATUS.set(callback)
    try:
        yield
    finally:
        _STATUS.reset(token)


def report_status(message: str) -> None:
    """Pass a status message to the active listener, if any.

    Args:
        message: Short user-facing text.
    """
    callback = _STATUS.get()
    if callback is not None:
        callback(message)


def _seconds(text: str) -> float:
    """Sum the "1m23.5s" / "450ms" tokens of a Groq wait time into seconds."""
    factors = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(value) * factors[unit] for value, unit in _WAIT_TOKEN_RE.findall(text))


def parse_retry_after(headers: Mapping[str, str] | None, message: str = "") -> float | None:
    """The wait a rate-limited provider asks for: the Retry-After header, else "try again in 7.66s" in the message.

    Args:
        headers: Response headers (case-insensitive mapping such as httpx.Headers), or None.
        message: The error message text.

    Returns:
        Seconds to wait (>= 0), or None when neither source gives a number.
    """
    raw = (headers or {}).get("retry-after") if headers is not None else None
    if raw:
        try:
            return max(float(raw), 0.0)
        except ValueError:
            pass  # an HTTP date: fall back to the message
    match = _TRY_AGAIN_RE.search(message or "")
    return _seconds(match.group(1)) if match else None


def wait_label(seconds: float) -> int:
    """Whole seconds shown to the user (rounded up, at least 1).

    Args:
        seconds: Wait time.

    Returns:
        The rounded-up number of seconds.
    """
    return max(math.ceil(seconds), 1)


def response_headers(exc: Any) -> Mapping[str, str] | None:
    """The HTTP response headers of an openai APIStatusError, or None.

    Args:
        exc: The exception.

    Returns:
        The headers mapping, if the exception carries a response.
    """
    response = getattr(exc, "response", None)
    return getattr(response, "headers", None)
