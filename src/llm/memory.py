"""Short conversation memory (B4): the last few question/answer turns, replayed to the LLM.

Each turn keeps the question, the generated code, a small Markdown preview of the result
and the answer. to_messages() turns them into compact chat messages so follow-up
questions ("and in 2024 only?") can reuse the earlier logic. Turns also keep the filters
that were active, the full result, the auto chart spec, the caption and the narrative check status, so
exports can rebuild each answer exactly as it was produced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.llm.formatting import dataframe_to_markdown

if TYPE_CHECKING:
    from src.llm.pipeline import PipelineResult

DEFAULT_MAX_TURNS = 5
ANSWER_CHARS_IN_CONTEXT = 400
PREVIEW_ROWS = 10


@dataclass(frozen=True)
class Turn:
    """One completed question and what the assistant produced for it."""

    question: str
    code: str
    result_preview: str
    answer: str
    filters_text: str = ""
    caption: str = ""
    caption_source: str = ""
    chart_spec: Any = field(default=None, compare=False)
    result: pd.DataFrame | None = field(default=None, compare=False, repr=False)
    n_rows_in_scope: int | None = None
    check_status: str = ""


def _truncate(text: str, limit: int) -> str:
    """Cut text to at most `limit` characters, ending with "..." when cut.

    Args:
        text: Text to shorten.
        limit: Maximum length.

    Returns:
        The original or shortened text.
    """
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


class ConversationMemory:
    """Keeps the most recent turns (oldest dropped first)."""

    def __init__(self, max_turns: int = DEFAULT_MAX_TURNS) -> None:
        """Create an empty memory.

        Args:
            max_turns: How many turns to keep.
        """
        self.max_turns = max_turns
        self._turns: list[Turn] = []

    def add(self, turn: Turn) -> None:
        """Store a turn, dropping the oldest when more than max_turns are held.

        Args:
            turn: The completed turn.
        """
        self._turns.append(turn)
        del self._turns[: max(0, len(self._turns) - self.max_turns)]

    def clear(self) -> None:
        """Forget every turn."""
        self._turns.clear()

    @property
    def turns(self) -> tuple[Turn, ...]:
        """The stored turns, oldest first (read-only)."""
        return tuple(self._turns)

    def __len__(self) -> int:
        """Number of stored turns."""
        return len(self._turns)

    @property
    def last_question(self) -> str | None:
        """The most recent question, or None when empty."""
        return self._turns[-1].question if self._turns else None

    @property
    def last_filters(self) -> str | None:
        """The filter description of the most recent turn, or None when empty."""
        return self._turns[-1].filters_text if self._turns else None

    def to_messages(self) -> list[dict[str, str]]:
        """Render the turns as chat messages: one user and one assistant message per turn.

        Returns:
            Messages in order; the assistant message holds the code, result preview and the
            answer cut to ANSWER_CHARS_IN_CONTEXT characters.
        """
        messages: list[dict[str, str]] = []
        for turn in self._turns:
            filters = f"Filters: {turn.filters_text}\n" if turn.filters_text else ""
            assistant = (
                f"{filters}Code:\n{turn.code}\n\n"
                f"Result (preview):\n{turn.result_preview}\n\n"
                f"Answer: {_truncate(turn.answer, ANSWER_CHARS_IN_CONTEXT)}"
            )
            messages.append({"role": "user", "content": f"Q: {turn.question.strip()}"})
            messages.append({"role": "assistant", "content": assistant})
        return messages


def turn_from_result(out: "PipelineResult") -> Turn | None:
    """Build a Turn from a successful pipeline result.

    Args:
        out: Result of run_question.

    Returns:
        The Turn, or None when the result has an error or no table/answer.
    """
    if out.error or out.result is None or not out.answer_markdown:
        return None
    preview = dataframe_to_markdown(out.result, max_rows=PREVIEW_ROWS)
    return Turn(question=out.question, code=out.code, result_preview=preview, answer=out.answer_markdown,
                filters_text=out.filters_text, caption=out.caption or "", caption_source=out.caption_source,
                chart_spec=out.chart_spec, result=out.result, n_rows_in_scope=out.n_rows_in_scope,
                check_status=out.check_status)
