"""Tests for src.llm.memory (conversation memory)."""

from __future__ import annotations

import pandas as pd

from src.llm.memory import ANSWER_CHARS_IN_CONTEXT, ConversationMemory, Turn, turn_from_result
from src.llm.pipeline import PipelineResult


def _turn(i: int, answer: str = "answer") -> Turn:
    """A small turn numbered i."""
    return Turn(question=f"question {i}", code=f"result = {i}", result_preview=f"| v |\n| --- |\n| {i} |", answer=answer)


def test_keeps_last_five_and_drops_oldest() -> None:
    """Adding 7 turns keeps turns 3-7, oldest first."""
    memory = ConversationMemory()
    for i in range(1, 8):
        memory.add(_turn(i))
    assert len(memory) == 5
    assert [t.question for t in memory.turns] == [f"question {i}" for i in range(3, 8)]
    assert memory.last_question == "question 7"


def test_custom_max_turns() -> None:
    """max_turns is respected."""
    memory = ConversationMemory(max_turns=2)
    for i in range(4):
        memory.add(_turn(i))
    assert [t.question for t in memory.turns] == ["question 2", "question 3"]


def test_turns_is_read_only() -> None:
    """turns returns a tuple, so callers cannot change the stored list."""
    memory = ConversationMemory()
    memory.add(_turn(1))
    assert isinstance(memory.turns, tuple)


def test_clear() -> None:
    """clear() empties the memory."""
    memory = ConversationMemory()
    memory.add(_turn(1))
    memory.clear()
    assert len(memory) == 0 and memory.to_messages() == [] and memory.last_question is None


def test_to_messages_shape() -> None:
    """Two messages per turn: user question then assistant with code, preview and answer."""
    memory = ConversationMemory()
    memory.add(_turn(1, "**One.**"))
    memory.add(_turn(2, "**Two.**"))
    messages = memory.to_messages()
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[0]["content"] == "Q: question 1"
    assert "result = 1" in messages[1]["content"] and "| 1 |" in messages[1]["content"]
    assert "**One.**" in messages[1]["content"]


def test_to_messages_truncates_answer() -> None:
    """Answers longer than 400 characters are cut and end with an ellipsis."""
    memory = ConversationMemory()
    memory.add(_turn(1, "x" * 1000))
    content = memory.to_messages()[1]["content"]
    answer_part = content.split("Answer: ", 1)[1]
    assert len(answer_part) == ANSWER_CHARS_IN_CONTEXT and answer_part.endswith("...")


def test_turn_from_result() -> None:
    """A successful result becomes a Turn with a 10-row preview; a failed one gives None."""
    table = pd.DataFrame({"n": range(30)})
    ok = PipelineResult(question="q", code="result = 1", result=table, answer_markdown="**A.**")
    turn = turn_from_result(ok)
    assert turn is not None and turn.question == "q" and "showing 10 of 30 rows" in turn.result_preview
    assert turn_from_result(PipelineResult(question="q", error="boom")) is None
