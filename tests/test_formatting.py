"""Tests for src.llm.formatting.normalize_markdown (blank line after a list before a paragraph)."""

from __future__ import annotations

import pytest

from src.llm.formatting import normalize_markdown


def test_blank_line_before_why_it_matters() -> None:
    """A bold line right after the last bullet gets its own paragraph."""
    text = "**Canada leads.**\n- Canada: 454,911.29\n- USA: 400,000.00\n**Why it matters:** focus there."
    assert normalize_markdown(text) == (
        "**Canada leads.**\n- Canada: 454,911.29\n- USA: 400,000.00\n\n**Why it matters:** focus there."
    )


def test_numbered_list_and_heading() -> None:
    """Numbered items and a following heading are separated too."""
    assert normalize_markdown("1. one\n2) two\n### Next") == "1. one\n2) two\n\n### Next"


@pytest.mark.parametrize("text", [
    "- a\n- b\n* c\n+ d",                       # consecutive items of any marker
    "- a\n\n**Why it matters:** x",             # already separated
    "- a\n  continued line\n- b",               # indented continuation
    "Plain paragraph\nsecond line",             # no list at all
    "**Bold** start\n- a",                      # paragraph followed by a list
    "",
])
def test_unchanged(text: str) -> None:
    """Text that is already well-formed is returned as is."""
    assert normalize_markdown(text) == text


def test_continuation_then_paragraph() -> None:
    """After an indented continuation of a bullet, a paragraph is still separated."""
    assert normalize_markdown("- a\n  more\nNext") == "- a\n  more\n\nNext"


def test_code_fence_untouched() -> None:
    """Lines inside a fenced code block are not changed."""
    text = "```\n- x = 1\nresult = x\n```"
    assert normalize_markdown(text) == text


def test_idempotent() -> None:
    """Normalising twice gives the same text as once."""
    text = "**A.**\n- x 1\n- y 2\n**Why it matters:** z"
    once = normalize_markdown(text)
    assert normalize_markdown(once) == once
