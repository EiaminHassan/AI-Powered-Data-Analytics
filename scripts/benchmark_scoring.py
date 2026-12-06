"""Automatic scoring for the 10-question benchmark (used by scripts.run_benchmark and the tests).

accuracy 0/1 (result table), completeness 0-2 and format 0-2 (Markdown answer).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROJECT_ROOT

QUESTIONS_PATH = PROJECT_ROOT / "benchmarks" / "questions.json"
TOLERANCE = 0.005  # 0.5% relative
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+\S", re.MULTILINE)


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Read the benchmark questions.

    Args:
        path: questions.json path.

    Returns:
        The list of question dicts.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def _targets(expected: dict[str, Any]) -> list[float]:
    """Expected value plus its accepted alternatives.

    Args:
        expected: {"value", "alternatives", "labels"}.

    Returns:
        Numbers that count as correct.
    """
    return [float(expected["value"]), *(float(v) for v in expected.get("alternatives", []))]


def _cell_matches(value: Any, target: float) -> bool:
    """True when a table cell is a number within TOLERANCE of target.

    Args:
        value: Table cell.
        target: Expected number.

    Returns:
        Whether it matches.
    """
    if isinstance(value, bool) or not pd.api.types.is_number(value) or pd.isna(value):
        return False
    return abs(float(value) - target) <= TOLERANCE * abs(target)


def _cell_is_label(value: Any, labels: list[str]) -> bool:
    """True when a cell's text equals one of the labels (case-insensitive).

    Args:
        value: Table cell.
        labels: Accepted labels.

    Returns:
        Whether it matches.
    """
    text = str(value).strip().lower()
    return any(text == label.strip().lower() for label in labels)


def score_accuracy(expected: dict[str, Any], table: pd.DataFrame | None) -> int:
    """1 when the result table holds the expected number (and, for label questions, the label in the same row).

    Args:
        expected: {"value", "alternatives", "labels"}.
        table: Pipeline result table.

    Returns:
        0 or 1.
    """
    if table is None or table.empty:
        return 0
    targets, labels = _targets(expected), expected.get("labels") or []
    for row in table.itertuples(index=False):
        has_number = any(_cell_matches(v, t) for v in row for t in targets)
        if has_number and (not labels or any(_cell_is_label(v, labels) for v in row)):
            return 1
    return 0


def _text_numbers(text: str) -> list[float]:
    """All numbers written in a text (thousands separators removed).

    Args:
        text: Markdown answer.

    Returns:
        Parsed numbers.
    """
    numbers = []
    for match in NUMBER_RE.findall(text):
        try:
            numbers.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return numbers


def states_number(text: str, target: float) -> bool:
    """True when the text states target exactly, rounded to 2 dp, or (when |target| >= 10) to a whole number.

    "$5,284,387.70" and "5,284,388" count for 5284387.70; "5.28 million" does not.

    Args:
        text: Markdown answer.
        target: Expected number.

    Returns:
        Whether the number is stated.
    """
    accepted = {round(target, 2), round(target, 4)}
    if abs(target) >= 10:
        accepted.add(float(round(target)))
    return any(abs(n - a) < 1e-6 for n in _text_numbers(text) for a in accepted)


def mentions_any(text: str, terms: list[str]) -> bool:
    """True when the text contains any term as a whole word or phrase (case-insensitive).

    Args:
        text: Markdown answer.
        terms: Words or phrases (a term may be a word stem such as "cancel").

    Returns:
        Whether one is present.
    """
    return any(re.search(rf"\b{re.escape(term)}", text, re.IGNORECASE) for term in terms)


def score_completeness(question: dict[str, Any], answer: str | None) -> int:
    """0-2: +1 when the answer states the expected number, +1 when it names the entity or measure.

    Args:
        question: Benchmark item (expected, answer_terms).
        answer: Markdown answer.

    Returns:
        Completeness score.
    """
    if not answer:
        return 0
    number = any(states_number(answer, t) for t in _targets(question["expected"]))
    return int(number) + int(mentions_any(answer, question.get("answer_terms", [])))


def score_format(answer: str | None) -> int:
    """0-2: +1 for a bold first sentence and at least 2 bullets, +1 for 60-250 words and no code block.

    Args:
        answer: Markdown answer.

    Returns:
        Format score.
    """
    if not answer:
        return 0
    first_line = next((line.strip() for line in answer.splitlines() if line.strip()), "")
    layout = first_line.startswith("**") and len(BULLET_RE.findall(answer)) >= 2
    words = len(answer.split())
    length = 60 <= words <= 250 and "```" not in answer
    return int(layout) + int(length)
