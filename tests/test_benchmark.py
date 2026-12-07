"""Tests for benchmarks/questions.json and the scoring functions in scripts.benchmark_scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.benchmark_scoring import (
    load_questions, score_accuracy, score_completeness, score_format, states_number,
)
from scripts.run_benchmark import comparison_section

GOOD_ANSWER = (
    "**Total revenue across all orders is $5,284,387.70.**\n"
    "- The figure covers all 10,000 orders, including cancelled and returned ones.\n"
    "- Revenue is summed over every order status and every region in the dataset.\n"
    "- Realised revenue would be lower because cancelled and returned orders are excluded there.\n"
    "**Why it matters:** this is the headline sales figure for the whole 2021-2024 period and the base for "
    "every share and growth rate shown elsewhere in the app."
)


def _question(qid: int) -> dict:
    """One benchmark item by id."""
    return next(q for q in load_questions() if q["id"] == qid)


def test_questions_file() -> None:
    """10 items with ids 1-10, expected values and checks; Q10 is a follow-up pair."""
    questions = load_questions()
    assert [q["id"] for q in questions] == list(range(1, 11))
    for q in questions:
        assert q["question"] and q["check"] in {"number", "label"} and "value" in q["expected"]
        assert q["check"] != "label" or q["expected"]["labels"]
    assert _question(1)["expected"]["value"] == 5284387.70
    assert _question(10)["setup_question"] == "Which region has the highest total profit?"
    assert _question(10)["expected"]["labels"] == ["Asia"]


def test_accuracy_number() -> None:
    """A table cell within 0.5% counts; a different value does not; alternatives count."""
    expected = _question(1)["expected"]
    assert score_accuracy(expected, pd.DataFrame({"Revenue": [5_284_387.7]})) == 1
    assert score_accuracy(expected, pd.DataFrame({"Revenue": [3_845_611.08]})) == 0
    assert score_accuracy(expected, None) == 0
    assert score_accuracy(_question(4)["expected"], pd.DataFrame({"pct": [18.52]})) == 1


def test_accuracy_label_needs_same_row() -> None:
    """Label questions need the label and the number in the same row; Month 10 counts as "10"."""
    expected = _question(2)["expected"]
    good = pd.DataFrame({"Country": ["Canada", "USA"], "Revenue": [454_911.29, 400_000.0]})
    wrong = pd.DataFrame({"Country": ["USA", "Canada"], "Revenue": [454_911.29, 1.0]})
    assert score_accuracy(expected, good) == 1 and score_accuracy(expected, wrong) == 0
    assert score_accuracy(_question(7)["expected"], pd.DataFrame({"Month": [10], "Revenue": [243_996.98]})) == 1


def test_accuracy_row_mean_margin_is_wrong() -> None:
    """Q6: the mean of row margins (23.34) is not accepted."""
    assert score_accuracy(_question(6)["expected"], pd.DataFrame({"m": [23.34]})) == 0


def test_states_number() -> None:
    """Separators, 2 dp and whole-number rounding count; "5.28 million" alone does not."""
    assert states_number("Revenue was $5,284,387.70.", 5_284_387.70)
    assert states_number("Revenue was about 5,284,388.", 5_284_387.70)
    assert not states_number("Revenue was 5.28 million.", 5_284_387.70)
    assert states_number("85.48% of them", 85.48) and states_number("about 85%", 85.48)
    assert not states_number("0 orders", 0.1852) and states_number("0.19 on average", 0.1852)


def test_completeness() -> None:
    """Number + measure gives 2; label only gives 1; nothing gives 0."""
    assert score_completeness(_question(1), GOOD_ANSWER) == 2
    assert score_completeness(_question(1), "**Revenue was 5.28 million.**") == 1
    assert score_completeness(_question(2), "**Canada leads.**") == 1
    assert score_completeness(_question(2), "**Canada leads with 454,911.29.**") == 2
    assert score_completeness(_question(3), None) == 0


def test_format() -> None:
    """Bold opening + 2 bullets + 60-250 words = 2; a short plain answer = 0; code blocks lose a point."""
    assert score_format(GOOD_ANSWER) == 2
    assert score_format("Revenue is 5,284,387.70.") == 0
    assert score_format(GOOD_ANSWER + "\n```python\nx = 1\n```") == 1
    assert score_format(None) == 0


def test_comparison_section(tmp_path: Path) -> None:
    """The baseline -> current table shows old and new totals for providers with a baseline only."""
    totals = {"accuracy": 8, "completeness": 19, "format": 14, "n": 10, "median_seconds": 18.4}
    (tmp_path / "results_ollama.json").write_text(json.dumps({"totals": totals}), encoding="utf-8")
    new = {"provider": "ollama", "model": "m", "totals": {**totals, "accuracy": 10, "median_seconds": 15.0}}
    other = {"provider": "groq", "model": "g", "totals": totals}
    lines = comparison_section([new, other], tmp_path)
    assert "| ollama / m | 8/10 -> 10/10 | 19/20 -> 19/20 | 14/20 -> 14/20 | 18.4 -> 15.0 |" in lines
    assert not any(line.startswith("| groq") for line in lines)
    assert comparison_section([other], tmp_path) == []
