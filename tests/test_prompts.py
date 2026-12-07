"""Tests for src.llm.prompts and src.llm.synonyms: content and size of the prompts."""

from __future__ import annotations

import pytest

from src.data.schema import DatasetSchema, load_schema
from src.llm.prompts import build_answer_messages, build_codegen_messages, build_retry_messages
from src.llm.synonyms import SYNONYMS, synonyms_as_text


@pytest.fixture(scope="module")
def schema() -> DatasetSchema:
    """The real schema from data/schema.json."""
    return load_schema()


@pytest.fixture(scope="module")
def system_prompt(schema: DatasetSchema) -> str:
    """The code-generation system prompt."""
    return build_codegen_messages("Total revenue?", schema)[0]["content"]


def test_message_roles(schema: DatasetSchema) -> None:
    """Codegen messages are [system, user] and the user message carries the question."""
    messages = build_codegen_messages("  Total revenue?  ", schema)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "Total revenue?" in messages[1]["content"]


def test_every_column_present(schema: DatasetSchema, system_prompt: str) -> None:
    """Every schema column name and Is_Realised appear in the prompt."""
    for column in schema.columns:
        assert f"{column.name} |" in system_prompt
    assert "Is_Realised" in system_prompt


def test_business_rules(system_prompt: str) -> None:
    """The Shipping_Cost business rule is included."""
    assert "Shipping_Cost is NOT included in Profit" in system_prompt


def test_synonyms_included(system_prompt: str) -> None:
    """At least 10 synonym terms appear in the prompt."""
    present = [term for term in SYNONYMS if term in system_prompt]
    assert len(present) >= 10
    assert "turnover" in system_prompt and "freight" in system_prompt


def test_code_rules_and_format(system_prompt: str) -> None:
    """The prompt names result, forbids imports and shows the JSON format."""
    assert "result" in system_prompt and "NO import" in system_prompt
    assert '"columns_used"' in system_prompt and '"code"' in system_prompt and '"explanation"' in system_prompt
    assert "observed=True" in system_prompt


def test_prompt_size(system_prompt: str) -> None:
    """The system prompt stays under 7,000 characters (~1,800 tokens)."""
    assert len(system_prompt) < 7000


def test_synonyms_as_text_groups_terms() -> None:
    """synonyms_as_text groups terms per target, one line each."""
    text = synonyms_as_text()
    assert "sales/turnover/income/takings -> Revenue" in text
    assert len(text.splitlines()) == len(set(SYNONYMS.values()))


def test_profitability_maps_to_margin(system_prompt: str) -> None:
    """profitable / profitability / how profitable map to a total-Profit / total-Revenue margin."""
    for term in ("profitable", "profitability", "how profitable"):
        assert SYNONYMS[term].startswith("Profit_Margin_%")
        assert "total Profit / total Revenue * 100 per group" in SYNONYMS[term]
    assert "profitable/profitability/how profitable -> Profit_Margin_%" in system_prompt


def test_retry_messages(schema: DatasetSchema) -> None:
    """Retry appends the previous output and the error without changing the input list."""
    base = build_codegen_messages("q", schema)
    retry = build_retry_messages(base, '{"code": "x"}', "KeyError: 'Nope'")
    assert len(base) == 2 and len(retry) == 4
    assert retry[2] == {"role": "assistant", "content": '{"code": "x"}'}
    assert "KeyError: 'Nope'" in retry[3]["content"] and "corrected JSON only" in retry[3]["content"]


def test_answer_messages() -> None:
    """Answer messages include question, code, table and the no-computed-numbers rule."""
    messages = build_answer_messages("Top region?", "result = 1", "| a |\n| --- |\n| 1 |", 1)
    assert "Never compute percentages, gaps, shares or totals yourself" in messages[0]["content"]
    assert "5%" in messages[0]["content"]
    assert "Top region?" in messages[1]["content"] and "| a |" in messages[1]["content"]


def test_rounding_and_top_rows_rules(system_prompt: str) -> None:
    """Code rules: money 2 dp, rates 4 dp; which/most questions return top rows with values."""
    assert "Round money to 2 dp; keep rates and ratios to 4 dp (or as a percentage with 2 dp)." in system_prompt
    assert "(sort_values + head), never only a label from idxmax/idxmin" in system_prompt


def test_answer_bullet_and_gap_rules() -> None:
    """Answer rules: 3-5 bullets and 80+ words without new numbers; numbers only from table/FACTS; 'small' < 5%."""
    system = build_answer_messages("Q?", "result = 1", "| a |\n| --- |\n| 1 |", 1)[0]["content"]
    assert "Always write 3 to 5 bullets and at least 80 words." in system
    assert "without adding numbers" in system
    assert "Call a difference small only if FACTS show a gap under 5%." in system
    assert "never name a region, country, category, segment, month or other entity" in system
