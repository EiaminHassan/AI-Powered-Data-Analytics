"""Tests for the grounded answer step (mocked LLM): one re-ask at most, check status, caption entity check,
LLM usage logging and the check status in exports; plus Year/money formatting in PDF, DOCX and st.dataframe."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pandas as pd
import pytest
from docx import Document

from src.data.loader import load_dataset
from src.data.schema import DatasetSchema, load_schema
from src.export.docx_report import build_docx
from src.export.report_content import build_report_content, table_cells
from src.llm.formatting import column_kind, format_table, streamlit_number_formats
from src.llm.memory import turn_from_result
from src.llm.narrative_trim import TRIM_NOTE
from src.llm.pipeline import run_question
from src.ui.assistant_widgets import dataframe_column_config
from tests.test_pipeline import FakeClient, _code_json

CODE = "result = df.groupby('Region', observed=True)['Profit'].sum().sort_values(ascending=False)"
GOOD = "**Europe leads with 30.00 profit.**\n- Europe: 30.00\n- Asia: 15.00\n- Gap: 15.00 (100.0%)"
BAD = "**Europe leads with 30.00 profit.**\n- Europe: 30.00\n- North America: 99.00\n- Asia: 15.00"
YEARLY = pd.DataFrame({"Year": [2023, 2024], "Revenue": [1234567.891, 981620.66], "Margin_%": [40.123, 12.0]})


@pytest.fixture(scope="module")
def schema() -> DatasetSchema:
    """The real schema from data/schema.json."""
    return load_schema()


@pytest.fixture
def df() -> pd.DataFrame:
    """A small prepared DataFrame: Europe profit 30, Asia 15."""
    return pd.DataFrame({"Region": pd.Categorical(["Asia", "Europe", "Asia"]), "Profit": [10.0, 30.0, 5.0],
                         "Is_Realised": [True, True, True]})


def _ask(df: pd.DataFrame, schema: DatasetSchema, *answers: str) -> tuple:
    """Run the pipeline with scripted answers; return (result, client)."""
    client = FakeClient([_code_json(CODE), *answers])
    return run_question("Which region has the highest profit?", df, schema, client), client


def test_grounded_answer_is_verified(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """A grounded first answer: no re-ask, status verified, facts in the prompt, usage logged per call."""
    out, client = _ask(df, schema, GOOD + "\nCaption: Europe leads with 30.00 profit.")
    assert out.check_status == "verified" and out.check_issues == [] and len(client.calls) == 2
    assert "FACTS (computed by code" in client.calls[1]["messages"][1]["content"]
    assert "Top region: Europe with Profit 30.00" in client.calls[1]["messages"][1]["content"]
    assert [c["step"] for c in out.llm_calls] == ["codegen", "answer"]
    assert out.llm_calls[0]["prompt_tokens"] == 10 and out.llm_calls[0]["completion_tokens"] == 5
    assert out.caption_source == "llm"


def test_reask_corrects(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """An ungrounded answer is re-asked once with the unsupported items; a grounded reply -> corrected."""
    out, client = _ask(df, schema, BAD, GOOD)
    assert out.check_status == "corrected" and out.answer_markdown == GOOD
    assert out.check_issues == ["99.00", "North America"]
    feedback = client.calls[2]["messages"][-1]["content"]
    assert "99.00" in feedback and "North America" in feedback and not client.calls[2]["json_mode"]
    assert [c["step"] for c in out.llm_calls] == ["codegen", "answer", "answer re-ask"]


def test_reask_at_most_once_then_trim(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """Two ungrounded answers: exactly one re-ask, then trimmed; the headline is kept, the note added."""
    out, client = _ask(df, schema, BAD, BAD, GOOD)
    assert len(client.calls) == 3 and client.script == [GOOD]
    assert out.check_status == "trimmed"
    lines = out.answer_markdown.splitlines()
    assert lines[0] == "**Europe leads with 30.00 profit.**"
    assert "North America" not in out.answer_markdown and out.answer_markdown.endswith(TRIM_NOTE)
    assert turn_from_result(out).check_status == "trimmed"


def test_caption_with_unknown_entity_falls_back(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """A caption quoting a result number but naming a country not in the result uses the data caption."""
    out, _ = _ask(df, schema, GOOD + "\nCaption: Europe leads with 30.00, ahead of Germany.")
    assert out.caption_source == "fallback" and "Germany" not in out.caption
    assert out.caption.startswith("Europe has the highest Profit")


def test_method_note_shows_check_status(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """The exports' method note names each answer's check status."""
    out, _ = _ask(df, schema, BAD, BAD)
    content = build_report_content([turn_from_result(out)], None, load_dataset(), "All data",
                                   SimpleNamespace(provider="fake", model="m"))
    assert "Narrative check: Q1 trimmed" in content.method_note


def test_column_kinds() -> None:
    """Year-like and *_ID columns are plain; money 2 dp with separators; percent 1 dp."""
    assert column_kind("Year", YEARLY["Year"]) == "plain"
    assert column_kind("Customer_ID", pd.Series([1234, 5678])) == "plain"
    assert column_kind("Order_Year", pd.Series([2023, 2024])) == "plain"  # integers all in 1900-2100
    assert column_kind("Revenue", YEARLY["Revenue"]) == "money"
    assert column_kind("Orders", pd.Series([1234, 99])) == "count"
    assert format_table(YEARLY) == [["2023", "1,234,567.89", "40.1%"], ["2024", "981,620.66", "12.0%"]]


def test_year_in_pdf_table_cells() -> None:
    """The PDF (and Word) table cells show Year as 2024 and money with separators."""
    _, rows, numeric = table_cells(YEARLY)
    assert rows[1][:2] == ["2024", "981,620.66"] and numeric == [True, True, True]


def test_year_in_docx_table(df: pd.DataFrame, schema: DatasetSchema) -> None:
    """The Word report's result table shows "2024", not "2,024"."""
    client = FakeClient([_code_json("result = pd.DataFrame({'Year': [2023, 2024], 'Revenue': [1.5, 981620.66]})"),
                         "**2024 had 981,620.66.**\n- 2023: 1.50\n- 2024: 981,620.66"])
    out = run_question("Revenue by year?", df, schema, client)
    content = build_report_content([turn_from_result(out)], None, load_dataset(), "All data",
                                   SimpleNamespace(provider="fake", model="m"))
    doc = Document(io.BytesIO(build_docx(content)))
    cells = [cell.text for table in doc.tables for row in table.rows for cell in row.cells]
    assert "2024" in cells and "981,620.66" in cells and "2,024" not in cells


def test_year_in_dataframe_config() -> None:
    """st.dataframe column_config uses printf formats: Year %d, money %,.2f, percent %.1f%%."""
    assert streamlit_number_formats(YEARLY) == {"Year": "%d", "Revenue": "%,.2f", "Margin_%": "%.1f%%"}
    config = dataframe_column_config(YEARLY)
    assert config["Year"]["type_config"]["format"] == "%d"
    assert config["Revenue"]["type_config"]["format"] == "%,.2f"
