"""Tests for D6 data storytelling: fact packs, the chart menu, the JSON story with a mocked LLM (valid, invalid
chart id, invalid JSON twice, LLM error, ungrounded text) and the story PDF/Word exports."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from docx import Document

from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.export.docx_report import build_docx
from src.export.feature_reports import build_story_report
from src.export.pdf_report import build_pdf_with_outline
from src.features.grounded import strip_internal_labels
from src.features.story_charts import CHART_MENU, SECTION_CHARTS, build_story_chart
from src.features.storytelling import FALLBACK_NOTE, build_story_facts, parse_story_reply, run_story
from src.llm.feature_prompts import STORY_KEYS, STORY_TITLES
from src.llm.llm_client import LLMTimeoutError
from src.llm.narrative_trim import TRIM_NOTE
from src.llm.pipeline import CodeParseError
from tests.test_pipeline import FakeClient

SETTINGS = SimpleNamespace(provider="fake", model="fake-model")
FILTERS = "All data · realised orders"
TEXTS = {
    "context": "The scope covers 7,235 orders with revenue of 3,845,611.08 and a margin of 27.6%.",
    "key_findings": "- North America leads regions with 25.5% of revenue.\n- Electronics holds 64.3% of revenue.",
    "deeper_analysis": "Discount and margin move against each other (r = -0.83).",
    "recommendations": "- Cap discounts at 30%: orders with a 40-50% discount lose money in 85.0% of cases.",
}


def story_json(chart_ids: dict[str, str] | None = None, texts: dict[str, str] | None = None) -> str:
    """A story reply with four sections (chart ids default to each section's first allowed id)."""
    chart_ids, texts = chart_ids or {}, {**TEXTS, **(texts or {})}
    return json.dumps({"title": "Sales story", "sections": [
        {"key": k, "markdown": texts[k], "chart_id": chart_ids.get(k, SECTION_CHARTS[k][0]),
         "chart_caption": "Revenue was 3,845,611.08 in this scope."} for k in STORY_KEYS]})


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    """The cleaned dataset (all statuses)."""
    return clean_dataset(load_dataset())[0]


@pytest.fixture(scope="module")
def realised(data: pd.DataFrame) -> pd.DataFrame:
    """Realised orders only (the default sidebar policy)."""
    return data[data["Is_Realised"]]


@pytest.fixture(scope="module")
def story(realised: pd.DataFrame, data: pd.DataFrame):
    """A story from a valid mocked reply."""
    return run_story(realised, data, FakeClient([story_json()]), FILTERS)


def test_four_fact_packs_with_key_values(realised: pd.DataFrame, data: pd.DataFrame) -> None:
    """The 4 packs exist; r is about -0.83 and the 40-50% band loss rate matches pandas on realised data."""
    packs = build_story_facts(realised, data, FILTERS)
    assert list(packs) == ["context", "key_findings", "deeper_analysis", "recommendations_basis"]
    assert all(pack.facts for pack in packs.values())
    assert packs["deeper_analysis"].values["discount_margin_r"] == pytest.approx(-0.83, abs=0.005)
    band = realised[(realised["Discount"] > 0.4) & (realised["Discount"] <= 0.5)]
    expected = float((band["Profit"] < 0).mean() * 100)
    assert expected == pytest.approx(84.96, abs=0.01)  # 85.48% is the all-orders figure (868 orders)
    assert packs["recommendations_basis"].values["band_40_50_loss_rate_pct"] == pytest.approx(expected, abs=0.01)
    assert any("40-50% discount lose money in 85.0%" in f for f in packs["recommendations_basis"].facts)


def test_band_loss_rate_on_all_orders(data: pd.DataFrame) -> None:
    """On all orders the 40-50% band loses money in 85.48% of cases."""
    packs = build_story_facts(data, data, "All data · all orders")
    assert packs["recommendations_basis"].values["band_40_50_loss_rate_pct"] == pytest.approx(85.48, abs=0.01)


@pytest.mark.parametrize("chart_id", list(CHART_MENU))
def test_every_chart_builds(chart_id: str, data: pd.DataFrame, realised: pd.DataFrame) -> None:
    """Every CHART_MENU id builds a Plotly figure and a PNG on full data and on Europe 2024."""
    europe = data[(data["Region"] == "Europe") & (data["Year"] == 2024)]
    for df, all_df in ((realised, data), (europe[europe["Is_Realised"]], europe)):
        chart = build_story_chart(chart_id, df, all_df)
        assert chart.figure.data and chart.png[:4] == b"\x89PNG"


def test_valid_json_gives_four_sections(story) -> None:
    """A valid reply gives 4 sections in order, each with a figure, a PNG and its caption; status verified."""
    assert [s.key for s in story.sections] == list(STORY_KEYS)
    assert all(s.figure is not None and s.png[:4] == b"\x89PNG" for s in story.sections)
    assert story.title == "Sales story" and story.check_status == "verified" and story.note is None
    assert story.sections[0].caption == "Revenue was 3,845,611.08 in this scope."


def test_invalid_chart_id_uses_default(realised: pd.DataFrame, data: pd.DataFrame) -> None:
    """An unknown chart id, or one not allowed in its section, becomes the section default."""
    reply = story_json({"context": "pie_chart", "recommendations": "monthly_trend"})
    out = run_story(realised, data, FakeClient([reply]), FILTERS)
    assert out.sections[0].chart_id == SECTION_CHARTS["context"][0]
    assert out.sections[3].chart_id == SECTION_CHARTS["recommendations"][0]


def test_invalid_json_twice_falls_back(realised: pd.DataFrame, data: pd.DataFrame) -> None:
    """Invalid JSON, one re-ask, invalid again: the facts as bullets in 4 sections with default charts."""
    client = FakeClient(["not json", "{still not"])
    out = run_story(realised, data, client, FILTERS)
    assert len(client.calls) == 2 and client.calls[0]["json_mode"]
    assert out.check_status == "fallback" and FALLBACK_NOTE in out.note and len(out.sections) == 4
    assert [s.chart_id for s in out.sections] == [SECTION_CHARTS[k][0] for k in STORY_KEYS]
    assert out.sections[0].markdown.startswith("- Scope")


def test_invalid_json_then_valid(realised: pd.DataFrame, data: pd.DataFrame) -> None:
    """A valid second reply after invalid JSON is used and marked corrected."""
    out = run_story(realised, data, FakeClient(["oops", story_json()]), FILTERS)
    assert out.check_status == "corrected" and out.note is None


def test_llm_error_falls_back(realised: pd.DataFrame, data: pd.DataFrame) -> None:
    """An LLM timeout gives the fallback with "Narrative unavailable" instead of an exception."""
    out = run_story(realised, data, FakeClient([LLMTimeoutError("Too slow.")]), FILTERS)
    assert "Narrative unavailable: Too slow." in out.note and len(out.sections) == 4


def test_ungrounded_section_is_trimmed(realised: pd.DataFrame, data: pd.DataFrame) -> None:
    """A made-up number survives the re-ask: the line is trimmed and a bad caption is replaced."""
    bad = story_json(texts={"deeper_analysis": "Discount hurts margin (r = -0.83).\n- Returns cost 77.7% of profit."})
    bad_caption = json.loads(bad)
    bad_caption["sections"][1]["chart_caption"] = "Asia had 12.34% growth."
    reply = json.dumps(bad_caption)
    client = FakeClient([reply, reply])
    out = run_story(realised, data, client, FILTERS)
    deeper, key = out.sections[2], out.sections[1]
    assert len(client.calls) == 2 and "77.7%" in client.calls[1]["messages"][-1]["content"]
    assert deeper.check_status == "trimmed" and "77.7%" not in deeper.markdown and TRIM_NOTE in deeper.markdown
    assert "12.34" not in key.caption and out.check_status == "trimmed"


def test_parse_story_reply_requires_all_sections() -> None:
    """The parser accepts fenced JSON and rejects a story with a missing section."""
    parsed = parse_story_reply(f"```json\n{story_json()}\n```")
    assert [p["key"] for p in parsed] == ["title", *STORY_KEYS]
    with pytest.raises(CodeParseError):
        parse_story_reply(json.dumps({"title": "x", "sections": [{"key": "context", "markdown": "a"}]}))


def test_story_exports_have_four_sections_and_images(story) -> None:
    """The story PDF and DOCX have the 4 section headings and 4 chart images."""
    content = build_story_report(story, load_dataset(), SETTINGS)
    pdf, outline = build_pdf_with_outline(content)
    assert pdf[:4] == b"%PDF"
    for i, key in enumerate(STORY_KEYS, start=1):
        assert f"{i}. {STORY_TITLES[key]}" in outline
    assert sum(1 for part in outline if part.startswith("chart image")) == 4
    doc = Document(io.BytesIO(build_docx(content)))
    headings = [p.text for p in doc.paragraphs if p.style.name == "Heading 2"]
    assert headings == [f"{i}. {STORY_TITLES[k]}" for i, k in enumerate(STORY_KEYS, start=1)]
    assert len(doc.inline_shapes) == 4
    assert "3. Data story" in [p.text for p in doc.paragraphs]


def test_single_region_scope_has_no_trivial_share(data: pd.DataFrame) -> None:
    """With one region in scope there is no "top region ... 100.0% of revenue" fact."""
    europe = data[(data["Region"] == "Europe") & (data["Year"] == 2024)]
    packs = build_story_facts(europe[europe["Is_Realised"]], europe, "Year: 2024 · Region: Europe")
    assert not any(f.startswith("Top region") for f in packs["key_findings"].facts)
    assert any(f.startswith("Top category") for f in packs["key_findings"].facts)


def test_story_currency_symbol_is_reasked_and_removed(realised: pd.DataFrame, data: pd.DataFrame) -> None:
    """A euro sign in a section triggers the re-ask and is stripped when it stays."""
    reply = story_json(texts={"context": "The scope covers 7,235 orders with revenue of €3,845,611.08."})
    client = FakeClient([reply, reply])
    out = run_story(realised, data, client, FILTERS)
    assert len(client.calls) == 2 and "€" not in out.sections[0].markdown
    assert "3,845,611.08" in out.sections[0].markdown


def test_inline_bullets_are_split(realised: pd.DataFrame, data: pd.DataFrame) -> None:
    """Bullets the model put on one line ("... 85.0%. - Next") become separate list items."""
    one_line = "- Cap discounts at 30%: 85.0% of 40-50% orders lose money. - Watch returns: 18.6% overall."
    out = run_story(realised, data, FakeClient([story_json(texts={"recommendations": one_line})]), FILTERS)
    lines = [line for line in out.sections[3].markdown.splitlines() if line.strip()]
    assert len(lines) == 2 and all(line.startswith("- ") for line in lines)


def test_internal_lever_labels_are_stripped(realised: pd.DataFrame, data: pd.DataFrame) -> None:
    """Fact-pack labels such as "(Discount lever)" never reach the displayed or exported story."""
    text = ("- Cap discounts at 30% (Discount lever): orders with a 40-50% discount lose money in 85.0% of cases.\n"
            "- Margin lever: Electronics holds 64.3% of revenue.")
    out = run_story(realised, data, FakeClient([story_json(texts={"recommendations": text})]), FILTERS)
    rec = out.sections[3].markdown
    assert "lever" not in rec.lower() and "85.0%" in rec and "- Electronics holds 64.3%" in rec
    doc = Document(io.BytesIO(build_docx(build_story_report(out, load_dataset(), SETTINGS))))
    assert "85.0%" in "\n".join(p.text for p in doc.paragraphs)
    assert not any("lever" in p.text.lower() for p in doc.paragraphs)
    assert strip_internal_labels("Watch returns [Returns lever].") == "Watch returns."
    assert strip_internal_labels("the discount lever: keep it") == "the discount lever: keep it"  # prose kept
