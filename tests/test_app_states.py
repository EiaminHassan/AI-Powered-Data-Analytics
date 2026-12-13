"""Phase 9: the app without LLM settings and with an empty filter result (Streamlit AppTest, no LLM calls)."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT, llm_setup_hint
from src.features.grounded import clean_display_text, soften_causal_wording
from src.ui.filters import EMPTY_STATE_MESSAGE

LLM_VARS = ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_FALLBACK_MODEL")


@pytest.fixture
def no_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every LLM variable from the environment (as on a fresh clone without .env)."""
    for name in LLM_VARS:
        monkeypatch.delenv(name, raising=False)


def test_setup_hint_rules(monkeypatch: pytest.MonkeyPatch, no_llm: None) -> None:
    """No provider -> hint; Ollama needs no key; Groq without a key -> hint naming LLM_API_KEY."""
    assert "LLM_PROVIDER is missing" in (llm_setup_hint() or "")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert llm_setup_hint() is None
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert "LLM_API_KEY is missing" in (llm_setup_hint() or "")
    monkeypatch.setenv("LLM_API_KEY", "x" * 20)
    assert llm_setup_hint() is None


def test_app_loads_without_llm_settings(no_llm: None) -> None:
    """Every tab renders without an exception; the AI tabs show the setup hint and no chat input."""
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    infos = " ".join(i.value for i in app.info)
    assert "The AI features are not set up yet" in infos
    assert len(app.chat_input) == 0  # the assistant stops at the hint
    assert len(app.metric) >= 6  # the Overview KPI row still renders


def _empty_tab_script(tab: str) -> None:
    """AppTest script: render one tab with filters that match no orders (a region and a country of another)."""
    import streamlit as st  # noqa: F401 - AppTest runs this function as a script

    from src.ui.filters import FilterState, apply_filters
    from src.ui.state import load_clean_data

    data, _ = load_clean_data()
    europe = set(data.loc[data["Region"] == "Europe", "Country"].astype(str))
    other = sorted(set(data["Country"].astype(str)) - europe)[0]
    filters = FilterState(regions=["Europe"], countries=[other])
    filtered = apply_filters(data, filters)
    assert filtered.empty
    if tab == "overview":
        from src.ui.tab_overview import render_overview_tab
        render_overview_tab(filtered, filters)
    elif tab == "explore":
        from src.ui.tab_explore import render_explore_tab
        render_explore_tab(filtered)
    elif tab == "assistant":
        from src.ui.tab_assistant import render_assistant_tab
        render_assistant_tab(filtered, filters)
    else:
        from src.ui.tab_advanced import render_advanced_tab
        render_advanced_tab(data, filtered, filters)


@pytest.mark.parametrize("tab", ["overview", "explore", "assistant", "advanced"])
def test_empty_filter_result_shows_friendly_state(tab: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Overview, Explore, Assistant, Compare and Story show a friendly empty state, never an exception."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")  # configured, so the empty state (not the setup hint) shows
    app = AppTest.from_function(_empty_tab_script, args=(tab,), default_timeout=60).run()
    assert not app.exception
    infos = [i.value for i in app.info]
    if tab == "advanced":  # Compare: nothing to compare; Story: the shared empty-state message
        assert any("nothing to compare" in i for i in infos) and EMPTY_STATE_MESSAGE in infos
    else:
        assert EMPTY_STATE_MESSAGE in infos


@pytest.mark.parametrize("text, expected", [
    # whole clauses, the verb agreeing with its subject and keeping its tense
    ("Higher discounts caused lower margins.", "Higher discounts were associated with lower margins."),
    ("The drop was due to fewer orders.", "The drop was associated with fewer orders."),
    ("Returns are largely due to Fashion.", "Returns are largely associated with Fashion."),
    ("Discounts led to losses.", "Discounts were associated with losses."),
    ("Revenue fell due to coverage.", "Revenue fell, which is associated with coverage."),
    ("Revenue fell, due to coverage.", "Revenue fell, which is associated with coverage."),
    ("This has caused a gap.", "This has been associated with a gap."),
    ("They have largely caused the gap.", "They have largely been associated with the gap."),
    ("The discount policy led to losses.", "The discount policy was associated with losses."),
    ("The discount policy leads to losses.", "The discount policy is associated with losses."),
    ("- Discounts above 40% led to losses.", "- Discounts above 40% were associated with losses."),
    ("**Price and discount** led to the gap.", "**Price and discount** were associated with the gap."),
    ("Revenue rose 12%, which led to higher profit.", "Revenue rose 12%, which was associated with higher profit."),
    ("Discounts rose, causing losses.", "Discounts rose, which is associated with losses."),
    ("Losses caused by discounts grew.", "Losses associated with discounts grew."),
    ("A gap due to coverage remains.", "A gap associated with coverage remains."),
    ("The main causes of losses are discounts.", "The main causes of losses are discounts."),  # noun, not a claim
])
def test_causal_wording_rewritten(text: str, expected: str) -> None:
    """Causal claims become grammatical "associated with" clauses (1(b) of the Phase 8 cleanup)."""
    assert soften_causal_wording(text) == expected


def test_clean_display_text_strips_labels_and_causal_wording() -> None:
    """Labels and causal wording are both removed before display/export, and the sentence stays grammatical."""
    assert clean_display_text("Cap discounts (Discount lever): they led to losses.") == \
        "Cap discounts: they were associated with losses."
