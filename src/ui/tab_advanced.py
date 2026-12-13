"""Advanced tab: D5 "Compare" and D6 "Data story" sub-tabs.

Compare runs on the sidebar-filtered all-status data with the compared dimension's own sidebar filter ignored
(said in the UI). Results are cached in st.session_state keyed by (filters, slices) or (filters), so switching
tabs never calls the LLM again; "Regenerate" drops the cached story. LLM work runs in a background thread with
the assistant's elapsed-time indicator (run_with_timer).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pandas as pd
import streamlit as st

from src.features.comparison import PRESETS, ComparisonResult, compare, run_comparison_narrative
from src.features.slices import (
    DIMENSION_LABELS, DIMENSIONS, SliceSpec, comparison_frame, dimension_values, ignored_filters_note,
)
from src.features.storytelling import run_story
from src.ui.advanced_widgets import render_comparison, render_story
from src.config import llm_setup_hint
from src.ui.filters import LIST_FIELDS, FilterState, apply_filters, describe_filters, show_empty_state
from src.ui.state import get_client, load_raw_data
from src.ui.tab_assistant import run_with_timer

DIM_KEY, A_KEY, B_KEY = "adv_dimension", "adv_slice_a", "adv_slice_b"
RUN_KEY = "adv_run_compare"
COMPARE_CACHE, ERRORS_KEY = "adv_compare_cache", "adv_compare_errors"
STORY_CACHE = "adv_story_cache"


def _selections(filters: FilterState) -> dict[str, list[Any]]:
    """Sidebar selections as dataset column -> values."""
    return {column: list(getattr(filters, name)) for name, column in LIST_FIELDS.items()}


def _apply_preset(name: str) -> None:
    """on_click callback: set dimension, A and B from a preset and ask for a run (before widgets are drawn)."""
    a, b = PRESETS[name]
    st.session_state.update({DIM_KEY: a.dimension, A_KEY: a.value, B_KEY: b.value, RUN_KEY: True})


def _slice_pickers(values: list[str]) -> tuple[str, str]:
    """A and B selectboxes; B never offers A's value, stale values are replaced first."""
    if st.session_state.get(A_KEY) not in values:
        st.session_state[A_KEY] = values[0]
    left, right = st.columns(2)
    a = left.selectbox("Slice A", values, key=A_KEY)
    b_options = [v for v in values if v != a]
    if st.session_state.get(B_KEY) not in b_options:
        st.session_state[B_KEY] = b_options[-1] if b_options else None
    b = right.selectbox("Slice B (reference for % difference)", b_options, key=B_KEY)
    return a, b


def _run_compare(data: pd.DataFrame, filters: FilterState, dimension: str, a: str, b: str,
                 key: tuple, filters_text: str) -> None:
    """Compute the comparison and its narrative, then store them in the session cache."""
    frame = comparison_frame(data, _selections(filters), dimension)
    result = compare(frame, SliceSpec(dimension, a), SliceSpec(dimension, b), filters.include_all_statuses)
    elapsed = None
    if result.error is None and llm_setup_hint() is None:  # without an LLM: KPIs and charts only
        _, elapsed, error = run_with_timer(lambda: run_comparison_narrative(result, get_client(), filters_text),
                                           st.empty(), "Writing the comparison")
        if error:
            st.session_state.setdefault(ERRORS_KEY, {})[key] = error
    st.session_state.setdefault(COMPARE_CACHE, {})[key] = (result, elapsed)


def _render_compare(data: pd.DataFrame, filters: FilterState) -> None:
    """The Compare sub-tab: pickers, presets, the Compare button and the cached result for the current choice."""
    st.caption("Compare two slices of one dimension: KPIs, revenue mix, monthly trend and a checked narrative.")
    presets = st.columns(len(PRESETS))
    for column, name in zip(presets, PRESETS, strict=True):
        column.button(name, on_click=_apply_preset, args=(name,), width="stretch", key=f"preset_{name}")
    st.session_state.setdefault(DIM_KEY, "Year")
    dimension = st.selectbox("Dimension", DIMENSIONS, key=DIM_KEY, format_func=DIMENSION_LABELS.get)
    selections = _selections(filters)
    values = dimension_values(comparison_frame(data, selections, dimension), dimension)
    st.caption(ignored_filters_note(dimension, selections))
    if len(values) < 2:
        st.info("Fewer than two values of this dimension match the sidebar filters; nothing to compare. "
                "Widen the sidebar filters or press Reset filters.", icon=":material/filter_alt_off:")
        return
    a, b = _slice_pickers(values)
    filters_text = f"{describe_filters(filters)}; {ignored_filters_note(dimension, selections)}"
    key = (describe_filters(filters), dimension, a, b)
    clicked = st.button("Compare", type="primary", icon=":material/compare_arrows:")
    if (clicked or st.session_state.pop(RUN_KEY, False)) and key not in st.session_state.get(COMPARE_CACHE, {}):
        _run_compare(data, filters, dimension, a, b, key, filters_text)
    cache = st.session_state.get(COMPARE_CACHE, {})
    if key not in cache:
        st.caption("Pick two values (or a preset) and press Compare.")
        return
    result, elapsed = cache[key]
    _show_comparison(result, key, filters_text, elapsed)


def _show_comparison(result: ComparisonResult, key: tuple, filters_text: str, elapsed: float | None) -> None:
    """A refusal message, an unexpected error, or the full comparison."""
    if result.error:
        st.warning(result.error)
        return
    error = st.session_state.get(ERRORS_KEY, {}).get(key)
    if error:
        st.error(error)
    render_comparison(result, key, filters_text, load_raw_data(), get_client().settings, elapsed)


def _render_story(data: pd.DataFrame, filtered: pd.DataFrame, filters: FilterState, hint: str | None) -> None:
    """The Data story sub-tab: filters, Generate / Regenerate, the cached story and its downloads (needs the LLM)."""
    filters_text = describe_filters(filters)
    st.caption(f"The story uses the sidebar filters: **{filters_text}** ({len(filtered):,} orders). "
               "Facts and charts are computed with pandas; the LLM only writes the text and picks charts.")
    key = (filters_text,)
    cache = st.session_state.setdefault(STORY_CACHE, {})
    left, right = st.columns(2)
    generate = left.button("Generate story", type="primary", icon=":material/auto_stories:", width="stretch")
    regenerate = right.button("Regenerate", icon=":material/refresh:", width="stretch", disabled=key not in cache)
    if show_empty_state(filtered):
        return
    if hint:
        st.info(hint, icon=":material/key:")
        return
    if regenerate:
        cache.pop(key, None)
    if (generate and key not in cache) or regenerate:
        all_status = apply_filters(data, dataclasses.replace(filters, include_all_statuses=True))
        story, _, error = run_with_timer(lambda: run_story(filtered, all_status, get_client(), filters_text),
                                         st.empty(), "Writing the story")
        if error or story is None:
            st.error(error or "The story could not be written.")
            return
        cache[key] = story
    if key not in cache:
        return
    story = cache[key]
    if story.error:
        st.warning(story.error)
        return
    render_story(story, key, load_raw_data(), get_client().settings)


def render_advanced_tab(data: pd.DataFrame, filtered: pd.DataFrame, filters: FilterState) -> None:
    """Draw the Advanced tab with its Compare and Data story sub-tabs.

    Args:
        data: The cleaned dataset (all rows, all statuses).
        filtered: The sidebar-filtered data (status policy applied).
        filters: The sidebar selections.
    """
    hint = llm_setup_hint()
    compare_tab, story_tab = st.tabs(["Compare", "Data story"])
    with compare_tab:
        if hint:
            st.info(f"{hint} Without it, Compare shows the KPI table and charts but no narrative.",
                    icon=":material/key:")
        _render_compare(data, filters)
    with story_tab:
        _render_story(data, filtered, filters, hint)
