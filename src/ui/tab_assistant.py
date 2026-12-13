"""AI Assistant tab: chat with the data, preset insight reports and a live elapsed-time indicator.

The LLM work runs in a background thread; the Streamlit script thread polls it every 0.5 s and
updates a placeholder ("Thinking... 7 s"). Streamlit functions are only called from the script thread.
Questions run on the same filtered frame as the dashboard (sidebar filters, described to the LLM);
each answer shows its auto chart with an override, its caption, its filters and download buttons.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from src.llm.answer_step import calls_summary, fallback_note
from src.llm.call_policy import status_listener
from src.llm.insights import InsightResult, run_insight
from src.llm.memory import Turn, turn_from_result
from src.llm.pipeline import DataScope, PipelineResult, prepare_dataframe_for_llm, run_question
from src.ui.assistant_widgets import (
    render_chart_area, render_conversation_export, render_export_buttons, show_dataframe, timestamp,
)
from src.config import llm_setup_hint
from src.ui.filters import FilterState, describe_filters, show_empty_state
from src.ui.state import get_chat_history, get_client, get_memory, load_app_data, reset_conversation

POLL_SECONDS = 0.5
PRESET_BUTTONS: tuple[tuple[str, str], ...] = (
    ("overview", "Dataset overview"),
    ("trend", "Trends & comparisons"),
    ("anomaly", "Anomalies & outliers"),
)
UNEXPECTED_ERROR = "Something went wrong while answering. Please try again or rephrase the question."


def run_with_timer(work: Callable[[], Any], placeholder: Any, label: str = "Thinking") -> tuple[Any, float, str | None]:
    """Run `work` in a background thread while showing the elapsed seconds in `placeholder`.

    Args:
        work: Zero-argument function to run (must not call Streamlit).
        placeholder: An st.empty() placeholder updated every POLL_SECONDS.
        label: Text shown before the seconds.

    Returns:
        (value returned by work or None, elapsed seconds, error text or None for an unexpected exception).
    """
    box: dict[str, Any] = {}

    def target() -> None:
        """Run `work` in the worker thread; store its value or a friendly error in `box`.

        Client status messages (e.g. "Groq rate limit reached — retrying in 7 s…") go to box["status"].

        Returns:
            None (results go into `box["value"]` or `box["error"]`).
        """
        try:
            with status_listener(lambda message: box.__setitem__("status", message)):
                box["value"] = work()
        except Exception as exc:  # noqa: BLE001 - shown to the user as a friendly message
            box["error"] = f"{UNEXPECTED_ERROR} ({type(exc).__name__})"

    start = time.perf_counter()
    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    while worker.is_alive():
        status = f" · {box['status']}" if box.get("status") else ""
        placeholder.info(f"{label}... {time.perf_counter() - start:.0f} s{status}")
        worker.join(POLL_SECONDS)
    placeholder.empty()
    return box.get("value"), round(time.perf_counter() - start, 1), box.get("error")


def _question_entry(out: PipelineResult | None, elapsed: float, error: str | None, filters_text: str,
                    turn: Turn | None) -> dict[str, Any]:
    """Turn a pipeline result into a chat-history entry.

    Args:
        out: Pipeline result (None after an unexpected exception).
        elapsed: Wall-clock seconds.
        error: Unexpected-exception message, if any.
        filters_text: The filters the question ran with.
        turn: The stored turn (chart, caption, exports), or None when the question failed.

    Returns:
        Entry dict for the chat history.
    """
    history = get_chat_history()
    entry: dict[str, Any] = {"role": "assistant", "kind": "question", "error": error, "elapsed": elapsed,
                             "filters_text": filters_text, "turn": turn, "id": uuid.uuid4().hex[:12],
                             "number": sum(1 for e in history if e.get("kind") == "question") + 1,
                             "answered_at": timestamp()}
    if out is not None:
        entry.update({"markdown": out.answer_markdown, "error": out.error, "code": out.code, "result": out.result,
                      "attempts": out.attempts, "retried": out.retried, "caption_source": out.caption_source,
                      "chart_reason": out.chart_spec.reason if out.chart_spec else "",
                      "check_status": out.check_status, "check_issues": out.check_issues,
                      "llm_calls": out.llm_calls})
    return entry


def _insight_entry(out: InsightResult | None, elapsed: float, error: str | None) -> dict[str, Any]:
    """Turn an insight result into a chat-history entry.

    Args:
        out: Insight result (None after an unexpected exception).
        elapsed: Wall-clock seconds.
        error: Unexpected-exception message, if any.

    Returns:
        Entry dict for the chat history.
    """
    if out is None:
        return {"role": "assistant", "kind": "insight", "error": error, "elapsed": elapsed}
    return {"role": "assistant", "kind": "insight", "markdown": out.markdown, "error": out.error,
            "tables": out.tables, "elapsed": elapsed}


def _render_check(entry: dict[str, Any]) -> None:
    """Show the narrative check status, the items the first answer could not support, and the LLM calls.

    Args:
        entry: A question entry.
    """
    issues = entry.get("check_issues") or []
    flagged = f" (first answer had unsupported: {', '.join(issues)})" if issues else ""
    st.caption(f"Narrative check: {entry.get('check_status') or '-'}{flagged}")
    if entry.get("llm_calls"):
        st.caption(f"LLM calls: {calls_summary(entry['llm_calls'])}")


def _render_entry(entry: dict[str, Any]) -> None:
    """Draw one chat-history entry inside st.chat_message.

    Args:
        entry: A user or assistant entry.
    """
    with st.chat_message(entry["role"]):
        if entry["role"] == "user":
            st.markdown(entry["content"])
            return
        if entry.get("error"):
            st.error(entry["error"])
        if entry.get("markdown"):
            st.markdown(entry["markdown"])
        if fallback_note(entry.get("llm_calls") or []):
            st.caption(fallback_note(entry["llm_calls"]))
        if entry.get("turn") is not None:
            kind = render_chart_area(entry)
            render_export_buttons(entry, kind, get_client().settings)
        if entry["kind"] == "question" and entry.get("filters_text"):
            st.caption(f"Filters: {entry['filters_text']}")
        st.caption(f"Answered in {entry['elapsed']:.1f} s")
        if entry["kind"] == "question" and entry.get("code"):
            with st.expander("Code and data"):
                st.code(entry["code"], language="python")
                if entry.get("result") is not None:
                    show_dataframe(entry["result"])
                st.caption(f"Attempts: {entry['attempts']} | retried: {'yes' if entry['retried'] else 'no'} | "
                           f"caption source: {entry.get('caption_source') or '-'} | "
                           f"chart: {entry.get('chart_reason') or '-'}")
                _render_check(entry)
        elif entry["kind"] == "insight" and entry.get("tables"):
            with st.expander("Tables used for this report"):
                for name, table in entry["tables"].items():
                    st.markdown(f"**{name}**")
                    show_dataframe(table)


def _handle_question(question: str, filtered: pd.DataFrame, filters: FilterState) -> None:
    """Run one question on the filtered data with memory; store the outcome in the chat history and memory.

    An empty filtered frame is answered by the pipeline with "No orders match the current filters."
    without calling the LLM.

    Args:
        question: The user's question.
        filtered: The sidebar-filtered dataset (same apply_filters as the dashboard).
        filters: The sidebar selections (described to the LLM and stored with the turn).
    """
    _, schema = load_app_data()
    df = prepare_dataframe_for_llm(filtered)
    scope = DataScope(describe_filters(filters), not filters.include_all_statuses, len(df))
    client, memory = get_client(), get_memory()
    history = get_chat_history()
    history.append({"role": "user", "content": question})
    _render_entry(history[-1])
    with st.chat_message("assistant"):
        out, elapsed, error = run_with_timer(
            lambda: run_question(question, df, schema, client, history=memory, scope=scope), st.empty())
    turn = turn_from_result(out) if out is not None else None
    history.append(_question_entry(out, elapsed, error, scope.description, turn))
    if turn is not None:
        memory.add(turn)


def _handle_preset(kind: str, label: str) -> None:
    """Run one preset insight report and store it in the chat history.

    Args:
        kind: "overview", "trend" or "anomaly".
        label: Button label, shown as the user message.
    """
    df, _ = load_app_data()
    client = get_client()
    history = get_chat_history()
    history.append({"role": "user", "content": f"Preset report: **{label}**"})
    _render_entry(history[-1])
    with st.chat_message("assistant"):
        out, elapsed, error = run_with_timer(lambda: run_insight(kind, df, client), st.empty(),
                                             "Writing the report")
    history.append(_insight_entry(out, elapsed, error))


def render_assistant_tab(filtered: pd.DataFrame, filters: FilterState) -> None:
    """Draw the AI Assistant tab: provider caption, reset, presets, chat history, exports and input.

    Args:
        filtered: The sidebar-filtered dataset used for questions.
        filters: The sidebar selections.
    """
    hint = llm_setup_hint()
    if hint:
        st.info(hint, icon=":material/key:")
        return
    if show_empty_state(filtered):
        return
    client, memory = get_client(), get_memory()
    st.caption(f"LLM: {client.provider} / {client.model} · Questions use the sidebar filters: "
               f"{describe_filters(filters)} ({len(filtered):,} orders)")
    columns = st.columns([1, 1, 1, 1])
    if columns[0].button("Reset conversation", icon=":material/restart_alt:", width="stretch"):
        reset_conversation()
        st.rerun()
    clicked = None
    for column, (kind, label) in zip(columns[1:], PRESET_BUTTONS, strict=True):
        if column.button(label, width="stretch"):
            clicked = (kind, label)

    for entry in get_chat_history():
        _render_entry(entry)

    render_conversation_export(memory.turns, client.settings)
    st.caption(f"Context: {len(memory)}/{memory.max_turns} previous turns")
    question = st.chat_input("Ask a question about the sales data, e.g. Which region has the highest profit?")
    if clicked is not None:
        _handle_preset(*clicked)
        st.rerun()
    elif question and question.strip():
        _handle_question(question.strip(), filtered, filters)
        st.rerun()
