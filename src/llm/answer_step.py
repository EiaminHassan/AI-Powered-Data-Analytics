"""Phase 3 of the pipeline: chart choice, the grounded Markdown answer, its check and the caption.

The answer prompt lists FACTS computed from the result (src.llm.facts). After the answer, verify_narrative checks
every number and dataset entity name. On failure the answer step (never the code step) is asked again ONCE with
the unsupported items; if the second answer still fails, its unsupported lines are trimmed (src.llm.narrative_trim).
The outcome is recorded as check_status "verified", "corrected" or "trimmed". The caption is kept only when it is
short, quotes a result number and passes the same number/entity check; otherwise a data-built caption is used.
Also holds timed_call(), which records prompt/completion tokens and seconds of every LLM call.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.llm.call_policy import can_afford
from src.llm.facts import compute_facts
from src.llm.grounding import GroundingContext, find_unsupported, grounding_context
from src.llm.formatting import caption_matches_result, dataframe_to_markdown, normalize_markdown, parse_caption
from src.llm.llm_client import LLMError, LLMResponse
from src.llm.narrative_trim import trim_narrative
from src.llm.prompts import build_answer_correction_messages, build_answer_messages
from src.viz.auto_chart import ChartSpec, choose_chart
from src.viz.chart_text import describe_chart, fallback_caption

if TYPE_CHECKING:
    from src.llm.pipeline import ChatClient, PipelineResult

logger = logging.getLogger(__name__)

ANSWER_MAX_TOKENS = 700
CAPTION_MAX_WORDS = 40


def add_time(out: PipelineResult, phase: str, start: float) -> None:
    """Add the seconds since `start` to out.timings[phase].

    Args:
        out: Result being built.
        phase: Timing key.
        start: time.perf_counter() value at the start of the phase.
    """
    out.timings[phase] = round(out.timings.get(phase, 0.0) + time.perf_counter() - start, 3)


def timed_call(out: PipelineResult, client: ChatClient, step: str, messages: list[dict[str, str]],
               max_tokens: int, json_mode: bool = False) -> LLMResponse:
    """Call the LLM and record step, prompt/completion tokens (API usage field) and seconds in out.llm_calls.

    Args:
        out: Result being built (mutated).
        client: LLM client.
        step: Label such as "codegen", "codegen retry", "answer", "answer re-ask".
        messages: Chat messages.
        max_tokens: Completion token limit.
        json_mode: Request a JSON object reply.

    Returns:
        The reply.

    Raises:
        LLMError: From the client (the failed call is not recorded).
    """
    start = time.perf_counter()
    reply = client.chat(messages, max_tokens=max_tokens, json_mode=json_mode)
    out.llm_calls.append({"step": step, "prompt_tokens": reply.prompt_tokens,
                          "completion_tokens": reply.completion_tokens,
                          "seconds": round(time.perf_counter() - start, 2),
                          "model": reply.model, "fallback": getattr(reply, "fallback", False)})
    return reply


def fallback_note(calls: list[dict[str, Any]]) -> str | None:
    """The label shown when LLM_FALLBACK_MODEL answered any call, e.g. "Answered by fallback model m".

    Args:
        calls: The recorded llm_calls.

    Returns:
        The label, or None when only the primary model answered.
    """
    models = list(dict.fromkeys(c.get("model") for c in calls if c.get("fallback")))
    return f"Answered by fallback model {', '.join(str(m) for m in models)}" if models else None


def choose_chart_safely(result: pd.DataFrame) -> ChartSpec:
    """Run the chart rules; an unexpected error falls back to a table so the answer is never lost.

    Args:
        result: The sandbox result.

    Returns:
        The auto ChartSpec, or a "table" spec when the rules raised.
    """
    try:
        return choose_chart(result)
    except Exception:  # noqa: BLE001 - chart choice must never break an answer
        logger.exception("chart selection failed; showing a table")
        return ChartSpec("table", reason="Table: the chart could not be chosen")


def _data_caption(out: PipelineResult) -> str:
    """The deterministic caption built from the data (never fails)."""
    try:
        return fallback_caption(out.result, out.chart_spec)
    except Exception:  # noqa: BLE001 - a caption must never break an answer
        logger.exception("fallback caption failed")
        return f"The result has {len(out.result):,} rows."


def set_caption(out: PipelineResult, caption: str | None, ctx: GroundingContext) -> None:
    """Keep the LLM caption when short, quoting a result number and fully grounded; else use the data caption.

    Args:
        out: Result with .result and .chart_spec set (mutated).
        caption: Caption parsed from the answer, or None.
        ctx: Grounding context of the answer (unknown numbers or entity names -> fallback).
    """
    if (caption and len(caption.split()) <= CAPTION_MAX_WORDS and caption_matches_result(caption, out.result)
            and find_unsupported(caption, ctx).ok):
        out.caption, out.caption_source = caption, "llm"
        return
    out.caption, out.caption_source = _data_caption(out), "fallback"


def _reask(out: PipelineResult, client: ChatClient, messages: list[dict[str, str]], first: str,
           items: list[str]) -> str | None:
    """The single corrective re-ask of the answer step; None when that call fails.

    Args:
        out: Result being built (mutated: llm_calls).
        client: LLM client.
        messages: The answer messages.
        first: The first reply text.
        items: Unsupported items of the first reply.

    Returns:
        The second reply text, or None after an LLMError or when the call budget is used up (the first answer
        is then trimmed).
    """
    if not can_afford(1):
        logger.info("answer re-ask skipped: the call budget is used up")
        return None
    try:
        reply = timed_call(out, client, "answer re-ask", build_answer_correction_messages(messages, first, items),
                           ANSWER_MAX_TOKENS)
    except LLMError as exc:
        logger.info("answer re-ask failed: %s", exc)
        return None
    return reply.text.strip()


def run_answer_step(question: str, out: PipelineResult, client: ChatClient, previous_question: str | None,
                    filters_text: str | None) -> None:
    """Choose the chart, write the grounded answer (one re-ask, then trim) and set the caption.

    Args:
        question: User question.
        out: Result with .result and .code set (mutated: answer, caption, facts, check, llm_calls).
        client: LLM client.
        previous_question: Previous question for follow-up context, or None.
        filters_text: The applied sidebar filters, or None.

    Raises:
        LLMError: When the first answer call fails (propagated to run_question).
    """
    start = time.perf_counter()
    out.chart_spec = choose_chart_safely(out.result)
    out.facts = compute_facts(out.result, question)
    messages = build_answer_messages(question, out.code, dataframe_to_markdown(out.result), len(out.result),
                                     previous_question, chart_description=describe_chart(out.result, out.chart_spec),
                                     filters_text=filters_text, facts=out.facts)
    text = timed_call(out, client, "answer", messages, ANSWER_MAX_TOKENS).text.strip()
    ctx = grounding_context(out.result, out.facts, question, filters_text or "")
    body, caption = parse_caption(text)
    check = find_unsupported(body, ctx)
    out.check_status, out.check_issues = "verified", check.items
    if not check.ok:
        second = _reask(out, client, messages, text, check.items)
        if second is not None:
            body2, caption2 = parse_caption(second)
            if find_unsupported(body2, ctx).ok:
                body, caption, out.check_status = body2, caption2, "corrected"
            else:
                body, caption = body2, caption2
        if out.check_status != "corrected":
            body, out.check_status = trim_narrative(body, ctx, _data_caption(out)), "trimmed"
    out.answer_markdown = normalize_markdown(body)
    set_caption(out, caption, ctx)
    add_time(out, "answer", start)


def calls_summary(calls: list[dict[str, Any]]) -> str:
    """One line per LLM call for logs and the UI, e.g. "codegen: 1,879 + 76 tokens, 11.7 s".

    Args:
        calls: PipelineResult.llm_calls.

    Returns:
        The lines joined with "; " ("" when there were no calls).
    """
    def tokens(value: Any) -> str:
        """Token count with separators, "?" when the provider gave none."""
        return f"{value:,}" if isinstance(value, int) else "?"

    return "; ".join(f"{c['step']}: {tokens(c['prompt_tokens'])} + {tokens(c['completion_tokens'])} tokens, "
                     f"{c['seconds']:.1f} s" for c in calls)
