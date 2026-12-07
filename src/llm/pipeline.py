"""Three-phase text-to-code pipeline: generate pandas code, run it safely, explain the result.

Phase 1: the LLM returns JSON {columns_used, code, explanation} (json_mode).
Phase 2: the code is validated and executed in the sandbox; on bad JSON, unsafe code or an
         execution error the LLM gets exactly one retry with the error message.
Phase 3: the auto chart is chosen from the result (no LLM); the LLM writes a Markdown answer using only
         numbers from the result table and ends it with a "Caption:" line about that chart. The caption is
         split off; when it is missing, too long or quotes no number from the result, a deterministic
         caption is built from the data (caption_source "fallback").
An optional DataScope tells the LLM which sidebar filters are already applied; an empty frame is
answered with NO_MATCH_MESSAGE without calling the LLM.
Expected failures never raise: they are reported in PipelineResult.error.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import pandas as pd

from src.data.schema import DatasetSchema
from src.llm.formatting import caption_matches_result, dataframe_to_markdown, normalize_markdown, parse_caption
from src.llm.llm_client import LLMError, LLMResponse
from src.llm.prompts import DataScope, build_answer_messages, build_codegen_messages, build_retry_messages
from src.llm.sandbox import SandboxExecutionError, SandboxTimeoutError, UnsafeCodeError, execute_code
from src.viz.auto_chart import ChartSpec, choose_chart
from src.viz.chart_text import describe_chart, fallback_caption

if TYPE_CHECKING:
    from src.llm.memory import ConversationMemory

logger = logging.getLogger(__name__)

CODEGEN_MAX_TOKENS = 700
ANSWER_MAX_TOKENS = 700
MAX_ATTEMPTS = 2
LLM_ONLY_COLUMNS_TO_DROP: tuple[str, ...] = ("Formula_OK", "Is_Outlier")
NO_MATCH_MESSAGE = "No orders match the current filters."
CAPTION_MAX_WORDS = 40


class ChatClient(Protocol):
    """What the pipeline needs from an LLM client (LLMClient or a test fake)."""

    provider: str
    model: str

    def chat(self, messages: list[dict[str, str]], max_tokens: int, temperature: float = 0.0,
             json_mode: bool = False) -> LLMResponse:
        """Send messages and return the reply."""
        ...


class CodeParseError(Exception):
    """The code-generation reply was not valid JSON with a non-empty "code" string."""


@dataclass
class GeneratedCode:
    """Parsed code-generation reply."""

    columns_used: list[str]
    code: str
    explanation: str


@dataclass
class PipelineResult:
    """Everything produced while answering one question."""

    question: str
    columns_used: list[str] = field(default_factory=list)
    code: str = ""
    explanation: str = ""
    result: pd.DataFrame | None = None
    answer_markdown: str | None = None
    error: str | None = None
    attempts: int = 0
    retried: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    provider: str = ""
    model: str = ""
    chart_spec: ChartSpec | None = None
    caption: str | None = None
    caption_source: str = ""
    filters_text: str = ""
    n_rows_in_scope: int | None = None


def _strip_fences(text: str) -> str:
    """Remove a surrounding ``` or ```json Markdown fence, if any.

    Args:
        text: Raw model reply.

    Returns:
        The text inside the fence (or the stripped text).
    """
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    return text.strip()


def parse_codegen_reply(text: str) -> GeneratedCode:
    """Parse the JSON code-generation reply.

    Args:
        text: Raw model reply, possibly wrapped in ``` fences or surrounded by prose.

    Returns:
        The parsed GeneratedCode.

    Raises:
        CodeParseError: When no JSON object with a non-empty "code" string is found.
    """
    body = _strip_fences(text)
    try:
        data: Any = json.loads(body)
    except json.JSONDecodeError:
        start, end = body.find("{"), body.rfind("}")
        try:
            data = json.loads(body[start:end + 1]) if 0 <= start < end else None
        except json.JSONDecodeError as exc:
            raise CodeParseError(f"Reply is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise CodeParseError("Reply is not a JSON object.")
    code = data.get("code")
    if not isinstance(code, str) or not code.strip():
        raise CodeParseError('JSON is missing a non-empty "code" string.')
    columns = data.get("columns_used") or []
    columns = [str(c) for c in columns] if isinstance(columns, list) else [str(columns)]
    return GeneratedCode(columns_used=columns, code=code.strip(), explanation=str(data.get("explanation", "")))


def prepare_dataframe_for_llm(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Drop internal quality flags the LLM should not see (Is_Realised is kept).

    Args:
        df_clean: Output of src.data.cleaning.clean_dataset.

    Returns:
        A DataFrame without Formula_OK and Is_Outlier.
    """
    return df_clean.drop(columns=[c for c in LLM_ONLY_COLUMNS_TO_DROP if c in df_clean.columns])


def _add_time(out: PipelineResult, phase: str, start: float) -> None:
    """Add the seconds since `start` to out.timings[phase].

    Args:
        out: Result being built.
        phase: Timing key.
        start: time.perf_counter() value at the start of the phase.
    """
    out.timings[phase] = round(out.timings.get(phase, 0.0) + time.perf_counter() - start, 3)


def _generate_and_run(question: str, df: pd.DataFrame, schema: DatasetSchema, client: ChatClient,
                      out: PipelineResult, history: list[dict[str, str]] | None = None,
                      scope: DataScope | None = None, filters_changed: bool = False) -> None:
    """Phases 1 and 2 with one retry; fills out.code/columns/result or out.error.

    Args:
        question: User question.
        df: DataFrame the code runs against.
        schema: Dataset schema for the prompt.
        client: LLM client.
        out: Result being built (mutated).
        history: Earlier turns as chat messages, or None.
        scope: Filters already applied to df, or None.
        filters_changed: The filters differ from the previous turn's.

    Raises:
        LLMError: Propagated to run_question, which turns it into out.error.
    """
    messages = build_codegen_messages(question, schema, history, scope=scope, filters_changed=filters_changed)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        out.attempts = attempt
        start = time.perf_counter()
        reply = client.chat(messages, max_tokens=CODEGEN_MAX_TOKENS, json_mode=True)
        _add_time(out, "codegen", start)
        start = time.perf_counter()
        try:
            generated = parse_codegen_reply(reply.text)
            out.columns_used, out.code, out.explanation = generated.columns_used, generated.code, generated.explanation
            out.result = execute_code(generated.code, df)
            _add_time(out, "execute", start)
            return
        except SandboxTimeoutError as exc:
            _add_time(out, "execute", start)
            out.error = f"The generated code took too long to run ({exc}). Try a simpler question."
            return
        except (CodeParseError, UnsafeCodeError, SandboxExecutionError) as exc:
            _add_time(out, "execute", start)
            logger.info("attempt %d failed: %s", attempt, exc)
            if attempt < MAX_ATTEMPTS:
                out.retried = True
                messages = build_retry_messages(messages, reply.text, str(exc))
                continue
            out.error = f"Sorry, I could not produce working analysis code for this question after a retry. ({exc})"


def _choose_chart_safely(result: pd.DataFrame) -> ChartSpec:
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


def _set_caption(out: PipelineResult, caption: str | None) -> None:
    """Keep the LLM caption when present, short enough and quoting a result number; else build the data fallback.

    Args:
        out: Result with .result and .chart_spec set (mutated).
        caption: Caption parsed from the answer, or None.
    """
    if caption and len(caption.split()) <= CAPTION_MAX_WORDS and caption_matches_result(caption, out.result):
        out.caption, out.caption_source = caption, "llm"
        return
    try:
        out.caption = fallback_caption(out.result, out.chart_spec)
    except Exception:  # noqa: BLE001 - a caption must never break an answer
        logger.exception("fallback caption failed")
        out.caption = f"The result has {len(out.result):,} rows."
    out.caption_source = "fallback"


def _answer(question: str, out: PipelineResult, client: ChatClient, previous_question: str | None,
            scope: DataScope | None) -> None:
    """Phase 3: choose the chart, ask for the Markdown answer with a caption line, split off the caption.

    Args:
        question: User question.
        out: Result with .result set (mutated).
        client: LLM client.
        previous_question: Previous question for follow-up context, or None.
        scope: Filters already applied to df, or None.

    Raises:
        LLMError: Propagated to run_question.
    """
    start = time.perf_counter()
    out.chart_spec = _choose_chart_safely(out.result)
    messages = build_answer_messages(question, out.code, dataframe_to_markdown(out.result), len(out.result),
                                     previous_question, chart_description=describe_chart(out.result, out.chart_spec),
                                     filters_text=scope.description if scope else None)
    reply = client.chat(messages, max_tokens=ANSWER_MAX_TOKENS)
    body, caption = parse_caption(reply.text.strip())
    out.answer_markdown = normalize_markdown(body)
    _set_caption(out, caption)
    _add_time(out, "answer", start)


def run_question(question: str, df: pd.DataFrame, schema: DatasetSchema, client: ChatClient,
                 history: ConversationMemory | None = None, scope: DataScope | None = None) -> PipelineResult:
    """Answer a plain-English question about the DataFrame.

    Args:
        question: The user's question.
        df: Prepared DataFrame (see prepare_dataframe_for_llm), possibly filtered.
        schema: Dataset schema for the prompt.
        client: LLM client (LLMClient or a compatible fake).
        history: Conversation memory for follow-up questions; None (default) or empty means no context.
        scope: The sidebar filters already applied to df (described to the LLM); None means no filter text.

    Returns:
        A PipelineResult; on failure .error holds a friendly message and earlier outputs are kept.
        An empty df gives .error == NO_MATCH_MESSAGE and no LLM call.
    """
    out = PipelineResult(question=question, provider=client.provider, model=client.model,
                         filters_text=scope.description if scope else "", n_rows_in_scope=len(df))
    if df.empty:
        out.error = NO_MATCH_MESSAGE
        return out
    history_messages = history.to_messages() if history is not None and len(history) else None
    previous_question = history.last_question if history_messages else None
    filters_changed = bool(scope and history_messages and history.last_filters != scope.description)
    total_start = time.perf_counter()
    try:
        _generate_and_run(question, df, schema, client, out, history_messages, scope, filters_changed)
        if out.error is None and out.result is not None:
            _answer(question, out, client, previous_question, scope)
    except LLMError as exc:
        out.error = exc.user_message
    _add_time(out, "total", total_start)
    return out
