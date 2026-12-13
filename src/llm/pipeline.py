"""Three-phase text-to-code pipeline: generate pandas code, run it safely, explain the result.

Phase 1: the LLM returns JSON {columns_used, code, explanation} (json_mode).
Phase 2: the code is validated and executed in the sandbox; on bad JSON, unsafe code or an
         execution error the LLM gets exactly one retry with the error message. The same single slot is used
         when a ranking question ("which region has the highest ...") got only a bare 1x1 label back: the code
         step is re-asked once for the label plus its measured value (src.llm.label_retry).
Phase 3 (src.llm.answer_step): the auto chart is chosen from the result (no LLM); FACTS are computed from
         the result by code; the LLM writes a Markdown answer using only numbers from the result table or FACTS
         and ends it with a "Caption:" line. The narrative is checked (numbers and entity names); a failed check
         gets one corrective re-ask of the answer step, then unsupported lines are trimmed (check_status
         "verified" / "corrected" / "trimmed"). Ungrounded captions fall back to a data-built caption.
Every LLM call's prompt/completion tokens and seconds are recorded in PipelineResult.llm_calls.
An optional DataScope tells the LLM which sidebar filters are already applied; an empty frame is
answered with NO_MATCH_MESSAGE without calling the LLM; too long, non-English and off-topic questions get a
polite refusal (src.llm.question_guard) without an LLM call. One question makes at most 4 LLM calls in total,
client retries included (src.llm.call_policy).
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
from src.llm.answer_step import ANSWER_MAX_TOKENS, CAPTION_MAX_WORDS, add_time, run_answer_step, timed_call  # noqa: F401
from src.llm.call_policy import can_afford, with_call_budget
from src.llm.label_retry import asks_for_ranking, build_label_retry_messages, is_bare_label
from src.llm.llm_client import LLMError, LLMResponse
from src.llm.prompts import DataScope, build_codegen_messages, build_retry_messages  # noqa: F401 - DataScope re-exported
from src.llm.question_guard import screen_question
from src.llm.sandbox import SandboxExecutionError, SandboxTimeoutError, UnsafeCodeError, execute_code
from src.viz.auto_chart import ChartSpec

if TYPE_CHECKING:
    from src.llm.memory import ConversationMemory

logger = logging.getLogger(__name__)

CODEGEN_MAX_TOKENS = 700
MAX_ATTEMPTS = 2
LLM_ONLY_COLUMNS_TO_DROP: tuple[str, ...] = ("Formula_OK", "Is_Outlier")
NO_MATCH_MESSAGE = "No orders match the current filters."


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
    facts: list[str] = field(default_factory=list)
    check_status: str = ""
    check_issues: list[str] = field(default_factory=list)
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    label_retried: bool = False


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


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM reply, tolerating ``` fences and prose around the object.

    Args:
        text: Raw model reply.

    Returns:
        The parsed object.

    Raises:
        CodeParseError: When the reply holds no valid JSON object.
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
    return data


def parse_codegen_reply(text: str) -> GeneratedCode:
    """Parse the JSON code-generation reply.

    Args:
        text: Raw model reply, possibly wrapped in ``` fences or surrounded by prose.

    Returns:
        The parsed GeneratedCode.

    Raises:
        CodeParseError: When no JSON object with a non-empty "code" string is found.
    """
    data = extract_json_object(text)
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


def _keep(out: PipelineResult, generated: GeneratedCode, result: pd.DataFrame) -> None:
    """Store a working code reply and its result in `out`."""
    out.columns_used, out.code, out.explanation = generated.columns_used, generated.code, generated.explanation
    out.result = result


def _wants_label_retry(question: str, result: pd.DataFrame, attempt: int) -> bool:
    """A bare label answered a ranking question and the retry slot (plus the answer call) is still free."""
    return attempt < MAX_ATTEMPTS and is_bare_label(result) and asks_for_ranking(question) and can_afford(2)


def _generate_and_run(question: str, df: pd.DataFrame, schema: DatasetSchema, client: ChatClient,
                      out: PipelineResult, history: list[dict[str, str]] | None = None,
                      scope: DataScope | None = None, filters_changed: bool = False) -> None:
    """Phases 1 and 2 with one retry; fills out.code/columns/result or out.error.

    The single retry slot is used either for an error (bad JSON, unsafe code, execution error) or, after a
    successful run that returned only a label for a ranking question, for the bare-label re-ask. When that re-ask
    fails or also returns a bare label, the first working result is kept. A retry is only made when the call
    budget still has room for it and the answer call.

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
    kept: tuple[GeneratedCode, pd.DataFrame] | None = None  # bare-label result kept while its re-ask runs
    for attempt in range(1, MAX_ATTEMPTS + 1):
        out.attempts = attempt
        start = time.perf_counter()
        step = "codegen" if attempt == 1 else ("codegen label retry" if kept else "codegen retry")
        try:
            reply = timed_call(out, client, step, messages, CODEGEN_MAX_TOKENS, json_mode=True)
        except LLMError:
            if kept is None:
                raise
            _keep(out, *kept)
            return
        add_time(out, "codegen", start)
        start = time.perf_counter()
        try:
            generated = parse_codegen_reply(reply.text)
            out.columns_used, out.code, out.explanation = generated.columns_used, generated.code, generated.explanation
            result = execute_code(generated.code, df)
            add_time(out, "execute", start)
        except (CodeParseError, UnsafeCodeError, SandboxExecutionError, SandboxTimeoutError) as exc:
            add_time(out, "execute", start)
            logger.info("attempt %d failed: %s", attempt, exc)
            if kept is not None:  # the label re-ask broke: keep the first, working answer
                _keep(out, *kept)
                return
            if isinstance(exc, SandboxTimeoutError):
                out.error = f"The generated code took too long to run ({exc}). Try a simpler question."
                return
            if attempt < MAX_ATTEMPTS and can_afford(2):
                out.retried = True
                messages = build_retry_messages(messages, reply.text, str(exc))
                continue
            after = " after a retry" if out.retried else ""
            out.error = f"Sorry, I could not produce working analysis code for this question{after}. ({exc})"
            return
        _keep(out, generated, result)
        if _wants_label_retry(question, result, attempt):
            kept, out.retried, out.label_retried = (generated, result), True, True
            messages = build_label_retry_messages(messages, reply.text)
            continue
        return


@with_call_budget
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
        An empty df gives .error == NO_MATCH_MESSAGE and no LLM call; so does a question refused by
        screen_question (too long, not English, off-topic). At most MAX_CALLS_PER_QUESTION LLM calls are made.
    """
    out = PipelineResult(question=question, provider=client.provider, model=client.model,
                         filters_text=scope.description if scope else "", n_rows_in_scope=len(df))
    refusal = screen_question(question)
    if refusal or df.empty:
        out.error = refusal or NO_MATCH_MESSAGE
        return out
    history_messages = history.to_messages() if history is not None and len(history) else None
    previous_question = history.last_question if history_messages else None
    filters_changed = bool(scope and history_messages and history.last_filters != scope.description)
    total_start = time.perf_counter()
    try:
        _generate_and_run(question, df, schema, client, out, history_messages, scope, filters_changed)
        if out.error is None and out.result is not None:
            run_answer_step(question, out, client, previous_question, scope.description if scope else None)
    except LLMError as exc:
        out.error = exc.user_message
    add_time(out, "total", total_start)
    return out
