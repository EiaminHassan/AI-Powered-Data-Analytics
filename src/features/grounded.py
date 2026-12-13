"""Grounded Markdown from one LLM call: check every number and name, one corrective re-ask, then trim.

Shared by D5 (comparison narrative) and D6 (story sections). It reuses the assistant's grounding check
(src.llm.grounding.find_unsupported, the engine behind src.llm.facts.verify_narrative), its call timer
(src.llm.answer_step.timed_call) and its trimming (src.llm.narrative_trim.trim_narrative), so the check status
means the same thing everywhere: "verified", "corrected" (passed after one re-ask) or "trimmed". A text that still
has problems after the re-ask that trimming cannot fix (a missing heading, or the re-ask itself failed) is "unverified".
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.llm.answer_step import timed_call
from src.llm.feature_prompts import build_feature_correction_messages
from src.llm.formatting import normalize_markdown
from src.llm.grounding import GroundingContext, find_unsupported
from src.llm.llm_client import LLMError
from src.llm.narrative_trim import trim_narrative

if TYPE_CHECKING:
    from src.llm.pipeline import ChatClient

logger = logging.getLogger(__name__)

FOREIGN_CURRENCY_RE = re.compile(r"[€£¥₹]\s?(?=\d)")  # the dataset is in USD
_LABEL = r"(?:Discount|Margin|Returns?|Shipping)\s+lever"
INLINE_LABEL_RE = re.compile(rf"\s*[(\[]\s*{_LABEL}s?\s*[)\]]", re.IGNORECASE)  # internal fact-pack labels
PREFIX_LABEL_RE = re.compile(rf"(?<![\w-]){_LABEL}\s*[:\u2013\u2014-]\s*(\w?)")  # as copied from the facts


def currency_problems(md: str) -> list[str]:
    """Foreign currency symbols in front of numbers (the dataset's money is USD).

    Args:
        md: Narrative text.

    Returns:
        One problem string per distinct symbol found.
    """
    return [f"currency symbol '{s.strip()}' (amounts are USD)" for s in dict.fromkeys(FOREIGN_CURRENCY_RE.findall(md))]


def strip_foreign_currency(md: str) -> str:
    """Remove foreign currency symbols in front of numbers, keeping the (checked) numbers.

    Args:
        md: Narrative text.

    Returns:
        The text without those symbols.
    """
    return FOREIGN_CURRENCY_RE.sub("", md)


def strip_internal_labels(md: str) -> str:
    """Remove the fact-pack labels ("Discount lever", "Margin lever", ...) that the model sometimes copies.

    Handles "(Discount lever)", "[Discount lever]" and a leading "Discount lever:" / "Discount lever -" (the next
    word is then capitalised).

    Args:
        md: Story text or caption.

    Returns:
        The text without those labels.
    """
    return INLINE_LABEL_RE.sub("", PREFIX_LABEL_RE.sub(lambda m: m.group(1).upper(), md))


@dataclass
class GroundedText:
    """A checked narrative, or the reason it is unavailable."""

    markdown: str | None = None
    check_status: str = ""
    issues: list[str] = field(default_factory=list)
    error: str | None = None
    llm_calls: list[dict[str, Any]] = field(default_factory=list)


def missing_headings(md: str, headings: tuple[str, ...]) -> list[str]:
    """The required "## ..." headings that the Markdown does not contain as a line of its own.

    Args:
        md: Markdown text.
        headings: Required heading lines, e.g. ("## Summary", "## Key differences").

    Returns:
        The missing headings, in order.
    """
    lines = {line.strip().lower() for line in md.splitlines()}
    return [h for h in headings if h.lower() not in lines]


def _problems(md: str, ctx: GroundingContext, headings: tuple[str, ...]) -> list[str]:
    """Unsupported numbers/names plus missing headings ("" problems = the text passes)."""
    return [*find_unsupported(md, ctx).items, *currency_problems(md),
            *(f"missing heading '{h}'" for h in missing_headings(md, headings))]


def write_grounded(client: ChatClient, messages: list[dict[str, str]], ctx: GroundingContext,
                   fallback_headline: str, max_tokens: int, headings: tuple[str, ...] = ()) -> GroundedText:
    """Ask for Markdown, check it, re-ask once with the problems, then trim what is still unsupported.

    Args:
        client: LLM client.
        messages: The narrative prompt.
        ctx: What the narrative may quote (facts, slice names, filters).
        fallback_headline: Data-built sentence used when the first line itself has to be replaced.
        max_tokens: Completion limit per call.
        headings: Required "## " headings (a missing one also triggers the re-ask).

    Returns:
        A GroundedText. When the first call fails, .error holds "Narrative unavailable: <reason>" and
        .markdown is None; a failed re-ask keeps the (trimmed) first answer. The status is "verified" only when
        the first answer had no problems; problems left after the re-ask give "trimmed" or "unverified".
    """
    out = GroundedText()
    try:
        first = timed_call(out, client, "narrative", messages, max_tokens).text.strip()
    except LLMError as exc:
        out.error = f"Narrative unavailable: {exc.user_message}"
        return out
    body, out.check_status = first, "verified"
    out.issues = _problems(first, ctx, headings)
    if out.issues:
        try:
            second = timed_call(out, client, "narrative re-ask",
                                build_feature_correction_messages(messages, first, out.issues), max_tokens).text.strip()
        except LLMError as exc:
            logger.info("narrative re-ask failed: %s", exc)
            second = None
        body, out.check_status = (second, "corrected") if second is not None else (first, "unverified")
        if not find_unsupported(body, ctx).ok:  # still ungrounded: remove the unsupported lines
            body, out.check_status = trim_narrative(body, ctx, fallback_headline), "trimmed"
        elif _problems(strip_foreign_currency(body), ctx, headings):  # e.g. a required heading still missing
            out.check_status = "unverified"
    out.markdown = normalize_markdown(strip_foreign_currency(body))
    return out
