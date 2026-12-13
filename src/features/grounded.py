"""Grounded Markdown from one LLM call: check every number and name, one corrective re-ask, then trim.

Shared by D5 (comparison narrative) and D6 (story sections). It reuses the assistant's grounding check
(src.llm.grounding.find_unsupported, the engine behind src.llm.facts.verify_narrative), its call timer
(src.llm.answer_step.timed_call) and its trimming (src.llm.narrative_trim.trim_narrative), so the check status
means the same thing everywhere: "verified", "corrected" (passed after one re-ask) or "trimmed". A text that still
has problems after the re-ask that trimming cannot fix (a missing heading, or the re-ask itself failed) is "unverified".
Before display and export, internal fact-pack labels are stripped and causal wording ("caused", "led to", "due to")
is rewritten as a grammatical "associated with" clause (clean_display_text).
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
# Causal wording the facts cannot support is rewritten clause by clause to "associated with" wording that keeps
# the sentence grammatical (soften_causal_wording). The patterns run in this order (most specific first).
_ADVERB = r"(\s+\w+ly)?"  # kept: "are largely due to" -> "are largely associated with"
BE_CAUSAL_RE = re.compile(rf"\b(is|was|are|were){_ADVERB}\s+(?:caused by|due to)\b", re.IGNORECASE)
PERFECT_CAUSAL_RE = re.compile(rf"\b(has|have|had){_ADVERB}\s+(?:caused|led to)\b", re.IGNORECASE)
PARTICIPLE_CAUSAL_RE = re.compile(r"(,\s*)?\b(?:caused by|causing|leading to)\b", re.IGNORECASE)
DUE_TO_RE = re.compile(r"(,?[ \t]*)\b(due to)\b", re.IGNORECASE)  # group 1 keeps the space in front
FINITE_CAUSAL_RE = re.compile(r"\b(caused|causes|led to|leads to)\b(?!\s+of\b)", re.IGNORECASE)  # not "causes of"
CLAUSE_START_RE = re.compile(r"(?:^|[.!?:;\n(,]|\s[-*]\s)\s*")  # where a subject can begin
SUBJECT_STOP_RE = re.compile(  # a subject's head noun comes before its first preposition
    r"\s+\b(?:above|below|of|in|for|with|from|on|at|under|over|between|during|by|across|per|within)\b.*$",
    re.IGNORECASE)
PLURAL_PRONOUNS = frozenset({"they", "we", "these", "those", "both", "many", "several"})
SINGULAR_ENDINGS = ("ss", "us", "is", "ics")  # "loss", "bonus", "analysis", "economics" read as singular
# Words before "due to" that end a clause (a verb), so the cause becomes ", which is associated with ...".
CLAUSE_VERBS = frozenset({"fell", "rose", "grew", "shrank", "sank", "came", "went", "falls", "rises", "grows",
                          "shrinks", "declines", "drops", "dips", "lags", "trails", "varies", "differs"})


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


def _keep_case(original: str, replacement: str) -> str:
    """Capitalise the replacement when the replaced text started with a capital letter."""
    return replacement[:1].upper() + replacement[1:] if original[:1].isupper() else replacement


def _subject_is_plural(text_before: str) -> bool:
    """Whether the clause subject just before a verb is plural ("Discounts", "they", "price and discount").

    Args:
        text_before: The text in front of the causal verb.

    Returns:
        True for a plural subject; False for a singular or unknown one.
    """
    subject = CLAUSE_START_RE.split(text_before.replace("**", "").replace("__", ""))[-1].strip()
    subject = SUBJECT_STOP_RE.sub("", subject)
    words = re.findall(r"[A-Za-z]+", subject)
    if not words:
        return False
    head = words[-1].lower()
    if " and " in f" {subject.lower()} " or head in PLURAL_PRONOUNS:
        return True
    return len(head) > 3 and head.endswith("s") and not head.endswith(SINGULAR_ENDINGS)


def _finite_replacement(match: re.Match[str]) -> str:
    """ "X caused Y" -> "X was/were associated with Y"; "X causes Y" -> "X is/are associated with Y"."""
    verb = match.group(1).lower()
    plural = _subject_is_plural(match.string[:match.start()])
    past = verb in ("caused", "led to")
    aux = ("were" if plural else "was") if past else ("are" if plural else "is")
    return _keep_case(match.group(0), f"{aux} associated with")


def _due_to_replacement(match: re.Match[str]) -> str:
    """After a verb ("Revenue fell due to X") -> ", which is associated with X"; after a noun -> "associated with"."""
    before = re.findall(r"[A-Za-z]+", match.string[:match.start()][-40:])
    after_verb = bool(before) and (before[-1].lower() in CLAUSE_VERBS or before[-1].lower().endswith("ed"))
    if after_verb:
        return ", which is associated with"
    return match.group(1) + _keep_case(match.group(2), "associated with")


def _participle_replacement(match: re.Match[str]) -> str:
    """ "..., causing X" -> "..., which is associated with X"; "losses caused by X" -> "losses associated with X"."""
    if match.group(1) and match.group(0).lower().rstrip().endswith(("causing", "leading to")):
        return ", which is associated with"
    return (match.group(1) or "") + _keep_case(match.group(0).lstrip(", "), "associated with")


def soften_causal_wording(md: str) -> str:
    """Rewrite causal claims ("caused", "led to", "due to", ...) as grammatical "associated with" clauses.

    The facts show co-occurrence in the data, not causes, so the narrative may not claim one. The verb agrees
    with its subject and keeps its tense: "Discounts led to losses." -> "Discounts were associated with losses.";
    "The drop was due to X." -> "The drop was associated with X."; "This has caused a gap." -> "This has been
    associated with a gap."; "Revenue fell due to X." -> "Revenue fell, which is associated with X.".

    Args:
        md: Narrative text.

    Returns:
        The text with causal wording replaced.
    """
    md = BE_CAUSAL_RE.sub(lambda m: f"{m.group(1)}{m.group(2) or ''} associated with", md)
    md = PERFECT_CAUSAL_RE.sub(lambda m: f"{m.group(1)}{m.group(2) or ''} been associated with", md)
    md = PARTICIPLE_CAUSAL_RE.sub(_participle_replacement, md)
    md = DUE_TO_RE.sub(_due_to_replacement, md)
    return FINITE_CAUSAL_RE.sub(_finite_replacement, md)


def clean_display_text(md: str) -> str:
    """Everything applied before a narrative is shown or exported: no internal labels, no causal claims.

    Args:
        md: Narrative text or caption.

    Returns:
        The cleaned text.
    """
    return soften_causal_wording(strip_internal_labels(md))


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
    out.markdown = normalize_markdown(clean_display_text(strip_foreign_currency(body)))
    return out
