"""Prompts for the Advanced tab: the D5 comparison narrative and the D6 data story (one LLM call each).

Both prompts follow the assistant's answer rules (src.llm.prompts.ANSWER_SYSTEM): numbers only from the listed
FACTS, copied exactly; no entity that is not in the slices or facts; no arithmetic by the model. The comparison
narrative has four fixed "##" headings; the story is one JSON object with four sections and a chart id each.
build_feature_correction_messages() is the single corrective re-ask after a failed check.
"""

from __future__ import annotations

from src.llm.prompts import FACTS_HEADER

COMPARISON_HEADINGS: tuple[str, ...] = ("## Summary", "## Key differences", "## Likely drivers", "## Recommendation")
STORY_KEYS: tuple[str, ...] = ("context", "key_findings", "deeper_analysis", "recommendations")
STORY_TITLES: dict[str, str] = {"context": "Context", "key_findings": "Key findings",
                                "deeper_analysis": "Deeper analysis", "recommendations": "Recommendations"}

GROUNDING_RULES = """\
NUMBERS: use ONLY numbers that appear in FACTS, copied exactly as written there (same rounding, same % sign).
Never compute differences, shares, ratios or totals yourself; if a number you want is not in FACTS, leave it out.
NAMES: never name a region, country, category, segment, month, year or other entity that is not in FACTS,
the slice labels or the filters.
Call a difference small (or the slices similar) when FACTS mark it as small; do not exaggerate small gaps.
MONEY: amounts are USD; write them as plain numbers exactly as in FACTS, with no €, £ or other currency symbol."""

COMPARISON_SYSTEM = f"""\
You are a business analyst comparing two slices of an e-commerce sales dataset for a manager.
Write Markdown with exactly these four headings, in this order, and nothing before the first one:
## Summary
<exactly 2 sentences: the overall result of the comparison>
## Key differences
<3 to 5 bullets, each with a number from FACTS>
## Likely drivers
<2 or 3 bullets, based only on the revenue-mix, discount and return-rate facts; word them as
"consistent with ...", never as a proven cause>
## Recommendation
<1 or 2 bullets with a concrete action tied to a fact>
{GROUNDING_RULES}
150-300 words. No tables, no code."""


def build_comparison_messages(a_label: str, b_label: str, filters_text: str, facts: list[str]) -> list[dict[str, str]]:
    """Messages for the D5 comparison narrative.

    Args:
        a_label: Slice A label, e.g. "Year: 2023".
        b_label: Slice B label, e.g. "Year: 2024".
        filters_text: The sidebar filters that apply to both slices.
        facts: Formatted fact strings from comparison_facts (the only numbers allowed).

    Returns:
        [system, user] chat messages.
    """
    fact_lines = "\n".join(f"- {fact}" for fact in facts) or "(none)"
    user = (f"Slice A: {a_label}\nSlice B: {b_label}\n"
            f"DATA SCOPE (sidebar filters applied to both slices): {filters_text}\n\n"
            f"{FACTS_HEADER}\n{fact_lines}\n\nWrite the comparison now.")
    return [{"role": "system", "content": COMPARISON_SYSTEM}, {"role": "user", "content": user}]


STORY_SYSTEM = f"""\
You are a senior business analyst writing a short data story about e-commerce sales for a manager.
Reply with ONLY one JSON object, no other text, in this form:
{{"title": "<short title, max 12 words>",
 "sections": [
  {{"key": "context", "markdown": "...", "chart_id": "...", "chart_caption": "..."}},
  {{"key": "key_findings", "markdown": "...", "chart_id": "...", "chart_caption": "..."}},
  {{"key": "deeper_analysis", "markdown": "...", "chart_id": "...", "chart_caption": "..."}},
  {{"key": "recommendations", "markdown": "...", "chart_id": "...", "chart_caption": "..."}}]}}
Each "markdown" is 50-120 words of Markdown (sentences or "- " bullets, no headings), written from the fact pack
of its section. "chart_id" must be one of the ids allowed for that section. "chart_caption" is one sentence,
max 25 words, with one number from FACTS.
The recommendations section has 2 or 3 bullets; each names a concrete action AND the fact that supports it
(for example "Cap discounts at 30%: orders with a 40-50% discount lose money in <rate from FACTS> of cases").
Never give generic advice that is not tied to a fact.
{GROUNDING_RULES}"""


def build_story_messages(filters_text: str, packs: dict[str, list[str]],
                         allowed_charts: dict[str, tuple[str, ...]]) -> list[dict[str, str]]:
    """Messages for the D6 data story (JSON reply).

    Args:
        filters_text: The sidebar filters of the story.
        packs: Section key -> fact strings (context, key_findings, deeper_analysis, recommendations).
        allowed_charts: Section key -> allowed chart ids (the first one is the default).

    Returns:
        [system, user] chat messages.
    """
    parts = []
    for key in STORY_KEYS:
        facts = "\n".join(f"- {fact}" for fact in packs.get(key, [])) or "(none)"
        parts.append(f"Section \"{key}\" ({STORY_TITLES[key]}); allowed chart ids: "
                     f"{', '.join(allowed_charts[key])}\n{FACTS_HEADER}\n{facts}")
    user = (f"DATA SCOPE (sidebar filters): {filters_text}\n\n" + "\n\n".join(parts)
            + "\n\nWrite the story JSON now.")
    return [{"role": "system", "content": STORY_SYSTEM}, {"role": "user", "content": user}]


def build_feature_correction_messages(previous_messages: list[dict[str, str]], previous_output: str,
                                      problems: list[str]) -> list[dict[str, str]]:
    """The single corrective re-ask: name the unsupported items (or missing headings / invalid JSON).

    Args:
        previous_messages: Messages of the failed call.
        previous_output: The model's reply.
        problems: Unsupported numbers and names, missing headings, or a JSON parse error.

    Returns:
        A new message list (the input list is not modified).
    """
    feedback = (f"Your reply has these problems: {'; '.join(problems)}.\n"
                "Rewrite the whole reply in the same format. Use only numbers copied from FACTS and only names from "
                "FACTS, the slice labels or the filters.")
    return [*previous_messages, {"role": "assistant", "content": previous_output},
            {"role": "user", "content": feedback}]

