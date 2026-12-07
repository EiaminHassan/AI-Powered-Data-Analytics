"""Last-resort cleanup of an LLM narrative that still fails the grounding check after one re-ask.

trim_narrative() removes bullets that contain unsupported numbers or entity names, removes unsupported sentences
from other lines, replaces an unsupported headline with a data-built one and appends TRIM_NOTE.
"""

from __future__ import annotations

import re

from src.llm.formatting import LIST_ITEM_RE
from src.llm.grounding import GroundingContext, find_unsupported

TRIM_NOTE = "_Some statements were removed because they could not be checked against the result table._"
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z*_])")
LABEL_ONLY_RE = re.compile(r"^\s*(\*\*[^*]+:\*\*|[A-Za-z ]+:)\s*$")


def _clean_sentences(line: str, ctx: GroundingContext) -> str:
    """Keep only the sentences of a paragraph line that pass the check ("" when none is left).

    Args:
        line: One non-list line.
        ctx: Grounding context of the answer.

    Returns:
        The line without its unsupported sentences, or "" when only a label (or nothing) remains.
    """
    kept = [s for s in SENTENCE_SPLIT_RE.split(line.strip()) if find_unsupported(s, ctx).ok]
    text = " ".join(kept).strip()
    if text.count("**") % 2:
        text = text.replace("**", "")
    return "" if not text or LABEL_ONLY_RE.match(text) else text


def trim_narrative(md: str, ctx: GroundingContext, fallback_headline: str) -> str:
    """Remove the unsupported parts of a narrative and add a note saying so.

    Args:
        md: The Markdown narrative (caption already removed).
        ctx: Grounding context of the answer (see src.llm.facts.grounding_context).
        fallback_headline: A data-built sentence used when the headline itself is unsupported.

    Returns:
        The trimmed Markdown, ending with TRIM_NOTE. A supported headline (first non-empty line) is kept as is.
    """
    out: list[str] = []
    headline_seen = False
    for line in md.splitlines():
        if not line.strip():
            out.append(line)
            continue
        is_headline, headline_seen = not headline_seen, True
        if find_unsupported(line, ctx).ok:
            out.append(line)
        elif is_headline:
            out.append(f"**{fallback_headline.strip()}**")
        elif not LIST_ITEM_RE.match(line):
            cleaned = _clean_sentences(line, ctx)
            if cleaned:
                out.append(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return f"{text}\n\n{TRIM_NOTE}"
