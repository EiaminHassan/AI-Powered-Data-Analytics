"""Preset insight reports (B3): our code computes small curated tables, the LLM writes the narrative.

Three presets: "overview", "trend" and "anomaly". The table builders live in
src.llm.insight_tables. run_insight() sends those tables to the LLM with strict writing rules
(numbers only from the tables) and a fixed "###" outline per preset (OUTLINES), and returns an InsightResult; LLM errors become a friendly
message instead of an exception.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import pandas as pd

from src.llm.formatting import dataframe_to_markdown, normalize_markdown
from src.llm.insight_tables import (
    MAX_TABLE_ROWS, build_anomaly_context, build_overview_context, build_trend_context, reference_year,
)
from src.llm.call_policy import with_call_budget
from src.llm.llm_client import LLMError

if TYPE_CHECKING:
    from src.llm.pipeline import ChatClient

__all__ = [
    "BUILDERS", "InsightResult", "MAX_TABLE_ROWS", "OUTLINES", "build_anomaly_context", "build_insight_messages",
    "build_overview_context", "build_trend_context", "reference_year", "run_insight", "section_for_tables",
]

InsightKind = Literal["overview", "trend", "anomaly"]
INSIGHT_MAX_TOKENS = 1200

BUILDERS: dict[str, tuple[str, Callable[[pd.DataFrame], dict[str, pd.DataFrame]]]] = {
    "overview": ("Dataset overview", build_overview_context),
    "trend": ("Trends & comparisons", build_trend_context),
    "anomaly": ("Anomalies & outliers", build_anomaly_context),
}

# Fixed outline per preset: (section title, number of consecutive tables it covers), in table order.
OUTLINES: dict[str, tuple[tuple[str, int], ...]] = {
    "overview": (("Key figures", 1), ("Category share", 1), ("Order status mix", 1),
                 ("Top products", 1), ("Bottom products", 1)),
    "trend": (("Yearly trend", 1), ("Monthly revenue", 1), ("Best and worst month", 1),
              ("Region comparison", 1), ("Customer segment comparison", 1)),
    "anomaly": (("Outlier counts", 1), ("Largest orders and losses", 2), ("Discounts and losses", 1),
                ("Unusual months", 1), ("Shipping cost vs speed", 1)),
}

INSIGHT_SYSTEM = """\
You are a senior business analyst writing a short report for a manager about e-commerce sales.
Rules:
- Use ONLY numbers that appear in the tables. Copy them exactly; never invent, estimate or recompute.
- Figures use all orders unless a row or table says realised.
- Start with the heading "## {title}", then exactly these "###" sections, in this order:
{sections}
- Write every section, no extra sections. Each section has 2-4 sentences or bullets about its own table(s).
- End every section with one line that starts with "**What this means:**".
- When two compared values differ by less than 5%, say explicitly that the difference is small.
- 250-450 words in total. Markdown only, no code, no tables."""


@dataclass
class InsightResult:
    """One preset insight report."""

    kind: str
    title: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    markdown: str | None = None
    elapsed_s: float = 0.0
    error: str | None = None


def section_for_tables(outline: tuple[tuple[str, int], ...], n_tables: int) -> list[str]:
    """Map every table position to the outline section that covers it.

    Args:
        outline: (section title, table count) pairs in table order.
        n_tables: Number of tables built for the preset.

    Returns:
        One section title per table, in table order.

    Raises:
        ValueError: When the outline does not cover exactly n_tables tables.
    """
    sections = [title for title, count in outline for _ in range(count)]
    if len(sections) != n_tables:
        raise ValueError(f"Outline covers {len(sections)} tables but {n_tables} were built.")
    return sections


def build_insight_messages(title: str, tables: dict[str, pd.DataFrame],
                           outline: tuple[tuple[str, int], ...]) -> list[dict[str, str]]:
    """Build the chat messages for an insight report with a fixed section outline.

    Args:
        title: Report title used in the "## " heading.
        tables: Curated tables (name -> DataFrame), in outline order.
        outline: (section title, table count) pairs (see OUTLINES).

    Returns:
        [system, user] messages.
    """
    owners = section_for_tables(outline, len(tables))
    body = "\n\n".join(f"Table for section \"{owner}\": {name}\n{dataframe_to_markdown(t, max_rows=MAX_TABLE_ROWS)}"
                       for owner, (name, t) in zip(owners, tables.items(), strict=True))
    sections = "\n".join(f"  {i}. ### {section}" for i, (section, _) in enumerate(outline, start=1))
    user = f"Tables computed from the dataset:\n\n{body}\n\nWrite the \"{title}\" report now."
    system = INSIGHT_SYSTEM.format(title=title, sections=sections)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


@with_call_budget
def run_insight(kind: InsightKind, df: pd.DataFrame, client: ChatClient) -> InsightResult:
    """Compute the tables for a preset and ask the LLM for the narrative.

    Args:
        kind: "overview", "trend" or "anomaly".
        df: Prepared orders DataFrame (possibly filtered).
        client: LLM client.

    Returns:
        An InsightResult; .error holds a friendly message when the LLM call fails (tables are kept).

    Raises:
        ValueError: For an unknown kind.
    """
    if kind not in BUILDERS:
        raise ValueError(f"Unknown insight kind: {kind!r}. Use one of {sorted(BUILDERS)}.")
    title, builder = BUILDERS[kind]
    start = time.perf_counter()
    out = InsightResult(kind=kind, title=title)
    if df.empty:
        out.error = "There are no orders to analyse."
        return out
    out.tables = builder(df)
    try:
        messages = build_insight_messages(title, out.tables, OUTLINES[kind])
        reply = client.chat(messages, max_tokens=INSIGHT_MAX_TOKENS)
        out.markdown = normalize_markdown(reply.text.strip())
        if getattr(reply, "fallback", False):
            out.markdown += f"\n\n_Answered by fallback model {reply.model}_"
    except LLMError as exc:
        out.error = exc.user_message
    out.elapsed_s = round(time.perf_counter() - start, 3)
    return out
