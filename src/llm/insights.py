"""Preset insight reports (B3): our code computes small curated tables, the LLM writes the narrative.

Three presets: "overview", "trend" and "anomaly". The table builders live in
src.llm.insight_tables. run_insight() sends those tables to the LLM with strict writing rules
(numbers only from the tables) and returns an InsightResult; LLM errors become a friendly
message instead of an exception.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import pandas as pd

from src.llm.formatting import dataframe_to_markdown
from src.llm.insight_tables import (
    MAX_TABLE_ROWS, build_anomaly_context, build_overview_context, build_trend_context, reference_year,
)
from src.llm.llm_client import LLMError

if TYPE_CHECKING:
    from src.llm.pipeline import ChatClient

__all__ = [
    "BUILDERS", "InsightResult", "MAX_TABLE_ROWS", "build_anomaly_context", "build_insight_messages",
    "build_overview_context", "build_trend_context", "reference_year", "run_insight",
]

InsightKind = Literal["overview", "trend", "anomaly"]
INSIGHT_MAX_TOKENS = 1200

BUILDERS: dict[str, tuple[str, Callable[[pd.DataFrame], dict[str, pd.DataFrame]]]] = {
    "overview": ("Dataset overview", build_overview_context),
    "trend": ("Trends & comparisons", build_trend_context),
    "anomaly": ("Anomalies & outliers", build_anomaly_context),
}

INSIGHT_SYSTEM = """\
You are a senior business analyst writing a short report for a manager about e-commerce sales.
Rules:
- Use ONLY numbers that appear in the tables. Copy them exactly; never invent, estimate or recompute.
- Figures use all orders unless a row or table says realised.
- Start with the heading "## {title}", then 3 to 5 "###" subsections, each with 2-4 sentences or bullets.
- End every subsection with one line that starts with "**What this means:**".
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


def build_insight_messages(title: str, tables: dict[str, pd.DataFrame]) -> list[dict[str, str]]:
    """Build the chat messages for an insight report.

    Args:
        title: Report title used in the "## " heading.
        tables: Curated tables (name -> DataFrame).

    Returns:
        [system, user] messages.
    """
    body = "\n\n".join(f"### Table: {name}\n{dataframe_to_markdown(t, max_rows=MAX_TABLE_ROWS)}"
                       for name, t in tables.items())
    user = f"Tables computed from the dataset:\n\n{body}\n\nWrite the \"{title}\" report now."
    return [{"role": "system", "content": INSIGHT_SYSTEM.format(title=title)}, {"role": "user", "content": user}]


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
        reply = client.chat(build_insight_messages(title, out.tables), max_tokens=INSIGHT_MAX_TOKENS)
        out.markdown = reply.text.strip()
    except LLMError as exc:
        out.error = exc.user_message
    out.elapsed_s = round(time.perf_counter() - start, 3)
    return out
