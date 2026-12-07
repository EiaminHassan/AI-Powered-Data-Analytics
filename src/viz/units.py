"""Unit and wording helpers for result columns: unit_of() classifies a column name as money, percent or count,
plural() writes "4 regions" / "18 countries". Pure functions, shared by charts, captions and number formatting.
"""

from __future__ import annotations

import re

from src.viz.theme import short_label

MONEY_WORDS = frozenset({"revenue", "profit", "cost", "price", "sales", "usd", "spend"})
PERCENT_WORDS = frozenset({"%", "margin", "pct", "percent", "percentage", "rate", "share"})
COUNT_WORDS = frozenset({"orders", "count", "quantity", "qty", "number", "n"})


def unit_of(column: str | None) -> str:
    """Classify a column by unit from its name.

    Args:
        column: Column name (e.g. "Revenue", "Profit_Margin_%", "Orders").

    Returns:
        "percent", "money", "count" or "other" (percent wins: "Profit_Margin_%" is not money).
    """
    name = (column or "").lower()
    tokens = set(re.split(r"[_\s()]+", name.replace("%", "_%_")))
    if tokens & PERCENT_WORDS:
        return "percent"
    if tokens & MONEY_WORDS:
        return "money"
    if tokens & COUNT_WORDS:
        return "count"
    return "other"


def plural(column: str, n: int) -> str:
    """Count with a plural noun from a column name: "1 region", "4 regions", "18 countries".

    Args:
        column: Column name, e.g. "Region".
        n: The count.

    Returns:
        The phrase.
    """
    word = short_label(column).lower()
    if n != 1:
        word = word[:-1] + "ies" if word.endswith("y") and word[-2:-1] not in "aeiou" else word + "s"
    return f"{n:,} {word}"
