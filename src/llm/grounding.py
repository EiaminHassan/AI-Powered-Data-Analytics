"""Narrative grounding check: which numbers and dataset entity names in LLM text are not supported.

find_unsupported() extracts every number (with its % or currency marker) and every entity name (Region, Country,
Category, Sub_Category, Customer_Segment and Order_Status values from schema.json, plus month names) and compares
them with a GroundingContext built once per answer from the result, the computed facts, the question and the
active filters. A year (2021-2024) or month name is supported only when it appears in one of those (never carried
over from an earlier turn). src.llm.facts.verify_narrative is the public entry point; src.llm.narrative_trim uses the
same check line by line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import pandas as pd

from src.config import SCHEMA_PATH
from src.data.schema import load_schema
from src.viz.auto_chart import MONTH_NAMES, normalise_result

ENTITY_COLUMNS: tuple[str, ...] = ("Region", "Country", "Category", "Sub_Category", "Customer_Segment",
                                   "Order_Status")
AMBIGUOUS_WORDS = frozenset({"New", "Regular"})  # segment names that are also ordinary English words
STATUS_WORDS = ("Delivered", "Processing", "Cancelled", "Returned")
FULL_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December")
DATASET_YEARS = range(2021, 2025)
SMALL_COUNT_MAX = 31  # bare integers up to this (no %, currency or decimals) are counting words ("top 3", "12 months")
NUMBER_RE = re.compile(
    r"(?<![\w.])(?P<cur>\$|USD\s?)?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w])"
    r"(?P<pct>\s?%|\s?percent\b)?")
YEAR_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
# a dataset year as a token: not part of a longer number and not a non-integer such as 2024.87 ("2024.0" counts)
YEAR_RE = re.compile(r"(?<![\d.,])(202[1-4])(?!\d)(?!\.\d*[1-9])")


@dataclass
class NarrativeCheck:
    """Outcome of verify_narrative: the unsupported numbers and entity names found (empty when grounded)."""

    numbers: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when nothing unsupported was found."""
        return not self.numbers and not self.entities

    @property
    def items(self) -> list[str]:
        """All unsupported items, numbers first."""
        return [*self.numbers, *self.entities]


@lru_cache(maxsize=1)
def _schema_entities() -> tuple[str, ...]:
    """Entity names from schema.json (full value lists of ENTITY_COLUMNS), longest first."""
    names: set[str] = set()
    if SCHEMA_PATH.exists():
        for column in load_schema().columns:
            if column.name in ENTITY_COLUMNS:
                names.update(column.values or column.samples)
    return tuple(sorted(names - AMBIGUOUS_WORDS, key=len, reverse=True))


def month_index(word: str) -> int | None:
    """1-12 for a month name or 3-letter abbreviation ("Sept" too), else None.

    Args:
        word: A capitalised word such as "January", "Jan" or "Sept".

    Returns:
        The month number, or None when the word is not a month.
    """
    for i, (full, short) in enumerate(zip(FULL_MONTHS, MONTH_NAMES, strict=True), start=1):
        if word in (full, short) or (i == 9 and word == "Sept"):
            return i
    return None


def _months_in(data: pd.DataFrame) -> set[int]:
    """Months (1-12) present in a result: Month numbers, "2024-01" labels, month names or dates."""
    months: set[int] = set()
    for name in data.columns:
        series = data[name].dropna()
        if pd.api.types.is_datetime64_any_dtype(series):
            months.update(int(m) for m in series.dt.month.unique())
        elif str(name).lower() == "month" and pd.api.types.is_numeric_dtype(series):
            months.update(int(m) for m in series if 1 <= m <= 12)
        elif not pd.api.types.is_numeric_dtype(series):
            for text in series.astype(str):
                match = YEAR_MONTH_RE.match(text)
                index = int(match.group(2)) if match else month_index(text.strip())
                if index:
                    months.add(index)
    return months


def _number_targets(data: pd.DataFrame, texts: list[str]) -> list[float]:
    """Absolute values a narrative number may match: result cells and numbers quoted in facts/question."""
    cells = pd.to_numeric(pd.Series(data.to_numpy().ravel()), errors="coerce").dropna()
    values = [abs(float(v)) for v in cells]
    values += [abs(float(m.group("num").replace(",", ""))) for text in texts for m in NUMBER_RE.finditer(text)]
    return values + [float(len(data))]


def _years_in(text: str, data: pd.DataFrame) -> set[int]:
    """Dataset years (2021-2024) written in text or held by datetime columns of a result."""
    years = {int(y) for y in YEAR_RE.findall(text)}
    for name in data.columns:
        if pd.api.types.is_datetime64_any_dtype(data[name]):
            years.update(int(y) for y in data[name].dropna().dt.year.unique() if y in DATASET_YEARS)
    return years


def _number_ok(match: re.Match[str], targets: list[float], years: set[int]) -> bool:
    """True when a narrative number matches a target after rounding to the shown precision.

    A bare dataset year (2021-2024) is accepted only when it is in `years` (question, filters, result or facts).
    """
    raw = match.group("num").replace(",", "")
    number, decimals = abs(float(raw)), len(raw.split(".")[1]) if "." in raw else 0
    bare = not match.group("cur") and not match.group("pct") and decimals == 0
    if bare and (number <= SMALL_COUNT_MAX or (int(number) in DATASET_YEARS and int(number) in years)):
        return True
    tolerance = 0.5 * 10 ** -decimals + 1e-9
    candidates = targets + ([t * 100 for t in targets if t <= 1] if match.group("pct") else [])
    return any(abs(t - number) <= tolerance for t in candidates)


def _entities_in(text: str) -> list[str]:
    """Dataset entity names and month names in text (case-sensitive, whole words, longest names first)."""
    found: list[str] = []
    for name in _schema_entities():
        pattern = re.compile(rf"(?<![\w&]){re.escape(name)}(?![\w])")
        if pattern.search(text):
            found.append(name)
            text = pattern.sub(" ", text)
    for word in re.findall(r"\b[A-Z][a-z]{2,8}\b", text):
        if month_index(word) and word not in found:
            found.append(word)
    return found


@dataclass
class GroundingContext:
    """What a narrative may use: number targets, allowed text (question, filters, result, facts) and the
    months and years found in the question, filters, result or facts."""

    targets: list[float]
    allowed_text: str
    months: set[int]
    allow_statuses: bool
    years: set[int] = field(default_factory=set)


def grounding_context(result: Any, facts: list[str], question: str, filters_text: str = "") -> GroundingContext:
    """Collect everything a narrative may quote, once per answer.

    Args:
        result: The sandbox result.
        facts: Output of compute_facts.
        question: The user's question.
        filters_text: The active sidebar filters ("" when none).

    Returns:
        The GroundingContext used by find_unsupported.
    """
    data = normalise_result(result)
    data = data if isinstance(data, pd.DataFrame) else pd.DataFrame({"value": [data]})
    raw = result if isinstance(result, pd.DataFrame) else data
    cells = " | ".join(str(v) for v in pd.concat([data.astype(str), raw.astype(str)], axis=1).to_numpy().ravel())
    columns = " | ".join(str(c) for c in [*data.columns, *raw.columns])
    allowed = f"{question} | {filters_text} | {columns} | {cells} | {' | '.join(facts)}"
    words = f"{question} {filters_text} {columns} {' '.join(facts)}"
    months = _months_in(data) | _months_in(raw) | {i for w in re.findall(r"[A-Za-z]+", words)
                                                    if (i := month_index(w.capitalize()))}
    years = _years_in(allowed, data) | _years_in("", raw)
    context = f"{question} {filters_text}".lower()
    return GroundingContext(_number_targets(data, [*facts, question]), allowed, months,
                            "realised" in context or "status" in context, years)


def find_unsupported(text: str, ctx: GroundingContext) -> NarrativeCheck:
    """Unsupported numbers and entity names in a piece of narrative.

    Args:
        text: Narrative text (a whole answer, one line or a caption).
        ctx: Output of grounding_context.

    Returns:
        A NarrativeCheck listing the offending items in order of appearance (no duplicates).
    """
    check = NarrativeCheck()
    for match in NUMBER_RE.finditer(text):
        shown = match.group(0).strip()
        if not _number_ok(match, ctx.targets, ctx.years) and shown not in check.numbers:
            check.numbers.append(shown)
    for name in _entities_in(text):
        month = month_index(name)
        if month is not None:
            ok = month in ctx.months
        elif name in STATUS_WORDS and ctx.allow_statuses:
            ok = True
        else:
            ok = re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", ctx.allowed_text, re.IGNORECASE) is not None
        if not ok:
            check.entities.append(name)
    return check
