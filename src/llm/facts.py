"""Grounded narrative support: facts computed from the result, and a check of the LLM's narrative.

compute_facts() derives short, pre-formatted fact strings from the RESULT table only (no LLM): top item, runner-up,
gap, shares and totals for a category table; first/last/highest/lowest period and changes for a time series; the
value of a scalar. The answer prompt lists them as the only numbers the model may use besides the table.
verify_narrative() then extracts every number and every dataset entity name (Region, Country, Category,
Sub_Category, Customer_Segment, Order_Status values from schema.json, and month names) from the narrative and
reports those that the result, the facts, the question or the active filters do not support (the extraction
and matching live in src.llm.grounding). Trimming of unsupported lines lives in src.llm.narrative_trim.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.llm.formatting import column_kind, format_cell
from src.llm.grounding import YEAR_MONTH_RE, NarrativeCheck, find_unsupported, grounding_context, month_index
from src.viz.auto_chart import MONTH_NAMES, column_roles, normalise_result, plural, scalar_value
from src.viz.theme import short_label


def _fmt(value: Any, name: str, series: pd.Series) -> str:
    """Format one value the way the narrative should show it (money 2 dp with separators, % 1 dp)."""
    return format_cell(value, column_kind(name, series))


def _period(value: Any, column: str) -> str:
    """Readable period label: "Jan 2024" for "2024-01", "Jan" for Month 1, else the value as text."""
    text = str(value)
    match = YEAR_MONTH_RE.match(text)
    if match and 1 <= int(match.group(2)) <= 12:
        return f"{MONTH_NAMES[int(match.group(2)) - 1]} {match.group(1)}"
    if column.lower() == "month" and pd.api.types.is_number(value) and 1 <= int(value) <= 12:
        return MONTH_NAMES[int(value) - 1]
    return f"{int(value)}" if pd.api.types.is_number(value) and float(value).is_integer() else text


def _pct(part: float, whole: float) -> str:
    """part / whole as a signed-free percentage with 1 dp ("n/a" when whole is 0)."""
    return "n/a" if whole == 0 else f"{part / whole * 100:.1f}%"


def _category_facts(data: pd.DataFrame, cat: str, measure: str, others: list[str]) -> list[str]:
    """Facts for a category + value table (top, runner-up, gap, bottom, total, shares, count)."""
    rows = data[[cat, measure]].dropna().sort_values(measure, ascending=False).reset_index(drop=True)
    series, n, word = rows[measure], len(rows), short_label(cat).lower()
    scope = f"the {plural(cat, n)} in this result"
    show = lambda v: _fmt(v, measure, series)  # noqa: E731 - tiny local formatter
    top = rows.iloc[0]
    facts = [f"Number of {plural(cat, n).split(' ', 1)[1]} in this result: {n}",
             f"Top {word}: {top[cat]} with {measure} {show(top[measure])}"]
    kind = column_kind(measure, series)
    additive = kind != "percent" and bool((series >= 0).all())
    if n >= 2:
        second, bottom = rows.iloc[1], rows.iloc[-1]
        facts.append(f"Runner-up {word}: {second[cat]} with {measure} {show(second[measure])}")
        gap = float(top[measure]) - float(second[measure])
        if kind == "percent":
            facts.append(f"Gap between {top[cat]} and {second[cat]}: {abs(gap):.1f} percentage points")
        else:
            facts.append(f"Gap between {top[cat]} and {second[cat]}: {show(gap)}, which is "
                         f"{_pct(gap, float(second[measure]))} of {second[cat]}'s {measure}")
        facts.append(f"Bottom {word}: {bottom[cat]} with {measure} {show(bottom[measure])}")
    if additive and n >= 2:
        total = float(series.sum())
        facts.append(f"Total {measure} of {scope}: {show(total)}")
        facts.append(f"{top[cat]}'s share of the total of {scope}: {_pct(float(top[measure]), total)}")
        if n > 3:
            names = ", ".join(str(v) for v in rows[cat].head(3))
            facts.append(f"Top-3 share ({names}) of the total of {scope}: {_pct(float(series.head(3).sum()), total)}")
    for other in others:
        best = data.loc[data[other].idxmax()]
        facts.append(f"Highest {other}: {best[cat]} with {_fmt(best[other], other, data[other])}")
    return facts


def _time_facts(data: pd.DataFrame, time: str, measure: str) -> list[str]:
    """Facts for a time series (first/last, highest/lowest, change, largest step, count, total)."""
    rows = data[[time, measure]].dropna()
    month_keys = rows[time].astype(str).map(lambda v: month_index(v.strip()))
    key = month_keys if month_keys.notna().all() else rows[time]
    rows = rows.assign(_key=key.to_numpy()).sort_values("_key", kind="stable").drop(columns="_key")
    rows = rows.reset_index(drop=True)
    series = rows[measure]
    show = lambda v: _fmt(v, measure, series)  # noqa: E731 - tiny local formatter
    label = lambda i: _period(rows.at[i, time], time)  # noqa: E731
    n = len(rows)
    facts = [f"Number of periods ({short_label(time).lower()} values) in this result: {n}",
             f"First period {label(0)}: {measure} {show(series.iloc[0])}",
             f"Last period {label(n - 1)}: {measure} {show(series.iloc[-1])}",
             f"Highest period: {label(int(series.idxmax()))} with {measure} {show(series.max())}",
             f"Lowest period: {label(int(series.idxmin()))} with {measure} {show(series.min())}"]
    if n >= 2:
        first, last = float(series.iloc[0]), float(series.iloc[-1])
        facts.append(f"Change from {label(0)} to {label(n - 1)}: {show(last - first)} "
                     f"({_pct(last - first, first)} of {label(0)})")
        steps = series.diff().iloc[1:]
        i = int(steps.abs().idxmax())
        before = float(series.iloc[i - 1])
        facts.append(f"Largest change between consecutive periods: {label(i - 1)} to {label(i)}, "
                     f"{show(steps[i])} ({_pct(float(steps[i]), before)} of {label(i - 1)})")
    if column_kind(measure, series) != "percent" and bool((series >= 0).all()):
        facts.append(f"Total {measure} over the {n} periods in this result: {show(series.sum())}")
    return facts


def compute_facts(result: Any, question: str = "") -> list[str]:
    """Compute short fact strings from the result table only (pure pandas, no LLM).

    Args:
        result: The sandbox result (DataFrame, Series or scalar).
        question: The user's question (kept for future wording; facts never depend on the LLM).

    Returns:
        Fact strings with numbers formatted as the narrative should show them, e.g.
        "Top-3 share (Italy, France, UK) of the total of the 5 countries in this result: 63.0%".
        An empty list when no facts apply (e.g. a mixed table).
    """
    del question  # facts come from the result only
    data = normalise_result(result)
    value = scalar_value(data)
    if value is not None:
        name = str(data.columns[0]) if isinstance(data, pd.DataFrame) else "value"
        series = data.iloc[:, 0] if isinstance(data, pd.DataFrame) else pd.Series([value])
        return [f"Result value ({name}): {_fmt(value, name, series)}"]
    if not isinstance(data, pd.DataFrame) or data.empty:
        return []
    time, category, numeric = column_roles(data)
    if time and numeric and not data[time[0]].duplicated().any():
        return _time_facts(data, time[0], numeric[0])
    if len(category) == 1 and numeric and not data[category[0]].duplicated().any():
        return _category_facts(data, category[0], numeric[0], numeric[1:3])
    return [f"Number of rows in this result: {len(data)}"]


def verify_narrative(md: str, result: Any, facts: list[str], question: str, filters_text: str = "") -> NarrativeCheck:
    """Check that every number and dataset entity in a narrative is supported.

    A number is supported when it matches (after rounding to its shown precision) a value in the result, a number
    in a fact or in the question; small bare counts are always accepted. A year (2021-2024) is supported only when
    it appears in the question, the active filters, the result (values or column names) or the facts. An entity
    (Region, Country, Category, Sub_Category, Segment or Status) is supported when it appears in the result, the
    question or the active filters; a month name also when it appears in the facts.

    Args:
        md: The Markdown narrative (without the caption line).
        result: The sandbox result.
        facts: Output of compute_facts.
        question: The user's question.
        filters_text: The active sidebar filters ("" when none).

    Returns:
        A NarrativeCheck; .ok is True when nothing unsupported was found.
    """
    return find_unsupported(md, grounding_context(result, facts, question, filters_text))
