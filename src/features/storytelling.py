"""D6 Data Storytelling: four fact packs computed with pandas, one LLM call for a JSON story, checked per section.

build_story_facts() computes context, key findings, deeper analysis and the recommendation basis (reusing
src.llm.insight_tables). run_story() asks the LLM once for {"title", "sections": [...]} (src.llm.feature_prompts),
parses it with the code-generation JSON parser, re-asks once on invalid JSON or unsupported numbers/names, trims
what is still unsupported, and falls back to the facts as bullets with the default charts when no usable story
comes back. An unknown chart id becomes the section's default.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.features.grounded import clean_display_text, currency_problems, strip_foreign_currency
from src.features.story_charts import CHART_MENU, SECTION_CHARTS, build_story_chart
from src.llm.answer_step import timed_call
from src.llm.call_policy import with_call_budget
from src.llm.feature_prompts import STORY_KEYS, STORY_TITLES, build_feature_correction_messages, build_story_messages
from src.llm.formatting import format_cell, normalize_markdown
from src.llm.grounding import GroundingContext, find_unsupported, grounding_context
from src.llm.insight_tables import _discount_table, _group_totals
from src.llm.llm_client import LLMError
from src.llm.narrative_trim import trim_narrative
from src.llm.pipeline import CodeParseError, extract_json_object

if TYPE_CHECKING:
    from src.llm.pipeline import ChatClient

logger = logging.getLogger(__name__)

STORY_MAX_TOKENS = 1800
PACK_FOR_SECTION = {"context": "context", "key_findings": "key_findings", "deeper_analysis": "deeper_analysis",
                    "recommendations": "recommendations_basis"}
FALLBACK_NOTE = "_The language model's story could not be used, so the computed facts are shown instead._"
LOSS_BAND = "40-50%"
INLINE_BULLET_RE = re.compile(r"(?<=[.!?)])\s+[-•]\s+(?=\S)")  # "... text. - next bullet" on one line


@dataclass
class FactPack:
    """One section's facts: formatted strings for the prompt and raw values for tests and the UI."""

    key: str
    facts: list[str] = field(default_factory=list)
    values: dict[str, float] = field(default_factory=dict)


def _money(value: float) -> str:
    """Money with separators and 2 dp."""
    return format_cell(value, "money")


def _context(df: pd.DataFrame, filters_text: str) -> FactPack:
    """Scope, period, orders, revenue, profit, margin, countries and customers."""
    revenue, profit = float(df["Revenue"].sum()), float(df["Profit"].sum())
    margin = profit / revenue * 100 if revenue else 0.0
    start, end = df["Order_Date"].min(), df["Order_Date"].max()
    return FactPack("context", [
        f"Scope (sidebar filters): {filters_text or 'All data'}",
        f"Period covered: {start:%d %b %Y} to {end:%d %b %Y}",
        f"Orders in scope: {len(df):,}", f"Revenue: {_money(revenue)}", f"Profit: {_money(profit)}",
        f"Profit margin (total profit / total revenue): {margin:.1f}%",
        f"Average order value: {_money(revenue / len(df))}",
        f"Countries: {df['Country'].nunique()}", f"Unique customers: {df['Customer_ID'].nunique():,}",
    ], {"orders": len(df), "revenue": revenue, "profit": profit, "margin_pct": margin})


def _key_findings(df: pd.DataFrame) -> FactPack:
    """Top region and category with shares, best and worst margin category, yearly trend."""
    pack, total = FactPack("key_findings"), float(df["Revenue"].sum())
    for column in ("Region", "Category"):
        g = _group_totals(df, column)
        if len(g) < 2:  # a single region or category in scope: its "share" would always be 100%
            continue
        top = g.iloc[0]
        share = top["Revenue"] / total * 100 if total else 0.0
        pack.facts.append(f"Top {column.lower()} by revenue: {top[column]} with {_money(top['Revenue'])} "
                          f"({share:.1f}% of revenue)")
        pack.values[f"top_{column.lower()}_share_pct"] = share
    cats = _group_totals(df, "Category").sort_values("Margin_%", ascending=False)
    best, worst = cats.iloc[0], cats.iloc[-1]
    pack.facts.append(f"Best margin category: {best['Category']} at {best['Margin_%']:.1f}%")
    pack.facts.append(f"Worst margin category: {worst['Category']} at {worst['Margin_%']:.1f}%")
    years = _group_totals(df, "Year").sort_values("Year")
    pack.facts.append("Revenue by year: " + "; ".join(f"{int(y)} {_money(r)} ({o:,} orders)" for y, r, o in
                                                      zip(years["Year"], years["Revenue"], years["Orders"], strict=True)))
    if len(years) >= 2:
        prev, last = years.iloc[-2], years.iloc[-1]
        change = (last["Revenue"] - prev["Revenue"]) / prev["Revenue"] * 100 if prev["Revenue"] else 0.0
        pack.facts.append(f"Revenue change from {int(prev['Year'])} to {int(last['Year'])}: {change:+.1f}%")
    month = df.groupby(df["Order_Date"].dt.to_period("M"))["Revenue"].sum()
    pack.facts.append(f"Best month: {month.idxmax():%b %Y} with revenue {_money(month.max())}")
    return pack


def _deeper(df: pd.DataFrame, all_df: pd.DataFrame) -> FactPack:
    """Discount vs margin r, loss rate per discount band, return rate by category, shipping cost vs days."""
    pack = FactPack("deeper_analysis")
    r = float(df["Discount"].corr(df["Profit_Margin_%"])) if len(df) > 2 else 0.0
    pack.values["discount_margin_r"] = r
    pack.facts.append(f"Correlation between Discount and profit margin per order (Pearson r): {r:.2f}")
    for _, band in _discount_table(df).iterrows():
        pack.facts.append(f"Discount band {band['Discount_band']}: {band['Orders']:,} orders, "
                          f"{band['Loss_rate_%']:.1f}% of them lose money, margin {band['Margin_%']:.1f}%")
        pack.values[f"loss_rate_{band['Discount_band']}"] = float(band["Loss_rate_%"])
    returns = (all_df["Order_Status"] == "Returned").groupby(all_df["Category"], observed=True).mean() * 100
    returns = returns.sort_values(ascending=False)
    overall = float((all_df["Order_Status"] == "Returned").mean() * 100)
    pack.values.update({"return_rate_pct": overall, "top_return_rate_pct": float(returns.iloc[0])})
    pack.facts.append(f"Return rate (all order statuses): {overall:.1f}% overall; highest {returns.index[0]} "
                      f"{returns.iloc[0]:.1f}%, lowest {returns.index[-1]} {returns.iloc[-1]:.1f}%")
    ship = df.groupby("Shipping_Method", observed=True).agg(c=("Shipping_Cost", "mean"), d=("Shipping_Days", "mean"))
    for method, row in ship.sort_values("d").iterrows():
        pack.facts.append(f"Shipping method {method}: mean shipping cost {_money(row['c'])}, "
                          f"mean shipping days {row['d']:.1f}")
    return pack


def _levers(df: pd.DataFrame, deeper: FactPack, key: FactPack) -> FactPack:
    """The 2-3 strongest levers: loss-making discount bands, the weakest-margin category, the top return rate."""
    pack = FactPack("recommendations_basis")
    loss = deeper.values.get(f"loss_rate_{LOSS_BAND}")
    if loss is not None:
        low = df.loc[df["Discount"] <= 0.2]
        low_loss = float((low["Profit"] < 0).mean() * 100) if len(low) else 0.0
        pack.values.update({"band_40_50_loss_rate_pct": loss, "low_discount_loss_rate_pct": low_loss})
        pack.facts.append(f"Discount lever: orders with a {LOSS_BAND} discount lose money in {loss:.1f}% of cases; "
                          f"orders with a discount of 20% or less lose money in {low_loss:.1f}% of cases")
    pack.facts += [f for f in deeper.facts if f.startswith(("Discount band 30-40%", "Correlation"))]
    pack.facts += [f"Margin lever: {f}" for f in key.facts if f.startswith(("Worst margin", "Best margin"))]
    pack.facts += [f"Returns lever: {f}" for f in deeper.facts if f.startswith("Return rate")]
    ship = df.groupby("Shipping_Method", observed=True).agg(c=("Shipping_Cost", "mean"), d=("Shipping_Days", "mean"))
    if len(ship) >= 2:
        dear, cheap = ship["c"].idxmax(), ship["c"].idxmin()
        pack.facts.append(f"Shipping lever: {dear} costs {_money(ship.at[dear, 'c'])} per order on average with "
                          f"{ship.at[dear, 'd']:.1f} mean shipping days; {cheap} costs {_money(ship.at[cheap, 'c'])} "
                          f"with {ship.at[cheap, 'd']:.1f} mean shipping days")
    return pack


def build_story_facts(filtered_df: pd.DataFrame, all_status_df: pd.DataFrame,
                      filters_text: str = "") -> dict[str, FactPack]:
    """Compute the four fact packs of a story with pandas.

    Args:
        filtered_df: The sidebar-filtered data (status policy applied).
        all_status_df: The same filters with all order statuses (for return rates).
        filters_text: The sidebar filters, for the context pack.

    Returns:
        {"context", "key_findings", "deeper_analysis", "recommendations_basis"} -> FactPack.
    """
    key, deeper = _key_findings(filtered_df), _deeper(filtered_df, all_status_df)
    return {"context": _context(filtered_df, filters_text), "key_findings": key, "deeper_analysis": deeper,
            "recommendations_basis": _levers(filtered_df, deeper, key)}


@dataclass
class StorySection:
    """One section as shown: Markdown, chart and caption, plus its check status."""

    key: str
    title: str
    markdown: str
    chart_id: str
    caption: str
    check_status: str = "verified"
    figure: Any = None
    png: bytes = b""


@dataclass
class StoryResult:
    """A whole story; .note is set for the fallback, .error when there is nothing to tell."""

    title: str = ""
    sections: list[StorySection] = field(default_factory=list)
    packs: dict[str, FactPack] = field(default_factory=dict)
    filters_text: str = ""
    check_status: str = ""
    note: str | None = None
    error: str | None = None
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    elapsed_s: float = 0.0


def parse_story_reply(text: str) -> list[dict[str, str]]:
    """Parse the story JSON into four section dicts in STORY_KEYS order (plus the title as key "title").

    Args:
        text: Raw LLM reply.

    Returns:
        [{"key": "title", "markdown": <title>}, then one dict per section key].

    Raises:
        CodeParseError: When the reply is not JSON or lacks a section with non-empty markdown.
    """
    data = extract_json_object(text)
    found = {str(s.get("key")): s for s in data.get("sections", []) if isinstance(s, dict)}
    missing = [k for k in STORY_KEYS if not str(found.get(k, {}).get("markdown", "")).strip()]
    if missing:
        raise CodeParseError(f"Story JSON lacks sections: {', '.join(missing)}")
    title = {"key": "title", "markdown": str(data.get("title", "")).strip()}
    return [title, *({k: str(v) for k, v in found[k].items()} for k in STORY_KEYS)]


def _problems(parsed: list[dict[str, str]], ctx: GroundingContext) -> list[str]:
    """Unsupported numbers and names across the title, section texts and captions."""
    items: list[str] = []
    for part in parsed:
        for text in (part.get("markdown", ""), part.get("chart_caption", "")):
            items += [i for i in [*find_unsupported(text, ctx).items, *currency_problems(text)] if i not in items]
    return items


def _section(part: dict[str, str], ctx: GroundingContext, status: str, df: pd.DataFrame,
             all_df: pd.DataFrame) -> StorySection:
    """Build one section: default chart for an invalid id, trimmed text and data caption when unsupported."""
    key = part["key"]
    allowed = SECTION_CHARTS[key]
    chart_id = part.get("chart_id", "") if part.get("chart_id") in allowed else allowed[0]
    body = INLINE_BULLET_RE.sub("\n- ", clean_display_text(strip_foreign_currency(part["markdown"].strip())))
    if not find_unsupported(body, ctx).ok:
        body, status = trim_narrative(body, ctx, STORY_TITLES[key]), "trimmed"
    caption = clean_display_text(strip_foreign_currency(part.get("chart_caption", "").strip()))
    if not caption or not find_unsupported(caption, ctx).ok:
        caption = f"{CHART_MENU[chart_id][0]}, computed from the filtered data."
    chart = build_story_chart(chart_id, df, all_df, caption)
    return StorySection(key, STORY_TITLES[key], normalize_markdown(body), chart_id, caption, status, chart.figure,
                        chart.png)


def _fallback(out: StoryResult, df: pd.DataFrame, all_df: pd.DataFrame, reason: str) -> StoryResult:
    """The facts as bullets per section with the default charts and a note."""
    out.title, out.check_status, out.note = f"Data story: {out.filters_text}", "fallback", f"{reason} {FALLBACK_NOTE}"
    for key in STORY_KEYS:
        bullets = "\n".join(f"- {fact}" for fact in out.packs[PACK_FOR_SECTION[key]].facts)
        part = {"key": key, "markdown": bullets, "chart_id": SECTION_CHARTS[key][0], "chart_caption": ""}
        out.sections.append(_section(part, grounding_context(pd.DataFrame(), [bullets], ""), "fallback", df, all_df))
    return out


def _ask(out: StoryResult, client: ChatClient, messages: list[dict[str, str]], step: str) -> tuple[str, Any]:
    """One story call: (raw text, parsed sections or the parse error message)."""
    text = timed_call(out, client, step, messages, STORY_MAX_TOKENS, json_mode=True).text
    try:
        return text, parse_story_reply(text)
    except CodeParseError as exc:
        return text, str(exc)


@with_call_budget
def run_story(filtered_df: pd.DataFrame, all_status_df: pd.DataFrame, client: ChatClient,
              filters_text: str) -> StoryResult:
    """Compute the facts, ask the LLM for the story once (one re-ask max), check and build every section.

    Args:
        filtered_df: The sidebar-filtered data (status policy applied).
        all_status_df: The same filters with all order statuses.
        client: LLM client.
        filters_text: The sidebar filters.

    Returns:
        A StoryResult; LLM failures and unusable replies give the fallback story (never an exception).
    """
    start, out = time.perf_counter(), StoryResult(filters_text=filters_text)
    if filtered_df.empty:
        out.error = "No orders match the current filters."
        return out
    out.packs = build_story_facts(filtered_df, all_status_df, filters_text)
    facts = [f for pack in out.packs.values() for f in pack.facts]
    ctx = grounding_context(pd.DataFrame(), facts, "", filters_text)
    messages = build_story_messages(filters_text, {k: out.packs[PACK_FOR_SECTION[k]].facts for k in STORY_KEYS},
                                    SECTION_CHARTS)
    try:
        text, parsed = _ask(out, client, messages, "story")
    except LLMError as exc:
        _fallback(out, filtered_df, all_status_df, f"Narrative unavailable: {exc.user_message}")
        out.elapsed_s = round(time.perf_counter() - start, 2)
        return out
    problems, status = [parsed] if isinstance(parsed, str) else _problems(parsed, ctx), "verified"
    if problems:
        try:
            _, second = _ask(out, client, build_feature_correction_messages(messages, text, problems), "story re-ask")
        except LLMError as exc:  # keep a usable first story (it is trimmed below)
            logger.info("story re-ask failed: %s", exc)
            second = "re-ask failed"
        if not isinstance(second, str):
            parsed, status = second, "corrected"
    if isinstance(parsed, str):
        _fallback(out, filtered_df, all_status_df, f"The story reply was not valid JSON twice ({parsed}).")
    else:
        title = clean_display_text(parsed[0]["markdown"])
        out.title = title if title and find_unsupported(title, ctx).ok else f"Data story: {filters_text}"
        out.sections = [_section(part, ctx, status, filtered_df, all_status_df) for part in parsed[1:]]
        order = ("verified", "corrected", "trimmed")
        out.check_status = max((s.check_status for s in out.sections), key=order.index)
    out.elapsed_s = round(time.perf_counter() - start, 2)
    return out
