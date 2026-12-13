"""D5 Comparative Analysis: KPIs, revenue mix, monthly trend and biggest movers of two slices, plus the narrative.

compare() is pure pandas. comparison_facts() turns the result into formatted fact strings (the assistant's number
format), which are the ONLY numbers the narrative may use. run_comparison_narrative() makes one LLM call, checks
the text with the assistant's grounding check, re-asks once and trims what is still unsupported; an LLM failure
leaves the tables and charts intact with "Narrative unavailable: <reason>".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from src.config import REALISED_STATUSES
from src.features.grounded import GroundedText, write_grounded
from src.features.slices import (
    KPI_SPECS, PERIOD_DIMENSIONS, SMALL_SAMPLE, SliceSpec, apply_slice, format_kpi, kpi_label, kpis,
)
from src.llm.call_policy import with_call_budget
from src.llm.feature_prompts import COMPARISON_HEADINGS, build_comparison_messages
from src.llm.grounding import grounding_context
from src.viz.auto_chart import MONTH_NAMES

if TYPE_CHECKING:
    from src.llm.pipeline import ChatClient

PRESETS: dict[str, tuple[SliceSpec, SliceSpec]] = {
    "2023 vs 2024": (SliceSpec("Year", "2023"), SliceSpec("Year", "2024")),
    "Europe vs North America": (SliceSpec("Region", "Europe"), SliceSpec("Region", "North America")),
    "Electronics vs Home & Kitchen": (SliceSpec("Category", "Electronics"), SliceSpec("Category", "Home & Kitchen")),
}
SMALL_GAP_PCT = 5.0
TOP_MOVERS = 3
NARRATIVE_MAX_TOKENS = 900


@dataclass
class ComparisonResult:
    """Everything a comparison shows. `error` is set (and the tables are empty) when it was refused."""

    a: SliceSpec
    b: SliceSpec
    include_all_statuses: bool = False
    kpis_a: dict[str, float] = field(default_factory=dict)
    kpis_b: dict[str, float] = field(default_factory=dict)
    kpi_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    mix_dimension: str = "Category"
    mix_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    trend: pd.DataFrame = field(default_factory=pd.DataFrame)
    trend_axis: str = "Month"
    movers: pd.DataFrame = field(default_factory=pd.DataFrame)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    narrative: GroundedText | None = None

    @property
    def basis_text(self) -> str:
        """Which orders the revenue KPIs use."""
        return "all orders" if self.include_all_statuses else "realised orders (Delivered + Processing)"


def _relative_pct(a: float, b: float) -> float | None:
    """(A - B) / B * 100, or None when B is 0."""
    return (a - b) / b * 100 if b else None


def _kpi_table(ka: dict[str, float], kb: dict[str, float], a: SliceSpec, b: SliceSpec,
               include_all: bool) -> pd.DataFrame:
    """One row per KPI: A, B, A - B, % difference relative to B and which slice is higher."""
    rows = []
    for key in KPI_SPECS:
        va, vb = ka[key], kb[key]
        higher = a.value if va > vb else b.value if vb > va else "equal"
        rows.append({"Key": key, "KPI": kpi_label(key, include_all), "A": va, "B": vb, "Difference": va - vb,
                     "Difference_%_vs_B": _relative_pct(va, vb), "Higher": higher})
    return pd.DataFrame(rows)


def _revenue_basis(df: pd.DataFrame, include_all: bool) -> pd.DataFrame:
    """The rows revenue figures use (all orders, or realised orders only)."""
    return df if include_all else df.loc[df["Order_Status"].isin(REALISED_STATUSES)]


def _shares(df: pd.DataFrame, by: str) -> pd.Series:
    """Revenue share % per group (empty Series when there is no revenue)."""
    revenue = df.groupby(by, observed=True)["Revenue"].sum()
    total = float(revenue.sum())
    return revenue / total * 100 if total else revenue * 0.0


def _mix_table(da: pd.DataFrame, db: pd.DataFrame, by: str) -> pd.DataFrame:
    """Revenue share % of each group in A and B and the difference in percentage points (A - B)."""
    table = pd.DataFrame({"A_share_%": _shares(da, by), "B_share_%": _shares(db, by)}).fillna(0.0)
    table["Difference_pp"] = table["A_share_%"] - table["B_share_%"]
    table.index = table.index.astype(str)
    return table.rename_axis(by).reset_index().sort_values("A_share_%", ascending=False, ignore_index=True)


def _period_key(df: pd.DataFrame, dimension: str) -> tuple[pd.Series, list, list[str], str]:
    """Trend x key per row, the full key list, its labels and the axis name for a dimension."""
    if dimension == "Year":
        return df["Month"].astype(int), list(range(1, 13)), list(MONTH_NAMES), "Month of year"
    if dimension == "Year-Quarter":
        return (df["Month"].astype(int) - 1) % 3 + 1, [1, 2, 3], ["Month 1", "Month 2", "Month 3"], "Month of quarter"
    key = df["Order_Date"].dt.strftime("%Y-%m")
    return key, [], [], "Month"


def _trend(da: pd.DataFrame, db: pd.DataFrame, dimension: str) -> tuple[pd.DataFrame, str]:
    """Monthly revenue of A and B; periods are aligned by month of year (or of quarter) so they overlay."""
    ka, keys, labels, axis = _period_key(da, dimension)
    kb = _period_key(db, dimension)[0]
    ra, rb = da.groupby(ka)["Revenue"].sum(), db.groupby(kb)["Revenue"].sum()
    if not keys:
        keys = sorted(set(ra.index) | set(rb.index))
        labels = list(keys)
    trend = pd.DataFrame({"Period": labels, "A": ra.reindex(keys, fill_value=0.0).to_numpy(),
                          "B": rb.reindex(keys, fill_value=0.0).to_numpy()})
    return trend, axis


def _refusal(a: SliceSpec, b: SliceSpec, ka: dict[str, float], kb: dict[str, float]) -> str | None:
    """Why a comparison cannot be made (different dimensions, identical or empty slices), or None."""
    if a.dimension != b.dimension:
        return "Both slices must use the same dimension."
    if a == b:
        return f"Slices A and B are identical ({a.label()}); pick two different values."
    for spec, values in ((a, ka), (b, kb)):
        if values["all_orders"] == 0:
            return f"{spec.label()} has no orders under the current sidebar filters; nothing to compare."
    return None


def compare(df: pd.DataFrame, a: SliceSpec, b: SliceSpec, include_all_statuses: bool = False) -> ComparisonResult:
    """Compare two slices of the comparison frame.

    Args:
        df: The comparison frame (slices.comparison_frame: sidebar filters except the compared dimension,
            ALL order statuses).
        a: Slice A.
        b: Slice B (the reference of the % difference).
        include_all_statuses: The sidebar toggle (revenue KPIs, mix and trend use all orders when True).

    Returns:
        A ComparisonResult; .error explains a refusal (identical slices, different dimensions, empty slice).
    """
    out = ComparisonResult(a, b, include_all_statuses)
    sa, sb = apply_slice(df, a), apply_slice(df, b)
    out.kpis_a, out.kpis_b = kpis(sa, include_all_statuses), kpis(sb, include_all_statuses)
    out.error = _refusal(a, b, out.kpis_a, out.kpis_b)
    if out.error:
        return out
    out.kpi_table = _kpi_table(out.kpis_a, out.kpis_b, a, b, include_all_statuses)
    da, db = _revenue_basis(sa, include_all_statuses), _revenue_basis(sb, include_all_statuses)
    out.mix_dimension = "Region" if a.dimension in ("Category", "Sub_Category") else "Category"
    out.mix_table = _mix_table(da, db, out.mix_dimension)
    order = out.mix_table["Difference_pp"].abs().sort_values(ascending=False).index[:TOP_MOVERS]
    out.movers = out.mix_table.loc[order].reset_index(drop=True)
    out.trend, out.trend_axis = _trend(da, db, a.dimension)
    for spec, values in ((a, out.kpis_a), (b, out.kpis_b)):
        if values["realised_orders"] < SMALL_SAMPLE:
            out.warnings.append(f"Small sample: {spec.label()} has only {values['realised_orders']:,} realised "
                                f"orders (fewer than {SMALL_SAMPLE}), so its figures are noisy.")
    return out


def _kpi_fact(row: pd.Series, a: SliceSpec, b: SliceSpec) -> str:
    """One KPI fact: both values, the difference and which slice is higher (small gaps marked)."""
    key, pct = row["Key"], row["Difference_%_vs_B"]
    if KPI_SPECS[key][1] == "percent":
        diff = f"{abs(row['Difference']):.1f} percentage points"
    else:
        diff = format_kpi(key, abs(row["Difference"]))
    relative = f" ({abs(pct):.1f}% relative to {b.value})" if pct is not None and pd.notna(pct) else ""
    higher = "equal" if row["Higher"] == "equal" else f"{row['Higher']} is higher"
    small = f"; small difference (under {SMALL_GAP_PCT:.0f}%)" if pct is not None and pd.notna(pct) and \
        abs(pct) < SMALL_GAP_PCT else ""
    return (f"{row['KPI']}: {a.value} {format_kpi(key, row['A'])}, {b.value} {format_kpi(key, row['B'])}; "
            f"difference {diff}{relative}; {higher}{small}")


def comparison_facts(result: ComparisonResult) -> list[str]:
    """Formatted fact strings for the narrative (money 2 dp with separators, % 1 dp, counts with separators).

    Args:
        result: A successful ComparisonResult.

    Returns:
        KPI facts, revenue-mix facts, the biggest mix shifts, trend facts and sample warnings; empty for a refusal.
    """
    if result.error:
        return []
    a, b = result.a, result.b
    facts = [f"Slice A is {a.label()}; slice B is {b.label()}; revenue KPIs use {result.basis_text}"]
    facts += [_kpi_fact(row, a, b) for _, row in result.kpi_table.iterrows()]
    by = result.mix_dimension
    for _, row in result.mix_table.iterrows():
        facts.append(f"Revenue share of {row[by]}: {a.value} {row['A_share_%']:.1f}%, {b.value} "
                     f"{row['B_share_%']:.1f}%; difference {abs(row['Difference_pp']):.1f} percentage points")
    for i, row in result.movers.iterrows():
        side = a.value if row["Difference_pp"] > 0 else b.value
        facts.append(f"Revenue-mix shift #{i + 1}: {row[by]} share is {abs(row['Difference_pp']):.1f} percentage "
                     f"points higher in {side}")
    facts += _trend_facts(result)
    return facts + result.warnings


def _trend_facts(result: ComparisonResult) -> list[str]:
    """Best month of each slice and, for aligned periods, how many months A was ahead of B."""
    trend, facts = result.trend, []
    for column, spec in (("A", result.a), ("B", result.b)):
        best = trend.loc[trend[column].idxmax()]
        facts.append(f"Best {result.trend_axis.lower()} for {spec.value}: {best['Period']} with revenue "
                     f"{format_kpi('revenue', best[column])}")
    if result.a.dimension in PERIOD_DIMENSIONS:
        ahead = int((trend["A"] > trend["B"]).sum())
        facts.append(f"{result.a.value} revenue was above {result.b.value} in {ahead} of {len(trend)} "
                     f"aligned months")
    return facts


def kpi_display_table(result: ComparisonResult) -> pd.DataFrame:
    """The KPI table as display strings, columns named after the slice values.

    Args:
        result: A successful ComparisonResult.

    Returns:
        Columns KPI, <A value>, <B value>, Difference (A - B), % difference vs B, Higher.
    """
    rows = []
    for _, row in result.kpi_table.iterrows():
        key, pct = row["Key"], row["Difference_%_vs_B"]
        diff = (f"{row['Difference']:+.1f} pp" if KPI_SPECS[key][1] == "percent"
                else ("+" if row["Difference"] > 0 else "") + format_kpi(key, row["Difference"]))
        rows.append([row["KPI"], format_kpi(key, row["A"]), format_kpi(key, row["B"]), diff,
                     "n/a" if pct is None or pd.isna(pct) else f"{pct:+.1f}%", row["Higher"]])
    return pd.DataFrame(rows, columns=["KPI", result.a.value, result.b.value, "Difference (A - B)",
                                       "% difference vs B", "Higher"])


def mix_display_table(result: ComparisonResult) -> pd.DataFrame:
    """The revenue-mix table as display strings.

    Args:
        result: A successful ComparisonResult.

    Returns:
        Columns <mix dimension>, <A value> share, <B value> share, Difference (pp).
    """
    table = result.mix_table
    return pd.DataFrame({
        result.mix_dimension: table[result.mix_dimension],
        f"{result.a.value} share": table["A_share_%"].map(lambda v: f"{v:.1f}%"),
        f"{result.b.value} share": table["B_share_%"].map(lambda v: f"{v:.1f}%"),
        "Difference (pp)": table["Difference_pp"].map(lambda v: f"{v:+.1f}"),
    })


@with_call_budget
def run_comparison_narrative(result: ComparisonResult, client: ChatClient, filters_text: str) -> GroundedText:
    """Write and check the comparison narrative (one call, one corrective re-ask max, then trim).

    Args:
        result: A successful ComparisonResult (the narrative is stored in result.narrative too).
        client: LLM client.
        filters_text: The sidebar filters that apply to both slices.

    Returns:
        The GroundedText (.error = "Narrative unavailable: <reason>" when the LLM call failed).
    """
    facts = comparison_facts(result)
    a, b = result.a, result.b
    question = f"Compare {a.label()} with {b.label()}"
    ctx = grounding_context(pd.DataFrame({"Slice": [a.value, b.value]}), facts, question, filters_text)
    messages = build_comparison_messages(a.label(), b.label(), filters_text, facts)
    result.narrative = write_grounded(client, messages, ctx, f"{question}.", NARRATIVE_MAX_TOKENS,
                                      COMPARISON_HEADINGS)
    return result.narrative
