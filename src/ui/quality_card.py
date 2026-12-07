"""Data quality card for the Overview tab (A3.3).

build_quality_card profiles the RAW loaded frame (26 columns, before cleaning flags are added)
and is pure pandas; render_quality_card draws it. The cached instance lives in src.ui.state.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from src.data.cleaning import CleaningReport
from src.data.quality import profile_dataset


@dataclass(frozen=True)
class QualityCard:
    """Numbers and tables shown on the data quality card."""

    rows: int
    columns: int
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    duplicate_order_ids: int
    outliers: pd.DataFrame
    cleaning_steps: pd.DataFrame


def build_quality_card(raw: pd.DataFrame, cleaning: CleaningReport) -> QualityCard:
    """Profile the raw frame and tabulate outliers and cleaning steps.

    Total missing % is computed from the raw null count over all cells (not from rounded
    per-column percentages).

    Args:
        raw: The dataset as loaded (before cleaning).
        cleaning: The report returned by clean_dataset for that frame.

    Returns:
        The QualityCard.
    """
    report = profile_dataset(raw)
    missing = int(raw.isna().sum().sum())
    outliers = pd.DataFrame(
        [{"Column": name, "Outliers": int(v["count"]), "% of rows": v["pct"], "Lower fence": v["lower"],
          "Upper fence": v["upper"]} for name, v in report.outliers.items()]
    )
    steps = pd.DataFrame(
        [{"Step": s.name, "What it does": s.description, "Rows checked": s.rows_checked,
          "Rows changed / flagged": s.rows_changed} for s in cleaning.steps]
    )
    return QualityCard(
        rows=report.n_rows,
        columns=report.n_columns,
        missing_cells=missing,
        missing_pct=missing / raw.size * 100 if raw.size else 0.0,
        duplicate_rows=report.duplicate_rows,
        duplicate_order_ids=report.duplicate_order_ids,
        outliers=outliers,
        cleaning_steps=steps,
    )


def render_quality_card(card: QualityCard) -> None:
    """Draw the data quality card: headline metrics, outlier table and cleaning-steps expander.

    Args:
        card: Output of build_quality_card.

    Returns:
        None.
    """
    with st.container(border=True):
        st.subheader("Data quality (raw file, before cleaning)")
        cols = st.columns(5)
        cols[0].metric("Rows", f"{card.rows:,}")
        cols[1].metric("Columns", card.columns)
        cols[2].metric("Missing values", f"{card.missing_pct:.2f}%", help=f"{card.missing_cells:,} empty cells")
        cols[3].metric("Duplicate rows", f"{card.duplicate_rows:,}")
        cols[4].metric("Duplicate Order_IDs", f"{card.duplicate_order_ids:,}")
        st.caption("Outlier flags per column (1.5 x IQR rule). Outliers are flagged, never removed.")
        st.dataframe(card.outliers, hide_index=True, width="stretch",
                     column_config={"% of rows": st.column_config.NumberColumn(format="%.2f%%")})
        with st.expander("Cleaning steps applied"):
            st.dataframe(card.cleaning_steps, hide_index=True, width="stretch")
