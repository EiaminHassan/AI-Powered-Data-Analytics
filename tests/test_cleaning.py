"""Tests for src.data.cleaning: no mutation, step reporting, dirty-fixture fixes and real-file counts."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data.cleaning import CleaningReport, clean_dataset
from src.data.loader import load_dataset

STEP_NAMES = ["standardise_text", "validate_dates", "validate_formulas", "flag_outliers", "add_policy_flag"]


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    """Load the real dataset once for this module."""
    return load_dataset()


@pytest.fixture(scope="module")
def cleaned(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean the real dataset once for this module."""
    return clean_dataset(raw)


@pytest.fixture()
def dirty(raw: pd.DataFrame) -> pd.DataFrame:
    """Six real rows with one padded Region, one wrong Season and one broken Revenue."""
    df = raw.head(6).copy()
    df["Region"] = df["Region"].astype("str")
    df.loc[0, "Region"] = "  Europe   "
    df["Region"] = df["Region"].astype("category")
    df["Season"] = df["Season"].astype("str")
    wrong = "Summer" if df.loc[1, "Season"] != "Summer" else "Winter"
    df.loc[1, "Season"] = wrong
    df["Season"] = df["Season"].astype("category")
    df.loc[2, "Revenue"] = df.loc[2, "Revenue"] + 100.0
    return df


def _step(report: CleaningReport, name: str):
    """Return the step with the given name."""
    return next(step for step in report.steps if step.name == name)


def test_input_not_mutated(raw: pd.DataFrame) -> None:
    """clean_dataset leaves the input DataFrame unchanged."""
    before = raw.copy(deep=True)
    clean_dataset(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_five_steps_reported(cleaned: tuple[pd.DataFrame, CleaningReport]) -> None:
    """The report lists the five steps in order and serialises to JSON."""
    _, report = cleaned
    assert [step.name for step in report.steps] == STEP_NAMES
    as_dict = report.to_dict()
    assert len(as_dict["steps"]) == 5
    json.dumps(as_dict)


def test_dirty_text_fixed(dirty: pd.DataFrame) -> None:
    """Padded ' Europe ' is stripped, counted once and Region stays categorical."""
    out, report = clean_dataset(dirty)
    assert out.loc[0, "Region"] == "Europe"
    assert _step(report, "standardise_text").rows_changed == 1
    assert isinstance(out["Region"].dtype, pd.CategoricalDtype)


def test_dirty_season_corrected(dirty: pd.DataFrame, raw: pd.DataFrame) -> None:
    """A wrong Season is corrected from Order_Date and counted once."""
    out, report = clean_dataset(dirty)
    assert out.loc[1, "Season"] == raw.loc[1, "Season"]
    step = _step(report, "validate_dates")
    assert step.rows_changed == 1
    assert step.details["mismatches_by_column"]["Season"] == 1
    assert isinstance(out["Season"].dtype, pd.CategoricalDtype)


def test_dirty_formula_flagged_not_overwritten(dirty: pd.DataFrame) -> None:
    """A broken Revenue is flagged in Formula_OK and its value is kept."""
    out, report = clean_dataset(dirty)
    assert out["Formula_OK"].tolist() == [True, True, False, True, True, True]
    assert out.loc[2, "Revenue"] == dirty.loc[2, "Revenue"]
    assert _step(report, "validate_formulas").rows_changed == 1


def test_real_file_text_and_dates_unchanged(cleaned: tuple[pd.DataFrame, CleaningReport]) -> None:
    """On the real file text and date steps change 0 rows and every formula holds."""
    df, report = cleaned
    assert _step(report, "standardise_text").rows_changed == 0
    assert _step(report, "validate_dates").rows_changed == 0
    assert _step(report, "validate_formulas").rows_changed == 0
    assert bool(df["Formula_OK"].all())


def test_real_file_outlier_flag(cleaned: tuple[pd.DataFrame, CleaningReport]) -> None:
    """Is_Outlier is boolean, rows are kept and the count matches the report."""
    df, report = cleaned
    assert len(df) == 10_000
    assert df["Is_Outlier"].dtype == bool
    assert int(df["Is_Outlier"].sum()) == _step(report, "flag_outliers").rows_changed


def test_real_file_realised_count(cleaned: tuple[pd.DataFrame, CleaningReport]) -> None:
    """Is_Realised marks exactly 7,235 Delivered or Processing orders."""
    df, report = cleaned
    assert int(df["Is_Realised"].sum()) == 7_235
    assert _step(report, "add_policy_flag").rows_changed == 7_235


def test_category_dtypes_restored(raw: pd.DataFrame, cleaned: tuple[pd.DataFrame, CleaningReport]) -> None:
    """Every column that was categorical before cleaning is still categorical."""
    df, _ = cleaned
    for name in raw.columns:
        if isinstance(raw[name].dtype, pd.CategoricalDtype):
            assert isinstance(df[name].dtype, pd.CategoricalDtype), name
