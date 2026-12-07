"""Tests for the data quality card (src.ui.quality_card) and the secrets bridge (src.ui.state)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.ui.quality_card import build_quality_card
from src.ui.state import copy_secrets_to_env


@pytest.fixture(scope="module")
def raw():
    """The raw dataset as loaded."""
    return load_dataset()


def test_card_profiles_raw_frame(raw) -> None:
    """The card reports the raw 26 columns, 10,000 rows, no missing values and no duplicates."""
    _, report = clean_dataset(raw)
    card = build_quality_card(raw, report)
    assert (card.rows, card.columns) == (10_000, 26)
    assert card.missing_cells == 0 and card.missing_pct == 0.0
    assert card.duplicate_rows == 0 and card.duplicate_order_ids == 0
    assert len(card.outliers) == 9
    assert card.cleaning_steps["Step"].tolist()[0] == "standardise_text"
    assert len(card.cleaning_steps) == 5


def test_missing_pct_uses_raw_counts(raw) -> None:
    """Total missing % = raw null cells / all cells, not an average of rounded column values."""
    small = raw.head(3).copy()
    small["Discount"] = small["Discount"].astype(float)
    small.loc[small.index[0], "Discount"] = np.nan
    _, report = clean_dataset(small)
    card = build_quality_card(small, report)
    assert card.missing_cells == 1
    assert card.missing_pct == pytest.approx(1 / (3 * 26) * 100)


def test_copy_secrets_to_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Root string secrets are copied, existing variables and nested sections are left alone."""
    monkeypatch.delenv("PHASE6_TEST_NEW", raising=False)
    monkeypatch.setenv("PHASE6_TEST_EXISTING", "keep")
    secrets = {"PHASE6_TEST_NEW": "value", "PHASE6_TEST_EXISTING": "other", "section": {"a": "b"}, "n": 3}
    try:
        copied = copy_secrets_to_env(secrets)
        assert copied == ["PHASE6_TEST_NEW"]
        assert os.environ["PHASE6_TEST_NEW"] == "value"
        assert os.environ["PHASE6_TEST_EXISTING"] == "keep"
        assert "section" not in os.environ
    finally:
        os.environ.pop("PHASE6_TEST_NEW", None)
