"""Tests for src.viz.geo: country name to ISO-3 mapping."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.loader import load_dataset
from src.viz.geo import COUNTRY_TO_ISO3, to_iso3


def test_all_dataset_countries_map() -> None:
    """All 18 countries in the dataset have an ISO-3 code."""
    countries = pd.Series(load_dataset()["Country"].unique())
    codes = to_iso3(countries)
    assert len(countries) == 18
    assert codes.str.len().eq(3).all()
    assert len(COUNTRY_TO_ISO3) == 18


def test_known_codes() -> None:
    """Spot-check the non-obvious codes (UK, UAE, South Korea)."""
    assert to_iso3(pd.Series(["UK", "UAE", "South Korea"])).tolist() == ["GBR", "ARE", "KOR"]


def test_unknown_country_raises() -> None:
    """An unmapped country raises ValueError naming it."""
    with pytest.raises(ValueError, match="Atlantis"):
        to_iso3(pd.Series(["USA", "Atlantis"]))
