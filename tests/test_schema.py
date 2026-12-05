"""Tests for src.data.schema: column summaries, verified counts and JSON round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.loader import EXPECTED_COLUMNS, load_dataset
from src.data.schema import DatasetSchema, build_schema, load_schema, save_schema


@pytest.fixture(scope="module")
def schema() -> DatasetSchema:
    """Build the schema from the real dataset once for this module."""
    return build_schema(load_dataset())


def test_has_26_described_columns(schema: DatasetSchema) -> None:
    """build_schema returns 26 columns, each with a non-empty description and role."""
    assert len(schema.columns) == 26 == schema.n_columns
    assert [c.name for c in schema.columns] == list(EXPECTED_COLUMNS)
    for col in schema.columns:
        assert col.description.strip(), col.name
        assert col.role in {"identifier", "datetime", "categorical", "numeric"}, col.name


def test_samples_and_ranges(schema: DatasetSchema) -> None:
    """Samples have at most 5 items; only numeric and datetime columns have min/max."""
    for col in schema.columns:
        assert 0 < len(col.samples) <= 5, col.name
        if col.role in ("numeric", "datetime"):
            assert col.min is not None and col.max is not None, col.name
        else:
            assert col.min is None and col.max is None, col.name


def test_verified_cardinalities(schema: DatasetSchema) -> None:
    """Country, Sub_Category and Product_Name have 18, 14 and 70 unique values."""
    unique = {c.name: c.n_unique for c in schema.columns}
    assert unique["Country"] == 18
    assert unique["Sub_Category"] == 14
    assert unique["Product_Name"] == 70


def test_save_load_round_trip(schema: DatasetSchema, tmp_path: Path) -> None:
    """save_schema followed by load_schema gives an equal schema."""
    path = save_schema(schema, tmp_path / "schema.json")
    assert load_schema(path) == schema


def test_samples_are_deterministic() -> None:
    """Building the schema twice gives identical samples."""
    df = load_dataset()
    first, second = build_schema(df), build_schema(df)
    assert [c.samples for c in first.columns] == [c.samples for c in second.columns]


def test_business_rules_mention_shipping_cost(schema: DatasetSchema) -> None:
    """business_rules is non-empty and mentions Shipping_Cost."""
    assert schema.business_rules
    assert any("Shipping_Cost" in rule for rule in schema.business_rules)
