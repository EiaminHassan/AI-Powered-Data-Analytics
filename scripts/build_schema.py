"""Build data/schema.json from the raw dataset.

Run from the project root: python -m scripts.build_schema
"""

from __future__ import annotations

from src.data.loader import load_dataset
from src.data.schema import build_schema, save_schema


def main() -> None:
    """Load the dataset, build its schema and save it to config.SCHEMA_PATH.

    Returns:
        None.
    """
    schema = build_schema(load_dataset())
    path = save_schema(schema)
    print(f"Schema written to {path} ({schema.n_columns} columns, {schema.n_rows} rows)")


if __name__ == "__main__":
    main()
