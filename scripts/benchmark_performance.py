"""Benchmark query speed and CSV vs Parquet storage, then write docs/performance.md.

Run from the project root: python -m scripts.benchmark_performance
The Parquet copy is written to data/processed/ (git-ignored).
"""

from __future__ import annotations

import os
import platform
import statistics
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from scripts.perf_app import app_section, feature_timings, first_run_seconds, server_ready_seconds
from scripts.run_sample_queries import SAMPLE_QUERIES, run_query
from src.config import DATA_PROCESSED_DIR, DATASET_PATH, DOCS_DIR, LARGE_DATASET_ROWS, QUERY_TARGET_MS
from src.data.cleaning import clean_dataset
from src.data.loader import CATEGORICAL_COLUMNS, load_dataset

OUTPUT_PATH = DOCS_DIR / "performance.md"
PARQUET_PATH = DATA_PROCESSED_DIR / "ecommerce_sales.parquet"
WARM_RUNS = 100
LOAD_RUNS = 5
MB = 1024 * 1024


def machine_info() -> dict[str, str]:
    """Non-personal machine details.

    Returns:
        OS, architecture, Python, pandas and pyarrow versions and logical CPU count.
    """
    import pyarrow

    return {
        "OS": f"{platform.system()} {platform.release()}",
        "Architecture": platform.machine(),
        "Python": platform.python_version(),
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "Logical CPUs": str(os.cpu_count()),
    }


def time_ms(func: Callable[[], object]) -> float:
    """Time one call in milliseconds.

    Args:
        func: Zero-argument callable.

    Returns:
        Elapsed milliseconds.
    """
    start = time.perf_counter()
    func()
    return (time.perf_counter() - start) * 1000


def query_benchmark(df: pd.DataFrame) -> dict[str, float]:
    """Time Q3 once cold, then WARM_RUNS times warm.

    Args:
        df: Cleaned dataset.

    Returns:
        cold, min, median, p95 and max in ms.
    """
    q3 = next(q for q in SAMPLE_QUERIES if q.qid == "Q3")
    cold = time_ms(lambda: run_query(df, q3))
    warm = [time_ms(lambda: run_query(df, q3)) for _ in range(WARM_RUNS)]
    return {
        "cold": cold,
        "min": min(warm),
        "median": statistics.median(warm),
        "p95": float(np.percentile(warm, 95)),
        "max": max(warm),
    }


def memory_mb(df: pd.DataFrame) -> float:
    """Deep in-memory size of a DataFrame.

    Args:
        df: Any DataFrame.

    Returns:
        Size in MB.
    """
    return df.memory_usage(deep=True).sum() / MB


def storage_benchmark(raw: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compare CSV and Parquet file size, load time and in-memory size.

    Args:
        raw: Dataset as loaded from CSV (category dtypes).

    Returns:
        {"CSV": {...}, "Parquet": {...}} with file_mb, load_ms (median) and memory_mb.
    """
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(PARQUET_PATH, index=False)
    loaders = {"CSV": lambda: load_dataset(DATASET_PATH), "Parquet": lambda: pd.read_parquet(PARQUET_PATH)}
    paths = {"CSV": DATASET_PATH, "Parquet": PARQUET_PATH}
    out: dict[str, dict[str, float]] = {}
    for name, loader in loaders.items():
        loaded = loader()
        out[name] = {
            "file_mb": paths[name].stat().st_size / MB,
            "load_ms": statistics.median(time_ms(loader) for _ in range(LOAD_RUNS)),
            "memory_mb": memory_mb(loaded),
        }
    return out


def dtype_benchmark(raw: pd.DataFrame) -> dict[str, float]:
    """In-memory size with category dtypes versus plain str and object dtypes.

    Args:
        raw: Dataset as loaded (category dtypes).

    Returns:
        MB for "category", "str" and "object" versions of the 12 categorical columns.
    """
    as_str = raw.astype({name: "str" for name in CATEGORICAL_COLUMNS})
    as_object = raw.astype({name: object for name in CATEGORICAL_COLUMNS})
    return {"category": memory_mb(raw), "str": memory_mb(as_str), "object": memory_mb(as_object)}


def trade_offs(storage: dict[str, dict[str, float]], dtypes: dict[str, float], rows: int) -> str:
    """Write the trade-offs paragraph from the measured numbers.

    Args:
        storage: Output of storage_benchmark.
        dtypes: Output of dtype_benchmark.
        rows: Dataset rows.

    Returns:
        One Markdown paragraph.
    """
    csv, pq = storage["CSV"], storage["Parquet"]
    size_ratio = csv["file_mb"] / pq["file_mb"]
    load_ratio = csv["load_ms"] / pq["load_ms"]
    saving = (1 - dtypes["category"] / dtypes["str"]) * 100
    faster = "faster" if load_ratio >= 1 else "slower"
    return (
        f"Parquet stores the same {rows:,} rows in {pq['file_mb']:.2f} MB instead of {csv['file_mb']:.2f} MB "
        f"({size_ratio:.1f}x smaller) and loads in {pq['load_ms']:.1f} ms instead of {csv['load_ms']:.1f} ms "
        f"({max(load_ratio, 1 / load_ratio):.1f}x {faster}), because it is columnar, compressed and keeps the dtypes, "
        f"so no date parsing or category conversion is needed. Category dtypes cut the in-memory size from "
        f"{dtypes['str']:.2f} MB (plain str) to {dtypes['category']:.2f} MB ({saving:.0f}% less), since each of the "
        f"12 low-cardinality text columns stores small integer codes plus one copy of each label. "
        f"At {rows:,} rows the absolute gains are only {csv['load_ms'] - pq['load_ms']:.0f} ms per load, "
        f"{csv['file_mb'] - pq['file_mb']:.2f} MB on disk and {dtypes['str'] - dtypes['category']:.2f} MB in memory, "
        f"so the CSV stays the "
        f"source file: it is human-readable, diff-friendly in Git, the format the assignment supplies, and the "
        f"loader validates its header on every load. Parquet and chunked CSV reading (above "
        f"{LARGE_DATASET_ROWS:,} rows) are the documented path if the data grows."
    )


def build_document(info: dict[str, str], query: dict[str, float], storage: dict, dtypes: dict, rows: int) -> str:
    """Assemble docs/performance.md.

    Args:
        info: machine_info() output.
        query: query_benchmark() output.
        storage: storage_benchmark() output.
        dtypes: dtype_benchmark() output.
        rows: Dataset rows.

    Returns:
        Markdown text.
    """
    verdict = "PASS" if query["p95"] < QUERY_TARGET_MS else "FAIL"
    lines = [
        "# Performance benchmark (A4)",
        "",
        "Generated by `python -m scripts.benchmark_performance`. Do not edit by hand; numbers vary between runs.",
        "",
        "## Machine",
        "",
        "| Item | Value |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in info.items()],
        "",
        "## Filtered aggregation (Q3) on the full cleaned dataset",
        "",
        f"Query: Europe only, Discount 0.3-0.5, Order_ID count, Profit sum and Profit_Margin_% mean by Category "
        f"on {rows:,} rows. One cold first call, then {WARM_RUNS} warm runs (timed with `time.perf_counter`).",
        "",
        "| Measure | ms |",
        "|---|---:|",
        f"| Cold first call | {query['cold']:.2f} |",
        f"| Warm min | {query['min']:.2f} |",
        f"| Warm median | {query['median']:.2f} |",
        f"| Warm p95 | {query['p95']:.2f} |",
        f"| Warm max | {query['max']:.2f} |",
        "",
        f"Target: under {QUERY_TARGET_MS:.0f} ms (judged on warm p95). Result: **{verdict}**.",
        "",
        "## Storage: CSV vs Parquet",
        "",
        f"Load time is the median of {LOAD_RUNS} runs. CSV load uses `load_dataset()` (header check, explicit dtypes, "
        "date parsing, category conversion); Parquet uses `pd.read_parquet()` (dtypes stored in the file).",
        "",
        "| Format | File size (MB) | Load time (ms) | In-memory size (MB) |",
        "|---|---:|---:|---:|",
        *[f"| {n} | {s['file_mb']:.2f} | {s['load_ms']:.2f} | {s['memory_mb']:.2f} |" for n, s in storage.items()],
        "",
        "## In-memory size by dtype of the 12 categorical columns",
        "",
        "| dtype of text columns | In-memory size (MB) |",
        "|---|---:|",
        *[f"| {n} | {mb:.2f} |" for n, mb in dtypes.items()],
        "",
        "## Trade-offs",
        "",
        trade_offs(storage, dtypes, rows),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Run all benchmarks, print the headline numbers and write docs/performance.md.

    Returns:
        None.
    """
    raw = load_dataset()
    df, _ = clean_dataset(raw)
    info = machine_info()
    query = query_benchmark(df)
    storage = storage_benchmark(raw)
    dtypes = dtype_benchmark(raw)
    features, ready_s, first_run_s = feature_timings(df), server_ready_seconds(), first_run_seconds()
    document = build_document(info, query, storage, dtypes, len(df)).rstrip("\n") + "\n" + app_section(
        features, ready_s, first_run_s)
    OUTPUT_PATH.write_text(document, encoding="utf-8")
    print("Q3 filtered aggregation (ms): " + ", ".join(f"{k}={v:.2f}" for k, v in query.items()))
    for name, s in storage.items():
        print(f"{name}: file {s['file_mb']:.2f} MB, load {s['load_ms']:.2f} ms, memory {s['memory_mb']:.2f} MB")
    print("Memory by dtype (MB): " + ", ".join(f"{k}={v:.2f}" for k, v in dtypes.items()))
    print(f"Cold start: server ready {ready_s:.2f} s, first full run {first_run_s:.2f} s")
    print("D5/D6 without LLM (ms): " + ", ".join(f"{k}={v:.1f}" for k, v in features.items()))
    print(f"Performance report written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
