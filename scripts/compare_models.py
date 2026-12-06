"""Compare providers end to end on 5 questions with known answers (live LLM calls).

Run from the project root: python -m scripts.compare_models
Ollama always runs; Groq runs only when GROQ_API_KEY is set. Writes docs/model_comparison.md.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

import pandas as pd

from scripts.ask import load_inputs, make_client
from src.config import DOCS_DIR, PROJECT_ROOT, get_groq_settings
from src.data.schema import DatasetSchema
from src.llm.formatting import format_value
from src.llm.pipeline import PipelineResult, run_question

OUTPUT_PATH = DOCS_DIR / "model_comparison.md"
TOLERANCE = 0.005  # 0.5% relative
RATE_LIMIT_WAIT_S = 60  # free tiers limit tokens per minute; wait once, then rerun the question


@dataclass(frozen=True)
class Check:
    """A question and its expected answer: a number, a label, or a label with its number."""

    question: str
    number: float | None
    label: str | None
    expected_text: str


CHECKS: tuple[Check, ...] = (
    Check("What is the total revenue across all orders?", 5_284_387.70, None, "5,284,387.70"),
    Check("Which region has the highest total profit?", 384_522.85, "Middle East", "Middle East (384,522.85)"),
    Check("How many orders were returned?", 1_857, None, "1,857"),
    Check("What is the average shipping cost for Overnight shipping?", 75.07, None, "75.07"),
    Check("Which product category had the highest revenue in 2023, across all orders?", 1_472_612.25,
          "Electronics", "Electronics (1,472,612.25)"),
)


def _number_matches(value: object, expected: float) -> bool:
    """True when value is numeric and within TOLERANCE of expected.

    Args:
        value: A table cell.
        expected: Expected number.

    Returns:
        Whether the cell matches.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) and not pd.api.types.is_number(value):
        return False
    return abs(float(value) - expected) <= TOLERANCE * abs(expected)


def _row_has_label(row: tuple, label: str) -> bool:
    """True when any cell of the row equals the label (case-insensitive).

    Args:
        row: Row values.
        label: Expected label.

    Returns:
        Whether the label is in the row.
    """
    return any(isinstance(v, str) and v.strip().lower() == label.lower() for v in row)


def is_correct(check: Check, table: pd.DataFrame | None) -> bool:
    """Decide whether a result table contains the expected answer.

    A number-only check passes when any cell matches. A label check passes when one row holds
    both the label and the expected number, or when the whole result is a single row holding the label.

    Args:
        check: The expected answer.
        table: The pipeline's result table.

    Returns:
        True when the expected answer is present.
    """
    if table is None or table.empty:
        return False
    rows = list(table.itertuples(index=False))
    if check.label is None:
        return any(_number_matches(v, check.number) for row in rows for v in row)
    if len(rows) == 1 and _row_has_label(rows[0], check.label):
        return True
    return any(_row_has_label(row, check.label) and any(_number_matches(v, check.number) for v in row)
               for row in rows)


def _first_row(out: PipelineResult) -> str:
    """Summarise the first result row for the report.

    Args:
        out: Pipeline result.

    Returns:
        Short text such as "Middle East, 384,522.85", plus any later-phase error.
    """
    if out.result is None or out.result.empty:
        return f"error: {out.error}" if out.error else "(no result)"
    text = ", ".join(format_value(v) for v in out.result.iloc[0].tolist())
    text = text if len(out.result) == 1 else f"{text} (+{len(out.result) - 1} rows)"
    return f"{text}; answer error: {out.error}" if out.error else text


def run_provider(provider: str, df: pd.DataFrame, schema: DatasetSchema) -> tuple[str, list[str]]:
    """Run all checks for one provider and build its Markdown section.

    Args:
        provider: "ollama" or "groq".
        df: Prepared DataFrame.
        schema: Dataset schema.

    Returns:
        (summary line, Markdown lines for the section).
    """
    client = make_client(provider)
    lines = [f"## {provider} / {client.model}", "",
             "| # | Question | Expected | First result row | Seconds | Retried | Correct |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    seconds, correct = [], 0
    for i, check in enumerate(CHECKS, start=1):
        out = run_question(check.question, df, schema, client)
        if out.error and "rate limit" in out.error:
            print(f"[{provider}] {i}. rate limited; waiting {RATE_LIMIT_WAIT_S} s and rerunning once")
            time.sleep(RATE_LIMIT_WAIT_S)
            out = run_question(check.question, df, schema, client)
        ok = out.error is None and is_correct(check, out.result)
        correct += ok
        total = out.timings.get("total", 0.0)
        seconds.append(total)
        got = _first_row(out).replace("|", "\\|")
        lines.append(f"| {i} | {check.question} | {check.expected_text} | {got} | {total:.1f} | "
                     f"{'yes' if out.retried else 'no'} | {'yes' if ok else 'no'} |")
        print(f"[{provider}] {i}. {'PASS' if ok else 'FAIL'} {total:.1f}s retried={out.retried} -> {got}")
        if out.error and out.error.startswith("Cannot reach"):
            print(f"[{provider}] stopping: {out.error}")
            break
    median = statistics.median(seconds) if seconds else 0.0
    summary = f"| {provider} | {client.model} | {correct} / {len(CHECKS)} | {median:.1f} |"
    lines += ["", f"Correct: **{correct} / {len(CHECKS)}**, median **{median:.1f} s** per question.", ""]
    return summary, lines


def main() -> None:
    """Run every available provider and write docs/model_comparison.md.

    Returns:
        None.
    """
    df, schema = load_inputs()
    providers = ["ollama"] + (["groq"] if get_groq_settings() is not None else [])
    summaries, sections = [], []
    for provider in providers:
        summary, section = run_provider(provider, df, schema)
        summaries.append(summary)
        sections += section
    lines = [
        "# Model comparison (end-to-end pipeline)",
        "",
        "Generated by `python -m scripts.compare_models`. Each question runs all three phases (code, sandbox,",
        "answer). Correct = no error in any phase and the result table contains the expected value (numbers within 0.5%; labels must",
        "appear in the same row as the expected number, or be the single-row answer). Seconds = total pipeline time",
        f"of the final run; a rate-limited question is rerun once after a {RATE_LIMIT_WAIT_S} s wait (wait not counted).",
        "",
        "| Provider | Model | Correct | Median seconds |",
        "| --- | --- | --- | --- |",
        *summaries,
        "",
        *sections,
    ]
    OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
