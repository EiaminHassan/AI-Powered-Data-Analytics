"""Run the 10-question benchmark end to end and score every answer automatically (live LLM calls).

Run from the project root:
    python -m scripts.run_benchmark [--provider ollama|groq|all]

"all" (default) runs Ollama and, when a Groq key is set (GROQ_API_KEY, or LLM_API_KEY with
LLM_PROVIDER=groq), Groq. Question 10 is a follow-up:
10a runs first and is added to a fresh ConversationMemory, then 10b runs with that memory.
Writes benchmarks/results_<provider>.json and rebuilds benchmarks/results.md from every
results_*.json present. Answers are never hardcoded or cached.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.ask import load_inputs, make_client
from scripts.benchmark_scoring import load_questions, score_accuracy, score_completeness, score_format
from src.config import PROJECT_ROOT, get_groq_settings
from src.data.schema import DatasetSchema
from src.llm.formatting import dataframe_to_markdown
from src.llm.memory import ConversationMemory, turn_from_result
from src.llm.pipeline import PipelineResult, run_question

BENCH_DIR = PROJECT_ROOT / "benchmarks"
RESULTS_MD = BENCH_DIR / "results.md"
BASELINE_DIR = BENCH_DIR / "history" / "v3"  # v3 = Phase 7 fixes (v1, v2 kept in history/)
RATE_LIMIT_WAIT_S = 60
PREVIEW_ROWS = 50  # result rows stored per question in results_<provider>.json


def _ask(question: str, df: pd.DataFrame, schema: DatasetSchema, client: Any,
         memory: ConversationMemory | None = None) -> PipelineResult:
    """Run one question; after a rate-limit error wait RATE_LIMIT_WAIT_S and rerun once.

    Args:
        question: Question text.
        df: Prepared DataFrame.
        schema: Dataset schema.
        client: LLM client.
        memory: Optional conversation memory.

    Returns:
        The pipeline result of the final run.
    """
    out = run_question(question, df, schema, client, history=memory)
    if out.error and "rate limit" in out.error:
        print(f"  rate limited; waiting {RATE_LIMIT_WAIT_S} s and rerunning once")
        time.sleep(RATE_LIMIT_WAIT_S)
        out = run_question(question, df, schema, client, history=memory)
    return out


def score_item(item: dict[str, Any], out: PipelineResult) -> dict[str, Any]:
    """Score one pipeline result and collect what the report needs.

    Args:
        item: Benchmark item.
        out: Pipeline result.

    Returns:
        Record for results_<provider>.json.
    """
    return {
        "id": item["id"], "question": item["question"], "expected": item["expected"],
        "accuracy": score_accuracy(item["expected"], out.result),
        "completeness": score_completeness(item, out.answer_markdown),
        "format": score_format(out.answer_markdown),
        "seconds": round(out.timings.get("total", 0.0), 2), "attempts": out.attempts,
        "retried": out.retried, "error": out.error, "code": out.code,
        "result_preview": dataframe_to_markdown(out.result, max_rows=PREVIEW_ROWS) if out.result is not None else None,
        "answer": out.answer_markdown, "check_status": out.check_status, "check_issues": out.check_issues,
        "llm_calls": out.llm_calls,
    }


def run_provider(provider: str, df: pd.DataFrame, schema: DatasetSchema) -> dict[str, Any]:
    """Run all questions for one provider.

    Args:
        provider: "ollama" or "groq".
        df: Prepared DataFrame.
        schema: Dataset schema.

    Returns:
        {"provider", "model", "items", "totals"}.
    """
    client = make_client(provider)
    records = []
    for item in load_questions():
        memory = None
        setup = None
        if "setup_question" in item:
            memory = ConversationMemory()
            first = _ask(item["setup_question"], df, schema, client)
            setup = {"question": item["setup_question"], "accuracy": score_accuracy(item["setup_expected"], first.result),
                     "seconds": round(first.timings.get("total", 0.0), 2), "error": first.error}
            turn = turn_from_result(first)
            if turn is not None:
                memory.add(turn)
        record = score_item(item, _ask(item["question"], df, schema, client, memory))
        if setup is not None:
            record["setup"] = setup
        records.append(record)
        print(f"[{provider}] {item['id']}. acc={record['accuracy']} comp={record['completeness']} "
              f"fmt={record['format']} {record['seconds']:.1f}s retried={record['retried']} "
              f"check={record['check_status']} error={record['error']}")
    seconds = [r["seconds"] for r in records]
    totals = {"accuracy": sum(r["accuracy"] for r in records), "completeness": sum(r["completeness"] for r in records),
              "format": sum(r["format"] for r in records), "n": len(records),
              "median_seconds": round(statistics.median(seconds), 2) if seconds else 0.0}
    return {"provider": provider, "model": client.model, "items": records, "totals": totals}


def provider_section(run: dict[str, Any]) -> list[str]:
    """Markdown section (table + totals) for one provider run.

    Args:
        run: Output of run_provider (or the saved JSON).

    Returns:
        Markdown lines.
    """
    t = run["totals"]
    lines = [f"## {run['provider']} / {run['model']}", "",
             "| # | Question | Accuracy | Completeness | Format | Seconds | Retried | Error |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in run["items"]:
        error = (r["error"] or "").replace("|", "\\|")[:80]
        lines.append(f"| {r['id']} | {r['question']} | {r['accuracy']} | {r['completeness']} | {r['format']} | "
                     f"{r['seconds']:.1f} | {'yes' if r['retried'] else 'no'} | {error} |")
    lines += ["", f"Totals: accuracy **{t['accuracy']}/{t['n']}**, completeness **{t['completeness']}/{2 * t['n']}**, "
              f"format **{t['format']}/{2 * t['n']}**, median **{t['median_seconds']:.1f} s** per question.", ""]
    return lines


def comparison_section(runs: list[dict[str, Any]], baseline_dir: Path = BASELINE_DIR) -> list[str]:
    """Markdown "v3 -> v4" table comparing each provider's totals with the saved v3 baseline.

    Args:
        runs: Current provider runs (saved JSON).
        baseline_dir: Folder holding the baseline results_<provider>.json files.

    Returns:
        Markdown lines (empty when no provider has a baseline).
    """
    lines = ["## v3 -> v4 comparison", "",
             "v3 = Phase 7 fixes, FACTS + narrative check (`benchmarks/history/v3/`; v1, v2 in `history/`); "
             "v4 = Phase 9 hardening (bare-label re-ask, rate-limit retry, 4-call budget).", "",
             "| Provider | Accuracy v3 -> v4 | Completeness v3 -> v4 | Format v3 -> v4 | Median s v3 -> v4 |",
             "| --- | --- | --- | --- | --- |"]
    rows = 0
    for run in runs:
        path = baseline_dir / f"results_{run['provider']}.json"
        if not path.exists():
            continue
        baseline = json.loads(path.read_text(encoding="utf-8"))
        if baseline == run:  # this provider was not re-run: say so instead of comparing v3 with itself
            lines.append(f"| {run['provider']} / {run['model']} | not re-run (results below are still v3) | - | - | - |")
            rows += 1
            continue
        old, new = baseline["totals"], run["totals"]
        n = new["n"]
        lines.append(f"| {run['provider']} / {run['model']} | {old['accuracy']}/{n} -> {new['accuracy']}/{n} | "
                     f"{old['completeness']}/{2 * n} -> {new['completeness']}/{2 * n} | "
                     f"{old['format']}/{2 * n} -> {new['format']}/{2 * n} | "
                     f"{old['median_seconds']:.1f} -> {new['median_seconds']:.1f} |")
        rows += 1
    return [*lines, ""] if rows else []


def write_report() -> Path:
    """Rebuild benchmarks/results.md from every results_<provider>.json present.

    Returns:
        The report path.
    """
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(BENCH_DIR.glob("results_*.json"))]
    lines = ["# Benchmark results (10 questions, end-to-end pipeline)", "",
             "Generated by `python -m scripts.run_benchmark`. Expected values: `benchmarks/questions.json`.",
             "Accuracy 0/1: the expected number (0.5% tolerance) is in the result table, and for label questions the",
             "label is in the same row. Completeness 0-2: the answer states the number (2 dp or nearest whole), and names",
             "the entity or measure. Format 0-2: bold first sentence and >= 2 bullets; 60-250 words, no code block.",
             "Q10 is a follow-up asked with memory of Q10a (\"Which region has the highest total profit?\").",
             "Seconds = total pipeline time; a rate-limited question is rerun once after a 60 s wait (not counted).", ""]
    lines += comparison_section(runs)
    for run in runs:
        lines += provider_section(run)
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")
    return RESULTS_MD


def main() -> None:
    """Parse arguments, run the chosen providers, write the JSON results and the Markdown report.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description="Run the 10-question benchmark.")
    parser.add_argument("--provider", choices=("ollama", "groq", "all"), default="all")
    args = parser.parse_args()
    providers = ["ollama", "groq"] if args.provider == "all" else [args.provider]
    if "groq" in providers and get_groq_settings() is None:
        print("Skipping groq: set GROQ_API_KEY, or LLM_PROVIDER=groq with LLM_API_KEY.")
        providers.remove("groq")
    df, schema = load_inputs()
    for provider in providers:
        run = run_provider(provider, df, schema)
        path = BENCH_DIR / f"results_{provider}.json"
        path.write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
        t = run["totals"]
        print(f"[{provider}] accuracy {t['accuracy']}/{t['n']}, completeness {t['completeness']}/{2 * t['n']}, "
              f"format {t['format']}/{2 * t['n']}, median {t['median_seconds']:.1f} s -> {path.relative_to(PROJECT_ROOT)}")
    print(f"Report written to {write_report().relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
