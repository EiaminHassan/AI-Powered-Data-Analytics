"""Ask one question end to end from the command line (live LLM call).

Run from the project root:
    python -m scripts.ask "Which region has the highest total profit?" [--provider ollama|groq]
        [--region Europe] [--year 2024] [--all-statuses] [--export docs/samples]

The question always runs on the same filtered frame as the app's AI Assistant (sidebar apply_filters +
describe_filters). The default is the app's default: all years and regions, realised orders only
(Delivered + Processing); --all-statuses includes cancelled and returned orders.
--export saves sample_answer.pdf/.docx and sample_chart.png/.svg for the answer into the given folder.

Also provides the shared helpers load_inputs() and make_client() used by the other LLM scripts.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.config import (
    DEFAULT_API_KEY, DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_TIMEOUT_SECONDS, SCHEMA_PATH, LLMSettings,
    get_groq_settings, get_llm_settings,
)
from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.data.schema import DatasetSchema, build_schema, load_schema
from src.llm.formatting import dataframe_to_markdown
from src.llm.llm_client import LLMClient
from src.llm.pipeline import DataScope, PipelineResult, prepare_dataframe_for_llm, run_question

PROVIDERS = ("ollama", "groq")


def settings_for(provider: str) -> LLMSettings | None:
    """Pick LLM settings for a provider name.

    Args:
        provider: "ollama" or "groq".

    Returns:
        Settings from the LLM_* variables when they name this provider; otherwise the Ollama
        defaults or the GROQ_* settings. None when Groq is requested but no key is configured.
    """
    configured = get_llm_settings()
    if configured.provider == provider:
        return configured
    if provider == "groq":
        return get_groq_settings()
    return LLMSettings("ollama", DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_API_KEY, DEFAULT_TIMEOUT_SECONDS)


def make_client(provider: str | None) -> LLMClient:
    """Build an LLMClient for the provider (None = whatever LLM_PROVIDER configures).

    Args:
        provider: "ollama", "groq" or None.

    Returns:
        A ready LLMClient.
    """
    settings = get_llm_settings() if provider is None else settings_for(provider)
    if settings is None:
        sys.exit("Groq is not configured: set GROQ_API_KEY (and optionally GROQ_MODEL) in .env.")
    return LLMClient(settings)


def load_inputs() -> tuple[pd.DataFrame, DatasetSchema]:
    """Load and clean the dataset and load (or build) the schema.

    Returns:
        (DataFrame prepared for the LLM, DatasetSchema).
    """
    raw = load_dataset()
    schema = load_schema() if SCHEMA_PATH.exists() else build_schema(raw)
    clean, _ = clean_dataset(raw)
    return prepare_dataframe_for_llm(clean), schema


def print_result(out: PipelineResult) -> None:
    """Print every part of a PipelineResult in a readable layout.

    Args:
        out: The pipeline result.
    """
    print(f"Provider/model: {out.provider} / {out.model}")
    print(f"Question: {out.question}")
    print(f"Columns used: {out.columns_used}")
    print(f"Attempts: {out.attempts} | retried: {'yes' if out.retried else 'no'}")
    print(f"Explanation: {out.explanation}")
    print("\n--- Code ---\n" + (out.code or "(none)"))
    if out.result is not None:
        print("\n--- Result ---\n" + dataframe_to_markdown(out.result))
    if out.answer_markdown:
        print("\n--- Answer ---\n" + out.answer_markdown)
    if out.chart_spec is not None:
        print(f"\nChart: {out.chart_spec.kind} | {out.chart_spec.reason}")
        print(f"Caption ({out.caption_source}): {out.caption}")
    if out.filters_text:
        print(f"Filters: {out.filters_text} ({out.n_rows_in_scope:,} orders)")
    if out.check_status:
        print(f"Narrative check: {out.check_status}"
              + (f" (first answer had unsupported: {', '.join(out.check_issues)})" if out.check_issues else ""))
    if out.llm_calls:
        from src.llm.answer_step import calls_summary

        print(f"LLM calls: {calls_summary(out.llm_calls)}")
    if out.error:
        print(f"\nERROR: {out.error}")
    print("\nTimings (s): " + ", ".join(f"{k}={v:.2f}" for k, v in out.timings.items()))


def export_samples(out: PipelineResult, settings: LLMSettings, folder: str) -> list[Path]:
    """Save a sample PDF, DOCX and chart PNG/SVG of one answer (same builders as the app's buttons).

    Args:
        out: A successful pipeline result.
        settings: LLM settings (provider/model for the method note).
        folder: Output folder (created when missing).

    Returns:
        The paths written.
    """
    from src.export.docx_report import build_docx
    from src.export.pdf_report import build_pdf
    from src.export.report_content import build_report_content, filters_summary
    from src.llm.memory import turn_from_result
    from src.viz.chart_text import chart_title
    from src.viz.static_charts import render_static, to_png_bytes, to_svg_bytes

    turn = turn_from_result(out)
    raw = load_dataset()
    content = build_report_content([turn], None, raw, filters_summary([turn], len(raw)), settings)
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    files = {"sample_answer.pdf": build_pdf(content), "sample_answer.docx": build_docx(content)}
    for name, encode in (("sample_chart.png", to_png_bytes), ("sample_chart.svg", to_svg_bytes)):
        files[name] = encode(render_static(turn.result, turn.chart_spec, chart_title(turn.chart_spec), turn.caption))
    for name, data in files.items():
        (target / name).write_bytes(data)
    return [target / name for name in files]


def main() -> None:
    """Parse arguments, run the pipeline once and print the outcome.

    Exits with status 1 when the pipeline reports an error, 0 on success.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description="Ask the data a question in plain English.")
    parser.add_argument("question")
    parser.add_argument("--provider", choices=PROVIDERS, default=None)
    parser.add_argument("--region", action="append", default=[], help="Region filter (repeatable).")
    parser.add_argument("--year", action="append", type=int, default=[], help="Year filter (repeatable).")
    parser.add_argument("--all-statuses", action="store_true", help="Include cancelled & returned orders.")
    parser.add_argument("--export", default=None, help="Folder for sample PDF/DOCX/PNG/SVG of the answer.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)  # fpdf2 font subsetting is very chatty at INFO
    df, schema = load_inputs()
    client = make_client(args.provider)
    from src.ui.filters import FilterState, apply_filters, describe_filters  # needs streamlit only at import

    state = FilterState(years=args.year, regions=args.region, include_all_statuses=args.all_statuses)
    df = apply_filters(df, state)
    scope = DataScope(describe_filters(state), not args.all_statuses, len(df))
    out = run_question(args.question, df, schema, client, scope=scope)
    print_result(out)
    if args.export and not out.error:
        for path in export_samples(out, client.settings, args.export):
            print(f"Saved {path}")
    sys.exit(1 if out.error else 0)


if __name__ == "__main__":
    main()
