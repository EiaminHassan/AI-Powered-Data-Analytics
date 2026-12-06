"""Ask one question end to end from the command line (live LLM call).

Run from the project root:
    python -m scripts.ask "Which region has the highest total profit?" [--provider ollama|groq]

Also provides the shared helpers load_inputs() and make_client() used by the other LLM scripts.
"""

from __future__ import annotations

import argparse
import logging
import sys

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
from src.llm.pipeline import PipelineResult, prepare_dataframe_for_llm, run_question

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
    if out.error:
        print(f"\nERROR: {out.error}")
    print("\nTimings (s): " + ", ".join(f"{k}={v:.2f}" for k, v in out.timings.items()))


def main() -> None:
    """Parse arguments, run the pipeline once and print the outcome.

    Exits with status 1 when the pipeline reports an error, 0 on success.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description="Ask the data a question in plain English.")
    parser.add_argument("question")
    parser.add_argument("--provider", choices=PROVIDERS, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    df, schema = load_inputs()
    out = run_question(args.question, df, schema, make_client(args.provider))
    print_result(out)
    sys.exit(1 if out.error else 0)


if __name__ == "__main__":
    main()
