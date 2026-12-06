"""Central configuration: project paths and LLM settings read from the environment.

Settings come only from environment variables (loaded from `.env` locally, or from
Streamlit Secrets when deployed). The API key is never printed or logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
DATASET_PATH: Path = DATA_RAW_DIR / "ecommerce_sales_dataset.csv"
SCHEMA_PATH: Path = PROJECT_ROOT / "data" / "schema.json"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Approved revenue policy: "realised" KPIs count only these order statuses.
REALISED_STATUSES: tuple[str, ...] = ("Delivered", "Processing")

# Data quality and cleaning thresholds.
FORMULA_TOLERANCE: float = 0.02  # absolute tolerance when re-checking Revenue / Profit / margin
IQR_MULTIPLIER: float = 1.5  # Tukey fence: outside [Q1 - k*IQR, Q3 + k*IQR] is an outlier

# Large-file loading (A4.2): above this many data rows the CSV is read in chunks.
LARGE_DATASET_ROWS: int = 1_000_000
CSV_CHUNK_SIZE: int = 200_000

# Performance target for one filtered aggregation on the full dataset (A4).
QUERY_TARGET_MS: float = 500.0

# Real environment variables take precedence over values in .env.
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_PROVIDER = "ollama"
DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5-coder:3b"
DEFAULT_API_KEY = "ollama"
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_CONTEXT_TOKENS = 8192
CONTEXT_WARNING_RATIO = 0.85  # warn when a prompt uses more than this share of the context window

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_REASONING_EFFORT = "low"
GROQ_MIN_MAX_TOKENS = 2000  # reasoning tokens count against max_tokens; keep room for the visible reply


@dataclass(frozen=True)
class LLMSettings:
    """Connection settings for an OpenAI-compatible LLM endpoint.

    The api_key field is excluded from repr so it never appears in logs or tracebacks.
    reasoning_effort and min_max_tokens are optional and only used for reasoning models:
    when set, the client sends extra_body={"reasoning_effort": ...} and raises every
    max_tokens request to at least min_max_tokens.
    """

    provider: str
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout_seconds: float
    reasoning_effort: str | None = None
    min_max_tokens: int | None = None


def _env(name: str, default: str) -> str:
    """Read an environment variable, treating unset or blank values as missing.

    Args:
        name: Environment variable name.
        default: Value returned when the variable is unset or blank.

    Returns:
        The stripped variable value, or the default.
    """
    value = os.getenv(name, "").strip()
    return value or default


def _parse_timeout(raw: str) -> float:
    """Convert a timeout string to a positive number of seconds.

    Args:
        raw: Timeout as text, e.g. "120".

    Returns:
        The parsed timeout, or the default when the text is not a positive number.
    """
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS


def _parse_optional_int(raw: str) -> int | None:
    """Convert text to a positive integer, or None when blank or invalid.

    Args:
        raw: Integer as text, e.g. "2000"; may be empty.

    Returns:
        The parsed positive integer, or None.
    """
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def get_llm_settings() -> LLMSettings:
    """Build LLM settings from environment variables with safe Ollama defaults.

    Reads LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY and LLM_TIMEOUT_SECONDS, plus the
    optional LLM_REASONING_EFFORT and LLM_MIN_MAX_TOKENS (both unset by default).

    Returns:
        An immutable LLMSettings instance.
    """
    return LLMSettings(
        provider=_env("LLM_PROVIDER", DEFAULT_PROVIDER).lower(),
        base_url=_env("LLM_BASE_URL", DEFAULT_BASE_URL),
        model=_env("LLM_MODEL", DEFAULT_MODEL),
        api_key=_env("LLM_API_KEY", DEFAULT_API_KEY),
        timeout_seconds=_parse_timeout(_env("LLM_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))),
        reasoning_effort=_env("LLM_REASONING_EFFORT", "") or None,
        min_max_tokens=_parse_optional_int(_env("LLM_MIN_MAX_TOKENS", "")),
    )


def get_context_tokens() -> int:
    """Read the model context window size used for prompt-size warnings.

    Reads LLM_CONTEXT_TOKENS (default 8192). Invalid or non-positive values fall back to the default.

    Returns:
        The context window size in tokens.
    """
    try:
        value = int(_env("LLM_CONTEXT_TOKENS", str(DEFAULT_CONTEXT_TOKENS)))
    except ValueError:
        return DEFAULT_CONTEXT_TOKENS
    return value if value > 0 else DEFAULT_CONTEXT_TOKENS


def get_groq_settings() -> LLMSettings | None:
    """Build Groq settings from GROQ_API_KEY and GROQ_MODEL, if a key is configured.

    Used by scripts that compare providers side by side; the app itself uses get_llm_settings().
    Groq's reasoning models get reasoning_effort "low" (override with GROQ_REASONING_EFFORT) and a
    floor of 2000 max tokens.

    Returns:
        LLMSettings for Groq's OpenAI-compatible endpoint, or None when GROQ_API_KEY is unset or blank.
    """
    api_key = _env("GROQ_API_KEY", "")
    if not api_key:
        return None
    return LLMSettings(
        provider="groq",
        base_url=GROQ_BASE_URL,
        model=_env("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        api_key=api_key,
        timeout_seconds=_parse_timeout(_env("LLM_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))),
        reasoning_effort=_env("GROQ_REASONING_EFFORT", DEFAULT_GROQ_REASONING_EFFORT),
        min_max_tokens=GROQ_MIN_MAX_TOKENS,
    )
