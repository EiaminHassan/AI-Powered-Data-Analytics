"""Tests for src.config: paths and environment-driven LLM settings."""

from __future__ import annotations

import pytest

from src import config

LLM_VARS = (
    "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT_SECONDS",
    "LLM_REASONING_EFFORT", "LLM_MIN_MAX_TOKENS",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remove all LLM_* variables (including any loaded from .env)."""
    for name in LLM_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_project_root_exists() -> None:
    """PROJECT_ROOT is a directory that contains src/config.py."""
    assert config.PROJECT_ROOT.is_dir()
    assert (config.PROJECT_ROOT / "src" / "config.py").is_file()


def test_dataset_path() -> None:
    """DATASET_PATH points to data/raw/ecommerce_sales_dataset.csv under the project root."""
    expected = config.PROJECT_ROOT / "data" / "raw" / "ecommerce_sales_dataset.csv"
    assert config.DATASET_PATH == expected
    assert config.DATASET_PATH.relative_to(config.PROJECT_ROOT).as_posix() == (
        "data/raw/ecommerce_sales_dataset.csv"
    )


def test_schema_and_dir_paths() -> None:
    """SCHEMA_PATH and the raw/processed data directories resolve under the project root."""
    assert config.SCHEMA_PATH == config.PROJECT_ROOT / "data" / "schema.json"
    assert config.DATA_RAW_DIR == config.PROJECT_ROOT / "data" / "raw"
    assert config.DATA_PROCESSED_DIR == config.PROJECT_ROOT / "data" / "processed"


def test_defaults_when_env_unset(clean_env: pytest.MonkeyPatch) -> None:
    """With no LLM_* variables set, settings fall back to the Ollama defaults."""
    s = config.get_llm_settings()
    assert s.provider == "ollama"
    assert s.base_url == "http://localhost:11434/v1"
    assert s.model == "qwen2.5-coder:3b"
    assert s.api_key == "ollama"
    assert s.timeout_seconds == 120.0


def test_overrides_when_env_set(clean_env: pytest.MonkeyPatch) -> None:
    """LLM_* environment variables override every default; provider is lower-cased."""
    clean_env.setenv("LLM_PROVIDER", "Groq")
    clean_env.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    clean_env.setenv("LLM_MODEL", "some-model")
    clean_env.setenv("LLM_API_KEY", "secret-test-key")
    clean_env.setenv("LLM_TIMEOUT_SECONDS", "30")
    s = config.get_llm_settings()
    assert s.provider == "groq"
    assert s.base_url == "https://api.groq.com/openai/v1"
    assert s.model == "some-model"
    assert s.api_key == "secret-test-key"
    assert s.timeout_seconds == 30.0


@pytest.mark.parametrize("bad", ["abc", "0", "-5", ""])
def test_invalid_timeout_falls_back(clean_env: pytest.MonkeyPatch, bad: str) -> None:
    """A non-numeric, zero, negative or blank timeout falls back to 120 seconds."""
    clean_env.setenv("LLM_TIMEOUT_SECONDS", bad)
    assert config.get_llm_settings().timeout_seconds == 120.0


def test_api_key_not_in_repr(clean_env: pytest.MonkeyPatch) -> None:
    """The API key never appears in the settings' repr or str."""
    clean_env.setenv("LLM_API_KEY", "secret-test-key")
    s = config.get_llm_settings()
    assert "secret-test-key" not in repr(s)
    assert "secret-test-key" not in str(s)


def test_settings_are_frozen(clean_env: pytest.MonkeyPatch) -> None:
    """LLMSettings is immutable once created."""
    s = config.get_llm_settings()
    with pytest.raises(AttributeError):
        s.model = "other"  # type: ignore[misc]


def test_reasoning_settings_from_env(clean_env: pytest.MonkeyPatch) -> None:
    """LLM_REASONING_EFFORT and LLM_MIN_MAX_TOKENS reach the settings (deployed Groq config); unset gives None."""
    assert config.get_llm_settings().reasoning_effort is None
    assert config.get_llm_settings().min_max_tokens is None
    clean_env.setenv("LLM_REASONING_EFFORT", "low")
    clean_env.setenv("LLM_MIN_MAX_TOKENS", "2000")
    s = config.get_llm_settings()
    assert s.reasoning_effort == "low"
    assert s.min_max_tokens == 2000
