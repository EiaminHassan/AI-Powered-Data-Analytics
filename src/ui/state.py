"""Cached app resources (data, quality card, schema, LLM client), the secrets bridge and per-session state."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from src.config import SCHEMA_PATH, get_llm_settings
from src.data.cleaning import CleaningReport, clean_dataset
from src.data.loader import load_dataset
from src.data.schema import DatasetSchema, build_schema, load_schema, save_schema
from src.llm.llm_client import LLMClient
from src.llm.memory import ConversationMemory
from src.llm.pipeline import prepare_dataframe_for_llm
from src.ui.quality_card import QualityCard, build_quality_card

MEMORY_KEY = "conversation_memory"
CHAT_KEY = "chat_history"

logger = logging.getLogger(__name__)


def copy_secrets_to_env(secrets: Mapping[str, Any]) -> list[str]:
    """Copy root-level string secrets into os.environ without overriding existing variables.

    Args:
        secrets: A mapping such as st.secrets; nested sections and non-string values are skipped.

    Returns:
        The names (never the values) of the variables that were newly set.
    """
    copied: list[str] = []
    for name, value in secrets.items():
        if isinstance(value, str) and name not in os.environ:
            os.environ[name] = value
            copied.append(name)
    return copied


@st.cache_resource
def bridge_secrets() -> list[str]:
    """Make Streamlit secrets visible to get_llm_settings(); runs once per server process.

    There is no secrets file locally, so any error reading st.secrets is ignored.

    Returns:
        The names of the variables copied (empty locally).
    """
    try:
        names = copy_secrets_to_env(st.secrets)
    except Exception:  # noqa: BLE001 - no secrets.toml (local dev) raises; nothing to copy
        return []
    logger.info("Copied %d Streamlit secret(s) into the environment", len(names))
    return names


@st.cache_resource(show_spinner="Loading the dataset...")
def load_raw_data() -> pd.DataFrame:
    """Load the CSV once per server process, exactly as read (26 columns, no cleaning flags).

    Returns:
        The raw DataFrame (shared; do not modify).
    """
    return load_dataset()


@st.cache_resource(show_spinner="Cleaning the dataset...")
def load_clean_data() -> tuple[pd.DataFrame, CleaningReport]:
    """Clean the raw frame once per server process.

    Returns:
        (cleaned DataFrame with Formula_OK, Is_Outlier and Is_Realised, CleaningReport); shared, do not modify.
    """
    return clean_dataset(load_raw_data())


@st.cache_resource(show_spinner="Profiling data quality...")
def get_quality_card() -> QualityCard:
    """Build the data quality card from the raw frame once per server process.

    Returns:
        The cached QualityCard.
    """
    _, report = load_clean_data()
    return build_quality_card(load_raw_data(), report)


@st.cache_resource(show_spinner="Loading the dataset...")
def load_app_data() -> tuple[pd.DataFrame, DatasetSchema]:
    """Load, clean and prepare the dataset once per server process.

    Returns:
        (DataFrame prepared for the LLM, DatasetSchema); the schema JSON is built when missing.
    """
    raw = load_raw_data()
    if SCHEMA_PATH.exists():
        schema = load_schema()
    else:
        schema = build_schema(raw)
        save_schema(schema)
    clean, _ = load_clean_data()
    return prepare_dataframe_for_llm(clean), schema


@st.cache_resource
def get_client() -> LLMClient:
    """Build the LLM client once from the environment / secrets.

    Returns:
        An LLMClient configured by get_llm_settings().
    """
    return LLMClient(get_llm_settings())


def get_memory() -> ConversationMemory:
    """Return this browser session's ConversationMemory (created on first use).

    Returns:
        The session's memory.
    """
    if MEMORY_KEY not in st.session_state:
        st.session_state[MEMORY_KEY] = ConversationMemory()
    return st.session_state[MEMORY_KEY]


def get_chat_history() -> list[dict]:
    """Return this session's list of chat entries (created on first use).

    Returns:
        The mutable list stored in st.session_state.
    """
    if CHAT_KEY not in st.session_state:
        st.session_state[CHAT_KEY] = []
    return st.session_state[CHAT_KEY]


def reset_conversation() -> None:
    """Clear the conversation memory and the displayed chat history."""
    get_memory().clear()
    get_chat_history().clear()
