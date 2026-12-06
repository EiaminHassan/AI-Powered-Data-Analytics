"""Cached app resources (data, schema, LLM client) and per-session state (conversation memory)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import SCHEMA_PATH, get_llm_settings
from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.data.schema import DatasetSchema, build_schema, load_schema, save_schema
from src.llm.llm_client import LLMClient
from src.llm.memory import ConversationMemory
from src.llm.pipeline import prepare_dataframe_for_llm

MEMORY_KEY = "conversation_memory"
CHAT_KEY = "chat_history"


@st.cache_resource(show_spinner="Loading the dataset...")
def load_app_data() -> tuple[pd.DataFrame, DatasetSchema]:
    """Load, clean and prepare the dataset once per server process.

    Returns:
        (DataFrame prepared for the LLM, DatasetSchema); the schema JSON is built when missing.
    """
    raw = load_dataset()
    if SCHEMA_PATH.exists():
        schema = load_schema()
    else:
        schema = build_schema(raw)
        save_schema(schema)
    clean, _ = clean_dataset(raw)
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
