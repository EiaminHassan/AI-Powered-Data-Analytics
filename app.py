"""Streamlit entry point for the AI-Powered E-Commerce Analytics app.

Sets up the page, sidebar and tabs only; all business logic lives in `src/`.
Tabs not built yet show a placeholder naming the phase that fills them.
"""

import streamlit as st

from src.ui.tab_assistant import render_assistant_tab

st.set_page_config(page_title="AI-Powered E-Commerce Analytics", layout="wide")

st.title("AI-Powered E-Commerce Analytics")
st.caption("Ask questions about global e-commerce sales in plain English and get answers, charts and reports.")

with st.sidebar:
    st.header("Filters")
    st.caption("Global filters arrive in Phase 6.")

overview_tab, explore_tab, assistant_tab, advanced_tab = st.tabs(
    ["Overview", "Explore", "AI Assistant", "Advanced"]
)

with overview_tab:
    st.info("KPI overview and summary charts arrive in Phase 6.")

with explore_tab:
    st.info("Interactive data exploration arrives in Phase 6.")

with assistant_tab:
    render_assistant_tab()

with advanced_tab:
    st.info("Comparative Analysis and Data Storytelling arrive in Phase 8.")
