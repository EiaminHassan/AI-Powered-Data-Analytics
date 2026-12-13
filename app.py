"""Streamlit entry point for the AI-Powered E-Commerce Analytics app.

Sets up the page, sidebar filters and tabs only; all business logic lives in `src/`.
The filtered data is computed once per rerun and shared by the Overview, Explore, AI Assistant and Advanced tabs.
"""

import streamlit as st

from src.ui.filters import apply_filters, render_filter_summary, render_sidebar_filters
from src.ui.state import bridge_secrets, load_clean_data
from src.ui.tab_advanced import render_advanced_tab
from src.ui.tab_assistant import render_assistant_tab
from src.ui.tab_explore import render_explore_tab
from src.ui.tab_overview import render_overview_tab

st.set_page_config(page_title="AI-Powered E-Commerce Analytics", layout="wide")
bridge_secrets()

st.title("AI-Powered E-Commerce Analytics")
st.caption("Ask questions about global e-commerce sales in plain English and get answers, charts and reports.")

data, _ = load_clean_data()
with st.sidebar:
    filters = render_sidebar_filters(data)
    filtered = apply_filters(data, filters)
    render_filter_summary(len(filtered), len(data), filters)

overview_tab, explore_tab, assistant_tab, advanced_tab = st.tabs(
    ["Overview", "Explore", "AI Assistant", "Advanced"]
)

with overview_tab:
    render_overview_tab(filtered, filters)

with explore_tab:
    render_explore_tab(filtered)

with assistant_tab:
    render_assistant_tab(filtered, filters)

with advanced_tab:
    render_advanced_tab(data, filtered, filters)
