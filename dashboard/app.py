"""College Financial Distress Monitor — Streamlit entry point.

Launch (from the project root):
    dashboard/.venv/bin/streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from components import ui  # noqa: E402

st.set_page_config(page_title="College Financial Distress Monitor", page_icon="🏛️", layout="wide")

PAGES = [
    st.Page("pages/1_risk_explorer.py", title="Institutional Risk Explorer", default=True),
    st.Page("pages/2_financial_intelligence.py", title="Financial Intelligence"),
    st.Page("pages/3_explainable_risk.py", title="Explainable Risk Analysis"),
    st.Page("pages/4_sector_overview.py", title="Sector Overview"),
    st.Page("pages/5_methodology.py", title="Research Methodology and Scope"),
]
nav = st.navigation(PAGES)
ui.header()
ui.sidebar_selection()
nav.run()
