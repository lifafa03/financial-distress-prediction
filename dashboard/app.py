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

PAGES = {
    "Start": [
        st.Page("pages/0_home.py", title="Home", url_path="home", default=True),
        st.Page("pages/0b_how_to_use.py", title="How to Use This Dashboard", url_path="how_to_use"),
    ],
    "Explore an institution": [
        st.Page("pages/1a_assessment.py", title="Institution Assessment", url_path="assessment"),
        st.Page("pages/1_risk_explorer.py", title="Institutional Risk Explorer", url_path="risk_explorer"),
        st.Page("pages/2_financial_intelligence.py", title="Financial Intelligence", url_path="financial_intelligence"),
        st.Page("pages/3_explainable_risk.py", title="Explainable Risk Analysis", url_path="explainable_risk"),
    ],
    "Compare and explore the sector": [
        st.Page("pages/6_compare.py", title="Compare Institutions", url_path="compare"),
        st.Page("pages/4_sector_overview.py", title="Sector Overview", url_path="sector_overview"),
    ],
    "Research data": [
        st.Page("pages/7_data_resources.py", title="Data and Resources", url_path="data_resources"),
        st.Page("pages/5_methodology.py", title="Research Methodology and Scope", url_path="methodology"),
    ],
}
nav = st.navigation(PAGES)
ui.header()
ui.sidebar_selection()
nav.run()
