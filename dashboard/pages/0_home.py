import streamlit as st

from components import ui
from services import data_access as da
from services.institution_registry import search

st.subheader("Welcome")
ui.disclaimer()
st.markdown(
    "This platform helps educators, administrators, trustees, researchers and accreditation professionals look at the "
    "**financial sustainability of U.S. private nonprofit colleges** using public federal data. For each college in scope "
    "it shows an estimate of how likely a closure or merger-absorption is within the next one to two years, how that "
    "compares with similar colleges, the financial history behind it, and which financial indicators raise or lower the "
    "estimate. The estimates come from a research model developed and tested on 2018–2025 outcomes.")

st.markdown("##### Find an institution")
c1, c2 = st.columns([3, 2])
q = c1.text_input("Type a college name, former name, state code or UNITID", key="home_query",
                  placeholder="e.g. Birmingham-Southern")
res = search(da.registry(), q, limit=25) if q else None
if res is not None:
    if res.empty:
        c1.caption("No institution in the IPEDS directory (2012–2025) matches this search.")
    else:
        labels = dict(zip(res.unitid.astype(int), res.search_label))
        u = c1.selectbox("Matches (state and UNITID shown to tell similar names apart)", list(labels),
                         format_func=lambda x: labels[x], key="home_pick")
        if c1.button("Open institution assessment", type="primary"):
            ui.select_institution(u, "pages/1a_assessment.py")
cov = da.coverage().set_index("measure")["count"]
get = lambda s: int(cov[[m for m in cov.index if m.strip().startswith(s)][0]])
with c2:
    k = st.columns(2)
    ui.card(k[0], "Searchable", f"{get('Searchable institutions (UNITIDs'):,}", "all colleges in the IPEDS directory")
    ui.card(k[1], "Scored for 2026–27", f"{get('Institutions scored for the latest forecast'):,}", "private nonprofit four-year colleges in scope")
    k = st.columns(2)
    ui.card(k[0], "With historical estimates", f"{get('Institutions with saved historical'):,}", "2018–2025 forecasts")
    ui.card(k[1], "Historically in scope", f"{get('Historically eligible institutions (any'):,}", "eligible in any year FY2012–FY2024")

st.markdown("##### What would you like to do?")
cols = st.columns(4)
TASKS = [
    ("Explore an institution", "See one college's estimated risk, financial history, the indicators behind the estimate "
     "and suggested questions for further review.", "pages/1a_assessment.py", "Institution assessment"),
    ("Compare institutions", "Put up to five colleges side by side for the same forecast year, filtered by name, state "
     "and enrollment size.", "pages/6_compare.py", "Compare institutions"),
    ("Explore the sector", "See how estimated risk and key financial indicators are distributed across states and "
     "college sizes (aggregate figures only).", "pages/4_sector_overview.py", "Sector overview"),
    ("Access research data", "Download assessments (PDF), financial histories (CSV/Excel), indicator definitions, "
     "aggregate statistics and the methodology.", "pages/7_data_resources.py", "Data and resources"),
]
for col, (title, text, page, label) in zip(cols, TASKS):
    with col.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(text)
        st.page_link(page, label=f"Go to {label} →")

st.markdown("##### Before you start")
ui.freshness_box()
st.markdown(
    "- **Scope.** Estimates exist only for private nonprofit four-year colleges with roughly 250–5,000 students (the "
    "population the model was built and tested on). Every other college can be searched, and the dashboard explains why it "
    "has no estimate.\n"
    "- **What the numbers mean.** An estimate is a *screening signal* based on past patterns in public data. A high "
    "relative position means a college resembles those that later closed or merged; it does not mean the college is in "
    "distress or will close. Colleges flagged in past years mostly did not close.\n"
    "- **New here?** The How to Use page walks through four example workflows.")
st.page_link("pages/0b_how_to_use.py", label="How to use this dashboard →")
