import streamlit as st

from components import ui

st.subheader("How to Use This Dashboard")
ui.disclaimer()
st.markdown("""
**In three steps:**
1. **Find a college.** Use the search box (on *Home* or in the sidebar) and type a name, a former name, a state code
   or an IPEDS UNITID. Colleges with similar names are listed with their state and UNITID.
2. **Pick a forecast year** in the sidebar. **2026** is the current application forecast. Earlier years (2018–2025)
   are the research model's historical estimates, which show what the model said *before* outcomes were known.
3. **Read the assessment**, then go deeper with *Financial Intelligence* (trends), *Explainable Risk Analysis* (the full
   model breakdown) or *Compare Institutions*.

**Terms in plain words**

| Term | Meaning |
|---|---|
| 1-year / 2-year risk | The model's estimated chance that the college closes or is absorbed in a merger within one / two years of the forecast date. |
| Relative position (percentile) | The share of all colleges estimated for the same year whose estimate is at or below this college's. |
| Top-10% watch list | The 10% of colleges with the highest estimates in a year. A screening flag for closer review, not a diagnosis. |
| Similar colleges / cohort median | The middle value among all colleges estimated for the same year. |
| Raises / lowers the estimate | How an indicator moves the model's estimate relative to a typical college. An association, not a cause. |
| Not reported (imputed) | IPEDS has no value for that year; the model used a typical value, so the factor reflects a data gap. |
""")
ui.freshness_box()

st.markdown("#### Example workflows (verified data)")
with st.expander("1 · A professor investigating an institution", expanded=True):
    st.markdown("""
- Search **Birmingham-Southern** and open the assessment. In the sidebar, choose forecast year **2024** (FY2022 data).
- The model estimated a 16.3% two-year risk, higher than 97.7% of the 815 colleges estimated that year, and placed the
  college on the top-10% watch list.
- The grey box records the verified outcome: closure on 31 July 2024. The estimate was made before the closure and did not
  use it.
- Section 4 shows what raised the estimate: very negative operating margins and a low ratio of unrestricted net assets to
  expenses. Section 6 lists the resulting questions for further investigation.
- Download the PDF for a record.
""")
    if st.button("Open this example", key="ex1"):
        ui.select_institution(100937, "pages/1a_assessment.py")
with st.expander("2 · A university administrator examining financial sustainability"):
    st.markdown("""
- Open your own institution's assessment and read **section 5** indicator by indicator: what it measures, your value,
  the median of similar colleges and the limitations.
- Use **section 6** as a checklist of questions for the finance or enrollment team. The prompts are not recommendations;
  they point to areas where the public data alone cannot tell the full story.
- Check **Financial Intelligence** for multi-year trends: revenue against expenses, enrollment, margins and reserves.
- A caution from verified data: **Wells College** (NY) closed in May 2024, yet at forecast year 2024 it ranked only around the
  89th percentile and was not on the watch list. A college outside the top 10% can still face serious difficulty, so the
  estimate is never a clean bill of health.
""")
    if st.button("Open the Wells College example", key="ex2"):
        ui.select_institution(197230, "pages/1a_assessment.py")
with st.expander("3 · A researcher comparing institutions"):
    st.markdown("""
- Go to **Compare Institutions**, choose forecast year **2024**, filter the state to **PA** and pick colleges that later closed
  or merged (verified): Cabrini University, Clarks Summit University, Peirce College and University of the Arts.
- All four were on the 2024 watch list, between the 92nd and 95th percentiles. The indicator table shows where they differ
  from each other and from the median of all 815 colleges.
- Percentiles and the watch list always refer to the full reference population, not to the selected group.
- Download the comparison as CSV or Excel.
""")
    if st.button("Load this comparison", key="ex3"):
        st.session_state["cmp_selected"] = [211352, 211024, 214883, 215105]
        st.session_state["cmp_origin"] = 2024
        st.switch_page("pages/6_compare.py")
with st.expander("4 · An educational policymaker exploring regional trends"):
    st.markdown("""
- Open **Sector Overview**, keep forecast year **2026**, and filter by state. For example, Pennsylvania has 63 colleges in
  scope for 2026–27, 4 of them on the national top-10% watch list, with a median two-year estimate of 0.32%.
- Filter by enrollment size to see how estimates and indicators differ for small colleges.
- The figures are aggregate. Download them from **Data and Resources**; no list of named colleges is published.
""")
    st.page_link("pages/4_sector_overview.py", label="Go to Sector Overview →")
