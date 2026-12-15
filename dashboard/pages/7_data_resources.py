from pathlib import Path

import pandas as pd
import streamlit as st

from components import ui
from services import data_access as da
from services.exports import PROVENANCE, excel_bytes, feature_values, financial_history, sector_statistics

DASH = Path(__file__).resolve().parents[1]
st.subheader("Data and Resources")
ui.disclaimer()
st.markdown("Downloads are generated from the same precomputed data the dashboard displays. Every file states its observation "
            "years, units, sources and missing-data flags.")

# ---- selected institution ---------------------------------------------------------------------------------------
st.markdown("##### Selected institution")
inst, fc, contrib = ui.current()
if inst is None:
    st.caption("Select an institution in the sidebar to enable institution downloads.")
else:
    st.markdown(f"**{inst.institution_name}** — {inst.state} · UNITID {inst.unitid}"
                + (f" · forecast year {fc.origin_year} ({'historical' if fc['mode'] == 'historical' else '2026–27 forecast'})" if fc is not None else ""))
    fh = financial_history(da.financials(), inst.unitid)
    ui.report_downloads(inst, fc, st.columns(2))
    c = st.columns(3)
    if fh.empty:
        c[0].caption("No financial history: the institution is not a private nonprofit four-year college in the research panel.")
    else:
        c[0].download_button("Financial history (CSV)", fh.to_csv(index=False).encode(), file_name=f"financial_history_{inst.unitid}.csv",
                             mime="text/csv", width="stretch")
        sheets = {"financial_history": fh}
        if fc is not None:
            sheets["21_indicators"] = feature_values(contrib, fc)
        sheets["sources_and_notes"] = pd.DataFrame({"note": [
            PROVENANCE, f"Institution: {inst.institution_name} (UNITID {inst.unitid}, {inst.state}).",
            "finance_has_imputed_items = IPEDS imputed at least one core finance item that year.",
            "Indicator values are for the predictor year shown; missing_imputed = not reported (the model used the training median).",
            "Estimates are for preliminary screening only and do not establish distress or closure."]})
        c[1].download_button("History + indicators (Excel)", excel_bytes(sheets), file_name=f"institution_{inst.unitid}.xlsx",
                             mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    if fc is not None:
        c[2].download_button("All 21 indicator values (CSV)", feature_values(contrib, fc).to_csv(index=False).encode(),
                             file_name=f"indicators_{inst.unitid}_{fc.origin_year}.csv", mime="text/csv", width="stretch")
    else:
        c[2].caption("No indicator values: no validated estimate for this institution.")

st.markdown("##### Comparisons")
st.page_link("pages/6_compare.py", label="Build and download a comparison of up to five institutions →")

# ---- aggregates --------------------------------------------------------------------------------------------------
st.markdown("##### Aggregate sector statistics (no institution names)")
by_origin, by_state = sector_statistics(da.predictions())
st.dataframe(by_origin.assign(median_two_year_probability=by_origin.median_two_year_probability.map(lambda x: f"{100 * x:.2f}%"))
             [["mode", "origin_year", "institutions_scored", "top_decile_flags", "median_two_year_probability", "observed_event_rows"]],
             hide_index=True, width="stretch")
c = st.columns(2)
c[0].download_button("Statistics by forecast year (CSV)", by_origin.to_csv(index=False).encode(), file_name="sector_by_origin.csv", mime="text/csv")
c[1].download_button("Statistics by state and forecast year (CSV)", by_state.to_csv(index=False).encode(), file_name="sector_by_state.csv", mime="text/csv")
st.caption("observed_event_rows: verified closures or absorptions within each historical two-year window (blank for the 2026–27 forecast). "
           "State medians are suppressed where fewer than five colleges were estimated.")

# ---- documentation -------------------------------------------------------------------------------------------------
st.markdown("##### Definitions and documentation")
ref = DASH / "artifacts/reference"
fd = pd.read_csv(ref / "feature_definitions.csv")
with st.expander("Indicator definitions (21 model indicators)"):
    st.dataframe(fd[["label", "display_unit", "what_it_measures", "definition_and_ipeds_source", "limitations"]], hide_index=True, width="stretch")
c = st.columns(4)
c[0].download_button("Indicator definitions (CSV)", (ref / "feature_definitions.csv").read_bytes(), file_name="feature_definitions.csv", mime="text/csv")
c[1].download_button("IPEDS source variables (CSV)", (ref / "financial_variables.csv").read_bytes(), file_name="financial_variables.csv", mime="text/csv")
c[2].download_button("Coverage counts (CSV)", da.coverage().to_csv(index=False).encode(), file_name="coverage_summary.csv", mime="text/csv")
c[3].download_button("Coverage and scope report (Markdown)", (DASH / "COVERAGE_REPORT.md").read_bytes(), file_name="COVERAGE_REPORT.md", mime="text/markdown")
st.page_link("pages/5_methodology.py", label="Research methodology, evaluation results and limitations →")

st.markdown("##### Data-sharing policy")
st.caption("Downloads cover one institution, or a comparison of at most five, at a time. Bulk publication of named-institution risk "
           "scores is deliberately not offered and requires supervisor approval. Aggregate statistics contain no institution names.")
