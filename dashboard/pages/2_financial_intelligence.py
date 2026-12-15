import pandas as pd
import streamlit as st

from components import charts, ui
from services import data_access as da
from services.feature_meta import FEATURES, ORDER

st.subheader("Financial Intelligence")
ui.disclaimer()
inst, fc, contrib = ui.current()
if inst is None:
    st.info("Search for an institution in the sidebar.")
    st.stop()
ui.institution_banner(inst)
fin = da.financials()
d = fin[fin.unitid == inst.unitid].sort_values("year")
if d.empty:
    ui.out_of_scope(inst)
    st.caption("Financial histories are prepared only for private not-for-profit four-year institutions in the research panel.")
    st.stop()

has = d[d.has_f2.astype(bool)]
last = has.iloc[-1] if len(has) else None
ef = d[d.has_ef.astype(bool)]
c = st.columns(6)
if last is not None:
    ui.card(c[0], "Total revenue", ui.fmt_money(last.total_revenue), f"FY{int(last.year)}, incl. investment return")
    ui.card(c[1], "Total expenses", ui.fmt_money(last.total_expenses), f"FY{int(last.year)}")
    ui.card(c[2], "Endowment", ui.fmt_money(last.endowment_eoy), f"end of FY{int(last.year)}")
    ui.card(c[3], "Total assets / liabilities", f"{ui.fmt_money(last.total_assets)} / {ui.fmt_money(last.total_liabilities)}", f"FY{int(last.year)}")
    ui.card(c[4], "Unrestricted net assets", ui.fmt_money(last.unrestricted_net_assets), "includes net plant; not cash")
else:
    c[0].info("No IPEDS F2 finance record in FY2012–FY2024.")
if len(ef):
    ui.card(c[5], "Fall enrollment", f"{ef.iloc[-1].fall_enrollment:,.0f}", f"Fall {int(ef.iloc[-1].year)}")
st.caption("IPEDS F2 (FASB) finance and Fall Enrollment, final release values. Missing years appear as gaps; nothing is interpolated.")

a, b = st.columns(2)
a.plotly_chart(charts.lines(d, {"total_revenue": "Total revenue (incl. investment return)", "total_expenses": "Total expenses"},
                            "Revenue and expenses", ",.0f", "$ millions", 1e-6), width="stretch")
b.plotly_chart(charts.lines(d, {"fall_enrollment": "Fall enrollment", "fall_first_time": "First-time students"},
                            "Enrollment", ",.0f", "Students"), width="stretch")
a, b = st.columns(2)
a.plotly_chart(charts.lines(d, {"operating_margin": "Operating margin (total)", "core_operating_margin": "Core operating margin (excl. investment return)"},
                            "Profitability", ".0%", "Margin"), width="stretch")
b.plotly_chart(charts.lines(d, {"unrestricted_na_to_expenses": "Unrestricted net assets / expenses", "endowment_to_expenses": "Endowment / expenses"},
                            "Balance-sheet reserve ratios", ".1f", "Multiple of annual expenses"), width="stretch")
st.caption("Unrestricted net assets include net property, plant and equipment; the ratio is a balance-sheet resource proxy, "
           "not cash or immediately available liquidity. Core margin is an investment-return-excluded profitability proxy.")

st.markdown("##### All 21 model features compared with the same-origin cohort")
if fc is None:
    st.caption("No scored forecast origin for this institution; the cohort comparison is unavailable.")
    st.stop()
coh = da.contributions()
coh = coh[(coh["mode"] == fc["mode"]) & (coh.origin_year == fc.origin_year)]
rows = []
for f in ORDER:
    r = contrib[contrib.feature == f].iloc[0]
    vals = coh[coh.feature == f].raw_value.dropna()
    pr = (vals <= r.raw_value).mean() * 100 if pd.notna(r.raw_value) and len(vals) else float("nan")
    m = FEATURES[f]
    rows.append({"Feature": m["label"], "Group": m["group"], "Unit": m["unit"], "Value": m["fmt"](r.raw_value),
                 "Cohort median": m["fmt"](r.peer_median), "Cohort percentile of value": None if pd.isna(pr) else round(pr, 1),
                 "Imputed": "yes" if r.imputed else "", "Capped (winsorized)": "yes" if r.winsorized else ""})
with st.expander(f"Show feature table (FY{fc.predictor_year} values; cohort = {int(fc.cohort_size)} institutions scored at origin {fc.origin_year})", expanded=True):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("Log-change features are differences in natural logs, not percentage changes (an approximate % is shown alongside).")
