import math

import numpy as np
import pandas as pd
import streamlit as st

from components import charts, ui
from services import data_access as da
from services.feature_meta import FEATURES, ORDER, axis_format

st.subheader("Sector Overview")
ui.disclaimer()
p = da.predictions()
reg = da.registry()
origins = sorted(p.origin_year.unique(), reverse=True)
c = st.columns([1, 2, 2])
origin = c[0].selectbox("Forecast origin", origins, format_func=lambda o: f"{o} ({'application' if o == 2026 else 'historical'})")
mode = "latest" if origin == 2026 else "historical"
coh = da.cohort(mode, origin).copy()
enr = da.contributions()
enr = enr[(enr["mode"] == mode) & (enr.origin_year == origin) & (enr.feature == "log_enrollment")].set_index("unitid").raw_value
coh["enrollment"] = coh.unitid.map(enr).map(lambda x: math.expm1(x) if pd.notna(x) else np.nan)
bands = ["< 500", "500–999", "1,000–2,499", "2,500–4,999", "5,000+", "not reported"]
coh["size_band"] = pd.cut(coh.enrollment, [0, 500, 1000, 2500, 5000, np.inf], right=False, labels=bands[:5]).astype(str).replace("nan", "not reported")
states = c[1].multiselect("State filter", sorted(coh.state.dropna().unique()))
sizes = c[2].multiselect("Fall enrollment band", bands)
keep = pd.Series(True, index=coh.index)
if states:
    keep &= coh.state.isin(states)
if sizes:
    keep &= coh.size_band.isin(sizes)
f = coh[keep]

k = st.columns(4)
ui.card(k[0], "Historically eligible institutions", f"{int(reg.ever_eligible.sum()):,}", "any eligible year FY2012–FY2024")
ui.card(k[1], f"Scored at origin {origin}", f"{len(coh):,}", f"{len(f):,} after filters")
ui.card(k[2], "Top-decile flags", f"{int(f.top_decile.sum()):,}", f"of {int(coh.top_decile.sum())} at this origin (ranked across the full cohort)")
ui.card(k[3], "Median two-year probability", ui.fmt_pct(f.display_risk2.median(), 2), "filtered cohort")

cut = coh[coh.top_decile.astype(bool)].display_risk2.min()
a, b = st.columns(2)
a.plotly_chart(charts.histogram(f.display_risk2, "Distribution of two-year event probability", ".0%", cutoff=cut,
                                xtitle="Two-year probability"), width="stretch")
feat = b.selectbox("Indicator distribution", ORDER, index=ORDER.index("core_operating_margin"), format_func=lambda x: FEATURES[x]["label"])
fv = da.contributions()
fv = fv[(fv["mode"] == mode) & (fv.origin_year == origin) & (fv.feature == feat) & fv.unitid.isin(f.unitid)].raw_value.dropna()
lo, hi = fv.quantile(0.01), fv.quantile(0.99)
xt = FEATURES[feat]["unit"] + (" (model scale: natural log)" if feat in ("log_endowment", "log_enrollment") else "")
b.plotly_chart(charts.histogram(fv.clip(lo, hi), f"{FEATURES[feat]['label']} (FY{origin - 2}; display clipped to 1st–99th pct)",
                                axis_format(feat), xtitle=xt), width="stretch")

st.markdown("##### State-level coverage and screening counts")
s = f.groupby("state").agg(scored=("unitid", "size"), top_decile=("top_decile", "sum"),
                           median_two_year_prob=("display_risk2", "median")).reset_index()
s["median_two_year_prob"] = [f"{100 * m:.2f}%" if n >= 5 else "suppressed (< 5 scored)" for m, n in zip(s.median_two_year_prob, s.scored)]
st.dataframe(s.sort_values("state"), hide_index=True, width="stretch", height=280)
st.caption("Aggregate counts only; medians are suppressed for states with fewer than five scored institutions. Individual institutions are not ranked here: individual profiles are available through "
           "intentional search and the comparison tool below, for academic review.")

st.markdown("##### Compare institutions")
lab = (f.institution_name + " — " + f.state + " · " + f.unitid.astype(str)).to_dict()
pick = st.multiselect("Choose up to five institutions scored at this origin", list(lab), max_selections=5,
                      format_func=lambda i: lab[i])
if pick:
    sel = f.loc[pick]
    con = da.contributions()
    con = con[(con["mode"] == mode) & (con.origin_year == origin) & con.unitid.isin(sel.unitid)]
    tbl = {"Two-year probability": sel.set_index("unitid").display_risk2.map(lambda x: f"{100 * x:.2f}%"),
           "Percentile": sel.set_index("unitid").percentile.round(1),
           "Top decile": sel.set_index("unitid").top_decile.map({True: "yes", False: "no"}),
           "Features observed": sel.set_index("unitid").n_features_observed.astype(int).astype(str) + "/21"}
    out = pd.DataFrame(tbl).T
    for ft in ORDER:
        v = con[con.feature == ft].set_index("unitid").raw_value
        out.loc[FEATURES[ft]["label"]] = [FEATURES[ft]["fmt"](v.get(u)) for u in out.columns]
    out.columns = [sel.set_index("unitid").institution_name[u] + f" ({u})" for u in out.columns]
    st.dataframe(out, width="stretch")
