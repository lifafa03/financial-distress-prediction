import pandas as pd
import streamlit as st

from components import ui
from services import data_access as da
from services.exports import MAX_COMPARE, comparison_table, excel_bytes
from services.feature_meta import FEATURES, ORDER

st.subheader("Compare Institutions")
ui.disclaimer()
p = da.predictions()
origins = sorted((int(o) for o in p.origin_year.unique()), reverse=True)
c = st.columns([1, 2, 2, 2])
origin = c[0].selectbox("Forecast year", origins, format_func=lambda o: f"{o} ({'2026–27 forecast' if o == 2026 else 'historical'})",
                        key="cmp_origin")
mode = "latest" if origin == 2026 else "historical"
coh = da.cohort_with_size(mode, origin)
states = c[1].multiselect("Filter by state", sorted(coh.state.dropna().unique()), key="cmp_states")
bands = c[2].multiselect("Filter by fall enrollment", da.BANDS, key="cmp_bands")
name = c[3].text_input("Filter by name", key="cmp_name", placeholder="part of a name")
keep = pd.Series(True, index=coh.index)
if states:
    keep &= coh.state.isin(states)
if bands:
    keep &= coh.size_band.isin(bands)
if name.strip():
    keep &= coh.institution_name.str.contains(name.strip(), case=False, regex=False)
pool = coh[keep].sort_values("institution_name")
lab = dict(zip((int(u) for u in pool.unitid), pool.institution_name + " — " + pool.state + " · " + pool.size_band + " · UNITID " + pool.unitid.astype(str)))
pre = [u for u in st.session_state.get("cmp_selected", []) if u in lab]
pick = st.multiselect(f"Choose up to {MAX_COMPARE} institutions ({len(pool)} match the filters; all estimated for {origin})",
                      list(lab), default=pre, max_selections=MAX_COMPARE, format_func=lambda u: lab[u])
st.session_state["cmp_selected"] = pick
if not pick:
    st.caption("Use the filters to narrow the list, then pick institutions. Only colleges estimated for the same forecast year "
               "can be compared, so every figure below refers to the same year and the same model.")
    st.stop()

sel = coh.set_index("unitid").loc[pick].reset_index()
con = da.contributions()
con = con[(con["mode"] == mode) & (con.origin_year == origin) & con.unitid.isin(pick)]
tbl = comparison_table(sel, con)

st.markdown("##### Risk estimates (same forecast year)")
k = st.columns(len(sel))
for col, r in zip(k, sel.itertuples()):
    ui.card(col, r.institution_name, f"{100 * r.display_risk2:.1f}%",
            f"2-year risk · 1-year {100 * r.display_hazard_y1:.1f}% · higher than {ui.share_below(r):.1f}% of all {int(r.cohort_size)} · "
            f"{'on' if r.top_decile else 'not on'} the top-10% watch list")

st.markdown("##### Financial indicators")
view = pd.DataFrame(index=[FEATURES[f]["label"] for f in ORDER])
cv = da.contributions()
cv = cv[(cv["mode"] == mode) & (cv.origin_year == origin)]
for r in sel.itertuples():
    v = con[con.unitid == r.unitid].set_index("feature").raw_value
    view[f"{r.institution_name} ({r.state})"] = [FEATURES[f]["fmt"](v.get(f)) for f in ORDER]
grp = cv[cv.unitid.isin(pick)].groupby("feature").raw_value.median()
full = cv.groupby("feature").raw_value.median()
view["Median of selected group"] = [FEATURES[f]["fmt"](grp.get(f)) for f in ORDER]
view[f"Median of all {len(coh)} colleges ({origin})"] = [FEATURES[f]["fmt"](full.get(f)) for f in ORDER]
view.insert(0, "Unit", [FEATURES[f]["unit"] for f in ORDER])
st.dataframe(view, width="stretch", height=780)
st.info(f"**Comparison group vs reference population.** The selected group is your choice of {len(sel)} colleges. Percentiles and "
        f"the top-10% watch list are always computed against the **full reference population**: all {len(coh)} colleges "
        f"estimated for {origin} with the same model. They do not change when you change the selection, and the group median "
        "describes only the selected colleges.")

st.download_button("Download this comparison (CSV)", tbl.to_csv(index=False).encode(),
                   file_name=f"comparison_{origin}.csv", mime="text/csv")
st.download_button("Download this comparison (Excel)",
                   excel_bytes({"comparison": tbl, "notes": pd.DataFrame({"note": [
                       f"Forecast year {origin}; mode {mode}; reference population = {len(coh)} colleges estimated for {origin}.",
                       "Probabilities are model estimates for preliminary screening; they do not establish distress or closure.",
                       "Indicator values are raw IPEDS-derived values for the predictor year (FY origin-2); blank = not reported."]})}),
                   file_name=f"comparison_{origin}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
if st.button("Open the first selected institution's assessment"):
    ui.select_institution(pick[0], "pages/1a_assessment.py")
