import pandas as pd
import streamlit as st

from components import ui
from services import data_access as da
from services.exports import financial_history
from services.feature_meta import FEATURES
from services.guidance import data_gaps, indicator_rows, investigation_prompts

st.subheader("Institution Assessment")
ui.disclaimer()
inst, fc, contrib = ui.current()
if inst is None:
    st.info("Search for an institution in the sidebar or on the Home page.")
    st.stop()
ui.institution_banner(inst)

# ---- 1. overview & verified outcome ------------------------------------------------------------------------------
st.markdown("##### 1. Overview")
c = st.columns(4)
ui.card(c[0], "In the model's scope", "Yes" if inst.ever_eligible else "No",
        f"eligible in {int(inst.eligible_years)} of 13 years" if inst.ever_eligible else "outside the validated population")
ui.card(c[1], "Latest finance data", f"FY{int(inst.latest_financial_year)}" if pd.notna(inst.latest_financial_year) else "—", "IPEDS Finance (F2)")
ui.card(c[2], "Latest fall enrollment data", f"Fall {int(inst.latest_enrollment_year)}" if pd.notna(inst.latest_enrollment_year) else "—", "IPEDS Fall Enrollment")
ui.card(c[3], "Status for 2026–27 forecast", "Scored" if inst.latest_forecast_status == "scored" else "Not scored",
        "" if inst.latest_forecast_status == "scored" else inst.latest_forecast_status)
if pd.notna(inst.event_type):
    st.markdown(f'<div class="cfdm-outcome"><b>Verified institutional outcome (a recorded fact, not a model estimate):</b> '
                f'{inst.event_type.replace("_", " ")} effective {pd.Timestamp(inst.event_date).date()} — '
                f'<a href="{inst.event_source_url}" target="_blank">source</a>.</div>', unsafe_allow_html=True)
if inst.announced_event_pending:
    st.info("A closure or merger has been announced but was not completed by 13 Dec 2026. Announcements are not used by the model.")
if fc is None:
    ui.out_of_scope(inst)
    st.stop()

# ---- 2. risk ----------------------------------------------------------------------------------------------------
hist = fc["mode"] == "historical"
st.markdown("##### 2. Estimated risk (model estimate)")
st.caption(("This is a **historical** estimate made as of 1 January %d with FY%d data — the research model's saved prediction. "
            % (fc.origin_year, fc.predictor_year)) if hist else
           ("This is the **2026–27 application forecast** made as of 1 January 2026 with FY%d data (the latest available). "
            "It has not been prospectively validated." % fc.predictor_year))
c = st.columns(4)
ui.card(c[0], f"1-year risk ({fc.origin_year})", ui.fmt_pct(fc.display_hazard_y1, 1),
        "estimated chance of closure or merger-absorption in the first year")
ui.card(c[1], f"2-year risk ({fc.origin_year}–{fc.origin_year + 1})", ui.fmt_pct(fc.display_risk2, 1),
        "estimated chance within two years")
ui.card(c[2], "Relative position", f"higher than {ui.share_below(fc):.1f}%",
        f"of the {int(fc.cohort_size)} colleges estimated for the same year")
ui.card(c[3], "Annual watch list (top 10%)", "Yes" if fc.top_decile else "No", "a relative screening flag, not a diagnosis")
if hist:
    oc = {1.0: "a closure or merger did occur in this window", 0.0: "no closure or merger occurred in this window"}.get(fc.observed_y2, "unknown")
    st.caption(f"What actually happened (verified, not used by the estimate): **{oc}**.")
st.caption("Probabilities are model estimates from historical patterns, best read relative to other colleges; a low value is not "
           "proof of financial safety.")

# ---- 3. financial history -----------------------------------------------------------------------------------------
st.markdown("##### 3. Financial performance (IPEDS, nominal dollars)")
fh = financial_history(da.financials(), inst.unitid)
show = fh[fh.finance_reported | fh.fall_enrollment_reported].tail(6)
tab = pd.DataFrame({"Year": show.fiscal_or_fall_year.astype(int)})
for col, lab in (("Total revenue", "Revenue ($M)"), ("Total expenses", "Expenses ($M)"), ("Endowment", "Endowment ($M)"),
                 ("Unrestricted net assets", "Unrestricted net assets ($M)")):
    src = [k for k in show.columns if k.startswith(col)][0]
    tab[lab] = show[src].map(lambda v: "—" if pd.isna(v) else f"{v / 1e6:,.1f}")
src = [k for k in show.columns if k.startswith("Fall enrollment")][0]
tab["Fall enrollment"] = show[src].map(lambda v: "—" if pd.isna(v) else f"{v:,.0f}")
st.dataframe(tab, hide_index=True, width="stretch")
st.caption("Last six reported years; blank years are not reported (never filled in). Full charts: *Financial Intelligence*.")

# ---- 4/5. indicators in plain language, peers, contributions ---------------------------------------------------------
cohort = da.contributions()
cohort = cohort[(cohort["mode"] == fc["mode"]) & (cohort.origin_year == fc.origin_year)]
rows = indicator_rows(contrib, cohort)
st.markdown("##### 4. What raises and lowers the estimate")
a, b = st.columns(2)
for col, sign, title in ((a, 1, "Raise the estimated risk"), (b, -1, "Lower the estimated risk")):
    part = rows[(rows.contribution * sign) >= 0.05].sort_values("contribution", ascending=(sign < 0)).head(5)
    col.markdown(f"<span style='color:{ui.ADVERSE if sign > 0 else ui.FAVORABLE};font-weight:600'>{'▲' if sign > 0 else '▼'} {title}</span>",
                 unsafe_allow_html=True)
    if part.empty:
        col.caption("None above the display threshold.")
    for r in part.itertuples():
        col.markdown(f"- **{r.label}**: {r.value} (similar colleges: {r.peer_median})")
st.caption("“Similar colleges” = the median of all colleges estimated for the same year. Effects are statistical associations in "
           "the model, not causes. Full detail: *Explainable Risk Analysis*.")

st.markdown("##### 5. The indicators in plain language")
st.caption("Each indicator: what it measures, why it matters, this college's value against similar colleges, the model's "
           "reading, and limitations. Generated from the data by fixed rules; no AI-written text.")
for r in rows.itertuples():
    tag = "▲ raises" if r.contribution >= 0.05 else ("▼ lowers" if r.contribution <= -0.05 else "· little effect")
    with st.expander(f"{r.label} — {r.value}{' (not reported)' if r.imputed else ''} · similar colleges {r.peer_median} · {tag}"):
        st.markdown(f"**What it measures.** {r.what}  \n**Why it matters.** {r.why}  \n"
                    f"**This college.** {r.value} in FY{fc.predictor_year}; median of similar colleges {r.peer_median}"
                    + (f"; higher than {r.cohort_percentile:.0f}% of them" if pd.notna(r.cohort_percentile) else "")
                    + f" ({r.relative_to_peers}).  \n"
                    f"**Model reading.** In the fitted model this value {r.model_effect} ({r.contribution:+.2f} log-odds).  \n"
                    f"**Keep in mind.** {r.limits}"
                    + (" The value was outside the usual range and was capped for the model." if r.winsorized else ""))

# ---- 6. investigation prompts --------------------------------------------------------------------------------------
st.markdown("##### 6. Suggested areas for further investigation")
pr = investigation_prompts(rows)
if pr.empty:
    st.caption("No indicator met the prompt rule for this college and year.")
line = lambda r: f"- **{r.label}** ({r.value}; similar colleges {r.peer_median}; {r.basis}) — {r.prompt}"
for r in pr.head(6).itertuples():
    st.markdown(line(r))
if len(pr) > 6:
    with st.expander(f"Show {len(pr) - 6} more"):
        for r in pr.iloc[6:].itertuples():
            st.markdown(line(r))
for g in data_gaps(rows):
    st.markdown(f"- **Data gap.** {g}")
st.caption("Rule: an indicator appears when its value is on the financially weaker side of similar colleges *and* either the model "
           "reading raises the estimate or the value is in the weakest quarter. These are questions to explore with fuller "
           "information (audited statements, enrollment pipeline, governance), not recommendations or conclusions.")

# ---- 7. completeness and sources --------------------------------------------------------------------------------------
st.markdown("##### 7. Data completeness and sources")
st.markdown(f"- **{int(fc.n_features_observed)} of 21** indicators reported for FY{fc.predictor_year}"
            + (f"; not reported: {', '.join(rows[rows.imputed].label)}" if rows.imputed.any() else "") + ".\n"
            "- Sources: IPEDS Finance (F2, FASB form), Fall Enrollment, 12-month Enrollment, Completions and Institutional "
            "Characteristics (NCES), final releases; verified closure and merger records"
            + (f" ([source for this college's outcome]({inst.event_source_url}))" if pd.notna(inst.event_type) else "") + ".\n"
            f"- Model: {fc.model_version}.")

st.markdown("##### Download a report")
ui.report_downloads(inst, fc, st.columns(2), primary=True)
st.caption("**Executive Brief**: one page for leaders and boards. **Detailed Financial Health Assessment**: about six "
           "pages with charts, benchmarking, model contributions, investigation questions and a technical appendix. Both "
           "are generated by fixed rules from the same stored data shown here. More downloads (financial history, "
           "indicator values, definitions): *Data and Resources*.")
