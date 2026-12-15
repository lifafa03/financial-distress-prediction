import pandas as pd
import streamlit as st

from components import charts, ui
from services import data_access as da
from services.assessment import assessment_markdown
from services.explainability import top_factors
from services.feature_meta import FEATURES

st.subheader("Institutional Risk Explorer")
ui.disclaimer()
inst, fc, contrib = ui.current()
if inst is None:
    st.info("Search for an institution in the sidebar.")
    st.stop()
ui.institution_banner(inst)

if pd.notna(inst.event_type):
    st.markdown(f'<div class="cfdm-outcome"><b>Known outcome (verified, not a model output):</b> '
                f'{inst.event_type.replace("_", " ")} effective {pd.Timestamp(inst.event_date).date()}. '
                f'<a href="{inst.event_source_url}" target="_blank">source</a>. Historical forecasts below were made '
                f'before this outcome and are shown for retrospective evaluation only.</div>', unsafe_allow_html=True)
if inst.announced_event_pending:
    st.info("A closure or merger has been publicly announced for this institution but was not completed by the "
            "status date (13 Dec 2026). The model does not use announcements; the estimate below ignores it.")

if fc is None:
    ui.out_of_scope(inst)
    c = st.columns(3)
    ui.card(c[0], "Latest financial data", f"FY{int(inst.latest_financial_year)}" if pd.notna(inst.latest_financial_year) else "—")
    ui.card(c[1], "Latest fall enrollment data", f"{int(inst.latest_enrollment_year)}" if pd.notna(inst.latest_enrollment_year) else "—")
    ui.card(c[2], "Latest forecast status", "Not scored", inst.latest_forecast_status)
    st.download_button("Download institution record (Markdown)", assessment_markdown(inst, None, pd.DataFrame(), da.manifest()["built"]),
                       file_name=f"assessment_{inst.unitid}.md", mime="text/markdown")
    st.stop()

hist = fc["mode"] == "historical"
if hist:
    st.caption(f"**Historical research prediction** (saved out-of-time E4 output, unchanged) · origin 1 Jan {fc.origin_year} · "
               f"window {fc.forecast_window} · predictors FY{fc.predictor_year}")
else:
    st.caption(f"**Application forecast** (serving instance of the frozen E4 specification, trained on intervals ≤ 2025) · "
               f"origin 1 Jan 2026 · window 2026-01-01 to 2027-12-31 · predictors FY{fc.predictor_year} (latest available; "
               f"stale by up to two years) · not prospectively validated")

c = st.columns(5)
ui.card(c[0], f"Annual probability {fc.origin_year}", ui.fmt_pct(fc.display_hazard_y1, 2), "conditional on being open at origin")
ui.card(c[1], "Two-year probability", ui.fmt_pct(fc.display_risk2, 2), f"closure or absorption, {fc.origin_year}–{fc.origin_year + 1}")
ui.card(c[2], "Risk percentile", f"{fc.percentile:.1f}", f"among {int(fc.cohort_size)} institutions scored at origin {fc.origin_year}")
flag = ("<span class='cfdm-flag' style='background:#FDECE7;color:#9A2A07'>▲ Top decile</span>" if fc.top_decile
        else "<span class='cfdm-flag' style='background:#EEF2F6;color:#334155'>Not in top decile</span>")
ui.card(c[3], "Annual screening", flag, "relative indicator, not a diagnosis")
ui.card(c[4], "Data completeness", f"{int(fc.n_features_observed)}/21", f"features observed · FY{fc.predictor_year} data")

if hist:
    oc = {1.0: "event occurred in this window", 0.0: "no event in this window"}.get(fc.observed_y2, "unknown")
    st.caption(f"Known subsequent outcome for this window (not used by the forecast): **{oc}**"
               + (" — window observed only to 13 Dec 2026." if fc.window2_truncated else "."))
if fc.display_risk2 < 0.005:
    st.caption("A low displayed probability is a relative model estimate from historical data; it is not proof of financial safety.")

f = da.forecasts_for(inst.unitid)
p = da.predictions()
med = p.groupby("origin_year").display_risk2.median().rename("median_risk").reset_index()
cut = p[p.top_decile.astype(bool)].groupby("origin_year").display_risk2.min().rename("cutoff").reset_index()
st.plotly_chart(charts.trajectory_chart(f, med, cut, inst.event_date), width="stretch")
st.caption("Each origin uses a separate model trained only on data observable before that origin. "
           "Cohort median and threshold are computed within each origin's scored cohort.")

st.markdown("##### Key model contributions")
adv, fav = top_factors(contrib)
a, b = st.columns(2)
for col, part, title, color in ((a, adv, "Adverse (raise estimated risk)", ui.ADVERSE), (b, fav, "Favorable (lower estimated risk)", ui.FAVORABLE)):
    col.markdown(f"<span style='color:{color};font-weight:600'>{'▲' if part is adv else '▼'} {title}</span>", unsafe_allow_html=True)
    if part.empty:
        col.caption("None above the display threshold (|β·z| ≥ 0.05).")
    for _, r in part.iterrows():
        m = FEATURES[r.feature]
        col.markdown(f"- **{m['label']}**: {m['fmt'](r.raw_value)}{' (imputed)' if r.imputed else ''} · "
                     f"cohort median {m['fmt'](r.peer_median)} · {r.contribution:+.2f} log-odds")
st.caption("See *Explainable Risk Analysis* for the full decomposition. Contributions are log-odds, not percentage points.")

md = assessment_markdown(inst, fc, contrib, da.manifest()["built"])
st.download_button("Download institution assessment (Markdown)", md, file_name=f"assessment_{inst.unitid}_{fc['mode']}_{fc.origin_year}.md",
                   mime="text/markdown")
