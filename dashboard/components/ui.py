"""Shared layout: header, disclaimer, sidebar institution/origin selection, styling."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from services import data_access as da
from services.assessment import DISCLAIMER
from services.institution_registry import search

NAVY, SLATE, MUTED = "#1F2A44", "#475569", "#64748B"
ADVERSE, FAVORABLE, NEUTRAL = "#C4320A", "#00875F", "#98A2B3"

CSS = f"""
<style>
.block-container {{padding-top: 3.2rem; max-width: 1250px;}}
h1, h2, h3 {{color: {NAVY};}}
.cfdm-title {{font-size: 1.55rem; font-weight: 700; color: {NAVY}; margin: 0;}}
.cfdm-sub {{color: {SLATE}; margin: 0 0 .2rem 0; font-size: .98rem;}}
.cfdm-author {{color: {MUTED}; font-size: .8rem; margin-bottom: .6rem;}}
.cfdm-disclaimer {{border-left: 4px solid {SLATE}; background: #F1F5F9; padding: .55rem .8rem; font-size: .86rem; color: #334155; margin: .3rem 0 1rem 0;}}
.cfdm-card {{border: 1px solid #E2E8F0; border-radius: 8px; padding: .7rem .9rem; background: #FFFFFF; height: 100%;}}
.cfdm-card .k {{color: {MUTED}; font-size: .78rem; text-transform: uppercase; letter-spacing: .03em;}}
.cfdm-card .v {{color: {NAVY}; font-size: 1.45rem; font-weight: 650; line-height: 1.25;}}
.cfdm-card .s {{color: {MUTED}; font-size: .78rem;}}
.cfdm-flag {{display:inline-block; padding: .1rem .5rem; border-radius: 4px; font-size: .8rem; font-weight: 600;}}
.cfdm-outcome {{border: 1px solid #CBD5E1; background: #F8FAFC; padding: .55rem .8rem; border-radius: 6px; font-size: .88rem;}}
</style>
"""


def header():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<p class="cfdm-title">College Financial Distress Monitor</p>'
                '<p class="cfdm-sub">An Explainable Early-Warning System for U.S. Private Nonprofit Colleges</p>'
                '<p class="cfdm-author">Rohan Reddy Solipuram · Worcester Polytechnic Institute | M.S. Financial Technology | '
                'Independent Study 2026 · Supervised by Professor Kwamie Dunbar</p>', unsafe_allow_html=True)


def disclaimer():
    st.markdown(f'<div class="cfdm-disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def card(col, key, value, sub=""):
    col.markdown(f'<div class="cfdm-card"><div class="k">{key}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


DEFAULT_QUERY = "Birmingham"


def sidebar_selection():
    """Institution search (name, former name, state code or UNITID) and forecast-origin selector.
    Stores unitid, mode and origin in st.session_state."""
    reg = da.registry()
    with st.sidebar:
        st.markdown("### Institution")
        # a selection made elsewhere (landing page, compare page) is applied before the widgets are drawn
        if "pending_unitid" in st.session_state:
            u = st.session_state.pop("pending_unitid")
            st.session_state["query"] = str(u)
            st.session_state["unitid"] = u
        st.session_state.setdefault("query", DEFAULT_QUERY)
        q = st.text_input("Search by name, former name, state code or UNITID", key="query")
        res = search(reg, q, limit=60)
        if res.empty:
            st.info("No institution in the IPEDS directory (2012–2025) matches this search.")
            st.session_state["unitid"] = None
            return
        labels = dict(zip(res.unitid.astype(int), res.search_label))
        ids = list(labels)
        cur = st.session_state.get("unitid")
        idx = ids.index(cur) if cur in ids else 0
        # options are UNITIDs, so a new result list never shows a stale label
        pick = st.selectbox(f"{len(res)} match{'es' if len(res) != 1 else ''} (state · UNITID shown to disambiguate)",
                            ids, index=idx, format_func=lambda u: labels[u], key=f"pick_{hash(tuple(ids))}")
        st.session_state["unitid"] = int(pick)
        opts = da.options_for(st.session_state["unitid"])
        if opts:
            lab = {f"{m}:{o}": text for m, o, text in opts}
            keys = list(lab)
            prev = st.session_state.get("origin_key")
            j = keys.index(prev) if prev in keys else 0
            k = st.selectbox("Forecast origin", keys, index=j, format_func=lambda s: lab[s], key=f"origin_{pick}")
            st.session_state["origin_key"] = k
            m, o = k.split(":")
            st.session_state["mode"], st.session_state["origin"] = m, int(o)
        else:
            st.session_state["mode"] = st.session_state["origin"] = None
            st.caption("No validated model estimate is available for this institution.")
        st.divider()
        m = da.manifest()
        st.caption(f"Research run `{m['primary_run']}` · application forecast origin {m['latest_origin']} · "
                   f"status as of {m['status_date']}. Data: IPEDS FY2012–FY2024; verified events.")


def current():
    u = st.session_state.get("unitid")
    if u is None:
        return None, None, None
    inst = da.institution(u)
    mode, origin = st.session_state.get("mode"), st.session_state.get("origin")
    fc = da.forecast(u, mode, origin) if mode else None
    return inst, fc, (da.contributions_for(u, mode, origin) if fc is not None else pd.DataFrame())


def institution_banner(inst):
    alt = f" · formerly/also: {inst.alternative_names}" if inst.alternative_names else ""
    st.markdown(f"#### {inst.institution_name}")
    ctl = f"{inst.control} (latest directory)" if inst.control_changed else inst.control
    st.caption(f"UNITID {inst.unitid} · {inst.state} · {ctl} · {inst.level} · in IPEDS directory "
               f"{inst.first_directory_year}–{inst.last_directory_year}{alt}")
    if inst.control_changed:
        st.caption(f"Institutional control by directory year: {inst.control_history}. Model estimates exist only for years in "
                   "which the institution was private not-for-profit and eligible.")


def out_of_scope(inst):
    st.warning("**No validated model estimate is available for this institution.** "
               + (inst.exclusion_reason or inst.latest_forecast_status)
               + ". The model was developed and validated only for U.S. private not-for-profit four-year institutions "
               "with trailing median fall enrollment of 250–5,000 (with the research exclusions); scores are not "
               "extrapolated to other institutions.")


def fmt_pct(x, d=1):
    return "—" if pd.isna(x) else f"{100 * x:.{d}f}%"


def fmt_money(x):
    return "—" if pd.isna(x) else ("−" if x < 0 else "") + f"${abs(x) / 1e6:,.1f}M"


def select_institution(unitid: int, page: str | None = None):
    """Select an institution from any page and optionally open another page."""
    st.session_state["pending_unitid"] = int(unitid)
    st.session_state.pop("origin_key", None)
    if page:
        st.switch_page(page)
    st.rerun()


def freshness_box():
    m = da.manifest()
    st.info(
        "**About the data.** The dashboard is interactive, but its data and predictions are precomputed: there is nothing "
        "to upload and no model is trained while you use it. Financial and enrollment data come from IPEDS (FY2012–FY2024, "
        "final releases). The latest application forecast uses **FY2024** financial predictors (the most recent IPEDS "
        "release) and covers **1 January 2026 – 31 December 2027**; it has **not** been prospectively validated. Historical "
        f"estimates are the saved research predictions for 2018–2025. Institution status is as of {m['status_date']}. "
        "Updating the data requires a separate, controlled research pipeline; the dashboard never retrains or ingests "
        "data automatically.")


def share_below(fc) -> float:
    """Plain-language position: % of the same-origin cohort with a strictly lower estimate is approximated by the
    share at or below minus the institution itself (ties are negligible for continuous estimates)."""
    n = float(fc.cohort_size)
    return max(0.0, (fc.percentile / 100.0 * n - 1.0) / n * 100.0)


def report_downloads(inst, fc, cols, primary: bool = False):
    """The two PDF reports, generated on click (deferred) so pages stay fast."""
    from services.report_pdf import detailed_assessment_pdf, executive_brief_pdf
    mode, origin = (fc["mode"], int(fc.origin_year)) if fc is not None else (None, None)
    tag = f"{inst.unitid}_{origin}" if fc is not None else f"{inst.unitid}"
    cols[0].download_button("Executive Brief (PDF, 1 page)",
                            lambda: executive_brief_pdf(da.report_context(int(inst.unitid), mode, origin)),
                            file_name=f"executive_brief_{tag}.pdf", mime="application/pdf", width="stretch",
                            type="primary" if primary else "secondary", on_click="ignore")
    cols[1].download_button("Detailed Financial Health Assessment (PDF)",
                            lambda: detailed_assessment_pdf(da.report_context(int(inst.unitid), mode, origin)),
                            file_name=f"financial_health_assessment_{tag}.pdf", mime="application/pdf",
                            width="stretch", on_click="ignore")
