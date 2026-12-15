"""Cached, read-only access to the precomputed dashboard artifacts (dashboard/artifacts/).
The running application never imports the research code and never fits a model."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ART = Path(__file__).resolve().parents[1] / "artifacts"


@st.cache_data(show_spinner=False)
def registry() -> pd.DataFrame:
    return pd.read_parquet(ART / "registry.parquet")


@st.cache_data(show_spinner=False)
def predictions() -> pd.DataFrame:
    return pd.read_parquet(ART / "predictions.parquet")


@st.cache_data(show_spinner=False)
def contributions() -> pd.DataFrame:
    return pd.read_parquet(ART / "contributions.parquet")


@st.cache_data(show_spinner=False)
def financials() -> pd.DataFrame:
    return pd.read_parquet(ART / "financials.parquet")


@st.cache_data(show_spinner=False)
def coverage() -> pd.DataFrame:
    return pd.read_csv(ART / "coverage_summary.csv")


@st.cache_data(show_spinner=False)
def model_fits() -> pd.DataFrame:
    return pd.read_csv(ART / "model_fits.csv")


@st.cache_data(show_spinner=False)
def fit_checks() -> pd.DataFrame:
    return pd.read_csv(ART / "model_fit_checks.csv")


@st.cache_data(show_spinner=False)
def research() -> dict:
    return json.loads((ART / "research_metrics.json").read_text())


@st.cache_data(show_spinner=False)
def manifest() -> dict:
    return json.loads((ART / "build_manifest.json").read_text())


def institution(unitid: int) -> pd.Series:
    r = registry()
    return r[r.unitid == unitid].iloc[0]


def forecasts_for(unitid: int) -> pd.DataFrame:
    p = predictions()
    return p[p.unitid == unitid].sort_values("origin_year")


def forecast(unitid: int, mode: str, origin: int) -> pd.Series | None:
    p = predictions()
    hit = p[(p.unitid == unitid) & (p["mode"] == mode) & (p.origin_year == origin)]
    return None if hit.empty else hit.iloc[0]


def contributions_for(unitid: int, mode: str, origin: int) -> pd.DataFrame:
    c = contributions()
    return c[(c.unitid == unitid) & (c["mode"] == mode) & (c.origin_year == origin)].copy()


def cohort(mode: str, origin: int) -> pd.DataFrame:
    p = predictions()
    return p[(p["mode"] == mode) & (p.origin_year == origin)]


def options_for(unitid: int) -> list[tuple[str, int, str]]:
    """(mode, origin, label) for every forecast available for this institution, latest first."""
    f = forecasts_for(unitid).sort_values("origin_year", ascending=False)
    return [(r["mode"], int(r.origin_year),
             f"{int(r.origin_year)} · {'forecast' if r['mode'] == 'latest' else 'historical'} (FY{int(r.predictor_year)})")
            for _, r in f.iterrows()]


BANDS = ["< 500", "500–999", "1,000–2,499", "2,500–4,999", "5,000+", "not reported"]


def cohort_with_size(mode: str, origin: int) -> pd.DataFrame:
    """Same-origin cohort with fall enrollment (from the model's own log-enrollment input) and a size band."""
    import math

    import numpy as np
    coh = cohort(mode, origin).copy()
    c = contributions()
    enr = c[(c["mode"] == mode) & (c.origin_year == origin) & (c.feature == "log_enrollment")].set_index("unitid").raw_value
    coh["enrollment"] = coh.unitid.map(enr).map(lambda x: math.expm1(x) if pd.notna(x) else np.nan)
    coh["size_band"] = pd.cut(coh.enrollment, [0, 500, 1000, 2500, 5000, np.inf], right=False,
                              labels=BANDS[:5]).astype(str).replace("nan", "not reported")
    return coh


def report_context(unitid: int, mode: str | None, origin: int | None):
    """Inputs of the PDF reports for one institution and forecast (read-only; nothing is recomputed)."""
    from services.report_text import build_context
    inst = institution(unitid)
    fc = forecast(unitid, mode, origin) if mode is not None else None
    con = contributions()
    coh = con[(con["mode"] == mode) & (con.origin_year == origin)] if fc is not None else con.iloc[0:0]
    return build_context(inst, fc, coh[coh.unitid == unitid], coh, cohort(mode, origin) if fc is not None else None,
                         financials(), research(), manifest())
