"""Download builders (the PDF reports are in services/report_pdf.py): financial history (CSV / Excel), feature values, comparison tables,
aggregate sector statistics and documentation. Only one institution (or at most five compared institutions)
is exported at a time: there is deliberately no bulk export of named institution risk scores."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from services.feature_meta import FEATURES, ORDER

MAX_COMPARE = 5
FIN_LABELS = {
    "total_revenue": ("Total revenue incl. investment return", "USD", "F2D16"),
    "total_expenses": ("Total expenses", "USD", "F2E131"),
    "endowment_eoy": ("Endowment, end of year", "USD", "F2H02"),
    "total_assets": ("Total assets", "USD", "F2A02"),
    "total_liabilities": ("Total liabilities", "USD", "F2A03"),
    "unrestricted_net_assets": ("Unrestricted net assets", "USD", "F2A04"),
    "total_net_assets": ("Total net assets", "USD", "F2A06"),
    "tuition_revenue_net": ("Net tuition and fees", "USD", "F2D01"),
    "investment_return": ("Investment return", "USD", "F2D10"),
    "tuition_allowances": ("Allowances applied to tuition", "USD", "F2C08"),
    "fall_enrollment": ("Fall enrollment", "students", "EF: EFTOTLT, EFALEVEL=1"),
    "fall_first_time": ("First-time students (fall)", "students", "EF: EFTOTLT, EFALEVEL=4"),
    "annual_enrollment": ("12-month enrollment", "students", "EFFY: EFYTOTLT, EFFYLEV=1"),
}
PROVENANCE = ("Source: IPEDS (NCES) Finance F2, Fall Enrollment, Completions, 12-month Enrollment and Institutional "
              "Characteristics files, final release values, FY2012-FY2024; verified closure/merger records. "
              "Values are nominal US dollars as reported. Blank = not reported (never interpolated).")


def financial_history(fin: pd.DataFrame, unitid: int) -> pd.DataFrame:
    d = fin[fin.unitid == unitid].sort_values("year")
    out = pd.DataFrame({"unitid": d.unitid, "fiscal_or_fall_year": d.year,
                        "finance_reported": d.has_f2.astype(bool), "fall_enrollment_reported": d.has_ef.astype(bool),
                        "finance_has_imputed_items": d.fin_any_core_imputed.astype("boolean"),
                        "eligible_for_research_population": d.eligible.astype(bool)})
    for c, (lab, unit, src) in FIN_LABELS.items():
        out[f"{lab} [{unit}; {src}]"] = d[c].values
    return out.reset_index(drop=True)


def feature_values(contrib: pd.DataFrame, fc: pd.Series) -> pd.DataFrame:
    rows = []
    for f in ORDER:
        r = contrib[contrib.feature == f].iloc[0]
        m = FEATURES[f]
        rows.append({"feature": f, "label": m["label"], "unit": m["unit"], "observation_year": f"FY{int(fc.predictor_year)}",
                     "forecast_origin": int(fc.origin_year), "value_raw": r.raw_value, "value_display": m["fmt"](r.raw_value),
                     "missing_imputed": bool(r.imputed), "capped_winsorized": bool(r.winsorized),
                     "same_origin_cohort_median": r.peer_median, "training_reference": r.train_reference,
                     "model_contribution_log_odds": r.contribution, "limitations": m["limits"]})
    return pd.DataFrame(rows)


def comparison_table(sel: pd.DataFrame, con: pd.DataFrame) -> pd.DataFrame:
    """sel: up to MAX_COMPARE prediction rows of one mode/origin; con: their contribution rows."""
    if len(sel) > MAX_COMPARE:
        raise ValueError(f"at most {MAX_COMPARE} institutions can be compared")
    if sel[["mode", "origin_year"]].drop_duplicates().shape[0] > 1:
        raise ValueError("compared institutions must share one forecast origin")
    rows = []
    for _, s in sel.iterrows():
        row = {"institution": s.institution_name, "state": s.state, "unitid": int(s.unitid),
               "forecast_origin": int(s.origin_year), "predictor_year": f"FY{int(s.predictor_year)}",
               "one_year_probability": s.display_hazard_y1, "two_year_probability": s.display_risk2,
               "percentile_in_full_cohort": round(float(s.percentile), 1), "top_decile": bool(s.top_decile),
               "features_observed_of_21": int(s.n_features_observed)}
        c = con[con.unitid == s.unitid].set_index("feature")
        for f in ORDER:
            row[f"{FEATURES[f]['label']} [{FEATURES[f]['unit']}]"] = c.raw_value.get(f, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def sector_statistics(pred: pd.DataFrame, min_cell: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate statistics only (no institution names). State medians suppressed below min_cell."""
    by_origin = pred.groupby(["mode", "origin_year"]).agg(
        institutions_scored=("unitid", "size"), top_decile_flags=("top_decile", "sum"),
        median_two_year_probability=("display_risk2", "median"),
        p25=("display_risk2", lambda s: s.quantile(.25)), p75=("display_risk2", lambda s: s.quantile(.75)),
        p90=("display_risk2", lambda s: s.quantile(.90)),
        observed_event_rows=("observed_y2", lambda s: int((s == 1).sum()))).reset_index()
    st = pred.groupby(["mode", "origin_year", "state"]).agg(
        institutions_scored=("unitid", "size"), top_decile_flags=("top_decile", "sum"),
        median_two_year_probability=("display_risk2", "median")).reset_index()
    st.loc[st.institutions_scored < min_cell, "median_two_year_probability"] = np.nan
    st["note"] = np.where(st.institutions_scored < min_cell, f"median suppressed (< {min_cell} institutions)", "")
    return by_origin, st


def excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()
