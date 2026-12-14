"""Phase 4 — feature engineering (raw, untransformed features; scaling/winsorizing/imputation are
fitted on training data only inside the model pipelines).

All features for panel year t use observations dated <= t only. Rolling and streak features are
computed on the *calendar* sequence of years: a missing year breaks a streak / leaves a lag
undefined (NaN), it is never bridged with a later observation.

Usage:  python -m src.features.build_features
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

BASELINE = ["operating_margin", "tuition_dependence", "log_endowment", "stem_share", "business_share",
            "health_share", "log_enrollment", "enroll_decline_streak", "deficit_streak",
            "net_tuition_per_student"]
ENHANCED_NEW = ["core_operating_margin", "core_margin_volatility_3y", "cumulative_core_deficit_3y",
                "liabilities_to_assets", "unrestricted_na_to_expenses", "endowment_to_expenses",
                "revenue_expense_growth_gap", "tuition_discount_rate", "enroll_change_3y",
                "first_time_change_1y", "annual_enrollment_change_1y"]
ENHANCED = BASELINE + ENHANCED_NEW

DEFINITIONS = {
    "operating_margin": ("Baseline (Nischal)", "(F2D16 - F2E131) / F2D16. NOTE: F2D16 includes investment return, so this is a total margin, not a pure operating margin.", "winsorized 1/99 pct (train)"),
    "tuition_dependence": ("Baseline (Nischal)", "F2D01 (net tuition & fees) / F2D16", "winsorized 1/99 pct (train)"),
    "log_endowment": ("Baseline (Nischal)", "ln(1 + max(F2H02, 0)); missing if F2H02 not reported", ""),
    "stem_share": ("Baseline (Nischal)", "first-major completions in DHS STEM CIPs / all first-major completions (CIP 99 excluded)", ""),
    "business_share": ("Baseline (Nischal)", "CIP 52 completions / total", ""),
    "health_share": ("Baseline (Nischal)", "CIP 51 completions / total", ""),
    "log_enrollment": ("Baseline (Nischal)", "ln(1 + fall enrollment EFTOTLT at EFALEVEL=1)", ""),
    "enroll_decline_streak": ("Baseline (Nischal)", "consecutive years up to t with fall enrollment below prior year (gap breaks streak)", ""),
    "deficit_streak": ("Baseline (Nischal)", "consecutive years up to t with F2D16 - F2E131 < 0 (gap breaks streak)", ""),
    "net_tuition_per_student": ("Baseline (Nischal)", "F2D01 / fall enrollment, USD", "winsorized 1/99 pct (train)"),
    "core_operating_margin": ("Enhanced: profitability", "(F2D16 - F2D10 - F2E131) / (F2D16 - F2D10): margin excluding investment return", "winsorized 1/99 pct (train)"),
    "core_margin_volatility_3y": ("Enhanced: profitability", "std. dev. of core_operating_margin over t-2..t (all 3 years required)", "winsorized 1/99 pct (train)"),
    "cumulative_core_deficit_3y": ("Enhanced: profitability", "sum over t-2..t of (core revenue - expenses) / expenses_t (all 3 years required)", "winsorized 1/99 pct (train)"),
    "liabilities_to_assets": ("Enhanced: leverage/solvency", "F2A03 / F2A02", "winsorized 1/99 pct (train)"),
    "unrestricted_na_to_expenses": ("Enhanced: liquidity PROXY", "F2A04 / F2E131. Unrestricted net assets include net plant, so this is a solvency-based PROXY for available resources, not cash liquidity", "winsorized 1/99 pct (train)"),
    "endowment_to_expenses": ("Enhanced: cushion", "F2H02 / F2E131 (missing endowment -> NaN)", "winsorized 1/99 pct (train)"),
    "revenue_expense_growth_gap": ("Enhanced: growth", "log growth of core revenue (F2D16-F2D10) minus log growth of F2E131, t vs t-1", "winsorized 1/99 pct (train)"),
    "tuition_discount_rate": ("Enhanced: revenue", "F2C08 / (F2D01 + F2C08): institutional allowances as share of gross tuition", "winsorized 1/99 pct (train)"),
    "enroll_change_3y": ("Enhanced: demand", "ln(fall_t / fall_{t-3})", "winsorized 1/99 pct (train)"),
    "first_time_change_1y": ("Enhanced: demand", "ln((1+first-time fall_t) / (1+first-time fall_{t-1})), EFALEVEL=4", "winsorized 1/99 pct (train)"),
    "annual_enrollment_change_1y": ("Enhanced: demand", "ln(EFFY_t / EFFY_{t-1}): 12-month headcount (July-June), kept separate from fall enrollment", "winsorized 1/99 pct (train)"),
}


def sdiv(a, b):
    """Safe division: NaN when the denominator is 0, negative-zero or missing (no epsilon)."""
    b = b.where(b != 0)
    return a / b


def lag(df: pd.DataFrame, col: str, k: int) -> pd.Series:
    """Value of `col` at calendar year t-k for the same unitid (NaN if that year is absent)."""
    key = df[["unitid", "year"]].copy()
    key["year"] = key["year"] - k
    src = df[["unitid", "year", col]]
    return key.merge(src, on=["unitid", "year"], how="left")[col].values


def streak(df: pd.DataFrame, flag_col: str) -> pd.Series:
    """Run length of consecutive True up to t across consecutive calendar years.
    Missing flag (NaN) -> streak is NaN for that year and restarts afterwards."""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.sort_values(["unitid", "year"]).groupby("unitid"):
        run, prev_year = 0, None
        for idx, (yr, f) in zip(g.index, zip(g.year, g[flag_col])):
            if prev_year is not None and yr != prev_year + 1:
                run = 0
            if pd.isna(f):
                out[idx] = np.nan
                run = 0
            else:
                run = run + 1 if f else 0
                out[idx] = run
            prev_year = yr
    return out


def build(panel: pd.DataFrame) -> pd.DataFrame:
    d = panel.sort_values(["unitid", "year"]).reset_index(drop=True).copy()
    rev, exp_ = d.total_revenue, d.total_expenses
    core_rev = rev - d.investment_return
    d["net_income"] = rev - exp_
    # ---- baseline (Nischal definitions) ---------------------------------------------------
    d["operating_margin"] = sdiv(rev - exp_, rev)
    d["tuition_dependence"] = sdiv(d.tuition_revenue_net, rev)
    d["log_endowment"] = np.log1p(d.endowment_eoy.clip(lower=0))
    tot_c = d.total_completions.where(d.total_completions > 0)
    for b in ["stem", "business", "health"]:
        d[f"{b}_share"] = d[f"{b}_completions"] / tot_c
    d["log_enrollment"] = np.log1p(d.fall_enrollment)
    d["fall_prev"] = lag(d, "fall_enrollment", 1)
    decl = (d.fall_enrollment < d.fall_prev).astype(float)
    decl[d.fall_enrollment.isna() | pd.isna(d.fall_prev)] = np.nan
    # first observed year, or first year after a gap: no comparable prior year -> streak restarts
    # at 0 (mirrors Nischal's first-year construction; a gap is never bridged)
    decl[d.fall_enrollment.notna() & pd.isna(d.fall_prev)] = 0.0
    d["_decl"] = decl
    d["enroll_decline_streak"] = streak(d, "_decl")
    deficit = (d.net_income < 0).astype(float)
    deficit[d.net_income.isna()] = np.nan
    d["_def"] = deficit
    d["deficit_streak"] = streak(d, "_def")
    d["net_tuition_per_student"] = sdiv(d.tuition_revenue_net, d.fall_enrollment)
    # ---- enhanced -------------------------------------------------------------------------
    d["core_operating_margin"] = sdiv(core_rev - exp_, core_rev.where(core_rev > 0))
    d["_core_surplus_ratio"] = sdiv(core_rev - exp_, exp_)
    m1, m2 = lag(d, "core_operating_margin", 1), lag(d, "core_operating_margin", 2)
    d["core_margin_volatility_3y"] = np.nanstd(np.vstack([d.core_operating_margin, m1, m2]), axis=0, ddof=1)
    d.loc[np.isnan(np.vstack([d.core_operating_margin, m1, m2])).any(axis=0), "core_margin_volatility_3y"] = np.nan
    d["_core_surplus"] = core_rev - exp_
    s1, s2 = lag(d, "_core_surplus", 1), lag(d, "_core_surplus", 2)
    d["cumulative_core_deficit_3y"] = sdiv(d._core_surplus + s1 + s2, exp_)
    d["liabilities_to_assets"] = sdiv(d.total_liabilities, d.total_assets.where(d.total_assets > 0))
    d["unrestricted_na_to_expenses"] = sdiv(d.unrestricted_net_assets, exp_)
    d["endowment_to_expenses"] = sdiv(d.endowment_eoy.clip(lower=0), exp_)
    d["_core_rev"] = core_rev
    cr1, ex1 = lag(d, "_core_rev", 1), lag(d, "total_expenses", 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_rev = np.log(np.where((core_rev > 0) & (cr1 > 0), core_rev / cr1, np.nan))
        g_exp = np.log(np.where((exp_ > 0) & (ex1 > 0), exp_ / ex1, np.nan))
        d["revenue_expense_growth_gap"] = g_rev - g_exp
        d["tuition_discount_rate"] = sdiv(d.tuition_allowances, d.tuition_revenue_net + d.tuition_allowances)
        f3 = lag(d, "fall_enrollment", 3)
        d["enroll_change_3y"] = np.log(np.where((d.fall_enrollment > 0) & (f3 > 0), d.fall_enrollment / f3, np.nan))
        ft1 = lag(d, "fall_first_time", 1)
        d["first_time_change_1y"] = np.log((1 + d.fall_first_time) / (1 + ft1))
        a1 = lag(d, "annual_enrollment", 1)
        d["annual_enrollment_change_1y"] = np.log(np.where((d.annual_enrollment > 0) & (a1 > 0), d.annual_enrollment / a1, np.nan))
    d["fin_missing"] = ~d.has_f2
    d = d.drop(columns=[c for c in d.columns if c.startswith("_")] + ["fall_prev"])
    return d


def main() -> None:
    panel = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet")
    d = build(panel[panel.year <= 2024])
    keys = ["unitid", "year", "institution_name", "state", "eligible", "fin_missing", "data_availability_date"]
    d[keys + BASELINE].to_parquet(ROOT / "data/processed/baseline_features.parquet", index=False)
    d[keys + ENHANCED].to_parquet(ROOT / "data/processed/enhanced_features.parquet", index=False)
    e = d[d.eligible]
    cov = e.groupby("year")[ENHANCED].apply(lambda g: g.notna().mean().round(3))
    cov.to_csv(ROOT / "results/tables/feature_coverage.csv")
    pd.DataFrame([dict(feature=k, group=v[0], definition=v[1], transformation=v[2],
                       set="baseline" if k in BASELINE else "enhanced")
                  for k, v in DEFINITIONS.items()]).to_csv(ROOT / "results/tables/feature_definitions.csv", index=False)
    print(cov.T.to_string())
    print(e[ENHANCED].describe().T[["count", "mean", "50%", "min", "max"]].to_string())


if __name__ == "__main__":
    main()
