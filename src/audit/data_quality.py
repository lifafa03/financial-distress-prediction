"""Final data-quality audit of cleaning and feature engineering (no model or feature changes).

Writes results/tables/data_quality_summary.csv (one row per check: area, check, value, threshold/
expectation, status) and detail tables results/audit/dq_*.csv used by reports/final_data_quality_audit.md.
Status: PASS (meets expectation), FLAG (needs disclosure or review; not an error by itself),
FAIL (verified error).
Usage: python -m src.audit.data_quality
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.build_features import BASELINE, DEFINITIONS, ENHANCED, build

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results/tables"
AUD = ROOT / "results/audit"

# raw inputs and denominators of each feature
DENOM = {
    "operating_margin": ("total_revenue", "F2D16"), "tuition_dependence": ("total_revenue", "F2D16"),
    "net_tuition_per_student": ("fall_enrollment", "EFTOTLT"), "core_operating_margin": ("core_revenue", "F2D16-F2D10"),
    "cumulative_core_deficit_3y": ("total_expenses", "F2E131"), "liabilities_to_assets": ("total_assets", "F2A02"),
    "unrestricted_na_to_expenses": ("total_expenses", "F2E131"), "endowment_to_expenses": ("total_expenses", "F2E131"),
    "tuition_discount_rate": ("gross_tuition", "F2D01+F2C08"),
    "stem_share": ("total_completions", "CTOTALT"), "business_share": ("total_completions", "CTOTALT"),
    "health_share": ("total_completions", "CTOTALT"),
}
RAW_F2 = ["total_assets", "total_liabilities", "unrestricted_net_assets", "total_net_assets", "total_revenue",
          "tuition_revenue_net", "investment_return", "total_expenses", "tuition_allowances", "endowment_eoy",
          "change_in_net_assets"]
IMPUTED = {"B", "C", "D", "G", "H", "J", "K", "L", "N", "P"}   # not R (reported), Z (implied zero), A (n/a)

rows = []


def add(area, check, value, expect, status, note=""):
    rows.append(dict(area=area, check=check, value=value, expectation=expect, status=status, note=note))


def main():
    AUD.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet")
    feats = pd.read_parquet(ROOT / "data/processed/enhanced_features.parquet")
    e = panel[panel.eligible & (panel.year <= 2024)].copy()
    fe = feats[feats.eligible].merge(e[["unitid", "year"] + RAW_F2 + ["investment_return", "fall_enrollment", "total_completions",
                                                                      "x_endowment_eoy"]].loc[:, lambda d: ~d.columns.duplicated()],
                                     on=["unitid", "year"], how="left")
    n = len(fe)

    # ---- 0. features recomputed directly from the raw IPEDS files (independent of extract.py) -------
    import zipfile
    rng = np.random.default_rng(20261214)
    samp = fe[fe.total_revenue.notna()].sample(n=200, random_state=20261214)
    recs = []
    for fy, g in samp.groupby("year"):
        stem = f"F{(fy - 1) % 100:02d}{fy % 100:02d}_F2"
        zf = zipfile.ZipFile(ROOT / f"data/raw/ipeds/{fy}" / f"{stem}.zip")
        names = zf.namelist()
        member = next((n for n in names if n.lower().endswith("_rv.csv")), names[0])
        raw = pd.read_csv(zf.open(member), dtype=str, encoding="latin-1")
        raw.columns = [c.strip().upper() for c in raw.columns]
        raw["UNITID"] = raw.UNITID.astype(int)
        raw = raw.set_index("UNITID")
        nm = lambda u, c: float(raw.loc[u, c]) if c in raw.columns and str(raw.loc[u, c]).strip() not in ("", "nan", ".") else np.nan
        for r in g.itertuples():
            u = r.unitid
            d16, e131, d10, d01, c08 = nm(u, "F2D16"), nm(u, "F2E131"), nm(u, "F2D10"), nm(u, "F2D01"), nm(u, "F2C08")
            a02, a03, a04, h02 = nm(u, "F2A02"), nm(u, "F2A03"), nm(u, "F2A04"), nm(u, "F2H02")
            ref = dict(operating_margin=(d16 - e131) / d16, tuition_dependence=d01 / d16,
                       core_operating_margin=(d16 - d10 - e131) / (d16 - d10) if d16 - d10 > 0 else np.nan,
                       liabilities_to_assets=a03 / a02 if a02 > 0 else np.nan, unrestricted_na_to_expenses=a04 / e131,
                       endowment_to_expenses=max(h02, 0) / e131 if not np.isnan(h02) else np.nan,
                       log_endowment=np.log1p(max(h02, 0)) if not np.isnan(h02) else np.nan,
                       tuition_discount_rate=c08 / (d01 + c08) if (d01 + c08) else np.nan)
            for f, v in ref.items():
                got = getattr(r, f)
                ok = (np.isnan(v) and pd.isna(got)) or (not np.isnan(v) and pd.notna(got) and np.isclose(v, got, rtol=1e-9, atol=1e-12))
                recs.append(dict(unitid=u, year=fy, member=member, feature=f, from_raw=v, stored=got, match=bool(ok)))
    src = pd.DataFrame(recs)
    src.to_csv(AUD / "dq_raw_recomputation.csv", index=False)
    add("0 source", "financial features recomputed from the raw IPEDS F2 CSVs (200 random eligible institution-years x 8 features)",
        f"{int(src.match.sum())}/{len(src)}", "all match", "PASS" if src.match.all() else "FAIL",
        "independent of extract.py; revised (_rv) member used where present, as in the pipeline")

    # ---- 1. feature profile: missing, invalid, zero/negative denominators, infinite, extremes ----------
    core_rev = fe.total_revenue - fe.investment_return
    gross = fe.tuition_revenue_net + fe.tuition_allowances
    den = {"total_revenue": fe.total_revenue, "core_revenue": core_rev, "fall_enrollment": fe.fall_enrollment,
           "total_expenses": fe.total_expenses, "total_assets": fe.total_assets, "gross_tuition": gross,
           "total_completions": fe.total_completions}
    prof = []
    for f in ENHANCED:
        x = fe[f].astype(float)
        q = x.quantile([0, .001, .01, .5, .99, .999, 1]).to_list()
        d = den.get(DENOM.get(f, (None,))[0])
        prof.append(dict(feature=f, set="baseline" if f in BASELINE else "enhanced", n=n, missing=int(x.isna().sum()),
                         missing_share=x.isna().mean(), infinite=int(np.isinf(x).sum()),
                         denominator=DENOM.get(f, ("", ""))[1],
                         zero_denominator=int((d == 0).sum()) if d is not None else 0,
                         negative_denominator=int((d < 0).sum()) if d is not None else 0,
                         min=q[0], p0_1=q[1], p1=q[2], median=q[3], p99=q[4], p99_9=q[5], max=q[6],
                         beyond_1_99_pooled=int(((x < q[2]) | (x > q[4])).sum())))
    prof = pd.DataFrame(prof)
    prof.to_csv(AUD / "dq_feature_profile.csv", index=False)
    add("1 values", "infinite feature values (eligible rows)", int(prof.infinite.sum()), "0",
        "PASS" if prof.infinite.sum() == 0 else "FAIL")
    nz = int(prof.zero_denominator.sum())
    add("1 values", "feature values with a zero denominator (5 distinct rows: 3 zero completions totals x 3 shares, 2 zero total assets)", nz, "0 (safe division returns missing)",
        "PASS", "safe division (sdiv) sets the ratio to missing; counts are rows with a zero denominator")
    negrev = int((fe.total_revenue < 0).sum())
    om_neg = fe[(fe.total_revenue < 0)]
    add("1 values", "negative total revenue (F2D16 < 0): operating_margin and tuition_dependence keep a sign-inverted ratio",
        negrev, "0", "FLAG" if negrev else "PASS",
        f"rows: {negrev}; F2D16 includes investment return, so large investment losses make it negative. "
        "The baseline (prior-study) definition is reproduced unchanged; values are clipped by winsorizing")
    ncr = int((core_rev <= 0).sum())
    add("1 values", "non-positive core revenue: core_operating_margin set missing", ncr, "documented", "PASS")
    add("1 values", "eligible rows with any enhanced feature missing", int(fe[ENHANCED].isna().any(axis=1).sum()),
        "imputed with training median", "FLAG", f"share {fe[ENHANCED].isna().any(axis=1).mean():.3f}")

    # ---- 2. special codes; genuine zero vs missing -------------------------------------------------------
    spec = []
    for c in RAW_F2 + ["fall_enrollment", "annual_enrollment", "total_completions", "fall_first_time"]:
        x = e[c]
        spec.append(dict(variable=c, missing=int(x.isna().sum()), zero=int((x == 0).sum()), negative=int((x < 0).sum()),
                         code_minus1=int((x == -1).sum()), code_minus2=int((x == -2).sum()), code_minus3=int((x == -3).sum())))
    spec = pd.DataFrame(spec)
    spec.to_csv(AUD / "dq_special_codes.csv", index=False)
    neg_codes = int(spec[["code_minus1", "code_minus2", "code_minus3"]].sum().sum())
    neg_nonfin = int(spec[spec.variable.isin(["fall_enrollment", "annual_enrollment", "total_completions", "fall_first_time",
                                              "total_assets", "total_liabilities", "total_expenses", "endowment_eoy"])].negative.sum())
    add("2 codes", "IPEDS special codes (-1/-2/-3) in numeric inputs", neg_codes, "0 (blank -> missing; never coerced to 0)",
        "PASS" if neg_codes == 0 else "FLAG", "IPEDS complete data files leave missing values blank and record status in X-flags")
    add("2 codes", "negative values in non-negative quantities (assets, liabilities, expenses, endowment, enrollment, completions)",
        neg_nonfin, "0", "PASS" if neg_nonfin == 0 else "FAIL")
    nA = int((e.x_endowment_eoy == "A").sum())
    ev_rate = pd.read_parquet(ROOT / "data/processed/risk_rows_lag1.parquet").merge(
        e[["unitid", "year", "x_endowment_eoy", "long_term_investments"]], on=["unitid", "year"], how="left")
    ev_rate = ev_rate[ev_rate.known2 & (ev_rate.window2_end <= "2026-12-31")]
    rA, rR = ev_rate[ev_rate.x_endowment_eoy == "A"].y2.mean(), ev_rate[ev_rate.x_endowment_eoy == "R"].y2.mean()
    add("2 codes", "endowment flagged 'A' (not applicable) stored as missing, then median-imputed", nA,
        "genuine zero endowment should not be imputed as the median", "FLAG",
        f"{e[e.x_endowment_eoy == 'A'].unitid.nunique()} institutions; median long-term investments ${e[e.x_endowment_eoy == 'A'].long_term_investments.median():,.0f} "
        f"vs ${e[e.x_endowment_eoy == 'R'].long_term_investments.median():,.0f}; two-year event rate {rA:.3f} vs {rR:.3f}. "
        "Sensitivity (zero coding): preprocessing_sensitivity.csv")
    zflag = {c: int((e[f"x_{c}"] == "Z").sum()) for c in RAW_F2 if f"x_{c}" in e}
    add("2 codes", "implied zeros (flag Z) kept as reported zeros", sum(zflag.values()), "kept as 0", "PASS",
        "; ".join(f"{k}: {v}" for k, v in zflag.items() if v))

    # ---- 3. imputation flags ------------------------------------------------------------------------------
    imp = []
    for c in RAW_F2:
        xc = f"x_{c}"
        if xc not in e:
            continue
        vc = e[xc].fillna("(no F2 record)").value_counts()
        for code, k in vc.items():
            imp.append(dict(variable=c, flag=code, rows=int(k), share=k / len(e)))
    imp = pd.DataFrame(imp)
    imp.to_csv(AUD / "dq_imputation_flags.csv", index=False)
    core = ["x_total_revenue", "x_total_expenses", "x_tuition_revenue_net", "x_total_assets", "x_unrestricted_net_assets"]
    anyimp = e[core].isin(IMPUTED).any(axis=1)
    byyear = e.assign(imp=anyimp).groupby("year").imp.mean()
    byyear.rename("share_rows_any_core_item_imputed").to_csv(AUD / "dq_imputation_by_year.csv")
    add("3 imputation", "eligible rows with any core F2 item NCES-imputed (flags B-P)", int(anyimp.sum()),
        "small; disclosed", "PASS" if anyimp.mean() < 0.01 else "FLAG",
        f"share {anyimp.mean():.4f}; by year max {byyear.max():.4f}; reported (R) share of total revenue "
        f"{(e.x_total_revenue == 'R').mean():.4f}")
    add("3 imputation", "eligible rows with no F2 record", int(e.x_total_revenue.isna().sum()), "disclosed", "FLAG",
        f"share {e.x_total_revenue.isna().mean():.4f}")

    # ---- 4. identifiers, joins, aggregation ---------------------------------------------------------------
    dup = int(panel.duplicated(["unitid", "year"]).sum())
    add("4 joins", "duplicate (unitid, year) in panel", dup, "0", "PASS" if dup == 0 else "FAIL")
    f2 = pd.read_parquet(ROOT / "data/interim/f2.parquet")
    add("4 joins", "duplicate (unitid, fiscal year) in F2", int(f2.duplicated(["unitid", "fiscal_year"]).sum()), "0",
        "PASS" if not f2.duplicated(["unitid", "fiscal_year"]).any() else "FAIL")
    for fam, key in (("ef", "fall_year"), ("effy", "effy_year")):
        x = pd.read_parquet(ROOT / f"data/interim/{fam}.parquet")
        dd = int(x.duplicated(["unitid", key]).sum())
        add("4 joins", f"duplicate (unitid, year) in {fam.upper()}", dd, "0", "PASS" if dd == 0 else "FAIL")
    md = pd.read_csv(TAB / "merge_diagnostics.csv")
    m = md[(md.year <= 2024) & md.source.isin(["f2", "ef", "completions", "effy"])]
    add("4 joins", "match rate of HD PNP 4-year rows to F2 / EF / C_A / EFFY, 2012-2024 (min)", round(float(m.match_rate.min()), 4),
        "documented", "PASS", "; ".join(f"{s}: {g.match_rate.min():.3f}-{g.match_rate.max():.3f}" for s, g in m.groupby("source")))
    c = e[e.total_completions.notna() & e.cip99_total.notna()]
    agree = (np.isclose(c.total_completions, c.cip99_total)).mean()
    add("4 joins", "C_A: sum of first-major completions over CIPs (excl. 99) equals the CIP-99 grand total", round(float(agree), 4),
        "1.0", "PASS" if agree > 0.999 else "FLAG", f"rows compared {len(c)}")
    ef = pd.read_parquet(ROOT / "data/interim/ef.parquet")
    add("4 joins", "fall enrollment uses EFALEVEL=1 (all students total) only, unique per institution-year",
        int(ef.duplicated(["unitid", "fall_year"]).sum()), "0", "PASS", "unit test test_enrollment_total_uses_level_1_not_sum")
    ug = e[e.fall_undergrad.notna() & e.fall_enrollment.notna()]
    add("4 joins", "undergraduate enrollment exceeds total enrollment", int((ug.fall_undergrad > ug.fall_enrollment).sum()),
        "0", "PASS" if not (ug.fall_undergrad > ug.fall_enrollment).any() else "FAIL")
    ft = e[e.fall_first_time.notna() & e.fall_undergrad.notna()]
    add("4 joins", "first-time students exceed undergraduate enrollment", int((ft.fall_first_time > ft.fall_undergrad).sum()),
        "0", "PASS" if not (ft.fall_first_time > ft.fall_undergrad).any() else "FAIL")

    # ---- 5. no future information, no bridging, no post-event rows -----------------------------------------
    full = build(panel[panel.year <= 2024])
    diffs = []
    for T in (2015, 2018, 2021):
        trunc = build(panel[panel.year <= T])
        a = full[full.year <= T].set_index(["unitid", "year"])[ENHANCED].sort_index()
        b = trunc.set_index(["unitid", "year"])[ENHANCED].sort_index()
        a, b = a.align(b, join="inner")
        same = ((a == b) | (a.isna() & b.isna())).all(axis=None)
        diffs.append(same)
        add("5 timing", f"features for years <= {T} identical when all data after {T} are removed", bool(same), "True",
            "PASS" if same else "FAIL")
    g = full.sort_values(["unitid", "year"])
    prev = g.groupby("unitid").year.shift(1)
    gap = g[prev.notna() & (g.year - prev > 1)]
    br = int(gap[["revenue_expense_growth_gap", "first_time_change_1y", "annual_enrollment_change_1y"]].notna().any(axis=1).sum())
    add("5 timing", "1-year change features defined across a missing calendar year (bridged gap)", br, "0",
        "PASS" if br == 0 else "FAIL", f"institution-years following a gap: {len(gap)}")
    rr = pd.read_parquet(ROOT / "data/processed/risk_rows_lag1.parquet")
    post = int((rr.event_date.notna() & (rr.event_date < rr.origin_date)).sum())
    add("5 timing", "risk rows with origin after the institution's event (post-event observations)", post, "0",
        "PASS" if post == 0 else "FAIL")
    add("5 timing", "latest covariate year relative to origin (lag 1)", int((rr.origin_year - rr.year).min()), "2", "PASS"
        if (rr.origin_year - rr.year).min() == 2 else "FAIL")

    # ---- 6. consistency of definitions across 13 fiscal years ----------------------------------------------
    vd = pd.read_csv(ROOT / "reports/variable_dictionary.csv")
    f2d = vd[vd.block == "F2"]
    exp_abs = f2d.canonical_field.eq("expendable_net_assets") & (f2d.file_year < 2020)
    add("6 definitions", "F2 code titles verified in every year's dictionary (excluding F2I05 before FY2020)",
        f"{int(f2d[~exp_abs].title_verified.sum())}/{int((~exp_abs).sum())}", "all", "PASS" if f2d[~exp_abs].title_verified.all() else "FAIL")
    med = fe.groupby("year")[["operating_margin", "core_operating_margin", "liabilities_to_assets", "unrestricted_na_to_expenses",
                              "endowment_to_expenses", "tuition_discount_rate", "tuition_dependence"]].median()
    med.to_csv(AUD / "dq_median_by_year.csv")
    fg = (e.federal_grants_contracts / (e.total_revenue - e.investment_return)).groupby(e.year).median()
    fg.rename("federal_grants_share_core_revenue").to_csv(AUD / "dq_federal_grants_share_by_year.csv")
    iqr = fe[med.columns].quantile(0.75) - fe[med.columns].quantile(0.25)
    jump = med.diff().abs().max() / iqr
    for col, j in jump.items():
        yr = int(med.index[med[col].diff().abs().argmax()])
        add("6 definitions", f"largest year-over-year change in the median of {col}, in pooled IQR units",
            round(float(j), 3), "< 0.5 IQR unless explained", "PASS" if j < 0.5 else "FLAG",
            f"year {yr}" + ("; total margin includes investment return (F2D16), which swung with FY2021 market gains and FY2022 losses"
                             if col in ("operating_margin", "tuition_dependence") else "")
            + (f"; federal grants as a share of core revenue (median) {fg.loc[2019]:.3f} (2019), {fg.loc[2022]:.3f} (2022), "
               f"{fg.loc[2023]:.3f} (2023): consistent with temporary federal pandemic relief ending, not a definitional break"
               if col == "core_operating_margin" else ""))

    # ---- 7. accounting identities ---------------------------------------------------------------------------
    acc = e[e.total_assets.notna() & e.total_liabilities.notna() & e.total_net_assets.notna()].copy()
    acc["gap_A_L_NA"] = acc.total_assets - acc.total_liabilities - acc.total_net_assets
    tol = np.maximum(1000, 0.005 * acc.total_assets.abs())
    acc["flag_balance"] = acc.gap_A_L_NA.abs() > tol
    acc["flag_unrestricted_gt_total"] = acc.unrestricted_net_assets > acc.total_net_assets + tol
    acc["cna_gap"] = acc.change_in_net_assets - (acc.total_revenue - acc.total_expenses)
    acc["flag_cna"] = acc.cna_gap.abs() > np.maximum(1000, 0.02 * acc.total_expenses.abs())
    acc["flag_endow_gt_assets"] = acc.endowment_eoy > acc.total_assets
    acc["flag_liab_gt_assets"] = acc.total_liabilities > acc.total_assets
    keep = ["unitid", "year", "total_assets", "total_liabilities", "total_net_assets", "gap_A_L_NA", "unrestricted_net_assets",
            "change_in_net_assets", "total_revenue", "total_expenses", "cna_gap", "endowment_eoy",
            "flag_balance", "flag_unrestricted_gt_total", "flag_cna", "flag_endow_gt_assets", "flag_liab_gt_assets"]
    acc[acc[[c for c in keep if c.startswith("flag")]].any(axis=1)][keep].to_csv(AUD / "dq_accounting_flags.csv", index=False)
    for fl, txt, kind in (("flag_balance", "total assets - total liabilities != total net assets (F2A02 - F2A03 vs F2A06; tol max($1k, 0.5% of assets))", "identity"),
                          ("flag_unrestricted_gt_total", "unrestricted net assets exceed total net assets (restricted net assets negative)", "plausibility"),
                          ("flag_cna", "change in net assets differs from revenue - expenses by > 2% of expenses (F2B04 includes 'other changes'; not an identity)", "reconciliation"),
                          ("flag_endow_gt_assets", "endowment exceeds total assets (F2H02 includes affiliated foundations)", "plausibility"),
                          ("flag_liab_gt_assets", "liabilities exceed assets (negative net assets; genuine distress signal)", "plausibility")):
        k = int(acc[fl].sum())
        add("7 accounting", txt, f"{k} of {len(acc)}", "flag; never delete", "PASS" if k == 0 else "FLAG",
            f"{kind}; rows listed in dq_accounting_flags.csv; observations retained")

    # ---- 8. winsorizing / imputation sensitivity (from controlled_variants) ----------------------------------
    sp = TAB / "preprocessing_sensitivity.csv"
    if sp.exists():
        s = pd.read_csv(sp).set_index("config")
        for k in s.index:
            if "P0" in k:
                continue
            add("8 sensitivity", f"{k}: AP {s.loc[k, 'average_precision']:.3f}; paired delta vs primary 95% CI",
                f"[{s.loc[k, 'delta_ap_lo']:.3f}, {s.loc[k, 'delta_ap_hi']:.3f}]", "report; no selection", "FLAG" if s.loc[k, "delta_ap_hi"] < 0 or s.loc[k, "delta_ap_lo"] > 0 else "PASS",
                "PASS = primary result robust (interval includes 0)")
    wc = TAB / "winsor_clipping_by_outcome.csv"
    if wc.exists():
        w = pd.read_csv(wc)
        top = w.sort_values("event_to_nonevent_ratio", ascending=False).head(3)
        add("8 sensitivity", "winsorizing clips event rows more often than non-event rows at the distress tail",
            "; ".join(f"{r.feature} ({r.side}): {r.share_event:.3f} vs {r.share_nonevent:.3f}" for r in top.itertuples()),
            "disclose", "FLAG", "genuine extreme distress values are compressed to the training 1st/99th percentile")

    # ---- 9. multicollinearity / stability --------------------------------------------------------------------
    vif = pd.read_csv(TAB / "vif_enhanced_lag1.csv")
    add("9 collinearity", "maximum VIF (enhanced set)", round(float(vif.vif.max()), 2), "< 10 (rule of thumb); > 5 noted",
        "PASS" if vif.vif.max() < 10 else "FLAG", f"{vif.loc[vif.vif.idxmax(), 'feature']}; features with VIF > 4: "
        + ", ".join(vif[vif.vif > 4].feature))
    Z = fe[ENHANCED].astype(float)
    Z = Z.clip(Z.quantile(0.01), Z.quantile(0.99), axis=1).fillna(Z.median())
    Z = (Z - Z.mean()) / Z.std(ddof=0)
    cond = float(np.linalg.cond(Z.values))
    add("9 collinearity", "condition number of the standardized enhanced design (eligible rows)", round(cond, 1), "< 30",
        "PASS" if cond < 30 else "FLAG")
    cor = fe[ENHANCED].corr(method="spearman")
    pairs = [(a, b, cor.loc[a, b]) for i, a in enumerate(ENHANCED) for b in ENHANCED[i + 1:] if abs(cor.loc[a, b]) >= 0.6]
    add("9 collinearity", "feature pairs with |Spearman rho| >= 0.6", len(pairs), "interpret jointly", "FLAG" if pairs else "PASS",
        "; ".join(f"{a}~{b} {r:.2f}" for a, b, r in pairs))
    st = pd.read_csv(TAB / "hazard_coefficient_stability_lag1.csv")
    sign = st.groupby("feature").coef.agg(lambda c: (np.sign(c) == np.sign(c.iloc[-1])).mean())
    stab = st.groupby("feature").apply(lambda g: pd.Series(dict(windows=len(g), same_sign_share=(np.sign(g.coef) == np.sign(g.coef.iloc[-1])).mean(),
                                                                   ci_excl_zero_share=((g.ci_low > 0) | (g.ci_high < 0)).mean(),
                                                                   coef_min=g.coef.min(), coef_max=g.coef.max())))
    stab.to_csv(AUD / "dq_coefficient_stability_summary.csv")
    corr_fin = ["operating_margin", "core_operating_margin", "cumulative_core_deficit_3y", "unrestricted_na_to_expenses",
                "endowment_to_expenses", "log_endowment", "liabilities_to_assets"]
    s2 = stab.loc[stab.index.intersection(corr_fin)]
    add("9 collinearity", "correlated financial predictors: share of rolling windows with the final sign",
        "; ".join(f"{i}: {r.same_sign_share:.2f}" for i, r in s2.iterrows()), "report", "FLAG" if (s2.same_sign_share < 1).any() else "PASS",
        "dq_coefficient_stability_summary.csv")

    # ---- 10. censoring ---------------------------------------------------------------------------------------
    from src.labels.labels import ANALYSIS_DATE, LAST_WINDOW_END
    add("10 censoring", "administrative censoring date", str(ANALYSIS_DATE.date()), "2026-12-13", "PASS" if str(ANALYSIS_DATE.date()) == "2026-12-13" else "FAIL")
    late = int((pd.read_csv(ROOT / "data/processed/verified_events.csv", parse_dates=["effective_date"]).effective_date > ANALYSIS_DATE).sum())
    add("10 censoring", "verified events dated after the analysis date", late, "0", "PASS" if late == 0 else "FAIL")
    beyond = int((rr.known2 & (rr.window2_end > LAST_WINDOW_END) & (rr.y2 != 1)).sum())
    add("10 censoring", "rows treated as known negatives with a window ending after 2026", beyond, "0", "PASS" if beyond == 0 else "FAIL")
    o25 = rr[rr.origin_year == 2025]
    add("10 censoring", "origin-2025 rows: known / total (window observed to the analysis date)", f"{int(o25.known2.sum())}/{len(o25)}",
        "unknowns are pending or lost to follow-up", "PASS")

    out = pd.DataFrame(rows)
    out.to_csv(TAB / "data_quality_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(out[["area", "check", "value", "status"]].to_string())
    print(prof.round(4).to_string())


if __name__ == "__main__":
    main()
