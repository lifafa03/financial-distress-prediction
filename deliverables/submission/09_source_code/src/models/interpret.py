"""Phase 11 — interpretation.

* Full-sample discrete-time logistic hazard (Plan A) with cluster-robust (institution) standard
  errors: coefficients, odds ratios per 1 SD, 95% CIs. Odds ratios are for the conditional annual
  probability of loss of independence (discrete-time logit) - they are NOT continuous-time hazard
  ratios.
* Coefficient stability across rolling training cutoffs.
* Variance inflation factors for the enhanced set.
* HGB benchmark: SHAP (TreeExplainer) and permutation importance.

Usage: python -m src.models.interpret [--lag 1]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.features.build_features import BASELINE, ENHANCED
from src.labels.labels import survival_intervals
from src.models.models import TIME_CENTER, TIME_SCALE, HGBModel, HazardModel, Prep

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results/tables"


def fit_glm(ints: pd.DataFrame, feats: list[str]):
    prep = Prep(feats, scale=True).fit(ints)
    X = pd.DataFrame(prep.transform(ints), columns=feats, index=ints.index)
    X.insert(0, "time_trend_per_5y", (ints.interval_year - TIME_CENTER) / TIME_SCALE)
    X = sm.add_constant(X)
    res = sm.GLM(ints.event.values, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": ints.unitid.values}, maxiter=200)
    ci = res.conf_int()
    t = pd.DataFrame({"coef": res.params, "se_cluster": res.bse, "z": res.tvalues, "p_value": res.pvalues,
                      "ci_low": ci[0], "ci_high": ci[1]})
    t["odds_ratio"] = np.exp(t.coef)
    t["or_ci_low"], t["or_ci_high"] = np.exp(t.ci_low), np.exp(t.ci_high)
    t["unit"] = ["intercept", "per 5 calendar years"] + ["per 1 training SD (after winsorizing)"] * len(feats)
    t["sd_of_feature"] = [np.nan, np.nan] + list(prep.sd.values)
    return res, t


def vif(ints, feats):
    prep = Prep(feats, scale=True).fit(ints)
    X = prep.transform(ints)
    out = []
    for i, f in enumerate(feats):
        others = np.delete(X, i, axis=1)
        b, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(X)), others]), X[:, i], rcond=None)
        r2 = 1 - np.var(X[:, i] - np.column_stack([np.ones(len(X)), others]) @ b) / np.var(X[:, i])
        out.append(dict(feature=f, vif=1 / max(1 - r2, 1e-9)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, default=1)
    lag = ap.parse_args().lag
    rows = pd.read_parquet(ROOT / f"data/processed/risk_rows_lag{lag}.parquet")
    ints = survival_intervals(rows)
    print(f"intervals={len(ints)} events={ints.event.sum()} years={ints.interval_year.min()}-{ints.interval_year.max()}")
    for name, feats in [("E3_baseline", BASELINE), ("E4_enhanced", ENHANCED)]:
        res, t = fit_glm(ints, feats)
        t.to_csv(TAB / f"hazard_coefficients_{name}_lag{lag}.csv")
        print(name, "converged:", res.converged, "llf:", round(res.llf, 2), "AIC:", round(res.aic, 1))
        print(t[["coef", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].round(3).to_string())
    vif(ints, ENHANCED).to_csv(TAB / f"vif_enhanced_lag{lag}.csv", index=False)
    # coefficient stability across rolling cutoffs (Plan A, enhanced)
    stab = []
    for last in range(2017, int(ints.interval_year.max()) + 1):
        sub = ints[ints.interval_year <= last]
        try:
            _, t = fit_glm(sub, ENHANCED)
        except Exception as e:  # record failure, do not hide it
            stab.append(dict(train_through=last, feature="FIT_FAILED", coef=np.nan, note=str(e)[:100]))
            continue
        for f, r in t.iloc[2:].iterrows():
            stab.append(dict(train_through=last, feature=f, coef=r.coef, ci_low=r.ci_low, ci_high=r.ci_high,
                             events=int(sub.event.sum())))
    pd.DataFrame(stab).to_csv(TAB / f"hazard_coefficient_stability_lag{lag}.csv", index=False)
    # HGB benchmark interpretation: model trained on all fully observed rows
    ev = rows[rows.known2 & (rows.window2_end <= pd.Timestamp("2026-12-31"))]
    for name, feats in [("E1_baseline", BASELINE), ("E2_enhanced", ENHANCED)]:
        m = HGBModel(feats).fit(ev)
        X = m.prep.transform(ev)
        import shap
        sv = shap.TreeExplainer(m.m).shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        imp = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv).mean(axis=0),
                            "mean_shap_sign_corr": [np.corrcoef(X[:, i], sv[:, i])[0, 1] if np.std(X[:, i]) > 0 else np.nan
                                                    for i in range(len(feats))]})
        from sklearn.inspection import permutation_importance
        pi = permutation_importance(m.m, X, ev.y2.astype(int), scoring="average_precision", n_repeats=10, random_state=42)
        imp["permutation_ap_drop_in_sample"] = pi.importances_mean
        imp.sort_values("mean_abs_shap", ascending=False).to_csv(TAB / f"hgb_importance_{name}_lag{lag}.csv", index=False)
        print(imp.sort_values("mean_abs_shap", ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
