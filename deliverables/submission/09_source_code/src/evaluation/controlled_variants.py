"""Controlled, exploratory variants of the primary design (lag 1), on identical splits and cohorts.

1. Feature-group ablation with the discrete-time hazard model (Plan A), decision D-34:
     A0 baseline (10)              A1 A0 + profitability (core margin, 3y volatility, 3y cumulative deficit)
     A2 A0 + balance sheet (liabilities/assets, unrestricted NA/expenses, endowment/expenses)
     A3 A0 + growth/pricing (revenue-expense growth gap, tuition discount rate)
     A4 A0 + demand (3y enrollment change, first-time change, 12-month change)
     A5 all 21 features (= E4)
2. Preprocessing sensitivity (data-quality audit item 8), for E4 (hazard, 21 features) and E1 (HGB, 10):
     P0 primary: train-fitted 1st/99th winsorizing + train-median imputation
     P1 no winsorizing                P2 0.5th/99.5th winsorizing
     P3 endowment flagged "A" (not applicable) by IPEDS coded as zero instead of missing
3. Winsorizing diagnostics: share of test rows clipped at the train-fitted bounds, events vs non-events.

The splits are those of src.evaluation.run_experiments (HGB: origins <= O-2; hazard: intervals <= O-1;
test: evaluable rows of origin O). A5/P0 must reproduce the published E4 predictions exactly
(asserted), so every variant differs from the primary run only in the stated respect.
This is an explanatory analysis. It is NOT used to select features or preprocessing (D-34).

Usage: python -m src.evaluation.controlled_variants [--B 1000]
Writes results/runs/controlled_variants_lag1_<ts>/ and results/tables/feature_group_ablation.csv,
results/tables/preprocessing_sensitivity.csv, results/tables/winsor_clipping_by_outcome.csv
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src.evaluation.metrics import lead_time, topk_flags
from src.evaluation.run_experiments import evaluable
from src.features.build_features import BASELINE, ENHANCED
from src.labels.labels import survival_intervals
from src.models import models as M

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results/tables"
GROUPS = {
    "A0_baseline": [],
    "A1_profitability": ["core_operating_margin", "core_margin_volatility_3y", "cumulative_core_deficit_3y"],
    "A2_balance_sheet": ["liabilities_to_assets", "unrestricted_na_to_expenses", "endowment_to_expenses"],
    "A3_growth_pricing": ["revenue_expense_growth_gap", "tuition_discount_rate"],
    "A4_demand": ["enroll_change_3y", "first_time_change_1y", "annual_enrollment_change_1y"],
    "A5_all21": [c for c in ENHANCED if c not in BASELINE],
}
assert sorted(sum([v for k, v in GROUPS.items() if k not in ("A0_baseline", "A5_all21")], [])) == sorted(GROUPS["A5_all21"])


class PrepV(M.Prep):
    """Prep with configurable winsorizing quantiles (None = no winsorizing). Same imputation/scaling."""
    q = (0.01, 0.99)

    def fit(self, X):
        Xf = X[self.features].astype(float)
        if self.q is None:
            self.bounds = {}
        else:
            self.bounds = {c: (Xf[c].quantile(self.q[0]), Xf[c].quantile(self.q[1]))
                           for c in self.features if c not in M.NO_WINSOR}
        Xw = self._clip(Xf)
        self.empty = [c for c in self.features if Xf[c].notna().sum() == 0]
        self.med = Xw.median().fillna(0.0)
        Xi = Xw.fillna(self.med)
        self.mu, self.sd = Xi.mean(), Xi.std(ddof=0).replace(0, 1.0)
        return self


def with_q(q):
    return type("PrepQ", (PrepV,), {"q": q})


def fit_predict(kind, feats, tr_rows, tr_int, test, prep_cls):
    orig = M.Prep
    M.Prep = prep_cls                    # models.py looks Prep up at fit time
    try:
        m = M.HazardModel(feats, penalized=False) if kind == "hazard" else M.HGBModel(feats)
        m.fit(tr_int if kind == "hazard" else tr_rows)
        return m.predict_risk2(test), m.prep
    finally:
        M.Prep = orig


def rolling(rows, origins, configs):
    """configs: name -> (kind, features, prep_cls, rows_variant). Returns predictions per config and
    clipping diagnostics for the primary preprocessing."""
    ints_cache, out, clip = {}, {k: [] for k in configs}, []
    for O in origins:
        for name, (kind, feats, prep_cls, rv) in configs.items():
            r = rows[rv]
            if rv not in ints_cache:
                ints_cache[rv] = survival_intervals(r)
            ints = ints_cache[rv]
            test = r[(r.origin_year == O) & evaluable(r)]
            tr_rows = r[(r.origin_year <= O - 2) & r.known2]
            tr_int = ints[ints.interval_year <= O - 1]
            assert tr_rows.window2_end.max() < pd.Timestamp(f"{O}-01-01")
            assert tr_int.window1_end.max() < pd.Timestamp(f"{O}-01-01")
            risk, prep = fit_predict(kind, feats, tr_rows, tr_int, test, prep_cls)
            p = test[["unitid", "year", "origin_year", "origin_date", "y2", "event_date", "event_type"]].copy()
            p["risk"] = risk
            p["config"] = name
            out[name].append(p)
            if name == "A5_all21":       # primary preprocessing on the full feature set
                X = test[feats].astype(float)
                for c, (lo, hi) in prep.bounds.items():
                    for side, mask in (("low", X[c] < lo), ("high", X[c] > hi)):
                        for yv in (0, 1):
                            sel = test.y2 == yv
                            clip.append(dict(origin=O, feature=c, side=side, y2=yv,
                                             clipped=int((mask & sel).sum()), n=int(sel.sum())))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}, pd.DataFrame(clip)


def paired_bootstrap(preds: dict, ref: str, B: int, seed: int = 42):
    names = list(preds)
    base = preds[names[0]]
    for n in names:
        assert preds[n][["unitid", "origin_year", "y2"]].equals(base[["unitid", "origin_year", "y2"]]), n
    rng = np.random.default_rng(seed)
    idx = base.groupby("unitid").indices
    inst = base.unitid.unique()
    ap = {n: [] for n in names}
    br = {n: [] for n in names}
    for _ in range(B):
        ii = np.concatenate([idx[u] for u in rng.choice(inst, len(inst), replace=True)])
        y = base.y2.to_numpy(int)[ii]
        if y.sum() == 0:
            continue
        for n in names:
            r = preds[n].risk.to_numpy()[ii]
            ap[n].append(average_precision_score(y, r))
            br[n].append(brier_score_loss(y, r))
    res = {}
    for n in names:
        a, b = np.array(ap[n]), np.array(br[n])
        da, db = a - np.array(ap[ref]), b - np.array(br[ref])
        res[n] = dict(ap_lo=np.percentile(a, 2.5), ap_hi=np.percentile(a, 97.5),
                      d_ap_lo=np.percentile(da, 2.5), d_ap_hi=np.percentile(da, 97.5), d_ap_share_pos=(da > 0).mean(),
                      d_brier_lo=np.percentile(db, 2.5), d_brier_hi=np.percentile(db, 97.5))
    return res


def summarize(p):
    f = topk_flags(p, 0.10)
    y = p.y2.to_numpy(int)
    ev = set(p[p.y2 == 1].unitid)
    lt = lead_time(p)
    return dict(n_rows=len(p), n_pos=int(y.sum()), n_event_inst=len(ev),
                average_precision=average_precision_score(y, p.risk), brier=brier_score_loss(y, p.risk),
                mean_pred=p.risk.mean(), precision_top10=float((f & (p.y2 == 1)).sum() / f.sum()),
                capture_A_top10=len(set(p[f & (p.y2 == 1)].unitid)), capture_B_top10=int(lt.ever_flagged.sum()))


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--B", type=int, default=1000)
    a = ap_.parse_args()
    lag1 = (ROOT / "results/runs/LATEST_lag1.txt").read_text().strip()
    prim = ROOT / "results/runs" / lag1
    run_id = "controlled_variants_lag1_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "results/runs" / run_id
    out.mkdir(parents=True)
    rows = pd.read_parquet(ROOT / "data/processed/risk_rows_lag1.parquet")
    # variant data: endowment "A" (not applicable) -> 0
    pan = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet", columns=["unitid", "year", "x_endowment_eoy"])
    rows_e0 = rows.merge(pan, on=["unitid", "year"], how="left")
    na = rows_e0.x_endowment_eoy.eq("A")
    rows_e0.loc[na, "log_endowment"] = 0.0
    rows_e0.loc[na, "endowment_to_expenses"] = 0.0
    rows_e0 = rows_e0.drop(columns="x_endowment_eoy")
    data = {"primary": rows, "endow_A_zero": rows_e0}
    origins = json.loads((prim / "run_config.json").read_text())["test_origins"]
    P = with_q((0.01, 0.99))
    configs = {k: ("hazard", BASELINE + v, P, "primary") for k, v in GROUPS.items()}
    sens = {
        "E4_P0_primary": ("hazard", ENHANCED, P, "primary"),
        "E4_P1_no_winsor": ("hazard", ENHANCED, with_q(None), "primary"),
        "E4_P2_winsor_0.5_99.5": ("hazard", ENHANCED, with_q((0.005, 0.995)), "primary"),
        "E4_P3_endowment_A_as_zero": ("hazard", ENHANCED, P, "endow_A_zero"),
        "E1_P0_primary": ("hgb", BASELINE, P, "primary"),
        "E1_P1_no_winsor": ("hgb", BASELINE, with_q(None), "primary"),
        "E1_P2_winsor_0.5_99.5": ("hgb", BASELINE, with_q((0.005, 0.995)), "primary"),
        "E1_P3_endowment_A_as_zero": ("hgb", BASELINE, P, "endow_A_zero"),
    }

    class Rows(dict):
        def __getitem__(self, k):
            return data[k]

    allc = {**configs, **sens}
    preds, clip = rolling(Rows(), origins, allc)
    # reproduction checks against the published primary run
    e4 = pd.read_parquet(prim / "oot_predictions_E4_Hazard_enhanced.parquet")
    e3 = pd.read_parquet(prim / "oot_predictions_E3_Hazard_baseline.parquet")
    e1 = pd.read_parquet(prim / "oot_predictions_E1_HGB_baseline.parquet")
    chk = {}
    for k, ref in (("A5_all21", e4), ("A0_baseline", e3), ("E4_P0_primary", e4), ("E1_P0_primary", e1)):
        d = float(np.abs(preds[k].risk.to_numpy() - ref.risk.to_numpy()).max())
        same = preds[k][["unitid", "origin_year", "y2"]].reset_index(drop=True).equals(ref[["unitid", "origin_year", "y2"]].reset_index(drop=True))
        chk[k] = dict(max_abs_risk_diff=d, same_rows=same)
        assert same and d < 1e-9, f"{k} does not reproduce the primary run: {d}"
    for k, p in preds.items():
        p.to_parquet(out / f"oot_predictions_{k}.parquet", index=False)

    # feature-group ablation table
    bs = paired_bootstrap({k: preds[k] for k in GROUPS}, ref="A0_baseline", B=a.B)
    bs5 = paired_bootstrap({k: preds[k] for k in GROUPS}, ref="A5_all21", B=a.B)
    rowsA = []
    for k in GROUPS:
        s = summarize(preds[k])
        s.update(config=k, n_features=len(BASELINE) + len(GROUPS[k]), added=";".join(GROUPS[k]) or "(none)",
                 ap_ci_lo=bs[k]["ap_lo"], ap_ci_hi=bs[k]["ap_hi"],
                 delta_ap_vs_A0=s["average_precision"] - summarize(preds["A0_baseline"])["average_precision"],
                 delta_ap_vs_A0_lo=bs[k]["d_ap_lo"], delta_ap_vs_A0_hi=bs[k]["d_ap_hi"],
                 delta_ap_vs_A0_share_pos=bs[k]["d_ap_share_pos"],
                 delta_brier_vs_A0_lo=bs[k]["d_brier_lo"], delta_brier_vs_A0_hi=bs[k]["d_brier_hi"],
                 delta_ap_vs_A5_lo=bs5[k]["d_ap_lo"], delta_ap_vs_A5_hi=bs5[k]["d_ap_hi"])
        rowsA.append(s)
    abl = pd.DataFrame(rowsA)
    cols = ["config", "n_features", "added", "n_rows", "n_pos", "n_event_inst", "average_precision", "ap_ci_lo", "ap_ci_hi",
            "delta_ap_vs_A0", "delta_ap_vs_A0_lo", "delta_ap_vs_A0_hi", "delta_ap_vs_A0_share_pos",
            "delta_ap_vs_A5_lo", "delta_ap_vs_A5_hi", "brier", "delta_brier_vs_A0_lo", "delta_brier_vs_A0_hi",
            "mean_pred", "precision_top10", "capture_A_top10", "capture_B_top10"]
    abl = abl[cols]
    abl.to_csv(TAB / "feature_group_ablation.csv", index=False)
    abl.to_csv(out / "feature_group_ablation.csv", index=False)

    # preprocessing sensitivity
    rowsS = []
    for fam, ref in (("E4", "E4_P0_primary"), ("E1", "E1_P0_primary")):
        ks = [k for k in sens if k.startswith(fam)]
        b = paired_bootstrap({k: preds[k] for k in ks}, ref=ref, B=a.B)
        for k in ks:
            s = summarize(preds[k])
            s.update(config=k, model=fam, ap_ci_lo=b[k]["ap_lo"], ap_ci_hi=b[k]["ap_hi"],
                     delta_ap_vs_primary=s["average_precision"] - summarize(preds[ref])["average_precision"],
                     delta_ap_lo=b[k]["d_ap_lo"], delta_ap_hi=b[k]["d_ap_hi"],
                     delta_brier_lo=b[k]["d_brier_lo"], delta_brier_hi=b[k]["d_brier_hi"])
            rowsS.append(s)
    sp = pd.DataFrame(rowsS)
    sp = sp[["model", "config", "n_rows", "n_pos", "average_precision", "ap_ci_lo", "ap_ci_hi", "delta_ap_vs_primary",
             "delta_ap_lo", "delta_ap_hi", "brier", "delta_brier_lo", "delta_brier_hi", "precision_top10",
             "capture_A_top10", "capture_B_top10"]]
    sp.to_csv(TAB / "preprocessing_sensitivity.csv", index=False)
    sp.to_csv(out / "preprocessing_sensitivity.csv", index=False)

    # complete-case view of the primary predictions (imputation sensitivity, descriptive)
    feats_raw = rows[["unitid", "year"] + ENHANCED]
    cc = []
    for k, fl in (("E4_P0_primary", ENHANCED), ("E1_P0_primary", BASELINE)):
        p = preds[k].merge(feats_raw, on=["unitid", "year"], how="left")
        anymiss = p[fl].isna().any(axis=1)
        q = p[~anymiss]
        cc.append(dict(config=k, rows_with_any_imputed_feature=int(anymiss.sum()), share_rows_imputed=anymiss.mean(),
                       share_events_imputed=anymiss[p.y2 == 1].mean(), share_nonevents_imputed=anymiss[p.y2 == 0].mean(),
                       ap_all_rows=average_precision_score(p.y2, p.risk),
                       complete_case_rows=len(q), complete_case_pos=int(q.y2.sum()),
                       ap_complete_case=average_precision_score(q.y2, q.risk) if q.y2.sum() else np.nan,
                       prevalence_complete_case=q.y2.mean()))
    pd.DataFrame(cc).to_csv(TAB / "imputation_complete_case.csv", index=False)

    # winsorizing diagnostics
    g = clip.groupby(["feature", "side", "y2"])[["clipped", "n"]].sum().reset_index()
    g["share_clipped"] = g.clipped / g.n
    w = g.pivot_table(index=["feature", "side"], columns="y2", values=["clipped", "share_clipped"]).reset_index()
    w.columns = ["feature", "side", "clipped_nonevent", "clipped_event", "share_nonevent", "share_event"]
    w["event_to_nonevent_ratio"] = w.share_event / w.share_nonevent.replace(0, np.nan)
    w.to_csv(TAB / "winsor_clipping_by_outcome.csv", index=False)

    (out / "run_config.json").write_text(json.dumps(dict(
        run_id=run_id, based_on=lag1, test_origins=origins, bootstrap_B=a.B, seed=42, groups=GROUPS,
        sensitivity={k: dict(model=v[0], n_features=len(v[1]), prep=getattr(v[2], "q", None), data=v[3]) for k, v in sens.items()},
        reproduction_checks=chk, purpose="exploratory; not used for selection (D-34)",
        created=datetime.now().isoformat()), indent=2, default=str))
    pd.set_option("display.width", 250)
    print(abl.round(4).to_string())
    print(sp.round(4).to_string())
    print(pd.DataFrame(cc).round(4).to_string())
    print(w.sort_values("event_to_nonevent_ratio", ascending=False).round(3).to_string())
    print(run_id)


if __name__ == "__main__":
    main()
