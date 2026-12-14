"""Phases 7-10 — experiments E1-E4 under rolling-origin (primary) and institution-grouped CV.

E1 HGB + baseline   E2 HGB + enhanced   E3 hazard + baseline   E4 hazard + enhanced
(+ Plan B: L2-penalized hazard, E3b/E4b). E5 (regulatory) is not run: see research_limitations.md.

Temporal rules for test origin O:
  HGB training rows: two-year window fully observed before O  -> origin_year <= O - 2
  Hazard training intervals: one-year outcome observed before O -> interval_year <= O - 1
  Test rows: origin_year == O with a fully observed two-year outcome.
Preprocessing is fitted inside each training set. Hyper-parameters are fixed a priori (HGB) or
chosen by inner temporal validation inside the training window (Plan B); the test set is never
used for tuning.

Usage: python -m src.evaluation.run_experiments [--lag 1] [--B 1000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.evaluation.metrics import calibration_table, cluster_bootstrap, lead_time, per_origin, summarize
from src.features.build_features import BASELINE, ENHANCED
from src.labels.labels import ADMIN_END, ANALYSIS_DATE, survival_intervals
from src.models.models import HazardModel, HGBModel

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = {
    "E1_HGB_baseline": (HGBModel, BASELINE, {}),
    "E2_HGB_enhanced": (HGBModel, ENHANCED, {}),
    "E3_Hazard_baseline": (HazardModel, BASELINE, {"penalized": False}),
    "E4_Hazard_enhanced": (HazardModel, ENHANCED, {"penalized": False}),
    "E3b_HazardL2_baseline": (HazardModel, BASELINE, {"penalized": True}),
    "E4b_HazardL2_enhanced": (HazardModel, ENHANCED, {"penalized": True}),
}
FORBIDDEN = {"y1", "y2", "event", "event_date", "event_type", "years_to_event", "followup_end",
             "known1", "known2", "successor_unitid", "closure_date", "origin_year", "interval_year",
             "pending_event", "window2_truncated", "window1_obs_end", "window2_obs_end", "followup_end"}


def make(name):
    cls, feats, kw = EXPERIMENTS[name]
    assert not FORBIDDEN & set(feats), "target leakage: outcome field used as a feature"
    return cls(feats, **kw)


def evaluable(rows: pd.DataFrame) -> pd.Series:
    return rows.known2 & (rows.window2_end <= ADMIN_END)


def rolling(rows: pd.DataFrame, test_origins: list[int]) -> tuple[dict, pd.DataFrame]:
    ints = survival_intervals(rows)
    preds = {n: [] for n in EXPERIMENTS}
    splits = []
    for O in test_origins:
        test = rows[(rows.origin_year == O) & evaluable(rows)]
        tr_rows = rows[(rows.origin_year <= O - 2) & rows.known2]
        tr_int = ints[ints.interval_year <= O - 1]
        assert tr_rows.window2_end.max() < pd.Timestamp(f"{O}-01-01")
        assert tr_int.window1_end.max() < pd.Timestamp(f"{O}-01-01")
        splits.append(dict(test_origin=O, hgb_train_rows=len(tr_rows), hgb_train_pos=int(tr_rows.y2.sum()),
                           hgb_train_origins=f"{int(tr_rows.origin_year.min())}-{int(tr_rows.origin_year.max())}",
                           hazard_train_intervals=len(tr_int), hazard_train_events=int(tr_int.event.sum()),
                           hazard_train_years=f"{int(tr_int.interval_year.min())}-{int(tr_int.interval_year.max())}",
                           test_rows=len(test), test_pos=int(test.y2.sum())))
        for n in EXPERIMENTS:
            m = make(n)
            m.fit(tr_rows if isinstance(m, HGBModel) else tr_int)
            p = test[["unitid", "institution_name", "year", "origin_year", "origin_date", "y2", "event_date",
                      "event_type"]].copy()
            p["risk"] = m.predict_risk2(test)
            if isinstance(m, HazardModel):
                p["hazard1"] = m.predict_hazard1(test)
                p["C"] = m.C
            p["model"] = n
            preds[n].append(p)
    return {n: pd.concat(v, ignore_index=True) for n, v in preds.items()}, pd.DataFrame(splits)


def grouped_cv(rows: pd.DataFrame, k: int = 5) -> dict:
    ev = rows[evaluable(rows)].reset_index(drop=True)
    ints = survival_intervals(rows)
    gkf = GroupKFold(n_splits=k)
    preds = {n: [] for n in EXPERIMENTS}
    for fold, (tr, te) in enumerate(gkf.split(ev, ev.y2, groups=ev.unitid)):
        tr_inst = set(ev.unitid.iloc[tr])
        test = ev.iloc[te]
        for n in EXPERIMENTS:
            m = make(n)
            if isinstance(m, HGBModel):
                m.fit(ev.iloc[tr])
            else:
                m.fit(ints[ints.unitid.isin(tr_inst)])
            p = test[["unitid", "origin_year", "y2"]].copy()
            p["risk"] = m.predict_risk2(test)
            p["fold"] = fold
            preds[n].append(p)
    return {n: pd.concat(v, ignore_index=True) for n, v in preds.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    run_id = f"lag{a.lag}_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "results/runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(ROOT / f"data/processed/risk_rows_lag{a.lag}.parquet")
    max_origin = int(rows[evaluable(rows)].origin_year.max())
    test_origins = list(range(2018 if a.lag == 1 else 2017, max_origin + 1))
    preds, splits = rolling(rows, test_origins)
    splits.to_csv(out / "rolling_splits.csv", index=False)
    summ, po = [], []
    for n, p in preds.items():
        p.to_parquet(out / f"oot_predictions_{n}.parquet", index=False)
        s = summarize(p)
        s["model"] = n
        s["design"] = "rolling_origin"
        o = per_origin(p)
        s["mean_per_origin_ap"] = o.average_precision.mean()
        s["min_per_origin_ap"], s["max_per_origin_ap"] = o.average_precision.min(), o.average_precision.max()
        summ.append(s)
        po.append(o.assign(model=n))
        calibration_table(p).assign(model=n).to_csv(out / f"calibration_{n}.csv", index=False)
        lead_time(p).assign(model=n).to_csv(out / f"lead_time_{n}.csv", index=False)
    cv = grouped_cv(rows)
    for n, p in cv.items():
        p.to_parquet(out / f"cv_predictions_{n}.parquet", index=False)
        s = summarize(p.assign(origin_year=p.origin_year))
        fa = [summarize(g)["average_precision"] for _, g in p.groupby("fold")]
        s.update(model=n, design="grouped_cv_5fold", cv_fold_ap_mean=np.mean(fa), cv_fold_ap_sd=np.std(fa, ddof=1))
        summ.append(s)
    pd.DataFrame(summ).to_csv(out / "metrics_summary.csv", index=False)
    pd.concat(po).to_csv(out / "metrics_per_origin.csv", index=False)
    MAIN = ["E1_HGB_baseline", "E2_HGB_enhanced", "E3_Hazard_baseline", "E4_Hazard_enhanced",
            "E3b_HazardL2_baseline", "E4b_HazardL2_enhanced"]
    boot = cluster_bootstrap({n: preds[n] for n in MAIN}, B=a.B)
    boot.to_csv(out / "bootstrap_ci.csv", index=False)
    # Sensitivity (D-26): exclude the last origin (2025), whose window is truncated at the analysis
    # date and whose 2026 events rest on manual verification. Same fitted models, same rows otherwise.
    excl = max(test_origins)
    sub = {n: preds[n][preds[n].origin_year != excl].reset_index(drop=True) for n in MAIN}
    ss = []
    for n, p in sub.items():
        d = summarize(p)
        o = per_origin(p)
        d.update(model=n, design=f"rolling_origin_excl_{excl}", mean_per_origin_ap=o.average_precision.mean())
        ss.append(d)
    pd.DataFrame(ss).to_csv(out / f"metrics_summary_excl{excl}.csv", index=False)
    cluster_bootstrap(sub, B=a.B).to_csv(out / f"bootstrap_ci_excl{excl}.csv", index=False)
    meta = dict(run_id=run_id, lag=a.lag, test_origins=test_origins, seed=42, baseline_features=BASELINE,
                enhanced_features=ENHANCED, hgb_params=dict(max_depth=3, max_iter=200, learning_rate=0.05,
                l2_regularization=1.0), bootstrap_B=a.B, created=datetime.now().isoformat(),
                analysis_date=str(ANALYSIS_DATE.date()), last_window_end=str(ADMIN_END.date()),
                data_files={p.name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                            for p in sorted((ROOT / "data/processed").glob("*.parquet"))})
    (out / "run_config.json").write_text(json.dumps(meta, indent=2, default=str))
    (ROOT / "results/runs" / f"LATEST_lag{a.lag}.txt").write_text(run_id)
    pd.set_option("display.width", 250)
    s = pd.DataFrame(summ)
    print(s[["model", "design", "n_rows", "n_pos", "average_precision", "pr_auc_trapezoid", "roc_auc", "brier",
             "recall_top10", "inst_capture_top10", "mean_per_origin_ap", "cv_fold_ap_mean", "cv_fold_ap_sd"]].round(4).to_string())
    print(boot.round(4).to_string())
    print(splits.to_string())


if __name__ == "__main__":
    main()
