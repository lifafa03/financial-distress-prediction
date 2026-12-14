"""Controlled sensitivity: total-revenue ratios treated as missing when total revenue is nonpositive (D-36).

In a few institution-years investment losses make IPEDS total revenue (F2D16) zero or negative. The prior
study's ratios operating_margin = (F2D16 - F2E131) / F2D16 and tuition_dependence = F2D01 / F2D16 then change
sign and stop measuring what their names say. This variant sets both ratios to missing whenever
F2D16 <= 0; the missing values are then handled exactly as any other missing value (train-fitted
1st/99th winsorizing bounds, train-median imputation, standardization). Nothing else changes.

The treatment is applied to E1 (HGB, 10 features) and E4 (hazard, 21 features) with the splits, cohorts,
preprocessing and paired institution-cluster bootstrap of src.evaluation.controlled_variants. The primary
specification is preserved: the primary configurations are re-fitted here and must reproduce the published
E1 and E4 predictions exactly (asserted). This is a sensitivity analysis, not a respecification.

Usage: python -m src.evaluation.negative_revenue_sensitivity [--B 1000]
Writes results/runs/negative_revenue_lag1_<ts>/ and results/tables/negative_revenue_sensitivity.csv
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

from src.evaluation.controlled_variants import ROOT, TAB, paired_bootstrap, rolling, summarize, with_q
from src.features.build_features import BASELINE, ENHANCED

RATIOS = ["operating_margin", "tuition_dependence"]


def nonpositive_revenue_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Copy of the risk rows with RATIOS set to missing where total revenue <= 0."""
    pan = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet",
                          columns=["unitid", "year", "total_revenue"])
    v = rows.merge(pan, on=["unitid", "year"], how="left", validate="many_to_one")
    assert len(v) == len(rows)
    mask = v.total_revenue.le(0)
    v.loc[mask, RATIOS] = np.nan
    return v.drop(columns="total_revenue"), mask


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--B", type=int, default=1000)
    a = ap_.parse_args()
    lag1 = (ROOT / "results/runs/LATEST_lag1.txt").read_text().strip()
    prim = ROOT / "results/runs" / lag1
    run_id = "negative_revenue_lag1_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "results/runs" / run_id
    out.mkdir(parents=True)
    rows = pd.read_parquet(ROOT / "data/processed/risk_rows_lag1.parquet")
    rows_nr, mask = nonpositive_revenue_rows(rows)
    data = {"primary": rows, "nonpos_rev_missing": rows_nr}
    origins = json.loads((prim / "run_config.json").read_text())["test_origins"]
    P = with_q((0.01, 0.99))
    configs = {
        "E4_primary": ("hazard", ENHANCED, P, "primary"),
        "E4_nonpos_revenue_ratios_missing": ("hazard", ENHANCED, P, "nonpos_rev_missing"),
        "E1_primary": ("hgb", BASELINE, P, "primary"),
        "E1_nonpos_revenue_ratios_missing": ("hgb", BASELINE, P, "nonpos_rev_missing"),
    }

    class Rows(dict):
        def __getitem__(self, k):
            return data[k]

    preds, _ = rolling(Rows(), origins, configs)
    chk = {}
    for k, f in (("E4_primary", "oot_predictions_E4_Hazard_enhanced.parquet"),
                 ("E1_primary", "oot_predictions_E1_HGB_baseline.parquet")):
        ref = pd.read_parquet(prim / f)
        d = float(np.abs(preds[k].risk.to_numpy() - ref.risk.to_numpy()).max())
        same = preds[k][["unitid", "origin_year", "y2"]].reset_index(drop=True).equals(
            ref[["unitid", "origin_year", "y2"]].reset_index(drop=True))
        chk[k] = dict(max_abs_risk_diff=d, same_rows=same)
        assert same and d < 1e-9, f"{k} does not reproduce the primary run: {d}"
    for k, p in preds.items():
        p.to_parquet(out / f"oot_predictions_{k}.parquet", index=False)

    # exposure: affected rows in the panel used for training/testing and in the evaluated test cohort
    test_keys = preds["E4_primary"][["unitid", "year", "y2"]]
    aff = rows.assign(nonpos=mask.to_numpy())[["unitid", "year", "nonpos"]].drop_duplicates(["unitid", "year"])
    tk = test_keys.merge(aff, on=["unitid", "year"], how="left")
    exposure = dict(risk_rows_nonpositive_revenue=int(mask.sum()),
                    distinct_institution_years=int(aff.nonpos.sum()),
                    test_rows_affected=int(tk.nonpos.sum()),
                    test_event_rows_affected=int((tk.nonpos & (tk.y2 == 1)).sum()))

    res = []
    for fam in ("E4", "E1"):
        ks = [k for k in configs if k.startswith(fam)]
        ref = f"{fam}_primary"
        b = paired_bootstrap({k: preds[k] for k in ks}, ref=ref, B=a.B)
        s0 = summarize(preds[ref])
        for k in ks:
            s = summarize(preds[k])
            s.update(model=fam, config=k, ap_ci_lo=b[k]["ap_lo"], ap_ci_hi=b[k]["ap_hi"],
                     delta_ap_vs_primary=s["average_precision"] - s0["average_precision"],
                     delta_ap_lo=b[k]["d_ap_lo"], delta_ap_hi=b[k]["d_ap_hi"],
                     delta_brier_lo=b[k]["d_brier_lo"], delta_brier_hi=b[k]["d_brier_hi"])
            res.append(s)
    # E4 - E1 under each treatment (paired, same resamples)
    pair = {}
    for tag, k4, k1 in (("primary", "E4_primary", "E1_primary"),
                        ("nonpos_rev_missing", "E4_nonpos_revenue_ratios_missing", "E1_nonpos_revenue_ratios_missing")):
        b = paired_bootstrap({k1: preds[k1], k4: preds[k4]}, ref=k1, B=a.B)
        pair[tag] = dict(delta_ap=summarize(preds[k4])["average_precision"] - summarize(preds[k1])["average_precision"],
                         lo=b[k4]["d_ap_lo"], hi=b[k4]["d_ap_hi"])
    t = pd.DataFrame(res)[["model", "config", "n_rows", "n_pos", "n_event_inst", "average_precision", "ap_ci_lo",
                           "ap_ci_hi", "delta_ap_vs_primary", "delta_ap_lo", "delta_ap_hi", "brier",
                           "delta_brier_lo", "delta_brier_hi", "precision_top10", "capture_A_top10", "capture_B_top10"]]
    for tag, v in pair.items():
        t.loc[t.config.str.endswith("primary" if tag == "primary" else "missing"), ["e4_minus_e1", "e4_minus_e1_lo", "e4_minus_e1_hi"]] = \
            [v["delta_ap"], v["lo"], v["hi"]]
    t.to_csv(TAB / "negative_revenue_sensitivity.csv", index=False)
    t.to_csv(out / "negative_revenue_sensitivity.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(dict(
        run_id=run_id, based_on=lag1, test_origins=origins, bootstrap_B=a.B, seed=42,
        treatment="operating_margin and tuition_dependence set to missing where total_revenue (F2D16) <= 0",
        exposure=exposure, e4_minus_e1=pair, reproduction_checks=chk,
        purpose="sensitivity; primary specification unchanged (D-36)", created=datetime.now().isoformat()),
        indent=2, default=str))
    pd.set_option("display.width", 250)
    print(json.dumps(exposure), json.dumps(pair, default=float))
    print(t.round(4).to_string())
    print(run_id)


if __name__ == "__main__":
    main()
