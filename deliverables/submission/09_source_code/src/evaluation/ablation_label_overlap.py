"""Ablation: how much does the prior study's training cut-off inflate rolling-origin results?

The prior study's rolling design trained on all labelled rows up to origin O-1 and tested on origin O.
A two-year label at origin O-1 depends on events in years O-1 and O, so it overlaps the test window
(those outcomes would not be known at prediction time). This study's design trains HGB only on origins
<= O-2, whose windows end before O.

Both variants of E1 (HGB, baseline features) are evaluated on identical test rows. This is a
diagnostic, not a model to be used: in the "overlap" variant the latest training rows' outcome windows overlap the test window (D-29).

Usage: python -m src.evaluation.ablation_label_overlap --lag 0
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import cluster_bootstrap, per_origin, summarize
from src.evaluation.run_experiments import evaluable, make

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, default=0)
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    rows = pd.read_parquet(ROOT / f"data/processed/risk_rows_lag{a.lag}.parquet")
    max_origin = int(rows[evaluable(rows)].origin_year.max())
    origins = list(range(2018 if a.lag == 1 else 2017, max_origin + 1))
    preds = {"E1_cutoff_O-2_(this_study)": [], "E1_cutoff_O-1_(prior_study,_overlapping_labels)": []}
    for O in origins:
        test = rows[(rows.origin_year == O) & evaluable(rows)]
        for name, gap in [("E1_cutoff_O-2_(this_study)", 2), ("E1_cutoff_O-1_(prior_study,_overlapping_labels)", 1)]:
            tr = rows[(rows.origin_year <= O - gap) & rows.known2]
            m = make("E1_HGB_baseline").fit(tr)
            p = test[["unitid", "origin_year", "y2"]].copy()
            p["risk"] = m.predict_risk2(test)
            p["model"] = name
            preds[name].append(p)
    preds = {k: pd.concat(v, ignore_index=True) for k, v in preds.items()}
    run_id = f"ablation_overlap_lag{a.lag}_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "results/runs" / run_id
    out.mkdir(parents=True)
    s = []
    for k, p in preds.items():
        po = per_origin(p).assign(model=k)
        po.to_csv(out / f"per_origin_{k}.csv", index=False)
        d = summarize(p)
        d.update(model=k, mean_per_origin_ap=po.average_precision.mean())
        s.append(d)
    pd.DataFrame(s).to_csv(out / "metrics_summary.csv", index=False)
    cluster_bootstrap(preds, B=a.B).to_csv(out / "bootstrap_ci.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(dict(run_id=run_id, lag=a.lag, test_origins=origins,
                                                         B=a.B, created=datetime.now().isoformat()), indent=2))
    print(run_id)
    print(pd.DataFrame(s)[["model", "average_precision", "mean_per_origin_ap", "roc_auc"]].to_string())
    print(pd.read_csv(out / "bootstrap_ci.csv").to_string())


if __name__ == "__main__":
    main()
