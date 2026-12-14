"""Error analysis and comparison with the prior study's frozen results (primary lag-1 run).

Outputs (results/tables/):
  missed_events_{model}.csv      event institutions not captured under definition A (flagged at an origin
                                 whose two-year window contains the event) and/or definition B (flagged at
                                 any test origin on or before the event). They have closed or merged, so
                                 naming them is factual.
  capture_by_definition.csv      captured / missed counts under both definitions, by event type
  reserve_percentiles_captured_vs_missed_E4.csv   reserve-ratio percentiles (last test row) of captured vs
                                 missed event institutions, both definitions
  false_positive_summary.csv     aggregate counts only. Flagged institutions with no event are NOT listed
                                 by name in any report: a high score is not a prediction that an
                                 operating institution will fail.
  prior_study_comparison.csv     Nischal's frozen table1.json numbers next to this study's

Usage: python -m src.evaluation.error_analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import topk_flags

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results/tables"
MODELS = ["E1_HGB_baseline", "E2_HGB_enhanced", "E3_Hazard_baseline", "E4_Hazard_enhanced"]


def main() -> None:
    run = ROOT / "results/runs" / (ROOT / "results/runs/LATEST_lag1.txt").read_text().strip()
    run0 = ROOT / "results/runs" / (ROOT / "results/runs/LATEST_lag0.txt").read_text().strip()
    ev = pd.read_csv(ROOT / "data/processed/verified_events.csv")
    fp_rows, cap_rows = [], []
    for m in MODELS:
        p = pd.read_parquet(run / f"oot_predictions_{m}.parquet")
        p["flag"] = topk_flags(p, 0.10)
        lt = pd.read_csv(run / f"lead_time_{m}.csv")
        ev_inst = set(p[p.y2 == 1].unitid)
        in_window = set(p[p.flag & (p.y2 == 1)].unitid)                       # definition A
        any_prior = set(lt[lt.ever_flagged].unitid)                           # definition B
        assert ev_inst == set(lt.unitid), "lead-time cohort differs from evaluation cohort"
        evt = ev[["unitid", "institution_name", "event_type", "effective_date", "evidence_layer", "confidence"]]
        miss = (pd.DataFrame({"unitid": sorted(ev_inst)})
                .assign(flagged_in_window=lambda d: d.unitid.isin(in_window),
                        flagged_any_prior=lambda d: d.unitid.isin(any_prior))
                .merge(evt, on="unitid", how="left"))
        miss = miss[~miss.flagged_in_window | ~miss.flagged_any_prior]
        miss.to_csv(TAB / f"missed_events_{m}.csv", index=False)
        typ = ev.set_index("unitid").event_type
        for name, caught in [("A_in_window", in_window), ("B_any_prior_flag", any_prior)]:
            for t in ["closure", "merger_absorbed", "all"]:
                u = [x for x in ev_inst if t == "all" or typ.get(x) == t]
                c = [x for x in u if x in caught]
                cap_rows.append(dict(model=m, definition=name, event_type=t, event_institutions=len(u),
                                     flagged=len(c), missed=len(u) - len(c),
                                     miss_rate=(len(u) - len(c)) / len(u) if u else float("nan")))
        neg = p[p.y2 == 0]
        ever_event = set(ev.unitid)
        fl = neg[neg.flag]
        fp_rows.append(dict(model=m, flagged_negative_rows=len(fl),
                            flagged_negative_institutions=fl.unitid.nunique(),
                            of_which_later_event_outside_window=fl[fl.unitid.isin(ever_event)].unitid.nunique(),
                            of_which_no_event_through_analysis_date=fl[~fl.unitid.isin(ever_event)].unitid.nunique(),
                            event_institutions=len(ev_inst),
                            captured_A_in_window=len(in_window & ev_inst), captured_B_any_prior=len(any_prior)))
    pd.DataFrame(cap_rows).to_csv(TAB / "capture_by_definition.csv", index=False)

    # ---- reserve position of captured vs missed event institutions (E4) ----------------------
    # Percentile of each event institution's LAST test row (latest origin before its event) among
    # all rows of the pooled lag-1 test cohort, for the two reserve ratios. Descriptive only.
    feats = pd.read_parquet(ROOT / "data/processed/enhanced_features.parquet",
                            columns=["unitid", "year", "unrestricted_na_to_expenses", "endowment_to_expenses"])
    p = pd.read_parquet(run / "oot_predictions_E4_Hazard_enhanced.parquet").merge(feats, on=["unitid", "year"], how="left")
    p["flag"] = topk_flags(p, 0.10)
    for c in ["unrestricted_na_to_expenses", "endowment_to_expenses"]:
        p[c + "_pct"] = p[c].rank(pct=True)
    lt = pd.read_csv(run / "lead_time_E4_Hazard_enhanced.csv")
    evi = p[p.unitid.isin(set(p[p.y2 == 1].unitid))]
    last = evi.sort_values("origin_year").groupby("unitid").tail(1).set_index("unitid")
    last["A"] = last.index.isin(set(p[p.flag & (p.y2 == 1)].unitid))
    last["B"] = last.index.isin(set(lt[lt.ever_flagged].unitid))
    res = []
    for d in ("A", "B"):
        for t in ("closure", "merger_absorbed"):
            for cap_, g in last[last.event_type == t].groupby(d):
                res.append(dict(definition=d, event_type=t, captured=bool(cap_), n=len(g),
                                median_pct_unrestricted_na_to_expenses=g.unrestricted_na_to_expenses_pct.median(),
                                median_pct_endowment_to_expenses=g.endowment_to_expenses_pct.median()))
    pd.DataFrame(res).to_csv(TAB / "reserve_percentiles_captured_vs_missed_E4.csv", index=False)
    pd.DataFrame(fp_rows).to_csv(TAB / "false_positive_summary.csv", index=False)

    # ---- comparison with the prior study ----------------------------------------------------
    f = next((ROOT / "data/raw/prior_research").rglob("table1.json"))
    t1 = json.loads(f.read_text())
    s1 = pd.read_csv(run / "metrics_summary.csv").set_index(["design", "model"])
    s0 = pd.read_csv(run0 / "metrics_summary.csv").set_index(["design", "model"])
    E1 = "E1_HGB_baseline"
    rec = {r["top"]: r for r in t1["recall"]}
    rows = [
        ("Institution-years (universe)", t1["universe"]["institution_years"], None, None, "Prior: all panel rows to cutoff 2022; here: evaluated rows"),
        ("Grouped 5-fold CV average precision, HGB baseline", t1["grouped_cv"]["pr_auc_gbm"],
         s0.loc[("grouped_cv_5fold", E1), "average_precision"], s1.loc[("grouped_cv_5fold", E1), "average_precision"],
         "Pooled out-of-fold AP. Grouped CV mixes calendar years (not a forecast)"),
        ("Rolling-origin mean per-origin AP, HGB baseline", t1["rolling_origin"]["mean"],
         s0.loc[("rolling_origin", E1), "mean_per_origin_ap"], s1.loc[("rolling_origin", E1), "mean_per_origin_ap"],
         "Prior design trained on labels overlapping the test window; different origins (prior: 2019-2023)"),
        ("Out-of-time AP (prior: single 2023 test year)", t1["out_of_time"]["pr_auc"], None, None,
         "No single-year equivalent reported here; see per-origin table"),
        ("Institution capture, top 10%, HGB baseline", rec["10%"]["inst_recall"],
         s0.loc[("rolling_origin", E1), "inst_capture_top10"], s1.loc[("rolling_origin", E1), "inst_capture_top10"],
         "Prior: pooled across grouped-CV predictions; here: yearly watch lists in rolling-origin test"),
        ("Rolling-origin pooled AP, Hazard enhanced (E4)", None,
         s0.loc[("rolling_origin", "E4_Hazard_enhanced"), "average_precision"],
         s1.loc[("rolling_origin", "E4_Hazard_enhanced"), "average_precision"], "New in this study"),
    ]
    pd.DataFrame(rows, columns=["quantity", "prior_study_frozen_2026_08_07", "this_study_lag0", "this_study_lag1_primary", "note"]) \
        .to_csv(TAB / "prior_study_comparison.csv", index=False)
    print(pd.DataFrame(fp_rows).to_string())
    print(pd.read_csv(TAB / "prior_study_comparison.csv").to_string())


if __name__ == "__main__":
    main()
