"""Build the dashboard data mart from the frozen research artifacts (read-only).

Usage (from the project root):  dashboard/.venv/bin/python dashboard/build_data_mart.py
Writes only to dashboard/artifacts/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from services.research_link import DASH, PRIMARY_RUN, ROOT, RUN_DIR
from services import scoring
from services.institution_registry import build_registry
from src.evaluation.metrics import topk_flags
from src.evaluation.run_experiments import evaluable
from src.features.build_features import BASELINE, ENHANCED
from src.labels.labels import ANALYSIS_DATE, survival_intervals

ART = DASH / "artifacts"
LATEST_ORIGIN = 2026
SERVE_VERSION = f"E4-serve-O{LATEST_ORIGIN} (frozen E4 specification; intervals <= {LATEST_ORIGIN - 1})"
FIN_COLS = ["total_revenue", "total_expenses", "endowment_eoy", "total_assets", "total_liabilities",
            "unrestricted_net_assets", "total_net_assets", "tuition_revenue_net", "investment_return",
            "tuition_allowances", "fall_enrollment", "fall_first_time", "annual_enrollment", "fin_any_core_imputed",
            "has_f2", "has_ef", "eligible", "enroll_trailing_median", "data_availability_date"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ART.mkdir(exist_ok=True)
    src_files = {
        "risk_rows": ROOT / "data/processed/risk_rows_lag1.parquet",
        "e4_predictions": RUN_DIR / "oot_predictions_E4_Hazard_enhanced.parquet",
        "panel": ROOT / "data/processed/institution_year_panel.parquet",
        "directory": ROOT / "data/interim/hd.parquet",
        "events": ROOT / "data/processed/verified_events.csv",
        "candidates": ROOT / "data/processed/unverified_event_candidates.csv",
    }
    hashes_before = {k: sha(v) for k, v in src_files.items()}
    rows = pd.read_parquet(src_files["risk_rows"])
    saved = pd.read_parquet(src_files["e4_predictions"])
    panel = pd.read_parquet(src_files["panel"])
    hd = pd.read_parquet(src_files["directory"])
    events = pd.read_csv(src_files["events"])
    cand = pd.read_csv(src_files["candidates"])
    ints = survival_intervals(rows)

    # ---- historical: origin-specific refits verified against the saved predictions ----------------
    saved = saved.assign(saved_order=np.arange(len(saved)))
    saved["top_decile"] = topk_flags(saved, 0.10)          # research convention, saved row order
    fparams, heads, decs, contribs, checks = [], [], [], [], []
    for O in sorted(saved.origin_year.unique()):
        test = rows[(rows.origin_year == O) & evaluable(rows)].reset_index(drop=True)
        sv = saved[saved.origin_year == O].reset_index(drop=True)
        assert (test.unitid.values == sv.unitid.values).all(), f"row order differs at origin {O}"
        tr = ints[ints.interval_year <= O - 1]
        m = scoring.fit_origin(ints, O)
        fp, head = scoring.params(m, O, len(tr), int(tr.event.sum()))
        dec, long = scoring.score(test, fp, head)
        d_risk = float(np.abs(dec.risk2.values - sv.risk.values).max())
        d_h1 = float(np.abs(dec.hazard_y1.values - sv.hazard1.values).max())
        ok = d_risk < scoring.TOL and d_h1 < scoring.TOL
        checks.append(dict(origin_year=O, rows=len(test), max_abs_diff_risk2=d_risk, max_abs_diff_hazard1=d_h1,
                           reproduces_saved=ok, converged=head["converged"]))
        head["explanation_available"] = ok
        fparams.append(fp); heads.append(head)
        dec = dec.assign(unitid=test.unitid.values, origin_year=O, predictor_year=test.year.values,
                         data_availability_date=test.data_availability_date.values,
                         saved_risk2=sv.risk.values, saved_hazard1=sv.hazard1.values,
                         top_decile=sv.top_decile.values, observed_y2=sv.y2.values,
                         n_features_observed=test[ENHANCED].notna().sum(axis=1).values,
                         window2_truncated=test.window2_truncated.values, explanation_available=ok)
        decs.append(dec)
        contribs.append(long.assign(explanation_available=ok))
        print(f"origin {O}: {len(test)} rows, max|diff| risk {d_risk:.2e}, hazard1 {d_h1:.2e}, reproduces={ok}")
    hist = pd.concat(decs, ignore_index=True)
    hist["mode"] = "historical"
    hist["model_version"] = f"E4_Hazard_enhanced, run {PRIMARY_RUN} (saved out-of-time prediction)"
    hist["status_note"] = ""

    # ---- latest: application-serving fit at origin 2026 -------------------------------------------
    O = LATEST_ORIGIN
    cohort = rows[rows.origin_year == O].reset_index(drop=True)
    reg_hd = hd.groupby("unitid").hd_year.max()
    ev_date = cohort.event_date
    occurred = ev_date.notna() & (ev_date <= ANALYSIS_DATE)                 # verified event after origin, by status date
    not_listed = ~cohort.unitid.map(reg_hd).ge(2025) & ~occurred            # absent from the 2025 directory, status unknown
    ctrl25 = hd[hd.hd_year == 2025].set_index("unitid").institution_control
    not_pnp = cohort.unitid.map(ctrl25).ne(2) & ~occurred & ~not_listed     # no longer private nonprofit in 2025 directory
    status = np.where(occurred, "excluded: verified event on " + ev_date.dt.strftime("%Y-%m-%d").fillna("") + " (before the status date 2026-12-13)",
                      np.where(not_listed, "excluded: not in the 2025 IPEDS directory; operating status unverified",
                               np.where(not_pnp, "excluded: no longer private not-for-profit in the 2025 IPEDS directory (outside the validated population)",
                                        "scored")))
    cohort["status_note"] = status
    tr = ints[ints.interval_year <= O - 1]
    m = scoring.fit_origin(ints, O)
    fp, head = scoring.params(m, O, len(tr), int(tr.event.sum()))
    dec, long = scoring.score(cohort, fp, head)
    d_obj = float(np.abs(dec.risk2.values - m.predict_risk2(cohort)).max())
    checks.append(dict(origin_year=O, rows=len(cohort), max_abs_diff_risk2=d_obj, max_abs_diff_hazard1=np.nan,
                       reproduces_saved=np.nan, converged=head["converged"],
                       note="no saved prediction exists; difference is extracted parameters vs fitted model object"))
    assert d_obj < scoring.TOL
    head["explanation_available"] = True
    fparams.append(fp); heads.append(head)
    active = cohort.status_note.eq("scored").to_numpy()
    lat = dec.assign(unitid=cohort.unitid.values, origin_year=O, predictor_year=cohort.year.values,
                     data_availability_date=cohort.data_availability_date.values, saved_risk2=np.nan,
                     saved_hazard1=np.nan, observed_y2=np.nan,
                     n_features_observed=cohort[ENHANCED].notna().sum(axis=1).values,
                     window2_truncated=True, explanation_available=True, status_note=cohort.status_note.values)
    lat = lat[active].reset_index(drop=True)
    lat["top_decile"] = scoring.relative_position(lat.risk2)[1].values
    lat["mode"] = "latest"
    lat["model_version"] = SERVE_VERSION
    long = long[long.unitid.isin(lat.unitid)]
    contribs.append(long.assign(explanation_available=True))
    excluded_latest = cohort.loc[~active, ["unitid", "year", "status_note"]]

    pred = pd.concat([hist, lat], ignore_index=True)
    pred["display_risk2"] = np.where(pred["mode"] == "historical", pred.saved_risk2, pred.risk2)
    pred["display_hazard_y1"] = np.where(pred["mode"] == "historical", pred.saved_hazard1, pred.hazard_y1)
    pred["percentile"] = pred.groupby(["mode", "origin_year"]).display_risk2.transform(lambda s: s.rank(method="max", pct=True) * 100)
    pred["cohort_size"] = pred.groupby(["mode", "origin_year"]).unitid.transform("size")
    pred["forecast_window"] = pred.origin_year.astype(str) + "-01-01 to " + (pred.origin_year + 1).astype(str) + "-12-31"
    pred["completeness"] = pred.n_features_observed / len(ENHANCED)
    names = hd.sort_values("hd_year").groupby("unitid").tail(1).set_index("unitid")
    pred["institution_name"] = pred.unitid.map(names.institution_name.str.strip())
    pred["state"] = pred.unitid.map(names.state)
    assert not pred.duplicated(["mode", "origin_year", "unitid"]).any()

    contrib = pd.concat(contribs, ignore_index=True)
    contrib["mode"] = np.where(contrib.origin_year == LATEST_ORIGIN, "latest", "historical")
    cohort_raw = contrib.groupby(["mode", "origin_year", "feature"]).raw_value.median().rename("peer_median")
    contrib = contrib.join(cohort_raw, on=["mode", "origin_year", "feature"])
    assert not contrib.duplicated(["mode", "origin_year", "unitid", "feature"]).any()
    # contributions reconstruct the linear predictor
    s = contrib.groupby(["mode", "origin_year", "unitid"]).contribution.sum()
    chk = pred.set_index(["mode", "origin_year", "unitid"]).feature_sum
    assert np.abs(s.reindex(chk.index) - chk).max() < 1e-9

    # ---- registry -----------------------------------------------------------------------------
    reg = build_registry(hd, panel, events, cand)
    hcount = hist.groupby("unitid").size()
    reg["historical_estimates"] = reg.unitid.map(hcount).fillna(0).astype(int)
    reg["latest_forecast_status"] = "not in the origin-2026 eligible cohort (no eligible FY2024 record)"
    reg.loc[~reg.ever_eligible, "latest_forecast_status"] = "outside the validated research population"
    cs = cohort.set_index("unitid").status_note
    reg.loc[reg.unitid.isin(cs.index), "latest_forecast_status"] = reg.unitid.map(cs)
    pre = reg.event_date.notna() & (reg.event_date < pd.Timestamp(f"{LATEST_ORIGIN}-01-01")) & reg.ever_eligible
    reg.loc[pre, "latest_forecast_status"] = "excluded: verified event before the forecast origin"

    # ---- financial history (panel institutions; FY2012-FY2024) ----------------------------------
    fin = panel[(panel.year <= 2024)][["unitid", "year"] + FIN_COLS].copy()
    feats = pd.read_parquet(ROOT / "data/processed/enhanced_features.parquet")[["unitid", "year"] + ENHANCED]
    fin = fin.merge(feats, on=["unitid", "year"], how="left")
    assert not fin.duplicated(["unitid", "year"]).any()

    # ---- research metrics (copied from frozen artifacts, not recomputed) -------------------------
    ms = pd.read_csv(RUN_DIR / "metrics_summary.csv")
    mx = pd.read_csv(RUN_DIR / "metrics_summary_excl2025.csv")
    bc = pd.read_csv(RUN_DIR / "bootstrap_ci.csv")
    bx = pd.read_csv(RUN_DIR / "bootstrap_ci_excl2025.csv")
    research = dict(run_id=PRIMARY_RUN,
                    summary=ms[ms.design == "rolling_origin"].to_dict("records"),
                    summary_excl2025=mx.to_dict("records"), bootstrap=bc.to_dict("records"),
                    bootstrap_excl2025=bx.to_dict("records"),
                    ablation=pd.read_csv(ROOT / "results/tables/feature_group_ablation.csv").to_dict("records"),
                    false_positive=pd.read_csv(ROOT / "results/tables/false_positive_summary.csv").to_dict("records"),
                    global_coefficients=pd.read_csv(ROOT / "results/tables/hazard_coefficients_E4_enhanced_lag1.csv").to_dict("records"))

    # ---- coverage ---------------------------------------------------------------------------
    cov = [
        ("Searchable institutions (UNITIDs in the IPEDS HD directory, 2012–2025)", len(reg)),
        ("Private not-for-profit four-year institutions in the research panel", int(reg.in_research_panel.sum())),
        ("Historically eligible institutions (any eligible year FY2012–FY2024)", int(reg.ever_eligible.sum())),
        ("Eligible institution-years (FY2012–FY2024)", int(panel[(panel.year <= 2024)].eligible.sum())),
        ("Institutions with saved historical out-of-time E4 estimates (origins 2018–2025)", int(hist.unitid.nunique())),
        ("Historical institution-origin estimates", len(hist)),
        ("Historical estimates with verified local explanations", int(hist.explanation_available.sum())),
        (f"Institutions eligible for the latest forecast (origin {LATEST_ORIGIN}, FY2024 predictors)", len(cohort)),
        ("  excluded: verified event between origin and status date", int(occurred.sum())),
        ("  excluded: absent from 2025 directory, status unverified", int(not_listed.sum())),
        ("  excluded: control changed from private not-for-profit in the 2025 directory", int(not_pnp.sum())),
        (f"Institutions scored for the latest forecast (origin {LATEST_ORIGIN})", len(lat)),
        ("  of which top decile (relative screening flag)", int(lat.top_decile.sum())),
        ("  of which with an announced but not completed event (scored, flagged)", int(reg[reg.unitid.isin(lat.unitid)].announced_event_pending.sum())),
        ("Historically eligible institutions not scored at origin 2026", int(reg.ever_eligible.sum() - len(lat))),
        ("  with a verified event before 2026-01-01", int(pre.sum())),
        ("  excluded from the origin-2026 cohort (see the three exclusion lines above)", int((~active).sum())),
        ("  not eligible in FY2024 (no event; e.g. size band, exclusions or no FY2024 record)",
         int((reg.ever_eligible & ~reg.unitid.isin(cohort.unitid) & ~pre).sum())),
        ("Searchable institutions outside the validated population (never eligible)", int((~reg.ever_eligible).sum())),
    ]
    cov = pd.DataFrame(cov, columns=["measure", "count"])

    # ---- write --------------------------------------------------------------------------------
    reg.to_parquet(ART / "registry.parquet", index=False)
    pred.to_parquet(ART / "predictions.parquet", index=False)
    contrib.to_parquet(ART / "contributions.parquet", index=False)
    pd.concat(fparams, ignore_index=True).to_parquet(ART / "model_feature_params.parquet", index=False)
    pd.DataFrame(heads).to_csv(ART / "model_fits.csv", index=False)
    pd.DataFrame(checks).to_csv(ART / "model_fit_checks.csv", index=False)
    excluded_latest.to_csv(ART / "latest_forecast_exclusions.csv", index=False)
    fin.to_parquet(ART / "financials.parquet", index=False)
    cov.to_csv(ART / "coverage_summary.csv", index=False)
    (ART / "research_metrics.json").write_text(json.dumps(research, indent=1, default=str))
    hashes_after = {k: sha(v) for k, v in src_files.items()}
    assert hashes_before == hashes_after
    (ART / "build_manifest.json").write_text(json.dumps(dict(
        built=datetime.now().isoformat(timespec="seconds"), primary_run=PRIMARY_RUN, latest_origin=LATEST_ORIGIN,
        status_date=str(ANALYSIS_DATE.date()), serving_model=SERVE_VERSION, features=ENHANCED,
        baseline_features=BASELINE, sources={k: dict(path=str(v.relative_to(ROOT)), sha256=hashes_before[k]) for k, v in src_files.items()}),
        indent=1))
    print(cov.to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    main()
