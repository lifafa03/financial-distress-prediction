"""Automated checks behind reports/final_methodological_verification.md (D-35 to D-38).

Checks (each PASS or FAIL; judgement calls are made in the report, not here):
  C1 censoring    - truncated windows occur only for origin 2025, observed to the analysis date; no row whose
                    nominal window ends after 31 Dec 2026 is treated as a known negative; complete-follow-up
                    metrics recomputed independently from saved predictions match metrics_summary_excl2025.csv.
  C3 negative rev - the negative-revenue sensitivity table is recomputed from its saved predictions with the
                    independent AP of src.audit.verify_results; the re-fitted primary configurations equal the
                    published E1/E4 predictions; affected rows are exactly those with total revenue <= 0.
  C5/C6 wording   - superseded phrases (listed below) do not occur in any report, the README or the app template.
  C7 run IDs      - every run ID cited in reports, README and app is CURRENT in results/runs/RUNS_INDEX.md
                    (historical mentions are allowed only in the decision log, audit reports and RUNS_INDEX).
Usage: python -m src.audit.final_verification
Writes results/audit/final_verification_checks.csv and .md
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.audit.verify_results import ap

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/runs"
DOCS = sorted((ROOT / "reports").glob("*.md")) + [ROOT / "README.md", ROOT / "src/app/template.html"]
HISTORICAL = {"decision_log.md", "final_audit_report.md", "final_methodological_verification.md"}
SUPERSEDED_PHRASES = [
    r"earliest date on which", r"first public release", r"between November \*?t\*?\+1 and January",
    r"Nov t\+1 - Jan t\+2", r"after the covariates were first released", r"follows the first, provisional",
    r"follows the first \(provisional\)", r"probably understates", r"recall\s+are understated",
    r"unknown, never negative", r"reduces? the probability", r"lower probability of", r"reserves alone account",
    r"gain comes from the balance-sheet", r"gain in ranking comes from", r"locates the gain in",
    r"\bcauses?\b closure", r"Reserves, not the model",
]
RUN_RE = re.compile(r"\b((?:lag[01]|ablation_overlap_lag[01]|controlled_variants_lag1|negative_revenue_lag1)_\d{8}_\d{6})\b")


def run_status() -> dict:
    st = {}
    for line in (RUNS / "RUNS_INDEX.md").read_text().splitlines():
        m = re.match(r"\|\s*([\w]+_\d{8}_\d{6})\s*\|[^|]*\|\s*(.*)\|", line)
        if m:
            st[m.group(1)] = "CURRENT" if "CURRENT" in m.group(2) else ("ABORTED" if "ABORTED" in m.group(2) else "SUPERSEDED")
    return st


def main():
    out = []
    add = lambda item, check, ok, detail: out.append(dict(item=item, check=check, result="PASS" if ok else "FAIL", detail=detail))
    lag1 = (RUNS / "LATEST_lag1.txt").read_text().strip()
    cfg = json.loads((RUNS / lag1 / "run_config.json").read_text())
    an = pd.Timestamp(cfg.get("analysis_date", "2026-12-13"))

    # C1 censoring
    r = pd.read_parquet(ROOT / "data/processed/risk_rows_lag1.parquet")
    from src.evaluation.run_experiments import evaluable
    ev = r[evaluable(r)]
    tr = ev[ev.window2_truncated.astype(bool)]
    add("1 Censoring", "among evaluated rows, truncated two-year windows occur only for origin 2025, observed to the analysis date",
        set(tr.origin_year) <= {2025} and (tr.window2_obs_end == an).all(),
        f"{len(tr)} truncated rows; origins {sorted(set(tr.origin_year))}; obs_end {sorted(set(tr.window2_obs_end.dt.date))}")
    late = r[(r.window2_end > pd.Timestamp("2026-12-31")) & r.known2.astype(bool) & (r.y2 == 0)]
    add("1 Censoring", "no window ending after 31 Dec 2026 treated as a known negative", len(late) == 0, f"{len(late)} rows")
    p4 = pd.read_parquet(RUNS / lag1 / "oot_predictions_E4_Hazard_enhanced.parquet")
    p1 = pd.read_parquet(RUNS / lag1 / "oot_predictions_E1_HGB_baseline.parquet")
    sx = pd.read_csv(RUNS / lag1 / "metrics_summary_excl2025.csv").set_index("model")
    for name, p in (("E4_Hazard_enhanced", p4), ("E1_HGB_baseline", p1)):
        q = p[p.origin_year < 2025]
        v = ap(q.y2.to_numpy(int), q.risk.to_numpy())
        add("1 Censoring", f"complete-follow-up AP of {name} recomputed independently",
            abs(v - sx.loc[name, "average_precision"]) < 1e-9 and len(q) == sx.loc[name, "n_rows"],
            f"{v:.6f} vs {sx.loc[name, 'average_precision']:.6f}; rows {len(q)}")
    days = (an - pd.Timestamp("2025-01-01")).days + 1
    add("1 Censoring", "origin-2025 observed days", days == 712, f"{days} of 730")

    # C3 negative revenue
    nr = sorted(RUNS.glob("negative_revenue_lag1_*"))[-1]
    t = pd.read_csv(nr / "negative_revenue_sensitivity.csv").set_index("config")
    for k in t.index:
        p = pd.read_parquet(nr / f"oot_predictions_{k}.parquet")
        v = ap(p.y2.to_numpy(int), p.risk.to_numpy())
        add("3 Negative revenue", f"AP of {k} recomputed independently", abs(v - t.loc[k, "average_precision"]) < 1e-9,
            f"{v:.6f} vs {t.loc[k, 'average_precision']:.6f}")
    for k, ref in (("E4_primary", p4), ("E1_primary", p1)):
        p = pd.read_parquet(nr / f"oot_predictions_{k}.parquet")
        same = p[["unitid", "origin_year", "y2"]].reset_index(drop=True).equals(ref[["unitid", "origin_year", "y2"]].reset_index(drop=True))
        d = float(np.abs(p.risk.to_numpy() - ref.risk.to_numpy()).max())
        add("3 Negative revenue", f"{k} re-fit equals published predictions (same rows)", same and d < 1e-9, f"max |diff| {d:.2e}")
    a = pd.read_parquet(nr / "oot_predictions_E4_nonpos_revenue_ratios_missing.parquet")
    b = pd.read_parquet(nr / "oot_predictions_E1_nonpos_revenue_ratios_missing.parquet")
    add("3 Negative revenue", "treatment applied to E1 and E4 on identical cohorts",
        a[["unitid", "origin_year", "y2"]].equals(b[["unitid", "origin_year", "y2"]]) and len(a) == len(p4), f"{len(a)} rows each")
    pan = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet", columns=["unitid", "year", "total_revenue"])
    rc = json.loads((nr / "run_config.json").read_text())
    nonpos = r.merge(pan, on=["unitid", "year"], how="left").total_revenue.le(0).sum()
    add("3 Negative revenue", "affected rows = risk rows with total revenue <= 0",
        nonpos == rc["exposure"]["risk_rows_nonpositive_revenue"], f"{nonpos} rows; exposure {rc['exposure']}")

    # C7 metrics of the exploratory and sensitivity runs, recomputed from their saved predictions
    cv = sorted(RUNS.glob("controlled_variants_lag1_*"))[-1]
    for tab in ("feature_group_ablation.csv", "preprocessing_sensitivity.csv"):
        t = pd.read_csv(ROOT / "results/tables" / tab).set_index("config")
        for k in t.index:
            q = pd.read_parquet(cv / f"oot_predictions_{k}.parquet")
            y = q.y2.to_numpy(int)
            v = ap(y, q.risk.to_numpy())
            br = float(np.mean((q.risk.to_numpy() - y) ** 2))
            add("7 Reproducibility", f"{tab}: AP and Brier of {k} recomputed independently",
                abs(v - t.loc[k, "average_precision"]) < 1e-9 and abs(br - t.loc[k, "brier"]) < 1e-12 and len(q) == t.loc[k, "n_rows"],
                f"AP {v:.6f} vs {t.loc[k, 'average_precision']:.6f}; Brier {br:.6f}")

    # C5/C6 wording
    for doc in DOCS:
        txt = doc.read_text()
        hits = [ph for ph in SUPERSEDED_PHRASES if re.search(ph, txt, flags=re.I)]
        if doc.name in HISTORICAL:
            continue
        add("5-6 Wording", f"no superseded phrase in {doc.relative_to(ROOT)}", not hits, "; ".join(hits) or "none")

    # C7 run IDs
    st = run_status()
    for doc in DOCS:
        ids = sorted(set(RUN_RE.findall(doc.read_text())))
        if not ids or doc.name in HISTORICAL:
            continue
        bad = [i for i in ids if st.get(i) != "CURRENT"]
        add("7 Run IDs", f"run IDs cited in {doc.relative_to(ROOT)} are current", not bad,
            f"cited {ids}; not current {bad}" if bad else f"cited {ids}")
    for lag in (0, 1):
        cur = (RUNS / f"LATEST_lag{lag}.txt").read_text().strip()
        add("7 Run IDs", f"LATEST_lag{lag} is CURRENT in RUNS_INDEX", st.get(cur) == "CURRENT", cur)

    df = pd.DataFrame(out)
    df.to_csv(ROOT / "results/audit/final_verification_checks.csv", index=False)
    md = ["# Final verification: automated checks", "",
          f"{len(df)} checks, {int((df.result == 'PASS').sum())} PASS, {int((df.result == 'FAIL').sum())} FAIL. "
          "Generated by `src/audit/final_verification.py`.", "",
          "| Item | Check | Result | Detail |", "|---|---|---|---|"]
    md += [f"| {x.item} | {x.check} | {x.result} | {str(x.detail).replace('|', '/')} |" for x in df.itertuples()]
    (ROOT / "results/audit/final_verification_checks.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:3]))
    print(df[df.result == "FAIL"].to_string() if (df.result == "FAIL").any() else "no failures")


if __name__ == "__main__":
    main()
