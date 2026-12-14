"""Independent verification of reported results from saved predictions (pre-submission audit).

Recomputes every headline number from the saved out-of-time predictions without importing the
project's metric code (src.evaluation.metrics), and checks it against the reported tables:
  1. AP, ROC-AUC, Brier, prevalence, row / positive / institution counts  (metrics_summary.csv)
  2. top-k precision and recall, capture definitions A and B                (metrics_summary.csv, lead_time_*.csv)
  3. calibration deciles                                                    (calibration_*.csv)
  4. per-origin AP and its mean                                             (metrics_per_origin.csv)
  5. identical evaluation cohort across models and in the ablation run
  6. outcome labels re-derived from data/processed/verified_events.csv and the window rules
  7. training windows: no training outcome window ends on or after the test origin (rolling_splits.csv)
  8. institution-cluster bootstrap re-run with a different seed (CI stability)
  9. sensitivity excluding the last origin (metrics_summary_excl*.csv)

Run: .venv/bin/python -m src.audit.verify_results [--run results/runs/lag1_...]
Output: results/audit/verification_<run_id>.csv and .md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DATE = pd.Timestamp("2026-12-13")
TOL = 1e-9


# ---------- metrics written from first principles ------------------------------------------
def ap(y, s):
    """Average precision = sum_n (R_n - R_{n-1}) P_n over distinct score thresholds (descending)."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]      # last index of each tied block
    tp = np.cumsum(y)[last]
    k = last + 1
    prec, rec = tp / k, tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def roc(y, s):
    """ROC-AUC as the Mann-Whitney probability with ties counted one half."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    r = pd.Series(s).rank(method="average").to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def flags(p, frac):
    out = np.zeros(len(p), bool)
    for _, g in p.groupby("origin_year"):
        k = int(np.ceil(frac * len(g)))
        top = g.sort_values("risk", ascending=False, kind="mergesort").index[:k]
        out[p.index.get_indexer(top)] = True
    return out


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, area, item, reported, recomputed, tol=TOL, note=""):
        if isinstance(reported, (bool, np.bool_)) or isinstance(recomputed, (bool, np.bool_)):
            ok = bool(reported) == bool(recomputed)
        elif isinstance(reported, str) or isinstance(recomputed, str):
            ok = str(reported) == str(recomputed)
        else:
            ok = bool(np.isclose(float(reported), float(recomputed), atol=tol, rtol=0))
        self.rows.append(dict(area=area, item=item, reported=reported, recomputed=recomputed,
                              status="PASS" if ok else "FAIL", note=note))


def main(run: Path):
    c = Checks()
    cfg = json.loads((run / "run_config.json").read_text())
    summ = pd.read_csv(run / "metrics_summary.csv")
    summ = summ[summ.design == "rolling_origin"].set_index("model")
    per = pd.read_csv(run / "metrics_per_origin.csv")
    ev = pd.read_csv(ROOT / "data/processed/verified_events.csv", parse_dates=["effective_date"])
    ev_date = ev.set_index("unitid").effective_date
    preds = {m: pd.read_parquet(run / f"oot_predictions_{m}.parquet").reset_index(drop=True) for m in summ.index}

    # 5. cohort identity --------------------------------------------------------------------
    base_m = next(iter(preds))
    key = preds[base_m][["unitid", "origin_year", "y2"]]
    for m, p in preds.items():
        c.add("cohort", f"{m}: rows/labels identical to {base_m}", True,
              p[["unitid", "origin_year", "y2"]].equals(key))
        c.add("cohort", f"{m}: no duplicate (unitid, origin)", 0, int(p.duplicated(["unitid", "origin_year"]).sum()))
        c.add("cohort", f"{m}: no missing label or score", 0, int(p.y2.isna().sum() + p.risk.isna().sum()))

    # 6. labels from the event file -----------------------------------------------------------
    p = preds[base_m]
    ed = p.unitid.map(ev_date)
    wend = pd.to_datetime((p.origin_year + 1).astype(str) + "-12-31").clip(upper=ANALYSIS_DATE)
    y_re = (ed.notna() & (ed >= p.origin_date) & (ed <= wend)).astype(float)
    c.add("labels", "y2 re-derived from verified_events.csv (mismatching rows)", 0, int((y_re != p.y2).sum()))
    c.add("labels", "rows whose event precedes the origin (must be excluded)", 0, int((ed < p.origin_date).sum()))
    c.add("labels", "events after the analysis date counted as positive", 0,
          int(((ed > ANALYSIS_DATE) & (p.y2 == 1)).sum()))
    c.add("labels", "event date in prediction file equals event file", 0,
          int(((p.event_date.notna()) & (p.event_date != ed)).sum()))
    c.add("labels", "max nominal window end <= 31 Dec 2026", True, int(p.origin_year.max()) + 1 <= 2026)

    # 1-3. metrics --------------------------------------------------------------------------
    for m, p in preds.items():
        s = summ.loc[m]
        y, r = p.y2.to_numpy(int), p.risk.to_numpy()
        c.add("metrics", f"{m}: n_rows", s.n_rows, len(p))
        c.add("metrics", f"{m}: n_pos", s.n_pos, y.sum())
        c.add("metrics", f"{m}: n_event_inst", s.n_event_inst, p[p.y2 == 1].unitid.nunique())
        c.add("metrics", f"{m}: prevalence", s.prevalence, y.mean())
        c.add("metrics", f"{m}: average precision", s.average_precision, ap(y, r))
        c.add("metrics", f"{m}: ROC-AUC", s.roc_auc, roc(y, r))
        c.add("metrics", f"{m}: Brier", s.brier, np.mean((r - y) ** 2))
        ev_inst = set(p[p.y2 == 1].unitid)
        for k in (5, 10, 20):
            f = flags(p, k / 100)
            tp = int((f & (y == 1)).sum())
            c.add("top-k", f"{m}: precision top{k}", s[f"precision_top{k}"], tp / f.sum())
            c.add("top-k", f"{m}: recall top{k}", s[f"recall_top{k}"], tp / y.sum())
            a = set(p[f & (y == 1)].unitid)
            c.add("capture", f"{m}: definition A (in-window) top{k}", s[f"inst_caught_top{k}"], len(a))
            if f"inst_anyflag_caught_top{k}" in s:
                ed_m = p.unitid.map(ev_date)
                b = set(p[f & p.unitid.isin(ev_inst) & (p.origin_date <= ed_m)].unitid)
                c.add("capture", f"{m}: definition B (any prior flag) top{k}", s[f"inst_anyflag_caught_top{k}"], len(b))
                if k == 10:
                    lt = pd.read_csv(run / f"lead_time_{m}.csv")
                    c.add("capture", f"{m}: lead_time ever_flagged equals definition B", len(b), int(lt.ever_flagged.sum()))
                    c.add("capture", f"{m}: A is a subset of B", True, a <= b)
        cal = pd.read_csv(run / f"calibration_{m}.csv")
        q = pd.qcut(pd.Series(r).rank(method="first"), 10, labels=False)
        g = pd.DataFrame({"q": q, "r": r, "y": y}).groupby("q")
        c.add("calibration", f"{m}: decile mean predicted (max abs diff)", 0,
              float(np.abs(g.r.mean().to_numpy() - cal.mean_pred.to_numpy()).max()), tol=1e-12)
        c.add("calibration", f"{m}: decile observed rate (max abs diff)", 0,
              float(np.abs(g.y.mean().to_numpy() - cal.observed.to_numpy()).max()), tol=1e-12)
        c.add("calibration", f"{m}: decile sizes sum to n", len(p), int(cal.n.sum()))
        pm = per[per.model == m].set_index("origin_year")
        aps = {o: ap(g_.y2.astype(int), g_.risk) for o, g_ in p.groupby("origin_year")}
        c.add("per-origin", f"{m}: per-origin AP (max abs diff)", 0,
              float(max(abs(aps[o] - pm.loc[o, "average_precision"]) for o in aps)))
        c.add("per-origin", f"{m}: mean per-origin AP", s.mean_per_origin_ap, np.mean(list(aps.values())))

    # 7. training windows ---------------------------------------------------------------------
    sp = pd.read_csv(run / "rolling_splits.csv")
    lag = int(cfg.get("lag", 1))
    for _, rw in sp.iterrows():
        O = int(rw.test_origin)
        hgb_max = int(str(rw.hgb_train_origins).split("-")[-1])
        haz_max = int(str(rw.hazard_train_years).split("-")[-1])
        # HGB row with origin o has window to 31 Dec o+1; must end before 1 Jan O
        c.add("training", f"origin {O}: HGB last training window ends before origin", True, hgb_max + 1 <= O - 1)
        c.add("training", f"origin {O}: hazard last training interval ends before origin", True, haz_max <= O - 1)
        c.add("training", f"origin {O}: test rows match predictions", int(rw.test_rows),
              int((preds[base_m].origin_year == O).sum()))

    # ablation cohort -------------------------------------------------------------------------
    runs = ROOT / "results/runs"
    abl = sorted(runs.glob(f"ablation_overlap_lag{lag}_*"))
    if abl:
        a = pd.read_csv(abl[-1] / "metrics_summary.csv")
        e1 = summ.loc[[m for m in summ.index if m.startswith("E1")][0]]
        row = a[a.model.astype(str).str.contains("O-2", regex=False)]
        if len(row):
            c.add("ablation", f"{abl[-1].name}: O-2 arm n_rows equals main E1", e1.n_rows, row.n_rows.iloc[0])
            c.add("ablation", f"{abl[-1].name}: O-2 arm AP equals main E1", e1.average_precision,
                  row.average_precision.iloc[0], tol=1e-9)

    # 8. bootstrap with another seed ----------------------------------------------------------
    rng = np.random.default_rng(20261213)
    inst = preds[base_m].unitid.unique()
    idx = preds[base_m].groupby("unitid").indices
    ms = [m for m in preds if m.split("_")[0] in ("E1", "E2", "E3", "E4")]
    draws = {m: [] for m in ms}
    for _ in range(1000):
        ii = np.concatenate([idx[u] for u in rng.choice(inst, len(inst), replace=True)])
        yb = preds[base_m].y2.to_numpy(int)[ii]
        if yb.sum() == 0:
            continue
        for m in ms:
            draws[m].append(ap(yb, preds[m].risk.to_numpy()[ii]))
    bs = pd.read_csv(run / "bootstrap_ci.csv")
    for m in ms:
        lo, hi = np.percentile(draws[m], [2.5, 97.5])
        rep = bs[(bs.model == m) & (bs.metric == "average_precision")]
        if len(rep):
            c.add("bootstrap", f"{m}: AP 95% CI lower (seed 20261213 vs 42)", rep.lo.iloc[0], lo, tol=0.01)
            c.add("bootstrap", f"{m}: AP 95% CI upper (seed 20261213 vs 42)", rep.hi.iloc[0], hi, tol=0.02)
    e1, e4 = [m for m in ms if m.startswith("E1")][0], [m for m in ms if m.startswith("E4")][0]
    d = np.array(draws[e4]) - np.array(draws[e1])
    lo, hi = np.percentile(d, [2.5, 97.5])
    rep = bs[(bs.model == f"{e4} minus {e1}") & (bs.metric == "delta_average_precision")]
    if len(rep):
        c.add("bootstrap", "E4-E1 paired AP difference: lower bound > 0 under new seed",
              bool(rep.lo.iloc[0] > 0), bool(lo > 0), note=f"new seed CI [{lo:.3f}, {hi:.3f}]")

    # 9. sensitivity excluding the last origin -------------------------------------------------
    for f in run.glob("metrics_summary_excl*.csv"):
        ex = pd.read_csv(f).set_index("model")
        excl = int(f.stem.split("excl")[-1])
        for m in ex.index.intersection(list(preds)):
            q = preds[m][preds[m].origin_year != excl]
            c.add("sensitivity", f"{m}: AP excluding origin {excl}", ex.loc[m, "average_precision"],
                  ap(q.y2.astype(int), q.risk))
            c.add("sensitivity", f"{m}: n_rows excluding origin {excl}", ex.loc[m, "n_rows"], len(q))

    out = pd.DataFrame(c.rows)
    dst = ROOT / "results/audit"
    dst.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / f"verification_{run.name}.csv", index=False)
    n_fail = int((out.status == "FAIL").sum())
    lines = [f"# Independent verification: `{run.name}`", "",
             f"{len(out)} checks, {len(out) - n_fail} passed, {n_fail} failed. "
             "Recomputed from saved predictions without the project's metric code.", "",
             "| Area | Checks | Passed | Failed |", "|---|---|---|---|"]
    for a_, g in out.groupby("area", sort=False):
        lines.append(f"| {a_} | {len(g)} | {(g.status == 'PASS').sum()} | {(g.status == 'FAIL').sum()} |")
    if n_fail:
        lines += ["", "## Failed checks", "", "| Area | Item | Reported | Recomputed |", "|---|---|---|---|"]
        lines += [f"| {r.area} | {r.item} | {r.reported} | {r.recomputed} |" for r in out[out.status == "FAIL"].itertuples()]
    (dst / f"verification_{run.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return n_fail


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--run", default=None)
    a = ap_.parse_args()
    runs = [Path(a.run)] if a.run else [ROOT / "results/runs" / (ROOT / f"results/runs/LATEST_lag{l}.txt").read_text().strip()
                                         for l in (1, 0)]
    raise SystemExit(sum(main(r if r.is_absolute() else ROOT / r) for r in runs))
