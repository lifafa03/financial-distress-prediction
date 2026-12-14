"""Evaluation metrics for rare-event two-year risk predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score


def topk_flags(pred: pd.DataFrame, frac: float, by: str = "origin_year") -> pd.Series:
    """Flag the top `frac` of rows by predicted risk within each prediction origin (a yearly
    watch list), ties broken by order (ranking is deterministic given predictions)."""
    r = pred.groupby(by)["risk"].rank(ascending=False, method="first")
    n = pred.groupby(by)["risk"].transform("size")
    return r <= np.ceil(frac * n)


def summarize(pred: pd.DataFrame) -> dict:
    y, p = pred.y2.values.astype(int), pred.risk.values
    prec, rec, _ = precision_recall_curve(y, p)
    out = dict(n_rows=len(y), n_pos=int(y.sum()), n_event_inst=int(pred[pred.y2 == 1].unitid.nunique()),
               prevalence=y.mean(), average_precision=average_precision_score(y, p),
               pr_auc_trapezoid=auc(rec, prec), roc_auc=roc_auc_score(y, p),
               brier=brier_score_loss(y, p), mean_pred=p.mean())
    ev_inst = set(pred[pred.y2 == 1].unitid)
    for k in (0.05, 0.10, 0.20):
        f = topk_flags(pred, k)
        tp = int((f & (pred.y2 == 1)).sum())
        out[f"precision_top{int(k*100)}"] = tp / f.sum()
        out[f"recall_top{int(k*100)}"] = tp / max(y.sum(), 1)
        # (A) in-window capture: flagged at an origin whose two-year window contains the event
        caught = set(pred[f & (pred.y2 == 1)].unitid)
        out[f"inst_capture_top{int(k*100)}"] = len(caught) / max(len(ev_inst), 1)
        out[f"inst_caught_top{int(k*100)}"] = len(caught)
        # (B) any-prior-flag capture: flagged at ANY test origin on or before the event date,
        # including origins more than two years before it (those rows are labelled 0)
        if "event_date" in pred and "origin_date" in pred:
            pr = pred[pred.unitid.isin(ev_inst) & (pred.origin_date <= pred.event_date)]
            anyf = set(pr[f.loc[pr.index]].unitid)
            out[f"inst_anyflag_top{int(k*100)}"] = len(anyf) / max(len(ev_inst), 1)
            out[f"inst_anyflag_caught_top{int(k*100)}"] = len(anyf)
        out[f"false_pos_top{int(k*100)}"] = int((f & (pred.y2 == 0)).sum())
    return out


def per_origin(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for o, g in pred.groupby("origin_year"):
        if g.y2.sum() == 0:
            continue
        rows.append(dict(origin_year=o, n=len(g), pos=int(g.y2.sum()), prevalence=g.y2.mean(),
                         average_precision=average_precision_score(g.y2, g.risk),
                         roc_auc=roc_auc_score(g.y2, g.risk), brier=brier_score_loss(g.y2, g.risk)))
    return pd.DataFrame(rows)


def calibration_table(pred: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(pred.risk.rank(method="first"), bins, labels=False)
    return pred.groupby(q).agg(mean_pred=("risk", "mean"), observed=("y2", "mean"), n=("y2", "size")).reset_index(names="decile")


def cluster_bootstrap(preds: dict[str, pd.DataFrame], B: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Institution-level (cluster) bootstrap of AP and ROC-AUC on a common set of test rows.
    All models in `preds` must share identical rows (same order of (unitid, origin_year))."""
    rng = np.random.default_rng(seed)
    base = next(iter(preds.values()))
    key = base[["unitid", "origin_year"]].to_numpy()
    for m, p in preds.items():   # identical evaluation cohort and row order for every model (paired)
        assert np.array_equal(p[["unitid", "origin_year"]].to_numpy(), key), f"cohort mismatch: {m}"
        assert np.array_equal(p.y2.to_numpy(), base.y2.to_numpy()), f"label mismatch: {m}"
    inst = base.unitid.unique()
    idx_by_inst = base.groupby("unitid").indices
    res = {m: {"ap": [], "auc": []} for m in preds}
    for _ in range(B):
        draw = rng.choice(inst, size=len(inst), replace=True)
        idx = np.concatenate([idx_by_inst[u] for u in draw])
        y = base.y2.values[idx]
        if y.sum() == 0:
            continue
        for m, p in preds.items():
            r = p.risk.values[idx]
            res[m]["ap"].append(average_precision_score(y, r))
            res[m]["auc"].append(roc_auc_score(y, r))
    rows = []
    names = list(preds)
    for m in names:
        a = np.array(res[m]["ap"])
        rows.append(dict(model=m, metric="average_precision", lo=np.percentile(a, 2.5), hi=np.percentile(a, 97.5), sd=a.std()))
        a = np.array(res[m]["auc"])
        rows.append(dict(model=m, metric="roc_auc", lo=np.percentile(a, 2.5), hi=np.percentile(a, 97.5), sd=a.std()))
    for i, m1 in enumerate(names):
        for m2 in names[i + 1:]:
            d = np.array(res[m2]["ap"]) - np.array(res[m1]["ap"])
            rows.append(dict(model=f"{m2} minus {m1}", metric="delta_average_precision",
                             lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), sd=d.std(),
                             share_positive=(d > 0).mean()))
    return pd.DataFrame(rows)


def lead_time(pred: pd.DataFrame, frac: float = 0.10) -> pd.DataFrame:
    """For each institution with a verified event in the test cohort (at least one row with y2 = 1),
    the earliest test origin on or before the event at which it sat in the top `frac` of the yearly
    ranking, in years before the event. `ever_flagged` is the any-prior-flag capture definition (B);
    the flag may come from an origin more than two years before the event."""
    f = topk_flags(pred, frac)
    d = pred.assign(flag=f)
    d = d[d.event_date.notna() & (d.origin_date <= d.event_date)]
    rows = []
    for u, g in d.groupby("unitid"):
        if not (g.y2 == 1).any():
            continue
        fl = g[g.flag]
        lead = (g.event_date.iloc[0] - fl.origin_date.min()).days / 365.25 if len(fl) else np.nan
        rows.append(dict(unitid=u, event_date=g.event_date.iloc[0], first_flag_origin=fl.origin_year.min() if len(fl) else np.nan,
                         lead_years=lead, ever_flagged=len(fl) > 0, n_test_origins_before_event=len(g)))
    return pd.DataFrame(rows)
