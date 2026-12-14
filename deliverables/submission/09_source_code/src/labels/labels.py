"""Risk-set construction: prediction origins, two-year outcomes, censoring, survival intervals.

For an eligible institution-year with covariates from panel year t and availability lag L:
  prediction origin o = t + 1 + L           (origin date = 1 January o)
    L = 1 (PRIMARY, publication-lag-adjusted retrospective design): 1 January t+2 is an approximate
          publication-lag convention close to the first (provisional) release of FY t finance and fall t
          enrollment where NCES documents it (FY2024: 6 Jan 2026); not a guaranteed earliest date. Final
          values, used here, follow ~1 year later (D-28, D-37).
    L = 0 (Nischal-comparable): the convention of the prior study (event in t+1 or t+2).
  two-year outcome window [1 Jan o, 31 Dec o+1]; one-year window [1 Jan o, 31 Dec o].
  Administrative censoring (decision D-25): no follow-up is assumed beyond the analysis date,
  13 Dec 2026. A window that extends past it is observed only up to the analysis date
  (window*_obs_end). This truncates the last evaluable cohort (origin 2025) to 1 Jan 2025 - 13 Dec 2026.

Status per row:
  event before origin              -> row removed (no longer at risk; post-event exclusion)
  event inside window              -> y = 1
  follow-up covers the whole window and no event -> y = 0
  otherwise                        -> y unknown (excluded from binary metrics; censored in survival)

Follow-up end per institution:
  event                                  -> event date
  listed in HD2025 and no pending event  -> analysis date 2026-12-13 (D-25; was 2026-12-31 before)
  pending announced event (not complete) -> analysis date 2026-12-13, and any window that extends past
                                            the analysis date is UNKNOWN (the announced event may fall in it)
  otherwise (vanished / re-identified)   -> 31 Dec of the last HD year the institution appears in
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DATE = pd.Timestamp("2026-12-13")   # administrative censoring date (D-25)
LAST_WINDOW_END = pd.Timestamp("2026-12-31") # latest NOMINAL window end evaluated (origin <= 2025)
ADMIN_END = LAST_WINDOW_END                    # backward-compatible name used by the evaluation code


def followup_table(hd: pd.DataFrame, events: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    last = hd.groupby("unitid").hd_year.max().rename("last_hd_year").to_frame()
    last["followup_end"] = pd.to_datetime(last.last_hd_year.astype(int).astype(str) + "-12-31")
    last.loc[last.last_hd_year >= 2025, "followup_end"] = ANALYSIS_DATE
    pending = candidates[candidates.status.eq("announced_not_completed")].unitid
    last["pending_event"] = last.index.isin(pending)
    ev = events.set_index("unitid")
    last = last.join(ev[["event_type", "effective_date"]], how="left")
    last["event_date"] = pd.to_datetime(last.effective_date)
    last.loc[last.event_date.notna(), "followup_end"] = last.event_date
    return last.drop(columns="effective_date")


def risk_rows(features: pd.DataFrame, fu: pd.DataFrame, lag: int) -> pd.DataFrame:
    d = features[features.eligible].copy()
    cols = ["followup_end", "event_date", "event_type"] + (["pending_event"] if "pending_event" in fu else [])
    d = d.merge(fu[cols], left_on="unitid", right_index=True, how="left")
    if "pending_event" not in d:
        d["pending_event"] = False
    d["pending_event"] = d.pending_event.fillna(False).astype(bool)
    d["origin_year"] = d.year + 1 + lag
    d["origin_date"] = pd.to_datetime(d.origin_year.astype(str) + "-01-01")
    d["window1_end"] = pd.to_datetime(d.origin_year.astype(str) + "-12-31")
    d["window2_end"] = pd.to_datetime((d.origin_year + 1).astype(str) + "-12-31")
    d["window1_obs_end"] = d.window1_end.clip(upper=ANALYSIS_DATE)
    d["window2_obs_end"] = d.window2_end.clip(upper=ANALYSIS_DATE)
    d["window2_truncated"] = d.window2_end > ANALYSIS_DATE
    pre = d.event_date.notna() & (d.event_date < d.origin_date)
    d = d[~pre].copy()                                          # post-event / pre-origin events
    ev_in = lambda end: d.event_date.notna() & (d.event_date >= d.origin_date) & (d.event_date <= end)
    d["y1"] = ev_in(d.window1_obs_end).astype(float)
    d["y2"] = ev_in(d.window2_obs_end).astype(float)
    # observed through the (possibly truncated) window end; a pending announced event makes any
    # window that runs past the analysis date unknown rather than negative (D-08, D-25)
    # Truncation is accepted only for windows whose NOMINAL end is within the analysis year
    # (<= LAST_WINDOW_END, i.e. at most 18 days unobserved). Later windows (origin >= 2026 for the
    # two-year window) are unknown unless an event has already been observed in them.
    d["known1"] = (d.y1 == 1) | ((d.followup_end >= d.window1_obs_end) & (d.window1_end <= LAST_WINDOW_END)
                                 & ~(d.pending_event & (d.window1_end > ANALYSIS_DATE)))
    d["known2"] = (d.y2 == 1) | ((d.followup_end >= d.window2_obs_end) & (d.window2_end <= LAST_WINDOW_END)
                                 & ~(d.pending_event & (d.window2_end > ANALYSIS_DATE)))
    d.loc[~d.known1, "y1"] = np.nan
    d.loc[~d.known2, "y2"] = np.nan
    d["years_to_event"] = np.where(d.event_date.notna(), d.event_date.dt.year - d.year, np.nan)
    d["lag"] = lag
    return d.reset_index(drop=True)


def survival_intervals(rows: pd.DataFrame) -> pd.DataFrame:
    """One at-risk interval (calendar year j = origin year) per eligible covariate year.
    Interval is kept if its outcome is observed (event in j, or follow-up through 31 Dec j, or through
    the analysis date for the 2026 interval)."""
    s = rows[rows.known1].copy()
    s["interval_year"] = s.origin_year
    s["event"] = s.y1.astype(int)
    return s


def build_all(lags=(1, 0)) -> dict[int, pd.DataFrame]:
    hd = pd.read_parquet(ROOT / "data/interim/hd.parquet")
    ev = pd.read_csv(ROOT / "data/processed/verified_events.csv", parse_dates=["effective_date"])
    cand = pd.read_csv(ROOT / "data/processed/unverified_event_candidates.csv")
    fu = followup_table(hd, ev, cand)
    feats = pd.read_parquet(ROOT / "data/processed/enhanced_features.parquet")
    out = {}
    for L in lags:
        r = risk_rows(feats, fu, L)
        r.to_parquet(ROOT / f"data/processed/risk_rows_lag{L}.parquet", index=False)
        out[L] = r
    return out


if __name__ == "__main__":
    for L, r in build_all().items():
        k = r[r.known2]
        print(f"lag={L}: rows={len(r)} known2={len(k)} pos2={int(k.y2.sum())} "
              f"inst_with_pos={k[k.y2 == 1].unitid.nunique()} prevalence={k.y2.mean():.4f}")
        print(k.groupby("origin_year").agg(rows=("y2", "size"), pos=("y2", "sum")).T.to_string())
        print("unknown2 by origin:", r[~r.known2].groupby("origin_year").size().to_dict())
