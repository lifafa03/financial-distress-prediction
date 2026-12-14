"""Phase 5 — verified closure / merger event table.

Event of interest: loss of institutional independence (closure, or absorption in a merger).
Only completed events with an explicit official record or a cited source are positives.

Evidence layers (higher number wins when they disagree):
  1  IPEDS HD official fields: CLOSEDAT (closure date) and NEWID (successor UNITID).
  2  Nischal's adjudicated records with cited sources (label_adjudication_worksheet.csv and the
     ADJUDICATED / TYPE CORRECTION / RECONCILIATION rows of closure_overrides.csv).
  3  External verification for 2023-2026 performed for this study
     (data/raw/closures_mergers/external_event_verification.csv, one cited URL per row).
Nischal's seed-list overrides without a recorded source are NOT used unless layer 1 or 3 confirms.
Disappearance from IPEDS alone is never an event.

Usage:  python -m src.labels.events
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "data/raw/prior_research/reference"
ANALYSIS_DATE = pd.Timestamp("2026-12-13")
HD_URL = "https://nces.ed.gov/ipeds/datacenter/data/HD{y}.zip"


# HD NEWID records that reflect an administrative UNITID change or an internal reporting
# consolidation (same institution or same parent), not a loss of independence. Reviewed by name
# against the successor record on 2026-12-13; these are censored at last observation, not events.
ADMINISTRATIVE_REIDS = {
    161165: "UNITID change: Husson University -> Husson University (487524)",
    373827: "New England School of Communications already a Husson division; reporting consolidated",
    221014: "Rename: Milligan College -> Milligan University (new UNITID 486901)",
    199315: "Rename/re-ID: Piedmont International University -> Carolina University (489937)",
    490601: "UNITID change: Kansas City University -> Kansas City University (179812)",
    365426: "Internal consolidation: Mayo Clinic Graduate School into Mayo Clinic College of Medicine and Science",
    432357: "Branch consolidation: LIU Hudson at Westchester into Long Island University",
    480134: "Internal consolidation: Elizabethtown College SCPS into Elizabethtown College",
    **{u: "Baker College system consolidated campus reporting into Baker College (168847)"
       for u in (168838, 171298, 381617, 404073, 404082, 404648, 414160, 414708, 444167)},
}


def hd_events(hd: pd.DataFrame, universe: set[int]) -> pd.DataFrame:
    h = hd[hd.unitid.isin(universe)].sort_values(["unitid", "hd_year"])
    has_new = (h.successor_unitid > 0) & (h.successor_unitid != h.unitid)
    has_close = h.closure_date_parsed.notna()
    flagged = h[has_new | has_close]
    rows = []
    for u, g in flagged.groupby("unitid"):
        if u in ADMINISTRATIVE_REIDS:
            continue
        r = g.iloc[0]                                      # first HD year that carries the flag
        nid = g.loc[(g.successor_unitid > 0) & (g.successor_unitid != u), "successor_unitid"]
        cd = g.closure_date_parsed.dropna()
        if len(cd):
            date, prec = cd.iloc[0], "day"
        else:                                              # NEWID only: date known to the year
            yr = int(r.deletion_year) if r.deletion_year > 0 else int(r.hd_year)
            date, prec = pd.Timestamp(f"{yr}-06-30"), "year"
        rows.append(dict(unitid=u, institution_name=r.institution_name, state=r.state,
                         event_type="merger_absorbed" if len(nid) else "closure",
                         effective_date=date, date_precision=prec,
                         successor_unitid=int(nid.iloc[0]) if len(nid) else np.nan,
                         source_url=HD_URL.format(y=int(r.hd_year)),
                         source_publication_date=f"IPEDS HD{int(r.hd_year)} release",
                         verification_status="verified_ipeds_hd", confidence="high",
                         evidence_layer=1,
                         notes=f"HD{int(r.hd_year)}: CLOSEDAT={r.closure_date}, NEWID={r.successor_unitid}, "
                               f"CYACTIVE={r.operating_status}, DEATHYR={r.deletion_year}"))
    return pd.DataFrame(rows)


def prior_adjudicated() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nischal's cited adjudications -> (events, not_an_event list)."""
    a = pd.read_csv(PRIOR / "label_adjudication_worksheet.csv")
    ev, notev = [], []
    for r in a.itertuples():
        if r.ADJUDICATED_type in ("closure", "merger_absorbed") and r.STATUS in ("VERIFIED", "HIGH") \
                and isinstance(r.SOURCE_CITATION, str):
            sd = pd.to_datetime(r.SOURCE_DATE, errors="coerce")
            yr = int(r.ADJUDICATED_year)
            same = pd.notna(sd) and sd.year == yr
            ev.append(dict(unitid=r.unitid, institution_name=r.name, state=None,
                           event_type=r.ADJUDICATED_type,
                           effective_date=sd if same else pd.Timestamp(f"{yr}-06-30"),
                           date_precision="day" if same else "year", successor_unitid=np.nan,
                           source_url=r.SOURCE_CITATION[:300], source_publication_date=r.SOURCE_DATE,
                           verification_status="verified_prior_adjudication",
                           confidence="high" if r.STATUS == "VERIFIED" else "medium", evidence_layer=2,
                           notes=f"Nischal adjudication ({r.SOURCE_TYPE}): {str(r.reviewer_note)[:200]}"))
        elif r.ADJUDICATED_type == "NOT_AN_EVENT":
            notev.append(dict(unitid=r.unitid, institution_name=r.name, reason="prior adjudication: NOT_AN_EVENT",
                              source=str(r.SOURCE_CITATION)[:300]))
    o = pd.read_csv(PRIOR / "closure_overrides.csv")
    cited = o[o.note.str.startswith(("ADJUDICATED", "TYPE CORRECTION", "RECONCILIATION"), na=False)]
    for r in cited.itertuples():
        if r.unitid in {e["unitid"] for e in ev}:
            continue
        ev.append(dict(unitid=r.unitid, institution_name=r.matched, state=None, event_type=r.event_type,
                       effective_date=pd.Timestamp(f"{int(r.event_year)}-06-30"), date_precision="year",
                       successor_unitid=np.nan, source_url=str(r.note)[:300], source_publication_date=None,
                       verification_status="verified_prior_adjudication", confidence="high",
                       evidence_layer=2, notes="Nischal closure_overrides.csv (cited note)"))
    return pd.DataFrame(ev), pd.DataFrame(notev)


def external() -> pd.DataFrame:
    x = pd.read_csv(ROOT / "data/raw/closures_mergers/external_event_verification.csv")
    x["effective_date"] = pd.to_datetime(x.effective_date, errors="coerce")
    x["evidence_layer"] = 3
    return x


def build(hd: pd.DataFrame, universe: set[int]):
    l1 = hd_events(hd, universe)
    l2, notev = prior_adjudicated()
    l2 = l2[l2.unitid.isin(universe)]
    x = external()
    l3 = x[(x.verification_status == "verified_completed") & x.unitid.isin(universe)]
    l3 = l3[l3.effective_date <= ANALYSIS_DATE]
    allv = pd.concat([l1, l2, l3], ignore_index=True)
    # Merge rule: the highest evidence layer supplies type and date, EXCEPT that an exact IPEDS
    # CLOSEDAT (layer 1, day precision) is kept when the higher layer only knows the year and
    # agrees on the year.
    out = []
    for u, g in allv.groupby("unitid"):
        g = g.sort_values("evidence_layer")
        top = g.iloc[-1].to_dict()
        hdrow = g[g.evidence_layer == 1]
        if len(hdrow) and top["evidence_layer"] > 1 and top["date_precision"] == "year":
            h = hdrow.iloc[0]
            if h.date_precision == "day" and h.effective_date.year == pd.Timestamp(top["effective_date"]).year:
                top["effective_date"], top["date_precision"] = h.effective_date, "day"
        if pd.isna(top.get("institution_name")) and len(hdrow):
            top["institution_name"] = hdrow.iloc[0].institution_name
        top["corroborating_layers"] = ",".join(str(int(v)) for v in g.evidence_layer.unique())
        out.append(top)
    ev = pd.DataFrame(out)
    # NOT_AN_EVENT verdicts remove events only if no official HD flag exists
    conflict = ev.unitid.isin(notev.unitid) & ev.corroborating_layers.eq("1")
    ev = ev[~ev.unitid.isin(notev.unitid) | conflict]
    ev["event_year"] = pd.to_datetime(ev.effective_date).dt.year
    names = hd.sort_values("hd_year").groupby("unitid").agg(nm=("institution_name", "last"), st=("state", "last"))
    ev = ev.merge(names, left_on="unitid", right_index=True, how="left")
    ev["institution_name"] = ev.institution_name.fillna(ev.nm)
    ev["state"] = ev.state.fillna(ev.st)
    ev = ev.drop(columns=["nm", "st"])
    cols = ["unitid", "institution_name", "state", "event_type", "announcement_date", "effective_date",
            "event_year", "date_precision", "successor_unitid", "source_url", "source_publication_date",
            "verification_status", "confidence", "evidence_layer", "corroborating_layers", "notes"]
    for c in cols:
        if c not in ev:
            ev[c] = np.nan
    ev = ev[cols].sort_values(["event_year", "unitid"]).reset_index(drop=True)

    # ---- unverified candidates ------------------------------------------------------------
    cands = []
    last = hd[hd.unitid.isin(universe)].groupby("unitid").agg(last_hd=("hd_year", "max"),
                                                              name=("institution_name", "last"),
                                                              inactive=("operating_status", lambda s: (s == 3).any()))
    for u, r in last.iterrows():
        if u in set(ev.unitid):
            continue
        if r.last_hd < 2025 or r.inactive:
            cands.append(dict(unitid=u, institution_name=r["name"], last_hd_year=r.last_hd,
                              candidate_reason="absent from later HD without CLOSEDAT/NEWID" if r.last_hd < 2025
                              else "CYACTIVE=3 without CLOSEDAT/NEWID",
                              status="unverified - treated as lost to follow-up (censored), not an event"))
    for r in x[x.verification_status != "verified_completed"].itertuples():
        cands.append(dict(unitid=r.unitid, institution_name=r.institution_name, last_hd_year=np.nan,
                          candidate_reason=f"{r.verification_status}: {r.notes}", status=r.verification_status))
    seed = pd.read_csv(PRIOR / "closure_overrides.csv")
    seed = seed[seed.note.str.startswith("from closures_recent_seed", na=False) & ~seed.unitid.isin(ev.unitid)]
    for r in seed.itertuples():
        cands.append(dict(unitid=r.unitid, institution_name=r.matched, last_hd_year=np.nan,
                          candidate_reason=f"Nischal seed list (no source recorded), event_year={r.event_year}",
                          status="unconfirmed seed entry"))
    for u, why in ADMINISTRATIVE_REIDS.items():
        if u in universe:
            cands.append(dict(unitid=u, institution_name=None, last_hd_year=np.nan,
                              candidate_reason=f"HD NEWID reclassified as administrative: {why}",
                              status="excluded: administrative re-identification, censored"))
    for r in notev.itertuples():
        cands.append(dict(unitid=r.unitid, institution_name=r.institution_name, last_hd_year=np.nan,
                          candidate_reason=r.reason, status="excluded: adjudicated not an event"))
    cand = pd.DataFrame(cands).drop_duplicates(["unitid", "candidate_reason"])
    cand = cand.merge(last[["last_hd"]], left_on="unitid", right_index=True, how="left")
    cand["last_hd_year"] = cand.last_hd_year.fillna(cand.last_hd)
    cand = cand.drop(columns="last_hd")
    return ev, cand


def main() -> None:
    hd = pd.read_parquet(ROOT / "data/interim/hd.parquet")
    universe = set(hd[(hd.institution_control == 2) & (hd.institution_level == 1)].unitid)
    ev, cand = build(hd, universe)
    ev.to_csv(ROOT / "data/processed/verified_events.csv", index=False)
    cand.to_csv(ROOT / "data/processed/unverified_event_candidates.csv", index=False)
    p = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet")
    ever = set(p[p.eligible].unitid)
    e2 = ev[ev.unitid.isin(ever)]
    print(f"verified events (PNP 4yr universe): {len(ev)}; among ever-eligible: {len(e2)}")
    print(e2.groupby(["event_year", "event_type"]).size().unstack(fill_value=0).to_string())
    print(e2.verification_status.value_counts().to_string())
    print("candidates among ever-eligible:", cand.unitid.isin(ever).sum())


if __name__ == "__main__":
    main()
