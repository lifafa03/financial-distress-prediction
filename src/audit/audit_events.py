"""Audit of the verified event file (pre-submission audit item 7).

For every row of data/processed/verified_events.csv checks:
  unitid present in IPEDS HD; event name matches an HD name for that unitid; effective date on or
  before the analysis date (13 Dec 2026); event year consistent with the last HD year the institution
  appears in; successor unitid (mergers) present in HD; a source URL for every event (and a non-IPEDS
  source for layer-3 manual events); no duplicate unitids; event types restricted to the two
  modelled types.
Writes results/audit/event_audit.csv (one row per event, with flags) and event_audit_summary.md.
Flags are for review: a flag is not by itself an error (e.g. HD keeps a closed institution one
more year with a closure date, or a rename between years).
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DATE = pd.Timestamp("2026-12-13")


def _norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower().replace("&", " and "))
    s = re.sub(r"\b(the|of|inc|at)\b", " ", s)
    return " ".join(s.split())


def main():
    ev = pd.read_csv(ROOT / "data/processed/verified_events.csv", parse_dates=["effective_date"])
    hd = pd.read_parquet(ROOT / "data/interim/hd.parquet", columns=["unitid", "hd_year", "institution_name"])
    names = hd.groupby("unitid").institution_name.apply(lambda s: sorted(set(s)))
    last = hd.groupby("unitid").hd_year.max()
    first = hd.groupby("unitid").hd_year.min()

    out = ev[["unitid", "institution_name", "event_type", "effective_date", "date_precision",
              "evidence_layer", "confidence", "source_url", "successor_unitid"]].copy()
    out["in_hd"] = out.unitid.isin(names.index)
    out["best_name_similarity"] = [
        max((SequenceMatcher(None, _norm(n), _norm(h)).ratio() for h in names.get(u, [])), default=0.0)
        for u, n in zip(out.unitid, out.institution_name)]
    out["name_ok"] = out.best_name_similarity >= 0.80
    out["date_le_analysis_date"] = out.effective_date <= ANALYSIS_DATE
    out["first_hd_year"] = out.unitid.map(first)
    out["last_hd_year"] = out.unitid.map(last)
    # HD year y describes the institution in fall y; an institution closing in calendar year E is
    # normally last listed in HD E-1 or HD E (sometimes HD E+1 with a closure date).
    gap = out.effective_date.dt.year - out.last_hd_year
    out["last_hd_year_consistent"] = gap.between(-1, 1)
    out["successor_in_hd"] = out.successor_unitid.isna() | out.successor_unitid.isin(names.index)
    out["has_source"] = out.source_url.fillna("").str.startswith("http")
    out["layer3_non_ipeds_source"] = (out.evidence_layer != 3) | ~out.source_url.fillna("").str.contains("nces.ed.gov")
    out["duplicate_unitid"] = out.unitid.duplicated(keep=False)
    out["type_ok"] = out.event_type.isin(["closure", "merger_absorbed"])
    checks = ["in_hd", "name_ok", "date_le_analysis_date", "last_hd_year_consistent", "successor_in_hd",
              "has_source", "layer3_non_ipeds_source", "type_ok"]
    out["audit_flags"] = out.apply(lambda r: ";".join([c for c in checks if not r[c]] + (["duplicate_unitid"] if r.duplicate_unitid else [])), axis=1)
    dst = ROOT / "results/audit"
    dst.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / "event_audit.csv", index=False)

    lines = ["# Event file audit", "", f"{len(out)} verified events checked against IPEDS HD 2012-2025.", "",
             "| Check | Passed | Flagged |", "|---|---|---|"]
    for c in checks:
        lines.append(f"| {c} | {int(out[c].sum())} | {int((~out[c]).sum())} |")
    lines.append(f"| no duplicate unitid | {int((~out.duplicate_unitid).sum())} | {int(out.duplicate_unitid.sum())} |")
    fl = out[out["audit_flags"] != ""]
    if len(fl):
        lines += ["", "## Flagged events (for review; a flag is not by itself an error)", "",
                  "| unitid | name | type | effective | layer | last HD | name sim. | flags |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r.unitid} | {r.institution_name} | {r.event_type} | {r.effective_date.date()} | {r.evidence_layer} | "
                  f"{r.last_hd_year} | {r.best_name_similarity:.2f} | {r.audit_flags} |" for r in fl.itertuples()]
    (dst / "event_audit_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
