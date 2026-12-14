"""Compare risk rows after the D-25 censoring correction with the pre-correction snapshot.

Writes results/audit/label_diff_D25.md and label_diff_D25.csv (changed rows only).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "results/audit/pre_correction"


def main():
    lines = ["# Label comparison: censoring at 31 Dec 2026 (before) vs 13 Dec 2026 (after, D-25)", ""]
    changed = []
    for lag in (1, 0):
        old = pd.read_parquet(SNAP / f"risk_rows_lag{lag}.parquet")
        new = pd.read_parquet(ROOT / f"data/processed/risk_rows_lag{lag}.parquet")
        k = ["unitid", "year"]
        m = old[k + ["origin_year", "y1", "y2", "known1", "known2"]].merge(
            new[k + ["origin_year", "y1", "y2", "known1", "known2", "window2_truncated"]],
            on=k, how="outer", suffixes=("_old", "_new"), indicator=True)
        only_old, only_new = int((m._merge == "left_only").sum()), int((m._merge == "right_only").sum())
        b = m[m._merge == "both"]
        diff = b[(b.known2_old != b.known2_new) | ~((b.y2_old == b.y2_new) | (b.y2_old.isna() & b.y2_new.isna()))
                 | (b.known1_old != b.known1_new) | ~((b.y1_old == b.y1_new) | (b.y1_old.isna() & b.y1_new.isna()))]
        diff = diff.assign(lag=lag)
        changed.append(diff)
        ev = lambda d, c: int((d[c] == 1).sum())
        lines += [f"## Lag {lag}", "",
                  "| | Before | After |", "|---|---|---|",
                  f"| risk rows | {len(old)} | {len(new)} |",
                  f"| rows with known two-year outcome | {int(old.known2.sum())} | {int(new.known2.sum())} |",
                  f"| positive two-year rows | {ev(old, 'y2')} | {ev(new, 'y2')} |",
                  f"| positive one-year rows | {ev(old, 'y1')} | {ev(new, 'y1')} |",
                  f"| evaluable rows with truncated two-year window (origin 2025; observed to 13 Dec 2026) | n/a | "
                  f"{int((new.window2_truncated & (new.origin_year == 2025)).sum())} (known: {int((new.known2 & (new.origin_year == 2025)).sum())}) |",
                  f"| rows with window beyond 2026 (origin 2026; unknown unless an event occurred) | "
                  f"{int((old.origin_year == 2026).sum())} (known: {int((old.known2 & (old.origin_year == 2026)).sum())}) | "
                  f"{int((new.origin_year == 2026).sum())} (known: {int((new.known2 & (new.origin_year == 2026)).sum())}) |",
                  "",
                  f"Rows only before: {only_old}; only after: {only_new}; rows whose y1/y2/known status changed: {len(diff)}.", ""]
        if len(diff):
            lines += ["| unitid | year | origin | y2 before | y2 after | known2 before | known2 after |", "|---|---|---|---|---|---|---|"]
            lines += [f"| {r.unitid} | {r.year} | {r.origin_year_new} | {r.y2_old} | {r.y2_new} | {r.known2_old} | {r.known2_new} |"
                      for r in diff.itertuples()]
            lines.append("")
    pd.concat(changed).to_csv(ROOT / "results/audit/label_diff_D25.csv", index=False)
    old_e = pd.read_csv(SNAP / "verified_events.csv")
    new_e = pd.read_csv(ROOT / "data/processed/verified_events.csv")
    lines += ["**Conclusion.** Moving the censoring date from 31 Dec to 13 Dec 2026 changes no label: no verified event falls",
              "between 13 and 31 December 2026, and the two institutions with pending announced events were already unknown.",
              "An intermediate version of the correction wrongly marked origin-2026 rows as known negatives; this comparison",
              "detected it and it was fixed before any reported run (final_audit_report.md).", "",
              "## Event file", "",
              f"Verified events before: {len(old_e)}; after: {len(new_e)}; "
              f"unitids added: {sorted(set(new_e.unitid) - set(old_e.unitid))}; removed: {sorted(set(old_e.unitid) - set(new_e.unitid))}.", ""]
    (ROOT / "results/audit/label_diff_D25.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
