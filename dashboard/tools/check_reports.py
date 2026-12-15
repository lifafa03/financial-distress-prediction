"""Generate the Executive Brief and the Detailed Assessment for every saved estimate (and a sample of out-of-scope
institutions) and check the layout rules on each PDF:

  - the Executive Brief is exactly one page;
  - the Detailed Assessment has 5-8 pages, and no page is nearly empty (every page carries real text);
  - every page shows the attribution and "Page i of N";
  - in historical reports, no later financial year (> predictor year) appears before section 10.

Usage: dashboard/.venv/bin/python dashboard/tools/check_reports.py [--workers 6]
Writes dashboard/test_results/report_sweep.csv and report_sweep_summary.txt.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

DASH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DASH))
ART = DASH / "artifacts"
FOOTER = ("Rohan Reddy Solipuram", "Worcester Polytechnic Institute", "Independent Study 2026", "Kwamie Dunbar")
_D = {}


def _load():
    if not _D:
        _D.update(reg=pd.read_parquet(ART / "registry.parquet"), pred=pd.read_parquet(ART / "predictions.parquet"),
                  con=pd.read_parquet(ART / "contributions.parquet"), fin=pd.read_parquet(ART / "financials.parquet"),
                  res=json.loads((ART / "research_metrics.json").read_text()),
                  man=json.loads((ART / "build_manifest.json").read_text()))
        _D["con_by"] = {k: g for k, g in _D["con"].groupby(["mode", "origin_year"])}
        _D["pred_by"] = {k: g for k, g in _D["pred"].groupby(["mode", "origin_year"])}
    return _D


def context(unitid, mode, origin):
    from services.report_text import build_context
    d = _load()
    inst = d["reg"][d["reg"].unitid == unitid].iloc[0]
    if mode is None:
        return build_context(inst, None, None, None, None, d["fin"], d["res"], d["man"])
    coh = d["con_by"][(mode, origin)]
    cp = d["pred_by"][(mode, origin)]
    return build_context(inst, cp[cp.unitid == unitid].iloc[0], coh[coh.unitid == unitid], coh, cp, d["fin"], d["res"],
                         d["man"])


def pages_text(pdf: bytes) -> list[str]:
    from pypdf import PdfReader
    return [p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf)).pages]


def body_chars(t: str) -> int:
    """Characters on a page excluding the running header and the footer."""
    lines = [ln for ln in t.splitlines() if not ln.startswith(("Institutional Financial Health Assessment ·",
                                                                 "Rohan Reddy Solipuram", "College Financial Distress"))]
    return len("".join(lines).replace(" ", ""))


def check(args):
    from services.report_pdf import detailed_assessment_pdf, executive_brief_pdf
    unitid, mode, origin = args
    ctx = context(unitid, mode, origin)
    out = dict(unitid=unitid, mode=mode or "out_of_scope", origin_year=origin, problems="")
    probs = []
    for kind, fn in (("brief", executive_brief_pdf), ("detailed", detailed_assessment_pdf)):
        pdf = fn(ctx)
        pt = pages_text(pdf)
        n = len(pt)
        out[f"{kind}_pages"] = n
        out[f"{kind}_kb"] = round(len(pdf) / 1e3)
        chars = [body_chars(t) for t in pt]
        out[f"{kind}_min_page_chars"] = min(chars)
        if kind == "brief" and n != 1:
            probs.append(f"brief has {n} pages")
        if kind == "detailed" and mode is not None and not 5 <= n <= 8:
            probs.append(f"detailed has {n} pages")
        if kind == "detailed" and mode is not None and min(chars) < 250:
            probs.append(f"detailed page {chars.index(min(chars)) + 1} nearly empty ({min(chars)} chars)")
        for i, t in enumerate(pt, 1):
            flat = " ".join(t.split())
            if not all(f in flat for f in FOOTER) or f"Page {i} of {n}" not in flat:
                probs.append(f"{kind} page {i} missing attribution/page number")
        if kind == "detailed" and ctx.hist:
            full = " ".join(" ".join(pt).split())
            pre = full.split("10. After the forecast date")[0]
            later = [f"FY{y}" for y in range(ctx.P + 1, 2025)] + [f"fall {y}" for y in range(ctx.P + 1, 2025)]
            leak = [w for w in later if re.search(rf"\b{w}\b", pre)]
            if leak:
                probs.append(f"later years before section 10: {leak}")
            if "10. After the forecast date" not in full:
                probs.append("historical report without section 10")
    out["problems"] = "; ".join(probs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    d = _load()
    jobs = [(int(r.unitid), r.mode, int(r.origin_year)) for r in d["pred"].itertuples()]
    out_scope = d["reg"][~d["reg"].unitid.isin(d["pred"].unitid)].sample(50, random_state=7)
    jobs += [(int(u), None, None) for u in out_scope.unitid]
    if a.limit:
        jobs = jobs[: a.limit]
    t = time.time()
    with Pool(a.workers) as p:
        rows = p.map(check, jobs, chunksize=8)
    df = pd.DataFrame(rows)
    res = DASH / "test_results"
    df.to_csv(res / "report_sweep.csv", index=False)
    bad = df[df.problems != ""]
    s = [f"Report layout sweep: {len(df)} institution-forecasts ({(df['mode'] == 'historical').sum()} historical, "
         f"{(df['mode'] == 'latest').sum()} 2026 application, {(df['mode'] == 'out_of_scope').sum()} out-of-scope), "
         f"{time.time() - t:.0f} s",
         f"Executive Brief pages: {df.brief_pages.value_counts().sort_index().to_dict()}",
         f"Detailed Assessment pages (scored): {df[df['mode'] != 'out_of_scope'].detailed_pages.value_counts().sort_index().to_dict()}",
         f"Smallest page text in a scored detailed report: {df[df['mode'] != 'out_of_scope'].detailed_min_page_chars.min()} characters",
         f"Reports with problems: {len(bad)}"]
    s += [f"  {r.unitid} {r.mode} {r.origin_year}: {r.problems}" for r in bad.head(50).itertuples()]
    (res / "report_sweep_summary.txt").write_text("\n".join(s) + "\n")
    print("\n".join(s))


if __name__ == "__main__":
    main()
