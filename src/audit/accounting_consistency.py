"""Accounting-definition consistency of F2A04 (unrestricted net assets) across FY2012-FY2024 (D-38).

1. Reads the variable title and long description of F2A04 (and, for context, F2A02/F2A03/F2A05/F2A06,
   F2D16, F2D10) from every annual IPEDS F2 data dictionary in data/raw/dictionaries/ (read-only; the
   zip files are opened in memory, nothing is extracted to disk) and records whether the text changes.
2. Year-by-year profile of the F2A04-based measures in the eligible panel: median unrestricted net
   assets / expenses, median share of unrestricted in total net assets, share of negative F2A04, and
   the median within-institution year-on-year change. A definitional break at the FASB ASU 2016-14
   adoption year (FY2019 for most institutions) would appear as an unusual level shift.

The survey-instruction text (line 04 label and instructions, NACUBO crosswalk) was read from NCES PDFs;
see reports/final_methodological_verification.md §4. This script covers the parts that can be
recomputed from local files.
Usage: python -m src.audit.accounting_consistency
Writes results/audit/f2_dictionary_definitions_by_year.csv and results/tables/f2a04_consistency_by_year.csv
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VARS = ["F2A02", "F2A03", "F2A04", "F2A05", "F2A06", "F2D10", "F2D16"]


def dictionary_definitions() -> pd.DataFrame:
    rows = []
    for z in sorted((ROOT / "data/raw/dictionaries").glob("F*_F2_Dict.zip")):
        fy = 2000 + int(re.match(r"F\d\d(\d\d)_F2", z.name).group(1))
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".xlsx"))
            sh = pd.read_excel(io.BytesIO(zf.read(name)), sheet_name=None)
        vl = next(v for k, v in sh.items() if k.lower() == "varlist")
        de = next(v for k, v in sh.items() if k.lower() == "description")
        vl.columns = [c.lower() for c in vl.columns]
        de.columns = [c.lower() for c in de.columns]
        m = vl.merge(de[["varname", "longdescription"]], on="varname", how="left")
        for v in VARS:
            r = m[m.varname.str.upper() == v]
            title = r.vartitle.iloc[0] if len(r) else None
            desc = str(r.longdescription.iloc[0]) if len(r) else None
            norm = re.sub(r"\s+", " ", (desc or "").replace("_x000D_", " ")).strip()
            rows.append(dict(fiscal_year=fy, var=v, title=title, description=norm))
    d = pd.DataFrame(rows)
    d["same_as_first_year"] = d.groupby("var").apply(
        lambda g: (g.title == g.title.iloc[0]) & (g.description == g.description.iloc[0]), include_groups=False
    ).reset_index(level=0, drop=True)
    d["mentions_donor_restrictions"] = d.description.str.contains("donor restriction", case=False)
    return d


def series_profile() -> pd.DataFrame:
    p = pd.read_parquet(ROOT / "data/processed/institution_year_panel.parquet")
    if "eligible" in p:
        p = p[p.eligible]
    f = pd.read_parquet(ROOT / "data/processed/enhanced_features.parquet")
    d = p[["unitid", "year", "unrestricted_net_assets", "total_net_assets"]].merge(
        f[["unitid", "year", "unrestricted_na_to_expenses"]], on=["unitid", "year"])
    d["share_unres"] = d.unrestricted_net_assets / d.total_net_assets.where(d.total_net_assets > 0)
    d = d.sort_values(["unitid", "year"])
    consec = d.groupby("unitid").year.shift() == d.year - 1
    d["chg"] = (d.unrestricted_na_to_expenses - d.groupby("unitid").unrestricted_na_to_expenses.shift()).where(consec)
    d["schg"] = (d.share_unres - d.groupby("unitid").share_unres.shift()).where(consec)
    g = d.groupby("year").agg(n=("unitid", "size"), med_una_exp=("unrestricted_na_to_expenses", "median"),
                              med_share_unres=("share_unres", "median"),
                              neg_una=("unrestricted_net_assets", lambda s: (s < 0).mean()),
                              med_yoy_chg_una_exp=("chg", "median"), med_yoy_chg_share=("schg", "median"))
    g["iqr_yoy_chg_una_exp"] = d.groupby("year").chg.quantile(.75) - d.groupby("year").chg.quantile(.25)
    return g


def main():
    d = dictionary_definitions()
    d.to_csv(ROOT / "results/audit/f2_dictionary_definitions_by_year.csv", index=False)
    a04 = d[d["var"] == "F2A04"]
    print(f"F2A04: {len(a04)} dictionaries (FY{a04.fiscal_year.min()}-FY{a04.fiscal_year.max()}); "
          f"title and description identical to FY{a04.fiscal_year.min()} in {int(a04.same_as_first_year.sum())}; "
          f"mentions 'donor restriction' in {int(a04.mentions_donor_restrictions.sum())}; title: {a04.title.iloc[0]!r}")
    for v, g in d.groupby("var"):
        print(f"  {v}: unchanged in {int(g.same_as_first_year.sum())}/{len(g)}")
    g = series_profile()
    g.round(5).to_csv(ROOT / "results/tables/f2a04_consistency_by_year.csv")
    print(g.round(4).to_string())


if __name__ == "__main__":
    main()
