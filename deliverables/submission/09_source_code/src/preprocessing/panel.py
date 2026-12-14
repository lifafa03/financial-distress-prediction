"""Phase 3 — institution-year panel.

Panel year t aligns: HD t (directory, fall t), F2 fiscal year ending in t, fall enrollment t,
completions July(t-1)-June(t), 12-month enrollment July(t-1)-June(t), FLAGS t.

Population: private not-for-profit (CONTROL=2), four-year (ICLEVEL=1) according to HD of the
same year. Eligibility for the risk set is evaluated point-in-time from information dated <= t
(no future enrollment medians), see `eligibility()`.

Usage:  python -m src.preprocessing.panel
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data/interim"
PROCESSED = ROOT / "data/processed"
CFG = yaml.safe_load((ROOT / "configs/research_config.yaml").read_text())

# Structural exclusions reproduced from Nischal's Step 6 notebook (name patterns + curated list).
EXCLUDE_NAME_PATTERNS = ['seminary', 'theological', 'theolog', 'teologica', 'yeshiva', 'talmud',
    'rabbinical', 'torah', 'hebrew ', 'bible college', 'bible school', 'conservatory',
    'school of nursing', 'school of radiolog', 'radiologic', 'college of nursing',
    'health sciences', 'health professions', 'department of', 'adult degree',
    'online campus', '-online']
BRANCH_REGEX = r'\b(university|college|institute|school|academy)\s*-\s*\S'
CURATED_EXCLUSIONS = {
    465812, 438151, 460899, 474890, 478634, 485263, 460783, 444130, 110468, 225201, 126872,
    110945, 142887, 409616, 126049, 182829, 123448, 369002, 442295, 172477, 126012, 110778,
    374024, 441104, 445869, 409254, 495192, 146490, 177427, 110307}


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(INTERIM / f"{name}.parquet")


def checked_merge(left, right, on, name, diag, how="left"):
    """1:1 left join with validation; records match rates by year."""
    assert not right.duplicated(on).any(), f"{name}: duplicate keys in right table"
    out = left.merge(right, on=on, how=how, validate="1:1", indicator=f"_m_{name}")
    g = out.groupby("year")[f"_m_{name}"].apply(lambda s: (s == "both").mean())
    for y, r in g.items():
        diag.append(dict(source=name, year=y, left_rows=int((out.year == y).sum()), match_rate=round(float(r), 4)))
    out[f"has_{name}"] = out.pop(f"_m_{name}") == "both"
    return out


def trailing_median(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=1).median()


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    hd = load("hd")
    diag: list[dict] = []
    # Directory skeleton: every UNITID-year that HD lists as private NP four-year.
    base = hd[(hd.institution_control == 2) & (hd.institution_level == 1)].copy()
    base = base.rename(columns={"hd_year": "year"})
    base = base[base.year.between(2012, 2025)]
    assert not base.duplicated(["unitid", "year"]).any()

    f2 = load("f2").rename(columns={"fiscal_year": "year"})
    ef = load("ef").rename(columns={"fall_year": "year"})
    comp = load("completions").rename(columns={"completions_year": "year"})
    effy = load("effy").rename(columns={"effy_year": "year"})
    drv = load("drvef12").rename(columns={"effy_year": "year"})
    flags = load("flags").rename(columns={"flags_year": "year"})

    p = base
    p = checked_merge(p, f2, ["unitid", "year"], "f2", diag)
    p = checked_merge(p, ef, ["unitid", "year"], "ef", diag)
    p = checked_merge(p, comp, ["unitid", "year"], "completions", diag)
    p = checked_merge(p, effy, ["unitid", "year"], "effy", diag)
    p = checked_merge(p, drv, ["unitid", "year"], "drvef12", diag)
    p = checked_merge(p, flags, ["unitid", "year"], "flags", diag)

    # Explicit temporal metadata fields (brief §6)
    p["observation_year"] = p["year"]
    p["survey_collection_year"] = p["year"].astype(str) + "-" + (p["year"] + 1).astype(str)
    p["financial_fiscal_year"] = np.where(p.has_f2, p["year"], np.nan)
    p["fall_enrollment_term"] = "Fall " + p["year"].astype(str)
    p["academic_year_12m"] = (p["year"] - 1).astype(str) + "-" + p["year"].astype(str)
    # Public availability of FY t finance and fall t enrollment: provisional release ~January t+2
    # (verified for FY2024/fall 2024: January 2026, IPEDS202425Tablesdoc.xlsx).
    p["data_availability_date"] = pd.to_datetime((p["year"] + 2).astype(str) + "-01-01")

    p = p.sort_values(["unitid", "year"]).reset_index(drop=True)
    p = eligibility(p)
    return p, pd.DataFrame(diag)


def eligibility(p: pd.DataFrame) -> pd.DataFrame:
    pop = CFG["population"]
    w = pop["eligibility_window"]
    # trailing median of fall enrollment over the last `w` panel years <= t (no look-ahead)
    p["enroll_trailing_median"] = (p.groupby("unitid")["fall_enrollment"]
                                   .transform(lambda s: trailing_median(s, w)))
    nm = p["institution_name"].fillna("").str.lower()
    p["excl_name_pattern"] = nm.apply(lambda s: any(x in s for x in EXCLUDE_NAME_PATTERNS))
    p["excl_branch_name"] = nm.str.contains(BRANCH_REGEX, regex=True)
    p["excl_curated"] = p.unitid.isin(CURATED_EXCLUSIONS)
    p["excl_graduate_only"] = p.institution_category.eq(1)
    p["excl_finance_child"] = p.finance_parent_child.isin([2, 3, 5, 6])   # finances not stand-alone
    p["in_size_band"] = p.enroll_trailing_median.between(pop["min_enroll"], pop["max_enroll"])
    p["eligible"] = (p.in_size_band & ~p.excl_name_pattern & ~p.excl_branch_name & ~p.excl_curated
                     & ~p.excl_graduate_only & ~p.excl_finance_child & p.year.le(2024))
    return p


def main() -> None:
    p, diag = build()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    p.to_parquet(PROCESSED / "institution_year_panel.parquet", index=False)
    p.drop(columns=[c for c in p.columns if c.startswith("x_")]).to_csv(
        PROCESSED / "institution_year_panel.csv", index=False)
    diag.to_csv(ROOT / "results/tables/merge_diagnostics.csv", index=False)
    cov = p.groupby("year").agg(
        pnp4_institutions=("unitid", "nunique"),
        with_f2=("has_f2", "sum"), with_fall_enrollment=("fall_enrollment", lambda s: s.notna().sum()),
        with_completions=("has_completions", "sum"), with_effy=("has_effy", "sum"),
        finance_child=("excl_finance_child", "sum"), in_size_band=("in_size_band", "sum"),
        eligible=("eligible", "sum"))
    cov.to_csv(ROOT / "results/tables/panel_coverage_by_year.csv")
    print(cov.to_string())
    print(diag.pivot(index="year", columns="source", values="match_rate").to_string())


if __name__ == "__main__":
    main()
