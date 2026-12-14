"""Phase 2/3 — dictionary-verified extraction of IPEDS families into tidy long tables.

Outputs (data/interim/):
  hd.parquet, flags.parquet, f2.parquet, ef.parquet, effy.parquet, drvef12.parquet,
  completions.parquet
and reports/variable_dictionary.csv (code verification + coverage per year).

Usage:  python -m src.preprocessing.extract
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.acquisition.ipeds_files import parse_ipeds_name
from src.preprocessing.dictionaries import load_dictionary

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/ipeds"
INTERIM = ROOT / "data/interim"
MAP = yaml.safe_load((ROOT / "configs/feature_mapping.yaml").read_text())
STEM_CORE = {"14", "26", "27", "40"}


def find_zip(family: str, year: int) -> Path | None:
    for p in (RAW / str(year)).glob("*.zip"):
        pn = parse_ipeds_name(p.name)
        if pn and pn.family == family and pn.file_year == year and pn.kind == "data":
            return p
    return None


def read_family(family: str, year: int) -> tuple[pd.DataFrame, str, str] | None:
    """Read the revised member if present, else the original. Returns (df, member, release)."""
    p = find_zip(family, year)
    if p is None:
        return None
    with zipfile.ZipFile(p) as zf:
        csvs = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        rv = [m for m in csvs if "_rv" in m.lower()]
        member = rv[0] if rv else csvs[0]
        raw = zf.read(member)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(pd.io.common.BytesIO(raw), dtype=str, encoding=enc, low_memory=False)
            break
        except UnicodeDecodeError:
            continue
    df.columns = [c.strip().upper().lstrip("﻿") for c in df.columns]
    df["UNITID"] = pd.to_numeric(df["UNITID"], errors="raise").astype("int64")
    return df, member, ("revised" if rv else "original")


def num(s: pd.Series) -> pd.Series:
    """IPEDS numeric: blank -> NaN (never 0). Strips thousands separators."""
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip().replace({"": np.nan, ".": np.nan, "nan": np.nan}),
                         errors="coerce")


def dict_title(stem: str, code: str) -> str | None:
    v = load_dictionary(stem)["varlist"]
    hit = v[v.varname == code]
    return None if hit.empty else hit.vartitle.iloc[0]


VERIFY_ROWS: list[dict] = []


def verify(family_key: str, canon: str, code: str, stem: str, year: int, member: str,
           df: pd.DataFrame, title_regex: str | None, values: pd.Series | None, note: str = "") -> bool:
    title = dict_title(stem, code)
    in_data = code in df.columns
    ok_title = title is not None and (title_regex is None or re.search(title_regex, title.lower()) is not None)
    VERIFY_ROWS.append(dict(block=family_key, canonical_field=canon, ipeds_code=code, file_year=year,
                            source_file=stem, member=member, dictionary_title=title, in_data=in_data,
                            title_verified=ok_title, n_rows=len(df),
                            n_nonmissing=int(values.notna().sum()) if values is not None else None,
                            note=note))
    if in_data and not ok_title:
        raise ValueError(f"{stem}:{code} title '{title}' does not match /{title_regex}/ for {canon}")
    return in_data and ok_title


def extract_hd(years) -> pd.DataFrame:
    out = []
    for y in years:
        df, member, rel = read_family("HD", y)
        rec = pd.DataFrame({"unitid": df.UNITID, "hd_year": y})
        for canon, spec in MAP["directory_hd"].items():
            c = spec["code"]
            if c in df.columns:
                rec[canon] = df[c].str.strip()
            else:
                rec[canon] = np.nan
            verify("HD", canon, c, f"HD{y}", y, member, df, None, rec[canon])
        out.append(rec)
    hd = pd.concat(out, ignore_index=True)
    for c in ["institution_control", "institution_level", "institution_sector", "operating_status",
              "deletion_year", "postsecondary", "institution_category", "degree_granting",
              "highest_level_offered", "medical_degree", "successor_unitid"]:
        hd[c] = num(hd[c])
    hd["closure_date_parsed"] = pd.to_datetime(hd["closure_date"].where(~hd["closure_date"].isin(["-2", "-1"])),
                                               errors="coerce", format="mixed")
    return hd


def extract_flags(years) -> pd.DataFrame:
    out = []
    for y in years:
        df, member, rel = read_family("FLAGS", y)
        rec = pd.DataFrame({"unitid": df.UNITID, "flags_year": y})
        for canon, spec in MAP["flags"].items():
            c = spec["code"]
            rec[canon] = num(df[c]) if c in df.columns else np.nan
            verify("FLAGS", canon, c, f"FLAGS{y}", y, member, df, None, rec[canon])
        out.append(rec)
    return pd.concat(out, ignore_index=True)


def extract_f2(years) -> pd.DataFrame:
    out = []
    for fy in years:
        stem = f"F{(fy-1) % 100:02d}{fy % 100:02d}_F2"
        df, member, rel = read_family("F2", fy)
        rec = pd.DataFrame({"unitid": df.UNITID, "fiscal_year": fy, "f2_release": rel})
        for canon, spec in MAP["finance_f2"].items():
            c = spec["code"]
            vals = num(df[c]) if c in df.columns else pd.Series(np.nan, index=df.index)
            if verify("F2", canon, c, stem, fy, member, df, spec.get("title_regex"), vals, spec.get("partial", "")):
                rec[canon] = vals
                xc = "X" + c
                if xc in df.columns:
                    rec[f"x_{canon}"] = df[xc].str.strip()
            else:
                rec[canon] = np.nan
        out.append(rec)
    f2 = pd.concat(out, ignore_index=True)
    core = ["x_total_revenue", "x_total_expenses", "x_tuition_revenue_net", "x_endowment_eoy", "x_total_assets"]
    imputed_codes = {"R", "Z", "A"}            # reported / implied zero / not applicable
    f2["fin_any_core_imputed"] = f2[core].apply(lambda s: ~s.isin(imputed_codes) & s.notna()).any(axis=1)
    return f2


def extract_ef(years) -> pd.DataFrame:
    out = []
    for y in years:
        df, member, rel = read_family("EF_A", y)
        lev = num(df["EFALEVEL"])
        tot = num(df["EFTOTLT"])
        rec = None
        for canon, spec in MAP["fall_enrollment_ef_a"].items():
            code = int(re.search(r"(\d+)", spec["filter"]).group(1))
            s = pd.DataFrame({"unitid": df.UNITID[lev == code], canon: tot[lev == code]})
            assert s.unitid.is_unique, f"EF{y}: duplicate UNITID at EFALEVEL={code}"
            verify("EF_A", canon, "EFTOTLT", f"EF{y}A", y, member, df, None, s[canon], spec["filter"])
            rec = s if rec is None else rec.merge(s, on="unitid", how="outer", validate="1:1")
        rec["fall_year"] = y
        out.append(rec)
    return pd.concat(out, ignore_index=True)


def extract_effy(years) -> pd.DataFrame:
    out = []
    for y in years:
        df, member, rel = read_family("EFFY", y)
        lev = num(df["EFFYLEV"])
        s = pd.DataFrame({"unitid": df.UNITID[lev == 1], "annual_enrollment": num(df["EFYTOTLT"])[lev == 1]})
        assert s.unitid.is_unique, f"EFFY{y}: duplicate UNITID at EFFYLEV=1"
        verify("EFFY", "annual_enrollment", "EFYTOTLT", f"EFFY{y}", y, member, df, None, s.annual_enrollment, "EFFYLEV == 1")
        s["effy_year"] = y
        out.append(s)
    return pd.concat(out, ignore_index=True)


def extract_drvef12(years) -> pd.DataFrame:
    out = []
    for y in years:
        r = read_family("DRVEF12", y)
        if r is None:
            continue
        df, member, rel = r
        s = pd.DataFrame({"unitid": df.UNITID, "fte_12m": num(df["FTE12MN"]), "effy_year": y})
        verify("DRVEF12", "full_time_equivalent_enrollment", "FTE12MN", f"DRVEF12{y}", y, member, df, None, s.fte_12m)
        out.append(s)
    return pd.concat(out, ignore_index=True)


def norm_cip(c: str) -> tuple[str, str]:
    s = str(c).strip()
    if "." in s:
        a, b = s.split(".", 1)
        series = re.sub(r"\D", "", a).zfill(2)[:2]
        code6 = series + (re.sub(r"\D", "", b) + "0000")[:4]
    else:  # IPEDS writes 2-digit series totals without a decimal point, e.g. "99"
        digits = re.sub(r"\D", "", s)
        if len(digits) <= 2:
            series = digits.zfill(2)
            code6 = series + "0000"
        else:
            code6 = digits.zfill(6)[:6]
            series = code6[:2]
    return series, code6


def load_stem6() -> set[str]:
    p = ROOT / "data/raw/prior_research/reference/stem_cip_dhs.csv"
    return {norm_cip(x)[1] for x in pd.read_csv(p, dtype=str)["cipcode"].dropna()}


def classify_cip(series: str, code6: str, stem6: set[str]) -> str:
    if series in STEM_CORE or code6 in stem6:
        return "stem"
    if series == "52":
        return "business"
    if series == "51":
        return "health"
    return "other"


def extract_completions(years) -> pd.DataFrame:
    stem6 = load_stem6()
    out = []
    for y in years:
        df, member, rel = read_family("C_A", y)
        d = pd.DataFrame({"unitid": df.UNITID, "cip": df.CIPCODE.str.strip(),
                          "majornum": num(df.MAJORNUM), "n": num(df.CTOTALT).fillna(0)})
        sc = d.cip.map(norm_cip)
        d["series"] = sc.str[0]
        d["code6"] = sc.str[1]
        grand = d[(d.series == "99") & (d.majornum == 1)].groupby("unitid").n.sum().rename("cip99_total")
        d = d[(d.majornum == 1) & (d.series != "99")]
        d["bucket"] = [classify_cip(a, b, stem6) for a, b in zip(d.series, d.code6)]
        g = d.groupby(["unitid", "bucket"]).n.sum().unstack(fill_value=0)
        for b in ["stem", "business", "health", "other"]:
            if b not in g:
                g[b] = 0
        g = g[["stem", "business", "health", "other"]].add_suffix("_completions")
        g["total_completions"] = g.sum(axis=1)
        g = g.join(grand, how="left").reset_index()
        g["completions_year"] = y
        verify("C_A", "total_completions", "CTOTALT", f"C{y}_A", y, member, df, None, g.total_completions,
               "MAJORNUM==1, CIP 99 excluded")
        out.append(g)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    jobs = {
        "hd": (extract_hd, range(2012, 2026)),
        "flags": (extract_flags, range(2012, 2026)),
        "f2": (extract_f2, range(2012, 2025)),
        "ef": (extract_ef, range(2012, 2025)),
        "effy": (extract_effy, range(2012, 2026)),
        "drvef12": (extract_drvef12, range(2012, 2026)),
        "completions": (extract_completions, range(2012, 2026)),
    }
    for name, (fn, yrs) in jobs.items():
        t = fn(yrs)
        t.to_parquet(INTERIM / f"{name}.parquet", index=False)
        print(f"{name:12s} rows={len(t):7d} unitids={t.unitid.nunique()}")
    v = pd.DataFrame(VERIFY_ROWS)
    v["coverage_pct_all_rows"] = (100 * v.n_nonmissing / v.n_rows).round(1)
    v.to_csv(ROOT / "reports/variable_dictionary.csv", index=False)
    bad = v[v.in_data & ~v.title_verified & v.block.eq("F2")]
    print("unverified F2 codes:", len(bad))
    # cross-check: CIP 99 total vs our bucket sum
    c = pd.read_parquet(INTERIM / "completions.parquet")
    diff = (c.cip99_total - c.total_completions).abs()
    print("completions: CIP99 total vs bucket sum, share exact match:",
          round(float((diff[c.cip99_total.notna()] < 0.5).mean()), 4))


if __name__ == "__main__":
    main()
