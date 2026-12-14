"""Phase 1 — dataset audit.

Scans the configured download folders (read-only), inventories every IPEDS file,
verifies ZIP integrity, hashes files, reads every CSV member, records row/column
counts and UNITID structure, pairs data files with dictionaries and manifest URLs,
and copies one canonical copy of each distinct file into data/raw/.

Usage:  python -m src.acquisition.audit
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from src.acquisition.ipeds_files import PERIOD_SEMANTICS, parse_ipeds_name

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {  # family -> expected file years (from the research brief)
    "HD": range(2012, 2026), "IC": range(2012, 2026), "F2": range(2012, 2025),
    "EF_A": range(2012, 2025), "C_A": range(2012, 2026), "EFFY": range(2012, 2026),
    "DRVEF12": range(2012, 2026), "FLAGS": range(2012, 2026),
}
MULTIROW = {"EF_A": "EFALEVEL x LINE", "C_A": "CIPCODE x MAJORNUM x AWLEVEL",
            "EFFY": "EFFYLEV/EFFYALEV levels"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), dtype=str, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("undecodable CSV")


def profile_table(df: pd.DataFrame) -> dict:
    cols = [c.strip().upper() for c in df.columns]
    out = {"rows": len(df), "cols": len(cols), "has_unitid": "UNITID" in cols}
    if out["has_unitid"]:
        u = df.iloc[:, cols.index("UNITID")]
        out["n_unitid"] = int(u.nunique())
        out["dup_unitid_rows"] = int(len(u) - u.nunique())
    return out


def discover(scan_dirs: list[Path], prior_dir: Path) -> list[Path]:
    files = []
    for d in scan_dirs:
        for p in d.iterdir():                   # top level of Downloads only
            if p.is_file() or p.suffix == ".download":
                if parse_ipeds_name(p.name):
                    files.append(p)
        for p in d.glob("*.download/*"):        # Safari partial downloads
            if parse_ipeds_name(p.name):
                files.append(p)
    for sub in ("raw/ipeds_hd", "raw/ipeds_finance", "raw/ipeds_adm"):
        files += [p for p in (prior_dir / sub).rglob("*.zip") if parse_ipeds_name(p.name)]
    return sorted(set(f for f in files if f.is_file()))


def load_manifest_urls(paths: list[Path]) -> dict:
    urls = {}
    for p in paths:
        if not p.exists():
            continue
        for rec in json.loads(p.read_text())["files"]:
            fn = rec["url"].rsplit("/", 1)[-1]
            urls[fn.upper()] = rec["url"]
    return urls


def audit_file(p: Path, prior_dir: Path, urls: dict) -> tuple[dict, list[dict]]:
    pn = parse_ipeds_name(p.name)
    loc = "prior_research" if prior_dir in p.parents else (
        "safari_partial" if ".download" in str(p) else "downloads")
    rec = dict(path=str(p), file_name=p.name, location=loc, family=pn.family,
               file_year=pn.file_year, kind=pn.kind, stem=pn.stem,
               size_bytes=p.stat().st_size, sha256=sha256(p),
               period_semantics=PERIOD_SEMANTICS.get(pn.family, ""),
               source_url=urls.get((pn.stem + ("_DICT" if pn.kind == "dictionary" else "") + ".ZIP").upper(), ""),
               readable=False, zip_ok=None, members="", error="")
    members = []
    try:
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as zf:
                bad = zf.testzip()
                rec["zip_ok"] = bad is None
                rec["members"] = ";".join(zf.namelist())
                if pn.kind == "data":
                    for m in zf.namelist():
                        if not m.lower().endswith(".csv"):
                            continue
                        df = read_csv_bytes(zf.read(m))
                        prof = profile_table(df)
                        members.append(dict(sha256_zip=rec["sha256"], stem=pn.stem, family=pn.family,
                                            file_year=pn.file_year, location=loc, member=m,
                                            release=("revised" if "_rv" in m.lower() else "original"),
                                            columns="|".join(c.strip().upper() for c in df.columns),
                                            **prof))
            rec["readable"] = True
        elif p.suffix.lower() == ".csv":
            df = read_csv_bytes(p.read_bytes())
            prof = profile_table(df)
            members.append(dict(sha256_zip=rec["sha256"], stem=pn.stem, family=pn.family,
                                file_year=pn.file_year, location=loc, member=p.name,
                                release="loose_csv", columns="|".join(c.strip().upper() for c in df.columns),
                                **prof))
            rec["readable"] = True
        elif p.suffix.lower() in (".xlsx", ".xls"):
            pd.read_excel(p, sheet_name=None, nrows=5)
            rec["readable"] = True
    except Exception as e:  # corrupt or unreadable: record, never drop silently
        rec["zip_ok"] = False if p.suffix.lower() == ".zip" else rec["zip_ok"]
        rec["error"] = f"{type(e).__name__}: {str(e)[:150]}"
    return rec, members


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/research_config.yaml").read_text())
    scan = [Path(d).expanduser() for d in cfg["sources"]["scan_dirs"]]
    prior = Path(cfg["sources"]["prior_research_dir"]).expanduser()
    manifests = [Path(m).expanduser() for m in cfg["sources"]["manifests"]]
    urls = load_manifest_urls(manifests)
    man_dir = ROOT / "data/manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    for m in manifests:
        if m.exists():
            shutil.copy2(m, man_dir / m.name)

    files = discover(scan, prior)
    recs, members = [], []
    for p in files:
        r, ms = audit_file(p, prior, urls)
        recs.append(r)
        members += ms
        print(f"{r['family']:8s} {r['file_year']} {r['kind']:10s} ok={r['readable']} {p.name}")
    inv = pd.DataFrame(recs)

    # duplicates by content hash
    inv["dup_group_size"] = inv.groupby("sha256")["sha256"].transform("size")
    inv["_rank"] = inv.location.map({"downloads": 0, "prior_research": 1}).fillna(2)
    canon = (inv[inv.readable & (inv.zip_ok != False)]
             .sort_values(["_rank", "file_name"]).drop_duplicates("sha256"))
    inv = inv.drop(columns="_rank")
    inv["is_canonical_copy"] = inv.index.isin(canon.index)
    dups = inv[inv.dup_group_size > 1].sort_values(["sha256", "location"])
    # same stem, different hash => different release vintages (not identical downloads)
    data_dl = inv[(inv.kind == "data") & inv.readable]
    vintage = data_dl.groupby("stem")["sha256"].nunique()
    inv["stem_distinct_versions"] = inv["stem"].map(vintage).fillna(0).astype(int)

    # copy canonical files from Downloads into data/raw (originals untouched)
    raw = ROOT / "data/raw"
    for _, r in canon.iterrows():
        src = Path(r.path)
        if r.location == "downloads" and src.suffix.lower() == ".zip":
            dest = (raw / "dictionaries" if r.kind == "dictionary" else raw / "ipeds" / str(r.file_year)) / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(src, dest)
            inv.loc[inv.sha256 == r.sha256, "project_copy"] = str(dest.relative_to(ROOT))

    inv.to_csv(man_dir / "dataset_inventory.csv", index=False)
    dups.to_csv(man_dir / "duplicate_files.csv", index=False)
    mem = pd.DataFrame(members)
    mem.to_csv(man_dir / "member_inventory.csv", index=False)

    # schema inventory: one row per (family, year, release) with column list + changes vs prior year
    sch = (mem[mem.location == "downloads"].sort_values(["family", "file_year", "release"])
           .drop_duplicates(["family", "file_year", "release"]))
    rows = []
    for fam, g in sch[sch.release != "loose_csv"].groupby("family"):
        prev = None
        for _, r in g[g.release == "original"].iterrows():
            cols = set(r["columns"].split("|"))
            rows.append(dict(family=fam, file_year=r.file_year, n_columns=len(cols),
                             added_vs_prev="|".join(sorted(cols - prev)) if prev else "",
                             removed_vs_prev="|".join(sorted(prev - cols)) if prev else "",
                             rows=r.rows, n_unitid=r.get("n_unitid"),
                             dup_unitid_rows=r.get("dup_unitid_rows"),
                             expected_multirow=MULTIROW.get(fam, "no (one row per UNITID expected)")))
            prev = cols
    pd.DataFrame(rows).to_csv(man_dir / "schema_inventory.csv", index=False)

    # coverage matrix + missing list (Downloads only = the acquisition under audit)
    ok = inv[(inv.location == "downloads") & inv.readable & (inv.zip_ok != False)]
    miss, cov = [], []
    for fam, yrs in EXPECTED.items():
        for y in yrs:
            d = ok[(ok.family == fam) & (ok.file_year == y)]
            has_data = ((d.kind == "data") & d.file_name.str.lower().str.endswith(".zip")).any()
            has_dict = (d.kind == "dictionary").any()
            cov.append(dict(family=fam, year=y, data=has_data, dictionary=has_dict))
            if not has_data or not has_dict:
                bad = inv[(inv.family == fam) & (inv.file_year == y) & (inv.error != "")]
                miss.append(dict(family=fam, file_year=y, data_missing=not has_data,
                                 dictionary_missing=not has_dict,
                                 corrupt_copies=";".join(bad.file_name), note=""))
    cov = pd.DataFrame(cov)
    cov["status"] = cov.apply(lambda r: "D+Dict" if r.data and r.dictionary else ("D" if r.data else ("Dict" if r.dictionary else "-")), axis=1)
    matrix = cov.pivot(index="family", columns="year", values="status").fillna("n/a")
    matrix.to_csv(man_dir / "coverage_matrix.csv")
    pd.DataFrame(miss).to_csv(man_dir / "missing_files.csv", index=False)
    print(matrix.to_string())
    print(f"\n{len(inv)} files, {inv.sha256.nunique()} distinct, "
          f"{int((~inv.readable).sum())} unreadable, {len(miss)} family-years incomplete")


if __name__ == "__main__":
    main()
