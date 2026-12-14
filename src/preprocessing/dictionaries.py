"""Load IPEDS data dictionaries (varlist + description + frequencies) into tidy tables."""
from __future__ import annotations

import io
import warnings
import zipfile
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.acquisition.ipeds_files import parse_ipeds_name

ROOT = Path(__file__).resolve().parents[2]
DICT_DIR = ROOT / "data/raw/dictionaries"


def _sheet(book: dict, *names: str) -> pd.DataFrame | None:
    low = {k.lower(): k for k in book}
    for n in names:
        if n.lower() in low:
            df = book[low[n.lower()]].copy()
            df.columns = [str(c).strip().lower() for c in df.columns]
            return df
    return None


@lru_cache(maxsize=None)
def load_dictionary(stem: str) -> dict[str, pd.DataFrame]:
    p = DICT_DIR / f"{stem}_Dict.zip"
    if not p.exists():  # case variants
        cands = [q for q in DICT_DIR.glob("*_Dict.zip") if q.name.upper() == f"{stem}_DICT.ZIP"]
        if not cands:
            raise FileNotFoundError(p)
        p = cands[0]
    with zipfile.ZipFile(p) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith((".xlsx", ".xls"))][0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            book = pd.read_excel(io.BytesIO(zf.read(name)), sheet_name=None)
    out = {}
    v = _sheet(book, "varlist")
    v["varname"] = v["varname"].astype(str).str.strip().str.upper()
    v["vartitle"] = v["vartitle"].astype(str).str.replace("_x000D_\n", " ").str.replace(r"\s+", " ", regex=True).str.strip()
    out["varlist"] = v
    d = _sheet(book, "description")
    if d is not None:
        d["varname"] = d["varname"].astype(str).str.strip().str.upper()
        out["description"] = d
    f = _sheet(book, "frequencies")
    if f is not None:
        f["varname"] = f["varname"].astype(str).str.strip().str.upper()
        out["frequencies"] = f
    out["source_file"] = pd.DataFrame({"file": [p.name], "member": [name]})
    return out


def all_varlists() -> pd.DataFrame:
    rows = []
    for p in sorted(DICT_DIR.glob("*_Dict.zip")):
        pn = parse_ipeds_name(p.name)
        if pn is None:
            continue
        d = load_dictionary(pn.stem)
        v = d["varlist"][["varname", "vartitle"]].copy()
        if "description" in d and "longdescription" in d["description"]:
            v = v.merge(d["description"][["varname", "longdescription"]].drop_duplicates("varname"),
                        on="varname", how="left")
        v["family"], v["file_year"], v["stem"] = pn.family, pn.file_year, pn.stem
        rows.append(v)
    return pd.concat(rows, ignore_index=True)


def value_labels(stem: str, var: str) -> pd.DataFrame:
    f = load_dictionary(stem).get("frequencies")
    if f is None:
        return pd.DataFrame()
    return f[f.varname == var.upper()]
