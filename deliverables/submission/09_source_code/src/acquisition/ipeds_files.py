"""Filename parsing for IPEDS complete data files.

Each IPEDS family encodes its year differently. This module turns a filename into
(family, file_year, kind) and documents what period the file actually describes.
No year is guessed from file timestamps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Order matters: more specific patterns first.
_PATTERNS = [
    ("DRVEF12", re.compile(r"^DRVEF12(\d{4})", re.I)),
    ("EFFY", re.compile(r"^EFFY(\d{4})", re.I)),
    ("FLAGS", re.compile(r"^FLAGS(\d{4})", re.I)),
    ("EF_A", re.compile(r"^EF(\d{4})A", re.I)),
    ("C_A", re.compile(r"^C(\d{4})_A", re.I)),
    ("ADM", re.compile(r"^ADM(\d{4})", re.I)),
    ("HD", re.compile(r"^HD(\d{4})", re.I)),
    ("IC", re.compile(r"^IC(\d{4})(?![_A-Z])", re.I)),
    ("F2", re.compile(r"^F(\d{2})(\d{2})_F2", re.I)),
    ("F1A", re.compile(r"^F(\d{2})(\d{2})_F1A", re.I)),
    ("F3", re.compile(r"^F(\d{2})(\d{2})_F3", re.I)),
]

# What each file year means (documented in reports/data_audit.md).
PERIOD_SEMANTICS = {
    "HD": "Directory status for collection year Y-(Y+1); institution status as of fall Y",
    "IC": "Institutional characteristics, collection year Y-(Y+1)",
    "FLAGS": "Survey response/imputation flags, collection year Y-(Y+1)",
    "EF_A": "Fall enrollment headcount, fall term of year Y",
    "EFFY": "12-month unduplicated headcount, July 1 (Y-1) to June 30 Y",
    "DRVEF12": "Derived 12-month enrollment/FTE, July 1 (Y-1) to June 30 Y",
    "C_A": "Completions awarded July 1 (Y-1) to June 30 Y",
    "F2": "Finance (FASB, private nonprofit), fiscal year ending in Y (typically June 30 Y)",
    "F1A": "Finance (GASB, public), fiscal year ending in Y",
    "F3": "Finance (private for-profit), fiscal year ending in Y",
    "ADM": "Admissions, fall Y entering cohort",
}


@dataclass(frozen=True)
class ParsedName:
    family: str
    file_year: int          # the year that names the observation period (FY end for finance)
    kind: str               # 'data' or 'dictionary'
    stem: str               # canonical stem, e.g. F2324_F2


def parse_ipeds_name(name: str) -> ParsedName | None:
    """Parse an IPEDS filename such as 'F2324_F2 (1).zip' or 'ef2012a_rv.csv'.

    Returns None for files that are not IPEDS complete-data files.
    """
    base = name.rsplit("/", 1)[-1]
    base = re.sub(r"\s*\(\d+\)", "", base)          # browser duplicate suffix "(1)"
    stem = re.sub(r"\.(zip|csv|xlsx?|download)$", "", base, flags=re.I)
    stem = re.sub(r"\.(zip|csv|xlsx?)$", "", stem, flags=re.I)
    kind = "dictionary" if re.search(r"_dict$", stem, re.I) else "data"
    stem_core = re.sub(r"_dict$", "", stem, flags=re.I)
    stem_core = re.sub(r"_rv$", "", stem_core, flags=re.I)
    for family, pat in _PATTERNS:
        m = pat.match(stem_core)
        if not m:
            continue
        if family in ("F2", "F1A", "F3"):
            a, b = int(m.group(1)), int(m.group(2))
            if (a + 1) % 100 != b:
                return None
            year = 2000 + b
        else:
            year = int(m.group(1))
        if not 1990 <= year <= 2100:
            return None
        return ParsedName(family, year, kind, stem_core.upper())
    return None


def fiscal_year_code(fy_end: int) -> str:
    """FY ending 2024 -> 'F2324'."""
    return f"F{(fy_end - 1) % 100:02d}{fy_end % 100:02d}"
