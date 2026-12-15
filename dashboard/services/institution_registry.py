"""Institution registry (one row per IPEDS UNITID in the 2012-2025 HD directory) and name search."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

CONTROL = {1: "Public", 2: "Private not-for-profit", 3: "Private for-profit", -3: "Not available"}
LEVEL = {1: "Four or more years", 2: "At least 2 but less than 4 years", 3: "Less than 2 years", -3: "Not available"}
EXCL_FLAGS = [
    ("excl_name_pattern", "name matches the prior study's specialized-institution patterns (e.g. seminary, medical/art school)"),
    ("excl_branch_name", "branch-campus name"),
    ("excl_curated", "curated exclusion carried over from the prior study"),
    ("excl_graduate_only", "graduate-only institution (INSTCAT = 1)"),
    ("excl_finance_child", "finances reported with a parent institution (finance child record)"),
]


def build_registry(hd: pd.DataFrame, panel: pd.DataFrame, events: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    hd = hd.sort_values(["unitid", "hd_year"])
    last = hd.groupby("unitid").tail(1).set_index("unitid")
    names = hd.groupby("unitid").institution_name.apply(lambda s: list(dict.fromkeys(s.dropna().str.strip())))
    reg = pd.DataFrame(index=last.index)
    reg["institution_name"] = last.institution_name.str.strip()
    reg["alternative_names"] = [("; ".join(n for n in names[u] if n != reg.institution_name[u])) for u in reg.index]
    reg["state"] = last.state
    reg["control"] = last.institution_control.map(CONTROL).fillna("Unknown")
    reg["control_history"] = hd.groupby("unitid").apply(
        lambda g: "; ".join(f"{CONTROL.get(c, 'Unknown')} {int(y.min())}–{int(y.max())}"
                            for c, y in g.groupby("institution_control", sort=False).hd_year), include_groups=False)
    reg["control_changed"] = hd.groupby("unitid").institution_control.nunique() > 1
    reg["level"] = last.institution_level.map(LEVEL).fillna("Unknown")
    reg["first_directory_year"] = hd.groupby("unitid").hd_year.min()
    reg["last_directory_year"] = last.hd_year
    reg["in_2025_directory"] = reg.last_directory_year >= 2025
    reg["in_research_panel"] = reg.index.isin(panel.unitid.unique())

    pe = panel[panel.year <= 2024]
    reg["eligible_years"] = pe[pe.eligible].groupby("unitid").size().reindex(reg.index).fillna(0).astype(int)
    reg["ever_eligible"] = reg.eligible_years > 0
    reg["latest_eligible_year"] = pe[pe.eligible].groupby("unitid").year.max().reindex(reg.index)
    reg["latest_financial_year"] = pe[pe.has_f2.astype(bool)].groupby("unitid").year.max().reindex(reg.index)
    reg["latest_enrollment_year"] = pe[pe.has_ef.astype(bool)].groupby("unitid").year.max().reindex(reg.index)

    ev = events.set_index("unitid")
    reg["event_type"] = ev.event_type.reindex(reg.index)
    reg["event_date"] = pd.to_datetime(ev.effective_date.reindex(reg.index))
    reg["event_source_url"] = ev.source_url.reindex(reg.index)
    reg["event_verification"] = ev.verification_status.reindex(reg.index)
    pend = candidates[candidates.status.eq("announced_not_completed")].unitid
    reg["announced_event_pending"] = reg.index.isin(pend)

    # reason the institution is outside the validated research population (latest panel year if in panel)
    latest_panel = pe.sort_values("year").groupby("unitid").tail(1).set_index("unitid")
    reasons = []
    for u, r in reg.iterrows():
        if r.ever_eligible:
            reasons.append("")
            continue
        if not r.in_research_panel:
            parts = []
            if r.control != "Private not-for-profit":
                parts.append(f"control: {r.control}")
            if r.level != "Four or more years":
                parts.append(f"level: {r.level}")
            reasons.append("Outside the research population (" + "; ".join(parts or ["not a private not-for-profit four-year institution in the directory years used"]) + ")")
            continue
        lp = latest_panel.loc[u] if u in latest_panel.index else None
        parts = []
        if lp is not None:
            parts += [txt for col, txt in EXCL_FLAGS if bool(lp.get(col, False))]
            if not bool(lp.get("in_size_band", True)):
                m = lp.get("enroll_trailing_median")
                parts.append("trailing median fall enrollment outside 250–5,000" + (f" ({m:,.0f})" if pd.notna(m) else " (not reported)"))
        reasons.append("Never eligible in FY2012–FY2024: " + ("; ".join(parts) if parts else "no eligible year with the required data"))
    reg["exclusion_reason"] = reasons
    reg = reg.reset_index()
    reg["search_label"] = reg.institution_name + " — " + reg.state.fillna("??") + " · UNITID " + reg.unitid.astype(str)
    return reg


def search(reg: pd.DataFrame, query: str, limit: int = 50) -> pd.DataFrame:
    """Case-insensitive search over current and alternative names, state code and UNITID.
    Every token of the query must occur. Exact UNITID matches come first, then name-prefix matches."""
    q = str(query).strip().lower()
    if not q:
        return reg.iloc[0:0]
    if q.isdigit():
        hit = reg[reg.unitid.astype(str) == q]
        if len(hit):
            return hit
    toks = re.sub(r"[^a-z0-9 ]", " ", q).split()
    hay = (reg.institution_name.fillna("") + " " + reg.alternative_names.fillna("") + " " + reg.state.fillna("")).str.lower()
    hay = hay.str.replace(r"[^a-z0-9 ]", " ", regex=True)
    mask = np.ones(len(reg), bool)
    for t in toks:
        mask &= hay.str.contains(rf"\b{re.escape(t)}", regex=True).to_numpy()
    out = reg[mask].copy()
    out["_prefix"] = ~out.institution_name.str.lower().str.startswith(q)
    out["_elig"] = ~out.ever_eligible
    return out.sort_values(["_prefix", "_elig", "institution_name", "state"]).drop(columns=["_prefix", "_elig"]).head(limit)
