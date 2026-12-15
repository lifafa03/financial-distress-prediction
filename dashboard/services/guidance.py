"""Plain-language indicator explanations and investigation prompts.

Deterministic, rule-based text built from the actual feature values, the same-origin cohort and the existing
model contributions. Prompts are areas for further investigation, never recommendations or causal claims.

Prompt rule (documented on the page): an indicator generates a prompt when it has a defined financially
weaker direction (GUIDE["weak"]), its value lies on that weaker side of the same-origin cohort median, AND
  (a) the fitted model's contribution raises the estimated risk (beta*z >= 0.05 log-odds), or
  (b) the value is in the weakest quarter of the same-origin cohort.
Imputed (missing) values never generate a prompt; they generate a data-gap note instead.
"""
from __future__ import annotations

import pandas as pd

from services.explainability import NEUTRAL_LOGODDS, direction
from services.feature_meta import FEATURES, ORDER


def cohort_percentile(value, cohort_values: pd.Series) -> float:
    v = cohort_values.dropna()
    if pd.isna(value) or v.empty:
        return float("nan")
    return float((v <= value).mean() * 100)


def indicator_rows(contrib: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """contrib: the institution's 21 rows; cohort: all contribution rows of the same mode and origin."""
    out = []
    for f in ORDER:
        r = contrib[contrib.feature == f].iloc[0]
        m = FEATURES[f]
        cv = cohort[cohort.feature == f].raw_value
        pct = cohort_percentile(r.raw_value, cv)
        weak = m.get("weak")
        side = None
        if weak and pd.notna(r.raw_value) and pd.notna(r.peer_median) and r.raw_value != r.peer_median:
            side = "weaker" if (r.raw_value < r.peer_median) == (weak == "low") else "stronger"
        weakest_quarter = bool(weak and pd.notna(pct) and ((pct <= 25) if weak == "low" else (pct > 75)))
        d = direction(r.contribution)
        out.append(dict(
            feature=f, label=m["label"], unit=m["unit"], value=m["fmt"](r.raw_value), peer_median=m["fmt"](r.peer_median),
            cohort_percentile=pct, imputed=bool(r.imputed), winsorized=bool(r.winsorized), contribution=r.contribution,
            model_effect={"adverse": "raises estimated risk", "favorable": "lowers estimated risk",
                          "negligible": "little effect on the estimate"}[d],
            relative_to_peers=("not reported" if r.imputed else
                               ("no financially weaker direction (program mix)" if not weak else
                                {"weaker": "financially weaker than the cohort median",
                                 "stronger": "financially stronger than the cohort median"}.get(side, "at the cohort median"))),
            weaker_side=side == "weaker", weakest_quarter=weakest_quarter,
            what=m["what"], why=m["why"], limits=m["limits"], prompt=m["prompt"]))
    return pd.DataFrame(out)


def investigation_prompts(rows: pd.DataFrame) -> pd.DataFrame:
    p = rows[(rows.prompt != "") & ~rows.imputed & rows.weaker_side &
             ((rows.contribution >= NEUTRAL_LOGODDS) | rows.weakest_quarter)].copy()
    p["basis"] = [("model contribution raises risk; " if c >= NEUTRAL_LOGODDS else "") +
                  ("weakest quarter of the cohort" if w else "weaker than the cohort median")
                  for c, w in zip(p.contribution, p.weakest_quarter)]
    return p.sort_values("contribution", ascending=False)[["feature", "label", "value", "peer_median", "basis", "prompt"]]


def data_gaps(rows: pd.DataFrame) -> list[str]:
    return [f"{r.label} was not reported for this year; the model used the training median, so treat this factor "
            f"as a data gap rather than a finding." for r in rows[rows.imputed].itertuples()]
