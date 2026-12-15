"""Downloadable institution assessment (Markdown), generated deterministically from the data mart."""
from __future__ import annotations

import pandas as pd

from services.explainability import direction, interpretation, top_factors
from services.feature_meta import FEATURES

DISCLAIMER = ("This dashboard provides research-based estimates of closure or absorption-by-merger risk using "
              "historical public institutional data. Estimates are intended for preliminary screening and further "
              "investigation. They do not establish that an institution is financially distressed or will close.")


def pct(x, d=1):
    return "—" if pd.isna(x) else f"{100 * x:.{d}f}%"


def assessment_markdown(inst: pd.Series, fc: pd.Series | None, contrib: pd.DataFrame, built: str) -> str:
    L = [f"# Institution assessment: {inst.institution_name}", "",
         f"UNITID {inst.unitid} · {inst.state} · {inst.control} · {inst.level}", "",
         f"> {DISCLAIMER}", ""]
    if inst.alternative_names:
        L += [f"Other directory names: {inst.alternative_names}", ""]
    L += ["## Coverage", "",
          f"- Historically eligible for the research population: {'yes' if inst.ever_eligible else 'no'}",
          f"- Latest financial observation: {'FY%d' % inst.latest_financial_year if pd.notna(inst.latest_financial_year) else 'none in FY2012–FY2024'}",
          f"- Latest fall enrollment observation: {'Fall %d' % inst.latest_enrollment_year if pd.notna(inst.latest_enrollment_year) else 'none in 2012–2024'}",
          f"- Latest forecast status (origin 2026): {inst.latest_forecast_status}"]
    if inst.exclusion_reason:
        L.append(f"- Reason outside scope: {inst.exclusion_reason}")
    if pd.notna(inst.event_type):
        L.append(f"- Verified event: {inst.event_type.replace('_', ' ')} effective {pd.Timestamp(inst.event_date).date()} (source: {inst.event_source_url})")
    if fc is None:
        L += ["", "## Risk estimate", "", "No validated model estimate is available for this institution and origin. "
              "No score has been extrapolated."]
        return "\n".join(L) + "\n"
    hist = fc["mode"] == "historical"
    L += ["", "## Risk estimate", "",
          f"- Mode: {'historical out-of-time research prediction (saved, unchanged)' if hist else 'application forecast (serving instance of the frozen E4 specification)'}",
          f"- Model: {fc.model_version}",
          f"- Forecast origin: 1 January {fc.origin_year}; two-year window {fc.forecast_window}",
          f"- Predictor data: FY{fc.predictor_year} finance and Fall {fc.predictor_year} enrollment (assumed available by {pd.Timestamp(fc.data_availability_date).date()})",
          f"- Annual conditional event probability, {fc.origin_year}: {pct(fc.display_hazard_y1, 2)}",
          f"- Annual conditional event probability, {fc.origin_year + 1}: {pct(fc.hazard_y2, 2)}",
          f"- Cumulative two-year event probability (closure or absorption by merger): {pct(fc.display_risk2, 2)}",
          f"- Percentile within the {int(fc.cohort_size)} institutions scored at this origin: {fc.percentile:.1f}",
          f"- Annual top-decile screening flag: {'yes' if fc.top_decile else 'no'} (relative screening indicator, not a diagnosis)",
          f"- Predictor completeness: {int(fc.n_features_observed)} of 21 features observed"]
    if hist:
        oc = "event in window" if fc.observed_y2 == 1 else ("no event in window" if fc.observed_y2 == 0 else "unknown")
        L.append(f"- Known subsequent outcome for this window (not used by the forecast): {oc}"
                 + (" (window observed to 13 Dec 2026 only)" if fc.window2_truncated else ""))
    if not fc.explanation_available or contrib.empty:
        L += ["", "Local explanation unavailable."]
        return "\n".join(L) + "\n"
    L += ["", "## Model decomposition (annual log-odds)", "",
          f"- Intercept: {fc.intercept:+.3f}",
          f"- Calendar-time effect: {fc.time_effect_y1:+.3f} ({fc.origin_year}), {fc.time_effect_y2:+.3f} ({fc.origin_year + 1})",
          f"- Sum of feature contributions: {fc.feature_sum:+.3f}",
          f"- Linear predictor: {fc.eta_y1:+.3f} ({fc.origin_year}), {fc.eta_y2:+.3f} ({fc.origin_year + 1})", ""]
    adv, fav = top_factors(contrib)
    for title, part in (("Factors raising estimated risk (adverse)", adv), ("Factors lowering estimated risk (favorable)", fav)):
        L += [f"### {title}", ""]
        if part.empty:
            L.append("None above the display threshold.")
        for _, r in part.iterrows():
            m = FEATURES[r.feature]
            L.append(f"- **{m['label']}** ({r.contribution:+.3f} log-odds): " + interpretation(
                m, r.raw_value, r.peer_median, r.train_reference, r.contribution, bool(r.imputed), bool(r.winsorized), m["fmt"]))
        L.append("")
    L += ["## All 21 model features", "", "| Feature | Value | Cohort median | Training reference | Contribution | Direction | Imputed | Winsorized |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in contrib.iterrows():
        m = FEATURES[r.feature]
        L.append(f"| {m['label']} | {m['fmt'](r.raw_value)} | {m['fmt'](r.peer_median)} | {m['fmt'](r.train_reference)} | "
                 f"{r.contribution:+.3f} | {direction(r.contribution)} | {'yes' if r.imputed else 'no'} | {'yes' if r.winsorized else 'no'} |")
    L += ["", "Contributions are in annual log-odds relative to the training mean of each feature; they are not "
          "probability percentage points and are model associations, not causal effects.", "",
          f"Generated from dashboard data mart built {built}."]
    return "\n".join(L) + "\n"
