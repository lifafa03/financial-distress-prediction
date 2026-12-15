import pandas as pd
import streamlit as st

from components import ui
from services import data_access as da

st.subheader("Research Methodology and Scope")
ui.disclaimer()
R = da.research()
man = da.manifest()
s = pd.DataFrame(R["summary"]).set_index("model")
x = pd.DataFrame(R["summary_excl2025"]).set_index("model")
bc = pd.DataFrame(R["bootstrap"])
bx = pd.DataFrame(R["bootstrap_excl2025"])


def ci(t, model, metric="average_precision"):
    r = t[(t.model == model) & (t.metric == metric)].iloc[0]
    return f"{r.lo:.3f}–{r.hi:.3f}"


E1, E4 = "E1_HGB_baseline", "E4_Hazard_enhanced"
D = f"{E4} minus {E1}"
st.markdown(f"""
**Research question.** Can public IPEDS financial and enrollment data, observed with a publication lag, rank U.S. private
not-for-profit four-year colleges by their risk of closure or absorption by merger within two years, and does a
discrete-time hazard model with an enhanced set of 21 indicators outperform a reconstructed gradient-boosting benchmark?

**Population.** Private not-for-profit (CONTROL = 2), four-year (ICLEVEL = 1) institutions whose trailing median fall
enrollment is 250–5,000, excluding graduate-only institutions, finance child records, branch campuses and the prior study's
specialized-institution patterns. Eligibility is determined year by year (point-in-time).

**Outcome.** A verified closure or absorption by merger (combined; the model does not separate the two) within the two-year
window starting at the forecast origin. Verified events through the analysis date, 13 December 2026.

**Timing.** Predictors from fiscal year *t* (finance) and fall *t* (enrollment) are used from 1 January *t*+2, an approximate
publication-lag convention (D-28, D-37). Values are final IPEDS releases (a retrospective vintage), not the provisional
values available in real time.

**Model (E4).** Discrete-time logistic hazard on annual at-risk intervals, logit *h* = intercept + calendar-time trend + Σ β·z,
unpenalized maximum likelihood; 21 predictors winsorized at the training 1st/99th percentiles (ratio features),
median-imputed and standardized on the training data of each origin. Two-year probability = 1 − (1 − h₁)(1 − h₂).
Benchmark E1: HistGradientBoosting on the 10 baseline predictors with the prior study's hyper-parameters.
Rolling origins 2018–2025; each origin's model is trained only on outcomes observed before that origin.
""")

st.markdown("##### Dashboard coverage (exact counts)")
st.dataframe(da.coverage(), hide_index=True, width="stretch")

st.markdown(f"##### E1 versus E4 (primary run `{R['run_id']}`, frozen; values copied from the research artifacts)")
rows = []
for m, lab in ((E1, "E1 HGB, 10 baseline features"), (E4, "E4 hazard, 21 features")):
    r = s.loc[m]
    rows.append({"Model": lab, "Rows": int(r.n_rows), "Positive rows": int(r.n_pos), "Average precision": round(r.average_precision, 4),
                 "AP 95% CI (cluster bootstrap)": ci(bc, m), "ROC-AUC": round(r.roc_auc, 3), "Brier": round(r.brier, 5),
                 "Top-decile precision": round(r.precision_top10, 3),
                 "Event institutions caught (top decile, in window)": f"{int(r.inst_caught_top10)} of {int(r.n_event_inst)}",
                 "AP, complete follow-up 2018–2024": round(x.loc[m].average_precision, 4),
                 "AP CI, complete follow-up": ci(bx, m)})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
d1 = bc[(bc.model == D)].iloc[0]
d2 = bx[(bx.model == D)].iloc[0]
st.markdown(f"E4 − E1 difference in AP: pooled 2018–2025 interval {d1.lo:+.3f} to {d1.hi:+.3f}; complete follow-up 2018–2024 "
            f"interval {d2.lo:+.3f} to {d2.hi:+.3f}. The lower bounds are close to zero, and the independent review found the "
            "complete-follow-up lower bound sensitive to the bootstrap seed (it falls slightly below zero under one seed). "
            "The improvement is therefore positive on average but not precisely estimated. Origin 2025 is observed for 712 of 730 days.")

st.markdown("##### Exploratory feature-group ablation (E4 specification; not a confirmatory test)")
ab = pd.DataFrame(R["ablation"])
cols = [c for c in ["config", "n_features", "average_precision", "roc_auc", "brier", "inst_caught_top10"] if c in ab.columns]
st.dataframe(ab[cols].round(4), hide_index=True, width="stretch")
st.caption("Adding the three balance-sheet indicators to the baseline gives most of the full model's AP in this comparison. "
           "Ablation results describe model variants, not causal effects, and are distinct from the local explanations.")

st.markdown("##### False-positive screening burden (top decile, all origins)")
fp = pd.DataFrame(R["false_positive"])
st.dataframe(fp, hide_index=True, width="stretch")
st.caption("Most flagged institution-years do not experience an event within two years. A top-decile designation is a relative "
           "screening indicator, not a verified diagnosis of financial distress.")

st.markdown("##### Historical validation versus application forecasts")
fc = da.fit_checks()
st.markdown(f"""
- **Historical mode** shows the saved out-of-time E4 predictions of the research run, unchanged. For local explanations each
  origin's model was re-fitted with the frozen code in a separate workspace; all {int(fc.reproduces_saved.eq(True).sum())} historical
  origins reproduce the saved predictions (maximum absolute difference {fc.max_abs_diff_risk2.iloc[:-1].max():.1e}).
- **Application forecast** (origin 1 January 2026, window 2026–2027) is a new serving instance of the frozen E4 specification,
  trained on intervals ≤ 2025, scored with FY2024 finance and Fall 2024 enrollment (the latest IPEDS data). It has **not** been
  prospectively validated. Institutions with a verified event before the status date (13 Dec 2026) or absent from the 2025
  directory receive no active forecast. Part of the 2026 interval has already elapsed; events after the status date are unknown.
  No FY2025 or FY2026 data are used or imputed.
""")

st.markdown("##### Limitations")
st.markdown("""
- **Publication timing.** The 1 January *t*+2 origin approximates the first (provisional) release; earlier-year provisional dates
  were not all documented, and final values replace provisional ones about a year later.
- **Accounting comparability.** FASB ASU 2016-14 (effective FY2019 for most institutions) changed net-asset classes; the F2A04
  definition and crosswalk were checked and no aggregate break was found, but institution-level effects cannot be ruled out.
- **Missing data.** Missing predictors are median-imputed with training medians; imputed values are flagged throughout, and an
  imputed factor reflects missing data, not the institution's finances.
- **Outcome verification.** Events are verified from IPEDS and public sources; unrecorded closures or mergers cannot be ruled out,
  and announced-but-incomplete events are not counted.
- **Calibration.** Across all test origins the hazard models' mean predicted risk (0.017–0.020) is close to the observed rate
  (0.021), but event rates in recent years exceed those of earlier training years (calibration drift). Probabilities should be
  recalibrated before use as absolute risks and are best read relatively; a displayed probability near 0% is not proof of safety.
- **Scope.** No estimates are produced for public, for-profit, two-year, graduate-only, very small or large institutions.
- **Explanations** are model associations (β·z), not causes; unpenalized coefficients of correlated indicators can have
  counter-intuitive signs.
""")
st.caption(f"Data mart built {man['built']} from frozen research artifacts; source hashes in dashboard/artifacts/build_manifest.json.")
