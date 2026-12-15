import pandas as pd
import streamlit as st

from components import charts, ui
from services import data_access as da
from services.explainability import direction, interpretation, top_factors
from services.feature_meta import FEATURES

st.subheader("Explainable Risk Analysis")
ui.disclaimer()
inst, fc, contrib = ui.current()
if inst is None:
    st.info("Search for an institution in the sidebar.")
    st.stop()
ui.institution_banner(inst)
if fc is None:
    ui.out_of_scope(inst)
    st.stop()
if not fc.explanation_available or contrib.empty:
    st.warning("Local explanation unavailable: the origin-specific model could not be verified against the saved prediction.")
    st.stop()

st.caption(f"**Local, institution-specific explanation** for origin {fc.origin_year} ({'historical' if fc['mode'] == 'historical' else 'application'} "
           f"model: {fc.model_version}). It uses the exact coefficients and training-fitted preprocessing of the model that produced "
           f"this score{' (re-fitted and verified to reproduce the saved prediction to < 1e-10)' if fc['mode'] == 'historical' else ''}.")

c = st.columns(4)
ui.card(c[0], "Intercept", f"{fc.intercept:+.3f}", "annual log-odds at the training reference")
ui.card(c[1], "Calendar-time effect", f"{fc.time_effect_y1:+.3f} / {fc.time_effect_y2:+.3f}", f"{fc.origin_year} / {fc.origin_year + 1}")
ui.card(c[2], "Sum of feature contributions", f"{fc.feature_sum:+.3f}", "Σ β·z over 21 features")
ui.card(c[3], "Annual probability", f"{ui.fmt_pct(fc.hazard_y1, 2)} / {ui.fmt_pct(fc.hazard_y2, 2)}",
        f"two-year: {ui.fmt_pct(fc.risk2, 2)}")
st.plotly_chart(charts.contribution_chart(contrib, "Local feature contributions (annual log-odds relative to the training reference)"), width="stretch")
st.caption("Red ▲: raises estimated annual event log-odds; green ▼: lowers it; gray: negligible (|β·z| < 0.05). "
           "Reference (z = 0) is the training mean of each feature after capping and median imputation. "
           "Some contributions can run against financial intuition (for example, a long enrollment-decline streak lowering the "
           "estimate) because correlated indicators share information in the unpenalized model; read the factors jointly, "
           "as model associations rather than causes.")

adv, fav = top_factors(contrib)
for title, part in (("Top adverse factors", adv), ("Top favorable factors", fav)):
    st.markdown(f"##### {title}")
    if part.empty:
        st.caption("None above the display threshold.")
    for _, r in part.iterrows():
        m = FEATURES[r.feature]
        st.markdown(f"**{m['label']}** · {r.contribution:+.3f} log-odds · FY{fc.predictor_year}  \n"
                    + interpretation(m, r.raw_value, r.peer_median, r.train_reference, r.contribution, bool(r.imputed), bool(r.winsorized), m["fmt"]))

st.markdown("##### Full factor table")
tab = pd.DataFrame([{
    "Feature": FEATURES[r.feature]["label"], "Unit": FEATURES[r.feature]["unit"], "Value": FEATURES[r.feature]["fmt"](r.raw_value),
    "Observation year": f"FY{fc.predictor_year}", "Cohort median": FEATURES[r.feature]["fmt"](r.peer_median),
    "Training reference": FEATURES[r.feature]["fmt"](r.train_reference), "z": round(r.z, 2), "β": round(r.beta, 3),
    "Contribution (log-odds)": round(r.contribution, 3), "Direction": direction(r.contribution),
    "Reference-replacement sensitivity (pp of 2-yr prob.)": round(r.sensitivity_pp, 2),
    "Imputed": "yes" if r.imputed else "", "Capped": "yes" if r.winsorized else ""} for _, r in contrib.iterrows()])
st.dataframe(tab, hide_index=True, width="stretch")
st.caption("Reference-replacement sensitivity: the change in the two-year probability (percentage points, original minus replaced) when one "
           "feature alone is set to its training reference and all other inputs are held fixed. These are model sensitivities, not causal "
           "effects; financial ratios are correlated, so changing one in isolation may not describe a feasible institutional scenario.")

with st.expander("Mathematical explanation"):
    st.latex(r"\eta_{ij} = \beta_0 + \gamma\,\frac{j-2020}{5} + \sum_{k=1}^{21}\beta_k z_{ik},\qquad "
             r"h_{ij} = \frac{1}{1+e^{-\eta_{ij}}}")
    st.latex(r"z_{ik} = \frac{\tilde x_{ik} - \mu_k}{s_k},\quad \tilde x_{ik} = \text{median-imputed}\big(\text{clip}(x_{ik}, q^{(1)}_k, q^{(99)}_k)\big)")
    st.latex(r"P(\text{event in } [O, O+1]) = 1 - (1-h_{i,O})(1-h_{i,O+1})")
    st.markdown(f"Here: η = {fc.intercept:+.3f} + {fc.time_effect_y1:+.3f} + {fc.feature_sum:+.3f} = {fc.eta_y1:+.3f} for {fc.origin_year} "
                f"and {fc.eta_y2:+.3f} for {fc.origin_year + 1}; two-year probability {fc.risk2:.4%}. "
                "Quantiles, medians, means and standard deviations (μ, s) were fitted on the training intervals of this origin only; "
                "the logistic hazard is unpenalized maximum likelihood (E4). Covariates are held fixed across the two years.")

with st.expander("Global model coefficients and feature-group ablation (not used for this explanation)"):
    st.markdown("The table below is the research report's **full-sample** E4 fit with cluster-robust standard errors. It describes "
                "average associations and is **not** the model behind any specific forecast; local explanations above use the "
                "origin-specific model. The feature-group ablation is an exploratory comparison of model variants (Methodology page).")
    g = pd.DataFrame(da.research()["global_coefficients"]).rename(columns={"Unnamed: 0": "term"})
    st.dataframe(g[["term", "coef", "se_cluster", "p_value", "odds_ratio", "unit"]].round(4), hide_index=True, width="stretch")
