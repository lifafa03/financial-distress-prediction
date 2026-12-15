# Application Extension: College Financial Distress Monitor

*An explainable early-warning dashboard built on the frozen research model*

Rohan Reddy Solipuram · Worcester Polytechnic Institute, M.S. Financial Technology · Independent Study 2026 ·
Supervised by Professor Kwamie Dunbar

This document describes an application extension. It is not a new experiment. The research model (E4), its 21
predictors, its preprocessing, its saved predictions and its evaluation results are unchanged. All dashboard code and
outputs are in the project's `dashboard/` folder.

## 1. Objective

Professor Dunbar asked to explore "an interactive dashboard that allows me to view closure risk for any university by
name", reporting "relevant data/factors/variables that contribute positively/adversely", and to define "the number of
schools that you will be able to report accurately on".

The College Financial Distress Monitor answers each part:
- **Search by name:** any institution in the IPEDS directory can be found.
- **Risk:** the research model's two-year probability of closure or absorption by merger, for institutions inside the
  validated population.
- **Factors:** an exact decomposition of each score into adverse and favorable factors.
- **Scope:** exact counts of the institutions the dashboard can report on.

## 2. Scope and exact coverage

| Measure | Count |
|---|---:|
| Searchable institutions (all UNITIDs in the IPEDS HD directory, 2012–2025) | 9,447 |
| Historically eligible institutions (FY2012–FY2024) | 990 |
| Eligible institution-years | 10,972 |
| Institutions with saved historical out-of-time estimates (origins 2018–2025) | 913 (6,583 estimates) |
| Institutions in the origin-2026 eligible cohort (FY2024 predictors) | 800 |
| Institutions scored in the 2026 application forecast | 792 |
| Excluded from the 2026 forecast: verified event during 2026 / absent from the 2025 directory | 6 / 2 |
| Eligible institutions not scored in 2026: event before 2026 / not eligible in FY2024 | 101 / 89 |
| Searchable institutions outside the validated population | 8,457 |

**The dashboard reports validated estimates for 792 institutions (2026) and 913 institutions (historical, 2018–2025),
not for "every university".**

The validated population is U.S. private not-for-profit four-year institutions with a trailing median fall enrollment of
250–5,000, after the research exclusions: graduate-only institutions, finance child records, branch campuses and
specialized-institution name patterns.

For the other 8,457 searchable institutions the dashboard shows directory information and the reason no estimate
exists. These include public, for-profit, two-year and large universities. No score is extrapolated to them.
`dashboard/COVERAGE_REPORT.md` explains every count.

## 3. System architecture

The application uses Streamlit, Plotly, pandas and NumPy, and runs locally with its own virtual environment.

```
frozen research artifacts (read-only)            dashboard/build_data_mart.py              dashboard/app.py (Streamlit)
  risk_rows_lag1, saved E4 OOT predictions  -->  registry, origin-specific refits,   -->   5 pages, cached read-only
  institution-year panel, verified events        exact decomposition, coverage,            access to dashboard/artifacts/
  IPEDS directory (hd), metric tables            hash checks -> dashboard/artifacts/       (no model fitting at run time)
```

- **Precomputed data mart.** The application never fits a model or recomputes research results at run time. It holds
  these tables:
  - registry: 9,447 rows;
  - predictions: 7,375 rows;
  - feature contributions: 154,875 rows;
  - origin-specific model parameters;
  - financial histories;
  - coverage;
  - research metrics, copied from the frozen run `lag1_20261214_000632`.
- **Integrity.** The data mart build checks the SHA-256 hashes of its source files before and after reading them. A
  baseline of 1,013 research-file hashes was taken before any dashboard work began, and test 13 confirms that none of
  those files has changed.

## 4. Institution search

- The search matches every query token against current and former directory names, the state code and the UNITID.
  Names come from all HD years, 2012–2025; 1,997 institutions have alternative names.
- 482 directory entries share a name with another institution. Each result is labeled
  "name — state · UNITID", and selection is by UNITID.
- The registry also records the institution's control history. Five historically eligible institutions later changed
  control in the directory: four are now coded public, and one is shown as not available. Model estimates are shown
  only for years in which the institution was an eligible private not-for-profit.

## 5. Risk scoring methodology

**Historical mode.** The dashboard displays the saved out-of-time E4 predictions of the primary research run. The values
are unchanged, and test 4 checks them for exact equality. For each test origin *O*, 2018–2025, the model was trained
only on annual intervals observed before *O*.

**Application forecast mode** (origin 1 January 2026, window 1 January 2026 – 31 December 2027):
- **Model.** No fitted model had been saved, so a serving instance of the frozen E4 specification was fitted with the
  research code. It was trained on intervals ≤ 2025: 9,992 intervals and 88 events. There was no tuning, no feature
  change and no preprocessing change.
- **Predictors.** FY2024 finance and Fall 2024 enrollment, the latest IPEDS data, first released 6 January 2026. They
  are up to two years old at the time they are used. No FY2025 or FY2026 values are used or imputed.
- **Exclusions.** Institutions are excluded if they:
  - had a verified closure or absorption before the forecast origin (101);
  - had a verified event between the origin and the status date, 13 December 2026 (6);
  - are absent from the 2025 directory (2);
  - are no longer private not-for-profit (0).
- **Interpretation.** The forecast keeps the model's annual calendar-year structure. It is not a rolling 24-month
  forecast from today, and part of its window has already elapsed. It has **not** been prospectively validated.

**Relative position.** Two measures place a score within its own cohort:
- **Percentile:** the share of institutions scored at the same origin, in the same mode, whose two-year probability is
  at or below the institution's own.
- **Top-decile flag:** the research convention, `rank(method="first") ≤ ⌈0.10·n⌉` within each origin. It reproduces the
  research result that 56 of 75 event institutions were flagged within their two-year window (test 9).

No absolute low, medium or high probability thresholds are used.

## 6. Explainability methodology

For institution *i*, origin *O* and interval *j* ∈ {*O*, *O*+1}:

  η_ij = β₀ + γ·(j − 2020)/5 + Σₖ βₖ z_ik,  h_ij = logistic(η_ij),  P₂ = 1 − (1 − h_iO)(1 − h_i,O+1)

Here z_ik is the feature after the training-fitted 1st/99th-percentile capping, training-median imputation and
standardization by the training mean and standard deviation. The local contribution of feature *k* is βₖ·z_ik, in annual
log-odds relative to the training reference (z = 0, the training mean).

**Origin-specific models.** Explanations use the model that produced the score, not the full-sample interpretation fit.
- **Historical origins:** each of the 8 rolling-origin models was re-fitted with the frozen research code in the
  dashboard workspace. The prediction from the extracted parameters equals the saved prediction at every origin, with a
  maximum absolute difference of 1.1×10⁻¹⁵. Explanations would have been marked unavailable for any origin that failed
  this check.
- **Origin 2026:** the extracted parameters reproduce the fitted model to 5.6×10⁻¹⁶.

**Checks.** For every estimate:
- the intercept, the time effect and the 21 contributions sum to the linear predictor (error < 10⁻¹²);
- the linear predictors reproduce the annual hazards;
- the hazards reproduce the two-year probability (tests 5–7).

**Display.**
- The chart is a diverging bar chart: adverse (red ▲) raises the log-odds, favorable (green ▼) lowers it, and grey marks
  |β·z| < 0.05. The colors passed a colorblind-separation check, and direction and symbols give a second encoding.
- Up to five adverse and five favorable factors are listed. Each shows the value with its unit and observation year,
  the cohort median, the training reference, the signed contribution, and the imputation and capping flags.
- Each factor carries a deterministic interpretation generated from these values; no language model is involved.

**Reference-replacement sensitivity.** For each feature, the dashboard reports the change in the two-year probability,
in percentage points, when that feature alone is set to its training reference. These are model sensitivities, not
causal effects.

**Caveat.** Contributions of correlated indicators in an unpenalized model can run against intuition. In the example
below, a long enrollment-decline streak lowers the estimate. The dashboard says this beside the chart. The full-sample
coefficients and the feature-group ablation appear separately and are labeled as not used for local explanations.

## 7. Example assessment (verified data)

**Institution:** Birmingham-Southern College (UNITID 100937, AL). Verified closure effective 31 July 2024.

**Forecast:** historical origin 1 January 2024, using FY2022 data, which was saved before the closure.
- Annual probability 8.46% (2024) and 8.58% (2025); two-year probability **16.32%**.
- Percentile 97.8 among 815 institutions; **top decile**.
- 21 of 21 features observed.
- At the five earlier origins, 2018–2023, its estimate stayed between about 0% and 2%.

**Decomposition** (annual log-odds): intercept −6.769, time effect +0.061, features +4.327.

**Strongest adverse factors:**
- total operating margin −126.9%, against a cohort median of −6.4% (+1.60, capped);
- three-year cumulative core result −75.5% of expenses (+1.08);
- unrestricted net assets 0.14× expenses, against a median of 1.15× (+0.85);
- core operating margin −123.6% (+0.69);
- endowment 0.72× expenses (+0.63).

**Strongest favorable factors:**
- revenue–expense growth gap (−0.85);
- enrollment-decline streak of 7 years (−0.30);
- core-margin volatility (−0.24).

The forecast flagged the institution about seven months before its closure. This is one retrospective case. It
illustrates the explanation method; it does not validate the model.

## 8. Validation results

Both test suites were run on 14 December 2026.

| Suite | Result |
|---|---|
| Research tests (`tests/`, unchanged) | **39 passed** |
| Dashboard tests (`dashboard/tests/`) | **19 passed** (15 requirements; the page-load test runs once for each of the 5 pages) |

The dashboard tests check:
1. search by name and UNITID;
2. disambiguation of duplicate names;
3. no score for unsupported institutions;
4. historical scores equal to the saved predictions;
5. hazards reconstructing the two-year probability;
6. contributions reconstructing the linear predictor;
7. origin-specific coefficients, confirmed by an independent re-fit;
8. same-origin percentiles;
9. the top-decile convention, including 56 of 75;
10. no active forecast for closed institutions;
11. imputation and capping flags;
12. coverage counts against the artifacts;
13. research files unchanged against the 1,013-file hash baseline;
14. all five pages loading;
15. the downloaded assessment matching the displayed institution.

## 9. Practical value

- **Administrators and boards:** a transparent view of which reported indicators place their institution high or low
  relative to peers, with the history behind them.
- **Regulators and accreditors:** a reproducible, documented first-stage screen for prioritizing human review. It shows
  the screening burden: in the research, most top-decile institution-years had no event within two years.
- **Researchers:** exact, auditable decompositions tied to saved predictions and parameters; exact coverage counts; and a
  template for operationalizing a validated academic model without altering it.

## 10. Ethical and methodological limitations

- **Screening, not diagnosis.** A top-decile flag is relative and has a high false-positive rate. The dashboard does not
  publish a ranked list of named institutions, and it suppresses state medians for states with fewer than five scored
  institutions. It shows the required disclaimer on every page.
- **Stale data and no prospective validation.** The 2026 forecast uses FY2024 data. Historical performance comes from
  retrospective final-release data under an approximate publication-lag convention.
- **Calibration drift.** Recent event rates exceed earlier training years, so probabilities are best read relatively.
- **Missing data.** Imputed features are flagged; an imputed factor reflects missing data, not finances.
- **Outcome definition.** Closure and absorption by merger are combined; unrecorded events cannot be ruled out; announced
  events are shown but not modeled. Changes of control, such as an institution joining a public system, are not
  research events. The dashboard displays them and excludes such institutions from forecasts outside the validated
  population.
- **Explanations** are model associations, not causes.
- **Accounting comparability.** ASU 2016-14 limitations apply as in the research.

## 11. Screenshots of the running application

All screenshots were captured from the running Streamlit app with a headless browser (`dashboard/tools/screenshots.py`).

| Page | File |
|---|---|
| Institutional Risk Explorer (Birmingham-Southern College, origin 2024) | ![](../dashboard/screenshots/01_risk_explorer.png) |
| Financial Intelligence | ![](../dashboard/screenshots/02_financial_intelligence.png) |
| Explainable Risk Analysis | ![](../dashboard/screenshots/03_explainable_risk.png) |
| Sector Overview (origin 2026) | ![](../dashboard/screenshots/04_sector_overview.png) |
| Research Methodology and Scope | ![](../dashboard/screenshots/05_methodology.png) |
| Out-of-scope example (a public university) | ![](../dashboard/screenshots/06_out_of_scope_example.png) |

## 12. Future enhancements

- Prospective validation as FY2025 IPEDS data and 2027 outcomes become available.
- Recalibration to current base rates.
- Use of provisional-release data for real-time vintages.
- An optional penalized variant (E4b) shown side by side.
- Hosted deployment with access control.

---

## Practical Application: Interactive Institutional Risk Monitoring Dashboard

*(Standalone subsection for appending to the academic submission.)*

To make the research usable, the validated discrete-time hazard model (E4) was turned into a local interactive dashboard,
the College Financial Distress Monitor, without changing the model, its predictors or its results.

**Search and scope.** Users can search any of the 9,447 institutions in the IPEDS directory by name, former name, state
or UNITID. Validated estimates are reported only inside the research population: 913 institutions have historical
out-of-time estimates for 2018–2025 (6,583 estimates), and 792 are scored in an application forecast from 1 January 2026
using FY2024 data. For the other institutions, the dashboard explains why no estimate exists.

**Historical estimates and the 2026 forecast.** Historical views display the saved research predictions unchanged. The
2026 forecast comes from a separately fitted serving instance of the same specification, trained only on outcomes
observed before 2026. Institutions that had closed or merged by the status date are excluded. The forecast is labeled as
stale by up to two years and not prospectively validated.

**Explanations.** Each score is decomposed exactly: an intercept, a calendar-time effect and 21 feature contributions
βₖzₖ, computed with the coefficients and training-fitted preprocessing of the origin-specific model that produced it.
- For every historical origin, the re-fitted model was verified to reproduce the saved predictions (maximum difference
  1.1×10⁻¹⁵).
- The decomposition reconstructs the annual hazards and the two-year probability.
- Adverse and favorable factors are shown with the raw value, the unit, the cohort median, the training reference and
  the imputation and capping flags.

**Relative screening.** Risk is communicated relatively, through the same-origin percentile and the research's annual
top-decile convention, under the disclaimer that estimates support preliminary screening and do not establish distress.

**Testing.** Nineteen dashboard tests pass, alongside the unchanged 39 research tests. They confirm, among other things,
that displayed scores equal the saved predictions, that the decompositions are exact, that the coverage counts are
correct and that no research file was modified.

The application shows how an academic early-warning model can become a transparent, auditable screening tool for
administrators, accreditors, regulators and researchers, while keeping its limitations explicit.
