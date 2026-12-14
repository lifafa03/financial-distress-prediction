# Predicting Financial Distress in Private Nonprofit Colleges: A Replication with Non-Overlapping Training Windows and a Discrete-Time Hazard Extension

Rohan Reddy Solipuram, M.S. Financial Technology, Worcester Polytechnic Institute
Independent study supervised by Prof. Kwamie Dunbar. December 2026. Analysis date: 13 December 2026.

Revised after a pre-submission audit (`reports/final_audit_report.md`) and a final methodological
verification (`reports/final_methodological_verification.md`). Neither changed a reported metric.
They corrected the censoring rule, definitions, wording and citations, and added sensitivity analyses.

---

## 1. Abstract

**Aim.** This study replicates and extends an early-warning system for closure or absorption by
merger among U.S. private nonprofit four-year colleges (Nischal, 2026).

**Data.**
- IPEDS finance FY2012–FY2024, fall enrollment, completions and directory files.
- A point-in-time eligible population (250–5,000 students; about 820–870 institutions per year).
- 237 verified events, extended with public sources to 13 December 2026, the analysis and
  censoring date.

**Design.** Two models, both evaluated in a rolling-origin test. Each test origin is set by an
approximate publication-lag convention (1 January two years after the fiscal year, close to NCES's
documented first, provisional release of the Spring-collection data), and training uses only
outcome windows that close before the origin. Because the covariate values are mostly later final
releases, the design is a publication-lag-adjusted retrospective evaluation, not an exact real-time
simulation.
- A gradient-boosted classifier with the prior study's ten features (E1).
- A discrete-time logistic hazard model with 21 features (E4).

**Results.** Follow-up ends on 13 December 2026, so two cohorts are reported with equal prominence:
origins 2018–2024 have the complete two-year (730-day) outcome window; origin 2025 is observed for
712 of 730 days, and a 0 there means no event in those 712 days, not a fully observed two-year
negative outcome.

| Measure | E4 | E1 | E4 − E1 (paired 95% CI) |
|---|---|---|---|
| AP, complete follow-up, origins 2018–2024 (5,784 rows; 121 positives; 69 event institutions) | **0.197** (0.128–0.293) | **0.121** (0.071–0.205) | **+0.076** (0.001 to 0.163) |
| AP, pooled with the truncated 2025 cohort (6,583 rows; 135 positives; 75 event institutions; primary specification) | **0.177** (0.116–0.269) | **0.110** (0.070–0.174) | **+0.067** (0.008 to 0.140) |

The remaining pooled results (base rate 0.021):

| Measure | E4 | E1 |
|---|---|---|
| Event institutions in a yearly top-10% list at an origin whose two-year window contains the event (A) | 56 / 75 | 40 / 75 |
| Event institutions in a top-10% list at any earlier origin (B) | 60 / 75 | 47 / 75 |

- Adding the eleven enhanced features improves ranking. Replacing the classifier with a hazard model
  on the same features produces no statistically distinguishable change.
- An exploratory feature-group ablation (not used to select features) finds the gain concentrated
  in the balance-sheet group (leverage together with reserves relative to expenses): +0.050 AP over
  the baseline (0.021–0.088), statistically indistinguishable from all 21 features. It does not
  separate reserves from leverage, and the 13-feature configuration is not adopted.
- In both cohorts the lower bound of the E4 − E1 interval is close to zero.

**Ablation.**
- The prior study's rolling design trains on rows whose two-year outcome windows overlap the test
  window.
- Re-running the replicated model with that training cutoff on identical test rows raises AP by
  +0.071 (0.041–0.105) under the prior study's timing.
- Its mean per-origin AP (0.241) is then close to the prior study's reported 0.2385.

**Conclusion.** Even the best model's top-decile list is mostly false alarms (precision 0.12). It is
a screening aid for further review, not a forecast that any institution will fail.

## 2. Introduction

- Closures and absorptions of small private colleges displace students, strand staff and creditors,
  and affect local economies.
- Regulators, accreditors, lenders and the institutions themselves would benefit from early
  identification of vulnerable institutions.
- Public data are limited: IPEDS financial statements are annual, released with a lag of more than
  a year, and do not include cash or short-term liquidity.
- This study asks how much early-warning value can be extracted from those public data under an
  evaluation that respects publication timing, and whether a survival-analysis framing helps.

## 3. Research motivation

The prior study (Nischal, 2026) built an interpretable gradient-boosted classifier on IPEDS data and
reported encouraging out-of-time results. This extension has three motivations.

1. **Timing.** The prior design scores data for fiscal year *t* from 1 January *t*+1. The NCES IPEDS
   Data Release Schedule documents Spring-collection (finance, fall enrollment) releases about a year
   or more later: for FY2024 the provisional release was 6 January 2026, and final releases for
   FY2018–FY2023 fell between November *t*+2 and February *t*+3. So part of the prior study's outcome
   window precedes the data's release.
2. **Evaluation.** In the prior rolling-origin design, the two-year outcome windows of the latest
   training rows overlap the test window. Measuring how much this affects the reported scores is
   part of this study.
3. **Features and method.**
   - The ten prior predictors omit leverage, reserves relative to spending, tuition discounting and
     multi-year trends.
   - A discrete-time hazard model handles delayed entry, right-censoring and time-varying baseline
     risk.
   - It yields annual conditional probabilities that combine into multi-year risks.

## 4. Literature review

**Corporate failure prediction.**
- Discriminant analysis (Altman, 1968) and logistic models (Ohlson, 1980) established that
  accounting ratios carry information about bankruptcy risk.
- The hazard model follows the person-period formulation of discrete-time survival analysis (Singer &
  Willett, 2003).

**Gradient boosting and interpretation.**
- Gradient boosting (Friedman, 2001) is a strong benchmark for tabular data. The implementation used
  is scikit-learn (Pedregosa et al., 2011).
- SHAP values (Lundberg & Lee, 2017) give additive attributions for tree models.

**Imbalanced evaluation.** For rare outcomes, the precision–recall plot is more informative than the
ROC plot (Saito & Rehmsmeier, 2015).

**College closures and financial stress.**
- Kelchen (2020) examined the feasibility of predicting college closures empirically.
- Kelchen (2025) studied the relationship between institutional financial stress and student
  enrollment.
- Kelchen, Ritter and Webber (2024; also Federal Reserve FEDS 2025-003) built a national dataset of
  closures. They report that machine-learning models outperform linear models and federal
  accountability metrics, and that missing data among closing colleges impede identification.

Each reference was checked against its original publication (§16). The prior study cited "Kelchen and
Evans (2024)"; no publication matching that citation could be located, and the work with that title
is the single-authored Kelchen (2025).

## 5. Previous research

Nischal (2026), *Predicting Closure and Merger Risk in U.S. Private Nonprofit Colleges: An
Interpretable Early-Warning System*. The figures below come from the paper and its frozen results file
(`table1.json`, 7 August 2026).

| Element | Prior study |
|---|---|
| Population | 940 institutions; 10,762 institution-years; enrollment 250–5,000 (whole-period median) |
| Events | 80 institutions (66 closures, 14 mergers); 148 positive rows; base rate 1.375% |
| Model | HistGradientBoostingClassifier (depth 3, 200 iterations, learning rate 0.05, L2 1.0), 10 features |
| Grouped CV AP | 0.171 (SD 0.0905) |
| Rolling-origin AP | Mean 0.2385 over test years 2019–2023 |
| Top-10% institution capture | 55 of 80 (pooled grouped-CV predictions) |

Limitations the prior study itself listed:
- incomplete recent merger records;
- missing finance data;
- some failed institutions were never flagged;
- limited predictors.

## 6. Research question

> Can enhanced financial indicators, additional regulatory information and discrete-time survival
> analysis improve the early identification of closure and merger risk among private nonprofit
> colleges compared with an existing gradient-boosted classification approach?

| Sub-question | Experiment |
|---|---|
| (a) Do additional financial indicators help? | E2 vs E1, E4 vs E3 |
| (b) Does a discrete-time hazard model help? | E3 vs E1, E4 vs E2 |
| (c) Do regulatory indicators add value? | E5: **not run; future research** (§14) |
| (d) How early are institutions flagged? | Lead time |
| (e) Does extending events through 2026 matter? | Event coverage; sensitivity analysis excluding 2025 |

## 7. Data sources and coverage

Details: `reports/data_audit.md` and `reports/data_sources.md`.

**IPEDS complete data files from NCES:**
- HD, IC, FLAGS, C_A and EFFY: 2012–2025.
- F2 (FASB finance): FY2012–FY2024.
- EF_A: 2012–2024.
- DRVEF12: 2021–2025.

**Release status.**
- FY2024 finance and fall-2024 enrollment are provisional (January 2026 release).
- **FY2025 and FY2026 finance data are absent.** FY2025 finance and fall-2025 enrollment belong to the
  2025-26 Spring collection, for which the NCES Data Release Schedule listed no release when checked
  (14 December 2026); no FY2025 finance file was available when the data were acquired. FY2026 has not
  been collected. Nothing was imputed.
- Under the one-year lag, the last evaluated origin (2025) uses FY2023 covariates, so the evaluated
  cohorts are unaffected.
- Of 433 IPEDS files inventoried (250 distinct by SHA-256), every ZIP passed an integrity test except
  one partial browser download, which a complete copy supersedes.

**Event sources:**
- IPEDS HD closure and merger fields;
- the prior study's documented adjudications;
- 17 events verified against public sources;
- public sources located during the audit for 11 adjudicated events from 2018 onward
  (`results/audit/event_source_supplement.csv`).

## 8. Data preparation

Details: `reports/panel_construction.md`.

- **Variable mapping.** Variables were mapped by code. Their titles were verified against every
  year's data dictionary (651 of 667 code-years; the remaining 16 are expected absences). Revised
  (`_rv`) files were preferred.
- **Panel construction.** Validated 1:1 joins on (`unitid`, `year`) produced 23,436 PNP four-year
  institution-years.
- **Eligibility, decided point-in-time:**
  - trailing three-year median fall enrollment of 250–5,000;
  - the prior study's structural exclusions;
  - graduate-only institutions removed;
  - finance child records removed.
- **Result:** 990 institutions and 10,972 eligible institution-years.
- **Data-quality audit** (`reports/final_data_quality_audit.md`):
  - 1,600 of 1,600 sampled feature values recomputed from the raw IPEDS files match;
  - no infinite values, special codes or bridged gaps;
  - features unchanged when later data are removed;
  - the balance-sheet identity holds in every row;
  - 0.09% of rows contain an NCES-imputed core finance item;
  - no implementation error was found. Three data treatments are disclosed (§14).

**Labels** (`reports/event_label_methodology.md`):
- A two-year window starts at each forecast origin. A row is positive if a verified closure or
  absorption occurs inside the window.
- Follow-up ends at the analysis date, 13 December 2026 (D-25). The origin-2025 window is observed to
  that date, 712 of its 730 days.
- Rows with incomplete follow-up are unknown and excluded, with one stated exception (D-25, D-35): the
  origin-2025 rows are evaluated. For them a 0 means no event observed in 712 days, not a fully
  observed two-year negative; results without them are reported with equal prominence. Rows after the
  event are removed.

## 9. Feature engineering

Details: `reports/feature_engineering.md`.

- **Baseline:** the prior study's ten features, reproduced from its notebooks. Its "operating margin"
  includes investment return.
- **Enhanced (11 additions):**

| Area | Features |
|---|---|
| Profitability | Core operating margin, an investment-return-excluded profitability proxy ((F2D16 − F2D10 − F2E131) / (F2D16 − F2D10)); its 3-year volatility; 3-year cumulative core deficit |
| Leverage | Liabilities / assets |
| Reserves | Unrestricted net assets / expenses (a solvency-based proxy; F2 has no cash data; since FY2019 most institutions report net assets without donor restrictions on the same line, D-38); endowment / expenses |
| Growth | Revenue–expense growth gap |
| Pricing | Tuition discount rate |
| Demand | 3-year fall-enrollment change; first-time-student change; 12-month headcount change |

- Every feature uses data dated at or before *t*. Gaps break lags and streaks.
- Winsorizing, imputation and scaling are fitted on training data only.

## 10. Methodology

Details: `reports/model_methodology.md`.

**Primary model: discrete-time logistic hazard (E3, E4).**
- One row per institution per calendar year at risk.
- logit h = α + γ·(year − 2020)/5 + β′x.
- Plan A: unpenalized maximum likelihood. Plan B (E3b, E4b): L2 penalty chosen by inner temporal
  validation.
- Two-year risk = 1 − (1 − ĥ(o))(1 − ĥ(o+1)), with covariates held at their origin values.

**Benchmark (E1, E2).** HistGradientBoostingClassifier with the prior study's fixed hyper-parameters.

**Timing.**
- **Primary (lag 1):** covariates for FY *t* score events from 1 January *t*+2. This is an approximate
  publication-lag convention, not a guaranteed availability date: the one provisional Spring release
  date on the current NCES schedule (FY2024) is 6 January 2026, five days after the convention's
  origin for those data, and earlier provisional dates are not listed (D-37). The values used are
  mostly final releases published about a year later. This is a **publication-lag-adjusted
  retrospective evaluation**.
- **Comparison (lag 0):** the prior study's origin of 1 January *t*+1.

## 11. Experimental design

**Rolling-origin test** (origins 2018–2025 under lag 1; 2017–2025 under lag 0). For each origin *O*:
- the classifier trains on labelled rows whose two-year window closed before *O* (origins ≤ *O*−2);
- the hazard model trains on annual intervals ending before *O*;
- every model is scored on the same test rows.

**Other evaluations:**
- Grouped 5-fold CV by institution, reported for comparability only.
- An ablation refitting E1 with the prior study's training cutoff (origins ≤ *O*−1) on identical test
  rows.
- A sensitivity analysis excluding the 2025 origin, from the same predictions (D-26).
- An exploratory feature-group ablation with the hazard model (A0–A5, D-34) and preprocessing
  sensitivity analyses (winsorizing bounds; endowment coding), on identical splits and cohorts
  (`reports/feature_engineering_sensitivity.md`).

**Metrics:**
- Average precision (primary).
- ROC-AUC, Brier score and decile calibration.
- Top-5/10/20% yearly watch lists: row precision and recall, false positives, and institution capture
  under two named definitions (D-27):
  - **A, in-window:** flagged at an origin whose two-year window contains the event.
  - **B, any prior flag:** flagged at any test origin on or before the event.
- Lead time, using definition B.
- **Uncertainty:** institution-level cluster bootstrap (B = 1,000). All rows of an institution are
  resampled together, which accounts for repeated observations. Paired differences use identical
  resamples. The fitted models are held fixed, so the CIs reflect test-sample variability.

**Safeguards:**
- runtime assertions on training windows and on cohort identity;
- 39 unit tests;
- an independent recomputation of every reported metric from the saved predictions
  (`src/audit/verify_results.py`).

## 12. Results

Runs: `lag1_20261214_000632` (primary), `lag0_20261214_000715` (comparison) and
`ablation_overlap_*_20261214_*`. Full tables are in `reports/evaluation_results.md`, generated from
the run files.

**Primary test set (lag 1):** 6,583 institution-origins, 135 positives, 75 event institutions,
prevalence 0.021.

| Model | AP (95% CI) | Mean per-origin AP | ROC-AUC | Top-10% precision | Capture A, top 10% | Capture B, top 10% |
|---|---|---|---|---|---|---|
| E1 HGB, baseline | 0.110 (0.070–0.174) | 0.146 | 0.797 | 0.091 | 40 / 75 | 47 / 75 |
| E2 HGB, enhanced | 0.148 (0.101–0.225) | 0.194 | 0.868 | 0.106 | 46 / 75 | 56 / 75 |
| E3 Hazard, baseline | 0.122 (0.079–0.192) | 0.190 | 0.838 | 0.103 | 48 / 75 | 55 / 75 |
| **E4 Hazard, enhanced** | **0.177 (0.116–0.269)** | **0.254** | **0.876** | **0.124** | **56 / 75** | **60 / 75** |
| E3b Hazard L2, baseline | 0.109 (0.075–0.173) | 0.181 | 0.830 | — | — | — |
| E4b Hazard L2, enhanced | 0.165 (0.111–0.244) | 0.267 | 0.884 | — | — | — |

**Paired AP differences (95% CI):**

| Comparison | Δ AP (95% CI) | Reading |
|---|---|---|
| E4 − E1 | +0.067 (0.008 to 0.140) | Proposed model ranks better than the replication; lower bound close to zero |
| E4 − E3 | +0.056 (0.008 to 0.111) | Enhanced features help (hazard model) |
| E2 − E1 | +0.038 (−0.003 to 0.084) | Enhanced features, classifier: interval includes zero |
| E3 − E1 | +0.011 (−0.035 to 0.062) | Method alone: no detectable difference |
| E4 − E2 | +0.029 (−0.015 to 0.080) | Method alone: no detectable difference |

Intervals are not adjusted for multiple comparisons.

**Complete-follow-up cohort, excluding the truncated 2025 origin** (5,784 rows, 121 positives, 69
event institutions; reported with equal prominence to the pooled result, D-35):

| Model | AP (95% CI) |
|---|---|
| E4 | 0.197 (0.128–0.293) |
| E1 | 0.121 (0.071–0.205) |

- E4 − E1: +0.076 (0.001 to 0.163).

**Negative total revenue** (D-36): setting the prior study's operating margin and tuition dependence
to missing where total revenue is nonpositive (16 institution-years; 14 test rows, none an event)
leaves E4's AP unchanged (0.177; Δ −0.000 to 0.000) and changes E1's by −0.004 (−0.013 to 0.002).
E4 − E1 under this treatment: +0.071 (0.011 to 0.146).
- E4 − E3: 0.016 to 0.130.
- Conclusions are the same in direction. The E4 − E1 lower bound is closer to zero.

**Other results:**
- E4 has a higher AP than E1 in 7 of 8 test origins.
- **Calibration:** the hazard models' mean predicted risk (0.017–0.020) is close to the observed rate
  (0.021); the classifiers under-predict (0.012–0.014).
- **Lead time (definition B):** E4 first flags 60 of 75 event institutions at some origin on or
  before the event, a median of 3.3 years before it.
- **Missed events (E4, top 10%):**

| Definition | Mergers missed | Closures missed |
|---|---|---|
| A | 8 of 14 | 11 of 61 |
| B | 6 of 14 | 9 of 61 |

**Comparison timing (lag 0):** results agree in direction. E4 has AP 0.197, against 0.135 for E1;
under this design the paired E4 − E1 interval (−0.003 to 0.120) includes zero.

**Feature-group ablation (exploratory; hazard model; identical rows; D-34):**

| Configuration | AP (95% CI) | Δ AP vs baseline A0 (95% CI) | Capture A / B, top 10% |
|---|---|---|---|
| A0 baseline (= E3) | 0.122 (0.079–0.192) | — | 48 / 55 |
| A1 + profitability | 0.117 | −0.004 (−0.016 to 0.007) | 51 / 57 |
| A2 + balance sheet | 0.172 (0.114–0.255) | +0.050 (0.021 to 0.088) | 59 / 60 |
| A3 + growth / pricing | 0.116 | −0.005 (−0.014 to 0.002) | 48 / 56 |
| A4 + demand | 0.134 | +0.013 (−0.015 to 0.046) | 49 / 54 |
| A5 all 21 (= E4) | 0.177 (0.116–0.269) | +0.056 (0.008 to 0.111) | 56 / 60 |

- A2's AP is statistically indistinguishable from A5's: Δ −0.049 to 0.037.
- A2 is the only group that also improves the Brier score.
- The ablation explains the feature effect; it is not used to select a model.

**Preprocessing sensitivity (E4):**

| Variant | AP | Δ vs primary (95% CI) |
|---|---|---|
| No winsorizing | 0.153 | −0.064 to 0.001 |
| 0.5/99.5 winsorizing | 0.172 | −0.017 to 0.006 |
| Endowment flagged "not applicable" coded as zero | 0.180 | −0.011 to 0.021 |

The primary result is robust to each variant.

**Ablation (training cutoff only; identical test rows):**

| Design | AP, cutoff ≤ *O*−2 (this study) | AP, cutoff ≤ *O*−1 (prior study) | Mean per-origin AP | Δ AP (95% CI) |
|---|---|---|---|---|
| Lag 0 | 0.135 | 0.207 | 0.166 → 0.241 | +0.071 (0.041–0.105) |
| Lag 1 | 0.110 | 0.182 | 0.146 → 0.221 | +0.072 (0.041–0.111) |

- **Interpretation.** In the prior design, an event two years after the latest training year is a
  positive in both a training row and a test row of the same institution.
- **Effect.** On identical test rows, using that cutoff raises AP by about 0.07 and brings the mean
  per-origin AP close to the prior study's 0.2385.
- **Caveat.** Whether this overlap is look-ahead depends on the assumed prediction date:
  - if predictions are made at the start of the test window, those training outcomes are not yet
    observed;
  - if predictions are made after they are observed, part of the test window has already elapsed.

  The ablation isolates the cutoff effect only. Population, origins and event lists still differ from
  the prior study.

**Replication:** grouped-CV AP for E1 is 0.162 (lag 0) and 0.179 (lag 1), against the prior study's
0.171.

**Null and negative findings:**
- L2 penalization did not improve pooled AP: E4b 0.165, E3b 0.109.
- Performance is weakest for the 2024–2025 origins (E4 AP 0.140 and 0.124).
- Mergers are missed more often than closures under both capture definitions.

## 13. Financial interpretation

Full-sample hazard model, lag 1. Odds ratios are per one training standard deviation, with
cluster-robust 95% CIs (Figure 13). An odds ratio is the multiplicative difference in the odds of the
annual conditional event probability associated with a one-SD difference in a feature, other features
held fixed. It is an association, not a causal effect, and not a change in probability. The
exploratory feature-group ablation (§12) finds the gain in ranking concentrated in the balance-sheet
group as a whole, which contains both reserve ratios and leverage; it does not isolate reserves.

**Reserves relative to spending show the strongest associations.**
- Endowment / expenses: OR 0.083 (0.020–0.35).
- Unrestricted net assets / expenses: OR 0.35 (0.21–0.61).
- Both keep the same direction in every rolling training window.
- Once reserves are measured relative to expenses, the log level of the endowment is not
  distinguishable from no effect.

**Scale and demand.**
- Larger enrollment is associated with lower odds of the annual event: OR 0.55 (0.40–0.75).
- So is three-year enrollment growth: OR 0.72 (0.56–0.93).
- Institutions that later closed or merged were typically small and shrinking (Figure 7).

**Profitability.**
- Total margin: OR 0.55 (0.34–0.89).
- Core margin, its volatility and cumulative deficits are collinear with it and with reserves.
- In the baseline model, the deficit streak (OR 1.33) and the enrollment-decline streak (1.38) are
  significant. Their information overlaps with the reserve and trend features in the enhanced model.

**Not significant:** tuition dependence, tuition discount rate, leverage and program mix.

**Calendar trend:** OR 1.14 per 5 years (0.79–1.66), not significant.

**Missed institutions** (`reserve_percentiles_captured_vs_missed_E4.csv`):
- **Mergers:** event institutions missed under either definition had higher reserve ratios than
  those captured (median percentile of unrestricted net assets / expenses 0.59, against 0.19–0.26).
- **Closures, definition B:** closures never flagged had mid-range reserves (0.45, against 0.09).
- **Closures, definition A:** closures missed only within the window had low reserves (0.14). Most
  were flagged at earlier origins.
- **Reading:** absorptions, and a minority of closures, are not preceded by visible balance-sheet
  erosion in annual IPEDS data.

## 14. Limitations

Details: `reports/research_limitations.md`.

**Design:**
- A publication-lag-adjusted retrospective evaluation using mostly final-release values.
- FY2025 and FY2026 data absent.
- Censoring at 13 December 2026: the 2025 cohort is observed for 712 of 730 days, so its zeros are
  not fully observed two-year negatives; the complete-follow-up result (origins 2018–2024) is
  reported alongside.
- The 1 January *t*+2 origin is an approximate publication-lag convention (D-37).
- F2A04 is reported as "net assets without donor restrictions" by institutions that adopted ASU
  2016-14 (FY2019 for most); no break is visible in the series, but institution-level
  reclassifications cannot be ruled out (D-38).

**Events:**
- Few events per origin and wide CIs.
- Possible under-count of mergers and of unflagged closures.
- 24 events rest on documented adjudications without a stored URL; 11 of these were re-sourced.

**Methods:**
- A linear calendar baseline.
- Covariates held fixed within the window.
- No HGB tuning.
- A bootstrap that does not refit models.
- No CIs per origin.
- No multiplicity adjustment.
- The feature-group ablation is exploratory and does not separate reserves from leverage.

**Data treatment** (disclosed in `final_data_quality_audit.md`; the primary results are robust to
each):
- Endowments flagged "not applicable" by IPEDS (468 institution-years) are median-imputed, although
  most appear to be genuine zeros.
- 16 negative-revenue rows invert the prior study's margin ratios (a controlled sensitivity
  analysis treating them as missing leaves the comparison unchanged, D-36).
- Winsorizing compresses the most extreme distress values, and event rows are clipped 4–11 times more
  often.

**Regulatory indicators (E5) are future research.** Integrating heightened cash monitoring and
financial responsibility composite scores requires a point-in-time historical record of what was
published at each origin. The historical point-in-time coverage available was insufficient to build
that record without look-ahead. Whether such indicators would improve accuracy is a hypothesis for
future research, not a finding of this study.

**Use:** most top-decile flags are not followed by an event within the observed window. A score must not be
read as a forecast that any operating institution will fail.

## 15. Conclusion

- **Features:** adding reserve, leverage, pricing, profitability and trend indicators improves
  ranking. The best model (hazard, enhanced) raises AP from 0.110 to 0.177. The share of event
  institutions captured in the window by a top-10% list rises from 40 to 56 of 75.
- **Source of the feature gain:** the exploratory ablation finds it concentrated in balance-sheet
  position relative to spending (leverage, unrestricted net assets and endowment relative to expenses). Flow
  measures (margins, growth, discounting) and demand trends add little beyond the baseline.
- **Method:** replacing the classifier with a discrete-time hazard model gives better-calibrated,
  interpretable annual risks, but no statistically distinguishable gain in ranking on the same
  features.
- **Evaluation design:** the training cutoff materially affects rolling-origin scores. On identical
  test rows, allowing training outcome windows to overlap the test window raises AP by about 0.07.
  Results from designs with and without that overlap should not be compared directly.
- **Future research:** regulatory indicators (E5) remain the main untested extension, pending a
  point-in-time historical record. That they would improve accuracy is a hypothesis to be tested.
- **Practice:** model scores should be one input to human review, recalibrated to current base rates.

## 16. References

Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate
bankruptcy. *The Journal of Finance, 23*(4), 589–609. https://doi.org/10.1111/j.1540-6261.1968.tb00843.x

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of
Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Kelchen, R. (2020, November 23). *Examining the feasibility of empirically predicting college
closures.* Brookings Institution.
https://www.brookings.edu/articles/examining-the-feasibility-of-empirically-predicting-college-closures/

Kelchen, R. (2025). Examining the relationship between institutional financial stress and student
enrollment. *Journal of Postsecondary Student Success, 4*(3), 1–29. https://doi.org/10.33009/fsop_jpss137331

Kelchen, R., Ritter, D., & Webber, D. A. (2024). *Predicting college closures and financial distress*
(NBER Working Paper No. 33216). National Bureau of Economic Research. https://www.nber.org/papers/w33216
Also issued as Finance and Economics Discussion Series 2025-003, Board of Governors of the Federal
Reserve System. https://doi.org/10.17016/FEDS.2025.003

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In
*Advances in Neural Information Processing Systems 30*. Curran Associates.

Nischal (2026). *Predicting closure and merger risk in U.S. private nonprofit colleges: An
interpretable early-warning system* [Unpublished manuscript and project files, frozen run 7 August
2026].

Ohlson, J. A. (1980). Financial ratios and the probabilistic prediction of bankruptcy. *Journal of
Accounting Research, 18*(1), 109–131. https://doi.org/10.2307/2490395

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M.,
Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M.,
Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine
Learning Research, 12*(85), 2825–2830.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot
when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432.
https://doi.org/10.1371/journal.pone.0118432

Singer, J. D., & Willett, J. B. (2003). *Applied longitudinal data analysis: Modeling change and
event occurrence.* Oxford University Press. https://doi.org/10.1093/acprof:oso/9780195152968.001.0001

U.S. Department of Education, National Center for Education Statistics. (2012–2026). *Integrated
Postsecondary Education Data System (IPEDS) complete data files: HD, IC, FLAGS, F2, EF_A, EFFY,
DRVEF12, C_A, 2012–2025* [Data set]. https://nces.ed.gov/ipeds/datacenter/DataFiles.aspx

U.S. Department of Education, National Center for Education Statistics. (n.d.). *IPEDS data release
schedule.* Retrieved December 14, 2026, from https://nces.ed.gov/ipeds/survey-components/data-release-schedule

U.S. Department of Education, National Center for Education Statistics. (n.d.). *FASB not-for-profit
institutions: Crosswalk of ASU 2016-14 (new reporting model) to IPEDS Finance Survey for FY17 through
FY19.* Retrieved December 14, 2026, from https://nces.ed.gov/ipeds/pdf/Crosswalk_FASB_ASU201614.pdf

U.S. Department of Education, National Center for Education Statistics. (2017–2023). *IPEDS Finance
survey materials, degree-granting private not-for-profit institutions and public institutions using
FASB reporting standards, 2017-18, 2018-19, 2019-20 and 2023-24* [Survey forms and instructions].
https://nces.ed.gov/ipeds/use-the-data/download-survey-material/

Public sources for individual events are listed in `reports/data_sources.md`,
`data/raw/closures_mergers/external_event_verification.csv` and
`results/audit/event_source_supplement.csv`.

## 17. Appendices

**A1. Figures** (`results/figures/`, PNG and PDF):

| No. | Figure |
|---|---|
| 1 | File coverage |
| 2 | Institution counts |
| 3 | Events by year |
| 4 | Feature missingness |
| 5 | Indicator distributions |
| 6 | Feature correlation |
| 7 | Pre-event trajectories |
| 8 | Precision–recall curves |
| 9 | ROC curves |
| 10 | Calibration |
| 11 | Model comparison with CIs |
| 12 | Watch-list capture, definition A (in window) |
| 13 | Hazard odds ratios |
| 14 | Case trajectories (institutions that closed or merged in 2026) |
| 15 | Lead time, definition B (any prior flag) |
| 16 | Feature-group ablation (`feature_group_ablation.png`) |

**A2. Tables** (`results/tables/` and each run folder):
- coefficients, VIF, coefficient stability and HGB importance;
- capture by definition, missed events, reserve percentiles, false-positive summary and prior-study
  comparison;
- per-origin metrics, calibration, bootstrap CIs, sensitivity analysis excluding 2025, and rolling
  splits;
- data-quality summary, feature-group ablation, preprocessing sensitivity and winsorizing
  diagnostics.

**A3. Event verification sources.** `reports/data_sources.md` §3; `results/audit/event_audit_summary.md`.

**A4. Decisions.** `reports/decision_log.md` (D-01 to D-34).

**A5. Audit and reproduction.** `reports/final_audit_report.md`; `reports/final_data_quality_audit.md`;
`reports/feature_engineering_sensitivity.md`; `README.md`. The command
`.venv/bin/python run_pipeline.py` re-runs every step, from the audit through the independent
verification, report generation, tests and app. Each modelling run writes to its own
`results/runs/<run_id>/`.
