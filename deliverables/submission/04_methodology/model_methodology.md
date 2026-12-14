# Phases 7–9: Models, Experiments and Validation

Code:
- Models: `src/models/models.py`.
- Experiments: `src/evaluation/run_experiments.py`.
- Ablation: `src/evaluation/ablation_label_overlap.py`.
- Interpretation: `src/models/interpret.py`.

## 1. Primary method: discrete-time logistic hazard (Plan A)

For institution *i* at risk in calendar year *j*:

  logit h_i(j) = α + γ · (j − 2020)/5 + β′ x_i

- h_i(j) is the probability of closure or absorption in year *j*, given the institution is still
  operating on 1 January of *j*.
- x_i are the standardized covariates from the most recent data available at the origin.
- **Time scale:** calendar year with a linear trend (D-15). True institutional age is not in IPEDS.
  A linear trend can be extrapolated one year for the two-year forecast; year dummies cannot.
- **Estimation:** unpenalized maximum likelihood on person-period data, implemented directly with
  SciPy L-BFGS (D-18). It converged in every fit.
- **Two-year risk from origin *o*** (D-16): 1 − (1 − ĥ(o))(1 − ĥ(o+1)). Covariates are held at their
  origin values, because future covariates are unknown at prediction time.
- **Plan B (E3b, E4b):** the same model with an L2 penalty on β only (not on α or γ). C is chosen from
  {0.01, 0.03, 0.1, 0.3, 1.0} by log-loss on the last two interval years of each training window.
  This is an inner temporal validation; test data are never used.
- **Plan C (XGBoost):** not used.
- **Interpretation model:** a full-sample refit in statsmodels (GLM Binomial) with standard errors
  clustered by institution. It gives odds ratios per training SD.

Coefficients are odds ratios of the annual conditional event probability. They are not hazard ratios
from a proportional-hazards model.

## 2. Benchmark: HistGradientBoostingClassifier

- **Target:** the two-year label `y2`.
- **Hyper-parameters:** the prior study's values, fixed (D-19): max_depth 3, max_iter 200,
  learning_rate 0.05, l2_regularization 1.0, random_state 42.
- **Preprocessing:** the same `Prep` as the hazard model (training-fitted winsorizing and imputation),
  without scaling.

## 3. Experiments

| ID | Model | Features | Role |
|---|---|---|---|
| E1 | HGB | Baseline (10) | Prior-study replication |
| E2 | HGB | Enhanced (21) | Feature effect, HGB |
| E3 | Hazard, Plan A | Baseline | Method effect |
| **E4** | **Hazard, Plan A** | **Enhanced** | **Primary model** |
| E3b, E4b | Hazard, Plan B (L2) | Baseline / Enhanced | Penalization check |
| E5 | — | + regulatory data | **Not run; future research** (D-22): historical point-in-time coverage of regulatory indicators is insufficient |
| Ablation | HGB, baseline | Training cutoff *O*−1 vs *O*−2 | Measures the effect of training rows whose outcome windows overlap the test window (D-23, D-29) |

All experiments run under both timing designs (lag 1 primary, lag 0 comparison).

**Timing designs.** Under lag 1, covariates for fiscal year *t* score an origin of 1 January *t*+2,
an approximate publication-lag convention close to NCES's first (provisional) release of
Spring-collection data where documented (D-37); it is not a guaranteed availability date. The values
used are mostly from later final releases (D-01, D-28). The primary design is therefore a
**publication-lag-adjusted retrospective evaluation**, not an exact real-time simulation. Under lag 0
(the prior study's convention), the origin is 1 January *t*+1, about a year before the approximate first release.

**Censoring (D-25).** Follow-up ends at the analysis date, 13 December 2026. The origin-2025 two-year
window is observed to that date. A sensitivity analysis re-scores the saved predictions without the
2025 origin (D-26).

## 4. Validation (Phase 9)

**Rolling origin (primary evaluation).** For each test origin *O*:

| | Training data | Latest outcome used |
|---|---|---|
| HGB | Rows with origin ≤ *O*−2 and known label | Window ends 31 Dec *O*−1 |
| Hazard | Intervals with year ≤ *O*−1 | Interval ends 31 Dec *O*−1 |
| Test | Eligible rows with origin = *O* and a known two-year label | |

- Code assertions enforce that every training outcome ends before 1 Jan *O*.
- The test origins are 2018–2025 under lag 1 and 2017–2025 under lag 0.
- The hazard model uses one more year of one-year outcomes than HGB can use for two-year labels. Both
  are the information legitimately available at *O* (D-20).

Lag-1 training and test sizes (`rolling_splits.csv`):

| Test origin | HGB training rows (positives) | Hazard intervals (events) | Test rows (positives) |
|---|---|---|---|
| 2018 | 2,557 (29) | 3,403 (20) | 843 (17) |
| 2019 | 3,398 (41) | 4,247 (28) | 837 (16) |
| 2020 | 4,241 (58) | 5,085 (37) | 829 (10) |
| 2021 | 5,078 (74) | 5,914 (43) | 822 (12) |
| 2022 | 5,907 (84) | 6,736 (47) | 819 (19) |
| 2023 | 6,729 (96) | 7,555 (55) | 819 (25) |
| 2024 | 7,548 (115) | 8,374 (66) | 815 (22) |
| 2025 | 8,367 (140) | 9,191 (80) | 799 (14) |

**Grouped 5-fold CV by institution (secondary).** Reported only for comparability with the prior
study. It mixes calendar years, so it is not a forecast evaluation.

**Leakage controls (tested in `tests/test_pipeline.py`):**
- no outcome field can be a feature (`FORBIDDEN` set);
- preprocessing is fitted on training data only;
- features do not change when future data change;
- training windows end before the test origin (runtime assertions).

## 5. Metrics (Phase 10)

All metrics are computed on pooled rolling-origin test predictions; identical rows are used for every
model.

- **Primary:** average precision (AP, scikit-learn `average_precision_score`). The prior study's
  "PR-AUC" is the same statistic.
- **Also reported:**
  - trapezoidal PR-AUC;
  - ROC-AUC;
  - Brier score;
  - per-origin AP;
  - calibration by predicted-risk decile;
  - lead time: years from the first top-10% flag to the event.
- **Watch lists:** institutions in the top 5 / 10 / 20% of each origin's ranking. For each list we
  report:
  - row precision and recall;
  - institution capture under two named definitions (D-27): **A, in-window** (flagged at an origin
    whose two-year window contains the event) and **B, any prior flag** (flagged at any test origin
    on or before the event, including origins more than two years before it);
  - false-positive counts.
- **Uncertainty:** institution-level cluster bootstrap with B = 1,000 (seed 42). Institutions are
  resampled with all their rows, and paired AP differences are computed on the same resample.
  - Intervals are 95% percentile intervals.
  - Models are not refitted within resamples, so intervals reflect test-sample variability only.
  - Per-origin AP values have no intervals.
  - Every model, including E3b, is bootstrapped on identical rows (asserted in code; D-30).
  - No multiple-comparison adjustment is applied, so the pairwise comparisons should be read as
    descriptive.
