# Executive Summary

**Predicting Financial Distress in Private Nonprofit Colleges: a replication with non-overlapping
training windows and a discrete-time hazard extension.**

Rohan Reddy Solipuram, M.S. Financial Technology, Worcester Polytechnic Institute. Independent study
supervised by Prof. Kwamie Dunbar. December 2026. Analysis date: 13 December 2026.

## Question

Can enhanced financial indicators and a discrete-time survival model improve the early
identification of closure and absorption-by-merger risk among U.S. private nonprofit four-year
colleges, compared with the gradient-boosted classifier of Nischal (2026)? Regulatory indicators
(E5) are left to future research.

## Data and design

- **Data:** IPEDS FY2012–FY2024 finance, enrollment, completions and directory files, covering about
  820–870 eligible institutions per year (250–5,000 students, decided point-in-time). There are 237
  verified closures and absorptions, extended with public sources to 13 December 2026.
- **Outcome:** a verified closure or absorption within two years of a forecast origin. Follow-up is
  censored at 13 December 2026, so origins 2018–2024 have the full 730-day window and origin 2025 only
  712 of 730 days. For origin 2025 a 0 means no event in 712 days, not a fully observed two-year
  negative.
- **Evaluation:** a rolling-origin test (origins 2018–2025):
  - each origin (1 January two years after the fiscal year) is an approximate publication-lag
    convention, close to the first, provisional NCES release where documented; it is not a
    guaranteed availability date;
  - models train only on outcomes observed before the origin;
  - covariate values are mostly later final releases, so this is a **publication-lag-adjusted
    retrospective evaluation**, not an exact real-time simulation.
- **Models:**
  - E1: the prior study's classifier, with its ten features;
  - E4: a discrete-time logistic hazard model with 21 features;
  - E2 and E3 cross the two dimensions.

## Main results

| | E1 (replication) | E4 (proposed) | Paired gain, E4 − E1 |
|---|---|---|---|
| Average precision, complete two-year follow-up (origins 2018–2024; 5,784 rows) | 0.121 (0.071–0.205) | **0.197 (0.128–0.293)** | **+0.076 (0.001–0.163)** |
| Average precision, pooled with the truncated 2025 cohort (6,583 rows; primary specification) | 0.110 (0.070–0.174) | **0.177 (0.116–0.269)** | **+0.067 (0.008–0.140)** |

95% institution-cluster bootstrap intervals. Both cohorts are reported with equal prominence; in
both, the lower bound of the gain is close to zero. Remaining rows are for the pooled cohort (base
rate 2.1%):

| | E1 (replication) | E4 (proposed) |
|---|---|---|
| Event institutions flagged in a yearly top-10% list whose two-year window contains the event | 40 of 75 | **56 of 75** |
| … flagged at any earlier origin | 47 of 75 | 60 of 75 (median 3.3 years before the event) |
| Precision of the top-10% list | 0.09 | 0.12 |

1. **The enhanced features help; the change of model alone does not.**
   - E4 − E3 (features, same hazard model): +0.056 (0.008–0.111).
   - E3 − E1 and E4 − E2 (model, same features): intervals include zero.
   - The hazard model is better calibrated.
2. **The gain is concentrated in balance-sheet position relative to spending (exploratory).** In a
   feature-group ablation used for explanation only, leverage, unrestricted net assets / expenses and
   endowment / expenses together add +0.050 AP (0.021–0.088) to the baseline. This is statistically
   indistinguishable from all 21 features. Profitability, growth/pricing and demand groups add little
   beyond the baseline. The ablation does not separate reserves from leverage, and the 13-feature
   configuration is not adopted, because that would select features on test results.
3. **The evaluation design matters.**
   - In the prior study's rolling design, the latest training rows' outcome windows overlap the test
     window.
   - Reproducing that cutoff on identical test rows raises AP by +0.071 (0.041–0.105) and brings the
     mean per-origin AP to 0.241, close to the prior study's reported 0.2385.
   - Whether the overlap amounts to look-ahead depends on the assumed prediction date. Results from
     designs with and without it should not be compared directly.
4. **Robustness.**
   - Complete-follow-up cohort: shown in the main table above.
   - Results are robust to alternative winsorizing, to coding missing endowments as zero, and to
     treating the prior study's revenue ratios as missing when total revenue is nonpositive (E4 − E1
     +0.071, 0.011–0.146).
   - The lag-0 design agrees in direction, though its E4 − E1 interval includes zero.

## Weak spots

- Absorptions are missed more often than closures: 8 of 14 vs 11 of 61 in-window, and 6 of 14 vs
  9 of 61 at any prior origin. Absorbed institutions often had mid-range or higher reserves.
- Accuracy is lowest for the most recent origins (2024–2025).
- Most top-decile flags are false alarms.

## Integrity and reproducibility

- **Pre-submission audit** (`final_audit_report.md`): no critical findings. Six major findings were
  corrected: censoring date, mixed capture definitions, "real-time" wording, characterization of the
  prior study, attribution of the feature gain, and one citation that could not be located. None
  changed a reported metric.
- **Data-quality audit** (`final_data_quality_audit.md`): no implementation error. Sampled features
  recomputed from raw IPEDS files match exactly.
- **Final methodological verification** (`final_methodological_verification.md`): PASS/FLAG/FAIL
  review of censoring, publication timing, negative revenue, accounting consistency, interpretation,
  wording and reproducibility.
- Every metric was recomputed independently from the saved predictions (455 checks passed).
- A clean-environment rerun reproduced the predictions bit for bit. All automated tests pass.

## Use and limits

A top-decile score is a prompt for review, not a forecast that an institution will fail. No
operating institution is named as at risk.

**Limitations:**
- no cash or liquidity data in IPEDS;
- FY2025 and FY2026 data not yet released;
- few events and wide intervals;
- possible under-count of mergers;
- regulatory indicators not integrated; whether they would improve accuracy is a hypothesis for
  future research;
- F2A04 reported as "net assets without donor restrictions" after ASU 2016-14 (no visible break).
