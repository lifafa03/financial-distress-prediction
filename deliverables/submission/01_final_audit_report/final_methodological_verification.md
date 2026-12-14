# Final Methodological Verification

**Date:** 14 December 2026. **Scope:** the seven items set for the final verification only. The
primary E4 model, its 21 features, the experimental design and all existing results were frozen. No
dataset, model or feature was added.

**Classification:**
- **PASS:** verified, no issue.
- **FLAG:** a limitation that cannot be removed with the available evidence; disclosed.
- **FAIL:** a defect.

Every FAIL found was corrected in wording or presentation; none required a change to a computation
or a reported metric. The "As found" column records the state before correction.

**Automated checks:** `src/audit/final_verification.py` → `results/audit/final_verification_checks.md`
(46 checks, 46 PASS).

## Summary

| # | Item | As found | Final |
|---|---|---|---|
| 1a | 712-day truncated cohort distinguished from complete 730-day follow-up | FLAG | **PASS** |
| 1b | Results excluding origin 2025 prominent in abstract, executive summary and evaluation report | FLAG | **PASS** |
| 1c | Incomplete follow-up not described as a fully observed two-year negative | FAIL | **PASS** |
| 2a | Provisional release dates verified against NCES documentation | FAIL | **FLAG** |
| 2b | 1 January not claimed as a guaranteed earliest availability date | FAIL | **PASS** |
| 2c | Distinction between revised historical data and point-in-time data retained | PASS | **PASS** |
| 3 | Negative-revenue sensitivity analysis (E1 and E4, identical cohorts, paired bootstrap) | — | **PASS** |
| 4 | F2A04 economically comparable across FY2012–FY2024 (ASU 2016-14) | — | **FLAG** |
| 5 | Feature interpretation (ablation exploratory; reserves not isolated; odds ratios; no selection) | FLAG | **PASS** |
| 6 | Academic wording (missing events and recall; regulatory hypothesis; core margin) | FAIL | **PASS** |
| 7 | Reproducibility (metrics, tests, run IDs, superseded runs, decision log) | PASS | **PASS** |

**Remaining FLAGs: two (2a, 4). FAILs: none.**

## 1. Censoring

**Verified in data and code (PASS):**
- Among evaluated rows, only origin 2025 has a truncated window, observed from 1 January 2025 to the
  analysis date, 13 December 2026: 712 of 730 days.
- No row whose nominal two-year window ends after 31 December 2026 is treated as a known negative.
- Complete-follow-up AP for E1 and E4 was recomputed independently and matches.

| Cohort | Origins | Window observed | Rows | Positives | Event institutions | E4 AP (95% CI) | E1 AP (95% CI) | E4 − E1 (paired 95% CI) |
|---|---|---|---|---|---|---|---|---|
| Complete follow-up | 2018–2024 | 730 / 730 days | 5,784 | 121 | 69 | 0.197 (0.128–0.293) | 0.121 (0.071–0.205) | +0.076 (0.001 to 0.163) |
| Pooled (primary specification) | 2018–2025 | 2025: 712 / 730 | 6,583 | 135 | 75 | 0.177 (0.116–0.269) | 0.110 (0.070–0.174) | +0.067 (0.008 to 0.140) |

**Findings and corrections:**
- **1a, 1b (FLAG → PASS).** The 712-day truncation was stated in the methods and limitations. The
  results excluding 2025 appeared only as a secondary sensitivity line. They are now reported with
  equal prominence:
  - in a two-row results table in the abstract and the executive summary;
  - in a cohort table at the head of `evaluation_results.md` (generated, not typed);
  - on the app's headline tile.
- **1c (FAIL → PASS).** `final_research_report.md` §8 stated "rows with incomplete follow-up are
  unknown, never negative". The origin-2025 rows are an exception: they are evaluated, and their zeros
  rest on 712 days. Every report now states that a 0 for origin 2025 means no event observed in 712
  days, not a fully observed two-year negative (D-35). "Not followed by an event within two years"
  now reads "within the observed window".

## 2. Publication timing

**Sources checked:**
- [NCES IPEDS Data Release Schedule](https://nces.ed.gov/ipeds/survey-components/data-release-schedule),
  re-read 14 December 2026. It shows one date per collection year: its latest status.
- Spring provisional-release memos, 2018-19 to 2024-25
  (`release-memo?type=spring&year=2019…2025`). The 2025-26 memo returned HTTP 500.

| Spring collection | Data | Date on schedule | Status |
|---|---|---|---|
| 2018-19 | FY2018, fall 2018 | 2 Feb 2021 | Final |
| 2019-20 | FY2019, fall 2019 | 10 Nov 2021 | Final |
| 2020-21 | FY2020, fall 2020 | 17 Nov 2022 | Final |
| 2021-22 | FY2021, fall 2021 | 12 Dec 2023 | Final |
| 2022-23 | FY2022, fall 2022 | 5 Dec 2024 | Final |
| 2023-24 | FY2023, fall 2023 | 6 Jan 2026 | Final |
| 2024-25 | FY2024, fall 2024 | 6 Jan 2026 | Provisional |
| 2025-26 | FY2025, fall 2025 | not listed | — |

**Findings:**
- **2a (FAIL → FLAG).** The reports stated that provisional releases occurred "between November
  *t*+1 and January *t*+2". Only one provisional Spring date is documented (FY2024: 6 January 2026).
  The memos give collection periods, not release dates, so earlier provisional dates could not be
  verified. The unsupported range was withdrawn (D-37, amending D-28 and audit finding M3). It remains
  a FLAG because the earlier dates cannot be verified from current NCES pages.
- **2b (FAIL → PASS).** Three statements implied a guaranteed earliest date:
  - `panel_construction.md`: "the earliest date on which FY *t* finance and fall-*t* enrollment are
    public";
  - the abstract: "each test origin follows the first (provisional) public release";
  - the app: "each forecast starts after the covariates were first released".

  For FY2024 the documented provisional release came **five days after** the 1 January *t*+2 origin.
  All are replaced by "an approximate publication-lag convention, close to the first (provisional)
  release where documented; not a guaranteed availability date". The change covers the reports, app,
  README and the `labels.py` docstring. No computation changed.
- **2c (PASS).** The distinction between revised (`_rv`, mostly final) values and the provisional
  values a real-time user would have seen is retained throughout. The design is still described as a
  publication-lag-adjusted retrospective evaluation, not an exact real-time simulation.

## 3. Negative revenue (D-36)

**Treatment:**
- `operating_margin` and `tuition_dependence` are set to missing where total revenue (F2D16) is ≤ 0,
  then handled like any missing value (train-median imputation after train-fitted winsorizing).
- It is applied to E1 and E4 with identical cohorts, temporal splits, preprocessing and the paired
  institution-cluster bootstrap (B = 1,000, seed 42).
- Code: `src/evaluation/negative_revenue_sensitivity.py`; run `negative_revenue_lag1_20261214_031442`.

**Exposure:** 16 institution-years; 14 test rows, none an event.

| Model | Primary AP | Treated AP (95% CI) | Δ AP (paired 95% CI) | Capture A / B | E4 − E1 under the treatment |
|---|---|---|---|---|---|
| E4 | 0.177 | 0.177 (0.116–0.269) | +0.000 (−0.000 to 0.000) | 56 / 60 (unchanged) | +0.071 (0.011 to 0.146) |
| E1 | 0.110 | 0.106 (0.068–0.168) | −0.004 (−0.013 to 0.002) | 40 / 47 (unchanged) | |

**PASS:**
- The re-fitted primary configurations reproduce the published E1 and E4 predictions exactly
  (asserted). The treated predictions were rescored independently.
- The primary specification is preserved.
- The comparison is unchanged in direction and slightly larger.

## 4. Accounting consistency of F2A04 (D-38)

**Sources checked (descriptions and instructions, not only titles):**
- **The 13 annual F2 data dictionaries, FY2012–FY2024** (`src/audit/accounting_consistency.py` →
  `results/audit/f2_dictionary_definitions_by_year.csv`). The title ("Total unrestricted net assets")
  and long description of F2A04 are identical in all 13. None mentions donor restrictions. F2A02,
  F2A03, F2A05, F2A06, F2D10 and F2D16 are also unchanged.
- **IPEDS F2 survey packages for 2017-18, 2018-19, 2019-20 and 2023-24.** Line 04 keeps the label
  "Unrestricted net assets" and the same instruction text (FARM para. 450) in all four.
- **The 2018-19 package** adds: "a crosswalk has been developed to provide guidance for FASB
  Accounting Standard Update 2016-14".
- **The [NACUBO/NCES crosswalk](https://nces.ed.gov/ipeds/pdf/Crosswalk_FASB_ASU201614.pdf)** says:
  - the ASU is "effective for annual financial statements issued for fiscal years beginning after
    December 15, 2017 – FY19 for most independent institutions. Early adoption was permitted";
  - "unrestricted net assets are now referred to as net assets without donor restrictions";
  - for line 04, "enter the amount of net assets without donor restrictions".

**Data check** (`results/tables/f2a04_consistency_by_year.csv`):
- The median year-on-year change in unrestricted net assets / expenses is −0.012 in FY2019, against
  −0.109 to +0.153 in other years. The large moves (FY2021 +0.153, FY2022 −0.109) track investment
  returns.
- The median share of unrestricted in total net assets is 0.518 in FY2018 and 0.519 in FY2019.
- The share of negative F2A04 is 4.0% in FY2018 and 3.8% in FY2019.

**FLAG:**
- The reported concept moves from "unrestricted" to "net assets without donor restrictions" as
  institutions adopt ASU 2016-14. NCES treats the two as the same line, and no break is visible in the
  series.
- Other classification rules changed by ASU 2016-14 could shift individual institutions' values in
  the adoption year. The crosswalk does not address them, and they were not quantified. No primary
  FASB source was read for those rules, so none is asserted here.
- Documented in the limitations (item 3a), the data sources and the final report.

## 5. Feature interpretation (FLAG → PASS)

**Found:**
- The executive summary headed a finding "The gain comes from balance-sheet position relative to
  spending".
- The final report said the ablation "indicates that the gain in ranking comes from the
  balance-sheet group" and that larger enrollment was associated with "lower risk".

**Corrected:**
- The ablation is called exploratory wherever it is cited. The gain is "concentrated in" the
  balance-sheet group (leverage together with unrestricted net assets / expenses and endowment /
  expenses).
- The reports state that the ablation does not separate reserves from leverage.
- Odds ratios are defined as multiplicative differences in the odds of the annual conditional event
  probability per one training SD, other features held fixed. They are not causal effects and not
  changes in probability. This applies to the evaluation report, the final report, the limitations and
  the app.
- The 13-feature configuration (A2) is not adopted. The reports state that adopting it would select
  features on final test results.

## 6. Academic wording (FAIL → PASS)

| Found | Replaced by |
|---|---|
| "If some in fact closed, prevalence and recall are understated" | Prevalence would be understated. The effect on measured recall and AP is not determined, because it depends on how the models ranked the unrecorded events. |
| Absence of regulatory indicators "probably understates achievable accuracy" | Whether they would improve accuracy is a hypothesis for future research, not a finding. |
| Core margin "excludes investment return" | Core operating margin, (F2D16 − F2D10 − F2E131) / (F2D16 − F2D10): an investment-return-excluded profitability proxy, not a GAAP operating margin; missing when core revenue ≤ 0. |

The automated checks confirm that none of 18 superseded phrases remains in any current report, the
README or the app template. The decision log and audit reports keep them as history.

## 7. Reproducibility (PASS)

**Metrics:**
- **Primary and comparison runs:** every reported metric was recomputed from the saved predictions
  without the project's metric code. 226 of 226 checks pass for `lag1_20261214_000632` and 229 of 229
  for `lag0_20261214_000715`.
- **Ablation, sensitivity and complete-follow-up results:** the feature-group ablation (6
  configurations), preprocessing sensitivity (8), negative-revenue sensitivity (4) and
  complete-follow-up AP (2) were recomputed independently from their saved predictions; all match.

**Tests:** 39 of 39 automated tests pass. Two were added: the negative-revenue treatment changes
only the two ratios on the affected rows, and the core margin is missing when core revenue ≤ 0.

**Run IDs:**
- Every run ID cited in a current report, the README and the app is marked CURRENT in
  `results/runs/RUNS_INDEX.md`. `LATEST_lag0/1` point to current runs.
- Current runs:
  - `lag1_20261214_000632` (primary);
  - `lag0_20261214_000715` (comparison);
  - `ablation_overlap_lag0_20261214_000850` and `ablation_overlap_lag1_20261214_000906`;
  - `controlled_variants_lag1_20261214_001421`;
  - `negative_revenue_lag1_20261214_031442` (new).

**Records:**
- Superseded and aborted runs are preserved and marked in the run index.
- Decision log entries D-35 to D-38 record this verification. D-28 and audit finding M3 are amended,
  not deleted.

## Files changed

- **New:**
  - `src/evaluation/negative_revenue_sensitivity.py`;
  - `src/audit/accounting_consistency.py`;
  - `src/audit/final_verification.py`;
  - `results/tables/negative_revenue_sensitivity.csv`;
  - `results/tables/f2a04_consistency_by_year.csv`;
  - `results/audit/f2_dictionary_definitions_by_year.csv`;
  - `results/audit/final_verification_checks.{csv,md}`;
  - this report.
- **Revised:**
  - reports: `final_research_report.md`, `executive_summary.md`, `evaluation_results.md`
    (generator), `research_limitations.md`, `data_audit.md`, `data_sources.md`,
    `panel_construction.md`, `model_methodology.md`, `event_label_methodology.md`,
    `feature_engineering.md`, `final_audit_report.md` (M3 amendment), `decision_log.md`;
  - other files: `README.md`, `RUNS_INDEX.md`, the app template and builder, `labels.py` (docstring
    only), `run_pipeline.py`, `build_submission.py`, `tests/test_pipeline.py`.
- **No metric of any existing run changed.**
