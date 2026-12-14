# Final Data-Quality Audit: Cleaning and Feature Engineering

**Date:** 14 December 2026.
**Scope:** the 21 features of the primary model, from raw IPEDS files to the modelling rows. The
model and feature set were frozen; no feature, dataset or model was added.

**Code:**
- `src/audit/data_quality.py`: the checks;
- `src/evaluation/controlled_variants.py`: the sensitivity analyses and the feature-group ablation.

**Outputs:**
- `results/tables/data_quality_summary.csv`: one row per check;
- `results/audit/dq_*.csv`: detail tables.

**Status codes:**
- PASS: meets the expectation.
- FLAG: disclosed or reviewed, but not an error in itself.
- FAIL: a verified error. **No check failed.**

## Summary

| Area | Result |
|---|---|
| Definitions vs dictionaries and raw data | All F2 code titles verified in every year (252/252 F2 code-years where the item exists). 1,600 of 1,600 feature values recomputed from the raw IPEDS CSVs match the stored features |
| Invalid values | No infinite values. No negative values in quantities that cannot be negative. No IPEDS special codes (−1/−2/−3) in numeric inputs. Zero denominators (5 rows) yield missing ratios |
| Missing vs zero | Blanks are missing, never zero. Implied zeros (flag Z, 131 rows) are kept as zeros. **Flag:** 468 institution-years whose endowment IPEDS marks "not applicable" (A) are treated as missing and imputed with the training median |
| Imputation flags | 99.1% of eligible institution-years report every core finance item. 0.09% have an NCES-imputed core item. 0.86% have no F2 record |
| Identifiers and joins | No duplicate keys in the panel, F2, EF or EFFY. Completions over CIPs equal the CIP-99 grand total in 100% of rows. Enrollment levels are internally consistent |
| Timing | Features for years ≤ *T* are identical when all data after *T* are deleted (*T* = 2015, 2018, 2021). No change feature bridges a missing year. No post-event rows |
| Definitions over 13 years | No definitional break. Year-to-year movements in total margin and tuition dependence follow investment returns (FY2021/FY2022); the movement in core margin follows temporary federal pandemic relief |
| Accounting identities | Assets − liabilities = net assets holds for all 10,878 rows with a balance sheet. 71 rows with negative net assets are retained as genuine distress observations |
| Winsorizing and imputation sensitivity | AP of the primary model is robust to each variant (every paired interval includes zero). **Flag:** winsorizing clips event rows 4–11 times more often than non-event rows at the distress tail |
| Collinearity | Maximum VIF 5.3. Condition number 6.1. Six pairs with \|ρ\| ≥ 0.6. Reserve ratios have stable signs; leverage and log endowment do not |
| Censoring | 13 December 2026. No event after it. No row with a window past 2026 treated as negative |

**Verified implementation errors requiring correction: none.** The primary model and all original
results are unchanged. Three findings are disclosed, with sensitivity analyses:
1. the endowment "not applicable" coding;
2. negative total revenue in the prior study's margin definition;
3. compression of extreme distress values by winsorizing.

## 1. Feature definitions against the IPEDS dictionaries and source data

**Dictionary titles.** Each IPEDS code's title was checked against every year's dictionary
(`reports/variable_dictionary.csv`): 651 of 667 code-years are verified. The 16 exceptions are
expected absences:
- F1SYSCOD in 2012;
- the FLAGS 2025 finance and enrollment fields;
- F2I05 before FY2020, an item that does not exist in those years and is not used.

**Long descriptions** (FY2024 dictionary) confirm the economic content assumed by each feature:

| Code | Dictionary content | Feature consequence |
|---|---|---|
| F2D16 | "Total revenues and investment return" includes investment return, hospital and independent operations | `operating_margin` (prior-study definition) is a total margin. `core_operating_margin` removes F2D10 |
| F2D01 / F2C08 | Net tuition and fees after allowances / institutional allowances | `tuition_discount_rate` = F2C08 / (F2D01 + F2C08) is allowances over gross tuition |
| F2A04 | Total unrestricted net assets | Includes net plant, so `unrestricted_na_to_expenses` is a solvency-based proxy, not cash liquidity |
| F2H02 | Endowment assets "for the institution and any of its foundations and other affiliated organizations" | Endowment can exceed the institution's own assets (1 row) |
| F2A06 | Sum of unrestricted and restricted net assets | Used in the accounting identity check |
| F2B04 | Revenues + expenses + **other changes** in net assets | Not an identity with F2D16 − F2E131 (§7) |

**Recomputation from raw files.** For 200 randomly drawn eligible institution-years, eight financial
features were recomputed directly from the raw F2 CSV inside each IPEDS ZIP, independently of the
extraction code: margin, tuition dependence, core margin, leverage, unrestricted net assets /
expenses, endowment / expenses, log endowment and discount rate. All 1,600 values match
(`dq_raw_recomputation.csv`). The revised (`_rv`) member was used for FY2012–FY2023 and the
provisional file for FY2024, as in the pipeline.

The enrollment and completions features are covered by:
- unit tests: EFALEVEL = 1 total, not a sum of levels; CIP parsing; ratio and streak features;
- the aggregation checks in §4.

## 2. Missing, invalid, zero and negative values (`dq_feature_profile.csv`)

| Check | Count | Treatment |
|---|---|---|
| Infinite feature values | 0 | — |
| Zero denominators | Zero total completions in 3 rows (affecting the three program shares) and zero total assets in 2 rows | Safe division returns missing; no epsilon |
| Negative total revenue (F2D16 < 0) | 16 rows | **Flag.** Large investment losses make F2D16 negative. The prior study's `operating_margin` and `tuition_dependence` divide by it, so the sign of these ratios inverts. The baseline definition is reproduced unchanged for comparability; winsorizing bounds these values. The enhanced core margin divides by core revenue (F2D16 − F2D10), which is positive in every eligible row A controlled sensitivity analysis treating both ratios as missing (D-36) leaves E4's AP unchanged and moves E1's by −0.004 (−0.013 to 0.002). |
| Negative values in assets, liabilities, expenses, endowment, enrollment, completions | 0 | — |
| Negative unrestricted (342) or total (71) net assets | Retained | Genuine distress observations |
| Extreme ratios (beyond the pooled 1st/99th percentiles) | 0–218 per feature | Retained in the data; bounded only inside each training fit (§8) |

**Missing features.** 29.5% of eligible institution-years have at least one enhanced feature
missing. This is mainly because the three-year features are undefined in the first panel years by
construction. In the evaluated test rows, the share is 6.6%, the same for events (6.7%) and
non-events (6.6%) (`imputation_complete_case.csv`).

## 3. IPEDS missing-value conventions and imputation flags

IPEDS complete data files leave missing numeric values blank and record status in an X-flag per
variable. Blanks are read as missing, never as zero, and no −1/−2/−3 codes occur in the numeric
inputs (`dq_special_codes.csv`).

| Flag (FY2024 dictionary) | Meaning | Eligible institution-years (core F2 items) |
|---|---|---|
| R | Reported | 99.1% of rows for total revenue |
| Z | Implied zero | Kept as 0: investment return 117, tuition allowances 14 |
| A | Not applicable | **Endowment: 468 rows, 104 institutions** |
| C | Analyst corrected | ≤ 9 rows per item |
| N, P | Imputed (nearest neighbour, carry forward) | ≤ 3 rows per item |
| (no F2 record) | — | 94 rows (0.86%) |

- **Share NCES-imputed.** 10 eligible institution-years (0.09%) have any core finance item imputed by
  NCES (flags B–P). The maximum in any year is 0.36% (`dq_imputation_by_year.csv`). Imputed values
  are used as published.
- **Endowment "not applicable" (flag A) — finding D-33.** These rows have a blank F2H02. The pipeline
  treats them as missing, then imputes the training median inside each fit. The evidence indicates
  that most are genuine zero endowments:
  - median long-term investments of $2,396, against $42.3 million for reporting institutions;
  - a two-year event rate of 3.4%, against 1.7%.

  Median imputation therefore assigns a typical endowment to institutions that have none,
  attenuating a distress signal. This reproduces the prior study's convention, so it is not an
  implementation error. It was tested as a sensitivity analysis (§8, P3): coding these rows as zero
  changes AP by +0.003 for E4 (95% CI −0.011 to 0.021) and −0.000 for E1 (−0.027 to 0.019). E1's
  top-10% capture rises from 40 to 47 (A) and from 47 to 54 (B). The primary specification is
  retained and the finding disclosed. 42 of the 104 institutions report an endowment in other
  years.

## 4. Identifiers, joins and aggregation

| Check | Result |
|---|---|
| Duplicate (unitid, year) in panel; (unitid, fiscal year) in F2; (unitid, year) in EF and EFFY | 0 in each |
| HD → F2 / EF / C_A / EFFY match rates, 2012–2024 | F2 0.950–0.958 (non-matches are mainly finance child records and non-respondents); EF 0.973–0.988; C_A 0.978–0.992; EFFY 0.978–0.992 (`merge_diagnostics.csv`) |
| Completions: first-major totals over CIPs (CIP 99 excluded) vs the CIP-99 grand total | Equal in 10,892 of 10,892 rows |
| Fall enrollment | EFALEVEL = 1 (all students), unique per institution-year; never a sum of levels |
| Undergraduates > total; first-time > undergraduates | 0 rows each |
| Joins | All validated 1:1 on (unitid, year) |

Re-identified institutions (NEWID) are handled in event classification (D-07), not merged.

## 5. Future information, bridged gaps and post-event observations

- **Look-ahead test.** All features were rebuilt from a panel truncated at *T* = 2015, 2018 and 2021.
  Features for every year ≤ *T* are identical to those built from the full panel. No feature uses
  data dated after its covariate year.
- **Gaps.** Lags are taken on the calendar year, not the previous observation. None of the 9
  institution-years that follow a missing year has a one-year change feature defined. Three-year
  features require all three years; streaks restart after a gap (D-21).
- **Post-event rows.** 0 risk rows have an origin after the institution's event.
- **Lag.** Under lag 1, the covariate year is always origin − 2.

## 6. Consistency of accounting definitions across 13 fiscal years

- All F2 code titles are unchanged FY2012–FY2024 (§1). The same FASB form (F2) is used throughout.
- Cross-sectional medians by year (`dq_median_by_year.csv`) show no break attributable to a
  definition change:
  - liabilities / assets, unrestricted net assets / expenses, endowment / expenses and discount rate
    move by at most 0.21 IQR per year;
  - total margin (1.75 IQR, FY2022) and tuition dependence (0.61 IQR, FY2021) move with investment
    returns included in F2D16;
  - core margin (0.51 IQR, FY2023) falls as federal grants revert. Federal grants as a share of core
    revenue: median 1.2% in 2019, 9.0% in 2022 and 2.6% in 2023 (`dq_federal_grants_share_by_year.csv`).
    This is consistent with temporary federal pandemic relief.
- **F2I05** (expendable net assets) exists only from FY2020 and is not used.

## 7. Accounting identities (`dq_accounting_flags.csv`; observations flagged, never deleted)

| Check | Rows flagged (of 10,878 with a balance sheet) | Reading |
|---|---|---|
| F2A02 − F2A03 = F2A06 (tolerance max($1k, 0.5% of assets)) | 0 | Identity holds |
| Unrestricted net assets > total net assets | 0 | — |
| F2B04 ≠ F2D16 − F2E131 by more than 2% of expenses | 1,822 | Expected: F2B04 includes "other changes in net assets" |
| Endowment > total assets | 1 | F2H02 includes affiliated foundations |
| Liabilities > assets | 71 | Genuine negative net assets; retained |

## 8. Imputation and winsorizing sensitivity

Each variant changes one element of the primary specification. All use identical splits, cohorts,
models and metrics (`preprocessing_sensitivity.csv`). The primary configuration reproduces the
published E4 and E1 predictions exactly (asserted).

| Variant | E4 AP (Δ vs primary, 95% CI) | E1 AP (Δ vs primary, 95% CI) |
|---|---|---|
| P0 primary: train 1/99 winsorizing, train-median imputation | 0.177 | 0.110 |
| P1 no winsorizing | 0.153 (−0.064 to 0.001) | 0.111 (−0.002 to 0.004) |
| P2 0.5/99.5 winsorizing | 0.172 (−0.017 to 0.006) | 0.110 (−0.004 to 0.003) |
| P3 endowment flag A coded as 0 | 0.180 (−0.011 to 0.021) | 0.110 (−0.027 to 0.019) |
| Complete-case test rows only (descriptive) | 0.174 on 6,146 rows | 0.124 on 6,338 rows |

**Are genuine distress observations suppressed?** Partly, in magnitude, though not in ranking.
- At the training-fitted bounds, event rows are clipped far more often than non-event rows on the
  distress side of the distribution (`winsor_clipping_by_outcome.csv`):
  - 3-year enrollment change, low tail: 9.6% vs 0.8%;
  - liabilities / assets, high tail: 8.9% vs 0.8%;
  - unrestricted net assets / expenses, low tail: 6.7% vs 0.9%;
  - 12-month enrollment change, low tail: 7.4% vs 1.2%.
- Clipping compresses how extreme these institutions appear but keeps them at the top of the
  distribution.
- For the linear-logit hazard model, removing winsorizing lowers AP (0.153 vs 0.177). Unbounded
  extremes have high leverage on the coefficients, and calibration worsens (Brier difference, 95% CI +0.0003 to +0.0025).
- The tree-based E1 is insensitive, as expected.
- The 1/99 rule is retained. It was fixed before evaluation, is applied only inside training data,
  and was not selected by these results. The compression is disclosed as a limitation.

## 9. Multicollinearity and coefficient stability

- **VIF** (`vif_enhanced_lag1.csv`): maximum 5.3 (core operating margin). Values above 4: log
  endowment, endowment / expenses, core margin.
- **Condition number** of the standardized enhanced design: 6.1.
- **Pairs with |Spearman ρ| ≥ 0.6:**
  - log endowment ~ endowment / expenses (0.87);
  - operating margin ~ deficit streak (−0.80);
  - core margin ~ 3-year cumulative core deficit (0.79);
  - enrollment-decline streak ~ 3-year enrollment change (−0.67);
  - liabilities / assets ~ unrestricted net assets / expenses (−0.65);
  - 3-year ~ 12-month enrollment change (0.63).
- **Stability across 10 rolling training windows** (`dq_coefficient_stability_summary.csv`):

| Behaviour | Features | Same sign in |
|---|---|---|
| Stable | Unrestricted net assets / expenses; CI excludes zero in 7/10 windows | 10/10 |
| Stable | Endowment / expenses; CI excludes zero in 9/10 | 10/10 |
| Stable | Operating margin, cumulative core deficit, log enrollment | 10/10 |
| Unstable | Core margin | 7/10 |
| Unstable | Liabilities / assets, log endowment | 5/10 |

The unstable features are collinear with the reserve ratios. Their individual coefficients are not
interpreted; the correlated financial predictors should be read jointly. The feature-group ablation
(`reports/feature_engineering_sensitivity.md`) evaluates them as a group.

## 10. Administrative censoring and follow-up

- The censoring date is 13 December 2026 (D-25). No verified event is dated after it.
- No row whose two-year window ends after 2026 is treated as a known negative. The regression test
  `test_window_beyond_analysis_year_not_known_negative` covers this.
- 799 of 804 origin-2025 rows are known; the 5 unknown have pending announced events or left IPEDS.
- Correcting the censoring date changed no label (`results/audit/label_diff_D25.md`).

## Conclusion

The cleaning and feature pipeline reproduces the published IPEDS values exactly, uses no future
information, does not bridge gaps, and respects accounting identities. No implementation error
requiring correction was found, so the primary model and results stand. Three properties of the data
treatment are disclosed:
1. endowment "not applicable" is imputed, not set to zero;
2. 16 negative-revenue rows invert the prior study's margin ratios;
3. winsorizing compresses the most extreme distress values.

The primary conclusions are robust to each in the sensitivity analyses.
