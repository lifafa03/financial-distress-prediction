# Phase 4: Feature Engineering

Code: `src/features/build_features.py`. Definitions: `results/tables/feature_definitions.csv`.
Coverage: `results/tables/feature_coverage.csv`. Outputs: `data/processed/baseline_features.parquet`,
`data/processed/enhanced_features.parquet`.

## 1. Rules applied to every feature

1. **No future information.** A feature for panel year *t* uses observations dated ≤ *t* only. A unit
   test changes the year-2020 values and confirms that no feature for 2015–2019 changes.
2. **Calendar-year lags.** Lags are merged on (`unitid`, `year` − *k*). If year *t*−*k* is absent the
   lag is missing; it is never bridged with an earlier observation. Streaks restart after a gap (D-21).
3. **Safe division.** Division by zero or a missing denominator gives NaN; no epsilon is added. Signs are
   preserved.
4. **No transformation at this stage.** Winsorizing (1st/99th percentile), median imputation and
   standardization are fitted inside each training set only (`src/models/models.py`, `Prep`; D-13).

## 2. Baseline set (10 features, reproducing the prior study)

| Feature | Definition (IPEDS codes) |
|---|---|
| `operating_margin` | (F2D16 − F2E131) / F2D16. F2D16 includes investment return, so this is a **total** margin. |
| `tuition_dependence` | F2D01 / F2D16 |
| `log_endowment` | ln(1 + max(F2H02, 0)) |
| `stem_share`, `business_share`, `health_share` | First-major completions in the CIP bucket / all first-major completions (CIP 99 excluded). STEM = DHS list plus series 14, 26, 27, 40. |
| `log_enrollment` | ln(1 + fall headcount, EFALEVEL=1) |
| `enroll_decline_streak` | Consecutive years up to *t* with fall enrollment below the prior year. 0 in the first observed year and after a gap. |
| `deficit_streak` | Consecutive years up to *t* with F2D16 − F2E131 < 0 |
| `net_tuition_per_student` | F2D01 / fall headcount (USD) |

## 3. Enhanced set (11 new features; 21 in total, D-12)

| Group | Feature | Definition |
|---|---|---|
| Profitability | `core_operating_margin` | (F2D16 − F2D10 − F2E131) / (F2D16 − F2D10): an investment-return-excluded profitability proxy (not a GAAP operating margin; F2 has no operating/nonoperating split for FASB reporters); missing when core revenue ≤ 0 |
| | `core_margin_volatility_3y` | Std. dev. of the core margin over *t*−2..*t* (all 3 years required) |
| | `cumulative_core_deficit_3y` | Σ over *t*−2..*t* of (core revenue − expenses) / expenses at *t* |
| Leverage | `liabilities_to_assets` | F2A03 / F2A02 |
| Liquidity **proxy** | `unrestricted_na_to_expenses` | F2A04 / F2E131. Unrestricted net assets include net plant, so this measures solvency-based available resources, not cash. |
| Cushion | `endowment_to_expenses` | F2H02 / F2E131 |
| Growth | `revenue_expense_growth_gap` | Δ ln(core revenue) − Δ ln(F2E131), *t* vs *t*−1 |
| Pricing | `tuition_discount_rate` | F2C08 / (F2D01 + F2C08) |
| Demand | `enroll_change_3y` | ln(fall *t* / fall *t*−3) |
| | `first_time_change_1y` | ln((1 + first-time *t*) / (1 + first-time *t*−1)), EFALEVEL=4 |
| | `annual_enrollment_change_1y` | ln(EFFY *t* / EFFY *t*−1): 12-month headcount, kept separate from fall |

**Not built, and why:**
- **Cash and current ratios:** not collected on F2.
- **Expendable net assets (`F2I05`):** FY2020+ only.
- **12-month FTE (`DRVEF12`):** 2021+ only.
- **Finance-missingness indicator:** under lag 0, missing FY *t* finance can result from a closure after
  the origin (outcome leakage, D-14).

## 4. Coverage (share of eligible institution-years with a value)

| Feature | 2012 | 2013 | 2014 | 2015 | 2018 | 2024 |
|---|---|---|---|---|---|---|
| Single-year finance ratios | 1.00 | 1.00 | 0.997 | 0.978 | 0.992 | 0.987 |
| Endowment features | 0.94 | 0.95 | 0.94 | 0.93 | 0.96 | 0.94 |
| 3-year core volatility / deficit | 0 | 0 | 0.99 | 0.97 | 0.99 | 0.98 |
| `enroll_change_3y` | 0 | 0 | 0 | 0.97 | 0.98 | 0.98 |
| 1-year changes | 0 | 0.98–1.00 | 0.97–1.00 | 0.95–0.98 | 0.97–0.99 | 0.96–0.98 |

The trend features are undefined in the first panel years by construction (Figure 4). In the
earliest training windows they are imputed with the training median, so they carry no information
there.

## 5. Collinearity

Spearman correlations are in `results/tables/feature_correlation_spearman.csv` (Figure 6). Correlations
with |ρ| ≥ 0.6:
- `log_endowment` vs `endowment_to_expenses`: 0.87;
- `operating_margin` vs `deficit_streak`: −0.79;
- `core_operating_margin` vs `cumulative_core_deficit_3y`: 0.79;
- `enroll_decline_streak` vs `enroll_change_3y`: −0.67;
- `liabilities_to_assets` vs `unrestricted_na_to_expenses`: −0.65.

Variance inflation factors (enhanced set, `vif_enhanced_lag1.csv`) are all below 5.4. The largest are
`core_operating_margin` 5.3, `log_endowment` 4.2 and `endowment_to_expenses` 4.2. Individual coefficients
of correlated pairs should therefore be read together, not separately.


## Audit and sensitivity (14 December 2026)

The 21 definitions were re-verified against the IPEDS dictionaries and recomputed from the raw files
(`reports/final_data_quality_audit.md`). An exploratory feature-group ablation and preprocessing
sensitivity analyses are reported in `reports/feature_engineering_sensitivity.md`. The definitions above
are unchanged.
