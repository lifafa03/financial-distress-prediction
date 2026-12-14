# Feature Engineering Sensitivity and Feature-Group Ablation

**Date:** 14 December 2026.
**Code:** `src/evaluation/controlled_variants.py`, run `results/runs/controlled_variants_lag1_*`.
**Tables:**
- `results/tables/feature_group_ablation.csv`;
- `preprocessing_sensitivity.csv`;
- `winsor_clipping_by_outcome.csv`;
- `imputation_complete_case.csv`.

**Figure:** `results/figures/feature_group_ablation.png`.

## Purpose and safeguards

This is an **exploratory, explanatory analysis** (decision D-34). It asks which groups of the eleven
added features account for the improvement of the primary model (E4) over its baseline-feature
counterpart (E3). It is **not** used to select features. The primary 21-feature model is unchanged,
and no result here replaces a primary result.

**Controls:**
- Same model: the discrete-time logistic hazard, Plan A (unpenalized).
- Same splits:
  - training intervals with year ≤ *O*−1;
  - test rows of origin *O*, 2018–2025, lag 1;
  - training windows asserted to close before each origin.
- Same cohort: 6,583 test rows, 135 positives, 75 event institutions, identical for every
  configuration (asserted).
- Same preprocessing: train-fitted 1st/99th winsorizing, train-median imputation and standardization.
- Same metrics and the same paired institution-cluster bootstrap (B = 1,000, seed 42).
- **Reproduction check:** A5 reproduces the published E4 predictions and A0 the published E3
  predictions exactly (maximum absolute difference < 1e−9; asserted in code).

## Configurations

| ID | Features | Added to the 10 baseline features |
|---|---|---|
| A0 | 10 | none (= E3) |
| A1 | 13 | Profitability: core operating margin, 3-year margin volatility, 3-year cumulative core deficit |
| A2 | 13 | Balance sheet: liabilities / assets, unrestricted net assets / expenses, endowment / expenses |
| A3 | 12 | Growth and pricing: revenue–expense growth gap, tuition discount rate |
| A4 | 13 | Demand: 3-year fall-enrollment change, first-time-student change, 12-month headcount change |
| A5 | 21 | All eleven (= E4) |

## Results

| Config | AP (95% CI) | Δ AP vs A0 (95% CI) | Share of resamples Δ > 0 | Δ AP vs A5 (95% CI) | Brier | Δ Brier vs A0 (95% CI) | Top-10% precision | Capture A / B (of 75) |
|---|---|---|---|---|---|---|---|---|
| A0 baseline | 0.122 (0.079–0.192) | — | — | −0.111 to −0.008 | 0.01969 | — | 0.103 | 48 / 55 |
| A1 profitability | 0.117 (0.077–0.189) | −0.004 (−0.016 to 0.007) | 0.19 | −0.116 to −0.013 | 0.01975 | −0.0003 to 0.0003 | 0.110 | 51 / 57 |
| **A2 balance sheet** | **0.172 (0.114–0.255)** | **+0.050 (0.021 to 0.088)** | **1.00** | **−0.049 to 0.037** | **0.01881** | **−0.0017 to −0.00005** | **0.132** | **59 / 60** |
| A3 growth/pricing | 0.116 (0.076–0.188) | −0.005 (−0.014 to 0.002) | 0.08 | −0.115 to −0.015 | 0.01978 | −0.0001 to 0.0003 | 0.103 | 48 / 56 |
| A4 demand | 0.134 (0.089–0.213) | +0.013 (−0.015 to 0.046) | 0.84 | −0.082 to −0.011 | 0.01966 | −0.0008 to 0.0007 | 0.104 | 49 / 54 |
| A5 all 21 (= E4) | 0.177 (0.116–0.269) | +0.056 (0.008 to 0.111) | 0.99 | — | 0.01888 | −0.0021 to 0.0004 | 0.124 | 56 / 60 |

- Capture A: flagged at an origin whose two-year window contains the event.
- Capture B: flagged at any origin on or before the event (D-27).
- Prevalence: 0.0205.

## Interpretation

1. **The improvement is concentrated in the balance-sheet group.**
   - Adding leverage, unrestricted net assets / expenses and endowment / expenses alone raises AP
     by +0.050. The interval excludes zero, and the effect appears in 100% of resamples.
   - A2's AP is statistically indistinguishable from the full 21-feature model (Δ vs A5 −0.049 to
     0.037).
   - A2 is the only single group that also improves the Brier score: its interval lies just below
     zero.
2. **No other single group adds detectably to the baseline.**
   - Profitability and growth/pricing are flat or slightly negative. Their information overlaps
     with the baseline's total margin and deficit streak (|ρ| up to 0.80; see the data-quality audit
     §9).
   - Demand adds a small, uncertain amount (+0.013, −0.015 to 0.046). It overlaps with the
     baseline's enrollment level and decline streak.
3. **What this does and does not show.**
   - The balance-sheet group combines reserves (two ratios) and leverage (one ratio). The ablation
     does not separate them. Within the fitted model, the reserve ratios have stable signs, while
     leverage's sign is unstable across windows (data-quality audit §9).
   - The result supports the narrower statement that **balance-sheet position relative to spending
     carries most of the added ranking information**. It does not attribute the gain to reserves
     alone.
   - These are exploratory comparisons, without multiplicity adjustment, on 75 event institutions.
4. **Financial reading.** Annual flows (margins, growth, discounting) are noisy and already partly
   captured by the baseline's total margin. Accumulated stocks scaled by spending measure how long
   an institution can absorb losses. That is the quantity most directly related to the decision to
   close or to accept absorption. The ablation agrees with the coefficient results in direction,
   but it is the ablation, not the coefficients, that supports the group-level statement.
5. **Not used for selection.** A2 is not adopted as a model. Doing so would choose features on
   final test performance. The primary model remains A5 (E4), which was specified before
   evaluation.

## Preprocessing sensitivity (summary; details in `reports/final_data_quality_audit.md` §8)

| Variant | E4 AP | Δ vs primary (95% CI) | E1 AP | Δ vs primary (95% CI) |
|---|---|---|---|---|
| Primary (1/99 winsorizing, median imputation) | 0.177 | — | 0.110 | — |
| No winsorizing | 0.153 | −0.064 to 0.001 | 0.111 | −0.002 to 0.004 |
| 0.5/99.5 winsorizing | 0.172 | −0.017 to 0.006 | 0.110 | −0.004 to 0.003 |
| Endowment flag A coded as zero | 0.180 | −0.011 to 0.021 | 0.110 | −0.027 to 0.019 |

The primary result is robust to each variant. Winsorizing compresses the most extreme distress
values: events are clipped 4–11 times more often than non-events on the distress tail of enrollment
change, leverage and unrestricted net assets. Removing winsorizing nevertheless lowers AP and
worsens calibration for the linear hazard model. The primary preprocessing is retained, as specified
in advance, and the compression is disclosed.
