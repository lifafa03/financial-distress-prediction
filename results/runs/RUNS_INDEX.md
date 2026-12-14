# Run index

| Run ID | Lag | Status |
|---|---|---|
| lag1_20261213_213415 | 1 | SUPERSEDED: enrollment-decline streak returned NaN after a gap year (decision D-21). Kept for audit. |
| lag0_20261213_213732 | 0 | SUPERSEDED: same reason. |
| lag1_20261213_230746 | 1 | SUPERSEDED by the pre-submission audit (censoring D-25, added outputs D-26/D-27/D-30). Predictions identical to the current run. |
| lag0_20261213_230904 | 0 | SUPERSEDED by the pre-submission audit. Predictions identical to the current run. |
| ablation_overlap_lag0_20261213_231358 | 0 | SUPERSEDED (pre-audit) ablation. |
| ablation_overlap_lag1_20261213_231407 | 1 | SUPERSEDED (pre-audit) ablation. |
| lag1_20261214_000320 | 1 | ABORTED: stopped during the audit; intermediate censoring fix mislabelled origin-2026 rows (audit finding m2). Not used. |
| lag1_20261214_000632 | 1 | **CURRENT primary run** (clean environment from requirements.lock.txt; censoring 13 Dec 2026). |
| lag0_20261214_000715 | 0 | **CURRENT comparison run.** |
| ablation_overlap_lag0_20261214_000850 | 0 | **CURRENT** ablation: E1 with the prior study's training cut-off (origin ≤ O−1) vs this study's (≤ O−2). Diagnostic only. |
| ablation_overlap_lag1_20261214_000906 | 1 | **CURRENT** ablation, primary timing. |
| controlled_variants_lag1_20261214_001421 | 1 | **CURRENT** exploratory feature-group ablation (A0–A5) and preprocessing sensitivity (D-33, D-34); A5/A0/P0 reproduce E4/E3/E1 exactly. Not used for selection. |
| negative_revenue_lag1_20261214_031442 | 1 | **CURRENT** negative-revenue sensitivity (D-36): operating margin and tuition dependence missing where total revenue ≤ 0, E1 and E4; primary configurations reproduce the published predictions exactly. |

Two earlier lag-1 attempts crashed before writing any files (scikit-learn 1.10 API change, then an
all-missing feature in the earliest training window). Their empty folders were removed.
