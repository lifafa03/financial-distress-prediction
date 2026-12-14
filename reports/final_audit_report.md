# Final Pre-Submission Audit Report

**Study:** Predicting Financial Distress in Private Nonprofit Colleges: a replication of Nischal (2026)
with a discrete-time hazard extension.
**Audit dates:** 13–14 December 2026. **Analysis (censoring) date:** 13 December 2026.
**Scope frozen:** no new models, features or datasets were introduced during the audit. E5 was not run.

## 1. Summary

The audit re-examined every reported result, label, cohort, citation and claim. The model
configurations were frozen. Corrections were limited to verified errors in implementation, wording
and documentation. All affected outputs were regenerated in a clean environment with new run IDs, and
superseded runs were kept.

| Class | Count | Effect on reported numbers |
|---|---|---|
| Critical | 0 | — |
| Major | 6 | Wording, definitions, citations and the censoring rule. No reported metric changed. |
| Minor | 10 | Documentation, provenance and reproducibility of descriptive tables. |
| Passed | 15 checks, plus the data-quality audit (§4a) | — |

**No reported performance metric changed as a result of the audit.** Labels after the censoring
correction are identical to those before it (`results/audit/label_diff_D25.md`). The clean-environment
rerun reproduced the out-of-time predictions bit for bit. What changed is how the results are
described: capture definitions, the timing design, the comparison with the prior study and the
feature attribution. New outputs were also added: the sensitivity analysis excluding the 2025 origin
(D-26), a CI for E3b (D-30) and the audit tables.

**Current runs** (`results/runs/RUNS_INDEX.md`):

| Run | Role |
|---|---|
| `lag1_20261214_000632` | Primary (lag 1) |
| `lag0_20261214_000715` | Comparison (lag 0) |
| `ablation_overlap_lag0_20261214_000850` | Ablation |
| `ablation_overlap_lag1_20261214_000906` | Ablation |

## 2. Critical findings

None. No error was found that invalidates a reported result. Specifically, no leakage was found in
the rolling-origin evaluation, no label or cohort error, and no metric that differs from its
independent recomputation (§5).

## 3. Major findings (all corrected)

**M1. Administrative censoring date (D-25).**
- **Finding:** Institutions in HD2025 without an event were assumed event-free through 31 December
  2026, after the 13 December 2026 analysis date. Those 18 days cannot have been observed.
- **Correction:** Follow-up now ends at 13 December 2026. The origin-2025 window is evaluated as
  observed to that date (`window2_obs_end`, `window2_truncated`). Windows of institutions with
  pending announced events that run past the analysis date are unknown. Events after the analysis
  date are excluded.
- **Effect:** No label changed. No verified event falls between 13 and 31 December 2026, and the two
  pending institutions were already unknown (`label_diff_D25.md`). A sensitivity analysis excluding
  the 2025 origin was added (D-26, §6).

**M2. Two different institution-capture definitions reported under one name (D-27).**
- **Finding:** The abstract's "56 of 75 flagged before their event" counted an institution only when
  it was flagged at an origin whose two-year window contains the event (definition A). The lead-time
  figure of 60 of 75 counted a flag at any earlier origin (definition B). The missed-events table and
  the merger/closure split (6/14 vs 9/61) used B without saying so. `evaluation_results.md`
  described the A column with B's wording. E1's 40/75 (A) and 47/75 (B) had the same problem.
- **Correction:** Both definitions are computed in `metrics.py`, named in every table, figure and
  report, and broken down by event type (`capture_by_definition.csv`). Figure 12 is titled as
  definition A and Figure 15 as definition B. Missed-event tables state both.

**M3. "Real-time" description of the primary design (D-28).**
- **Finding:** The primary design was described as using "only data public at the time" and as "the
  honest real-time estimate".
- **Evidence:** The NCES IPEDS Data Release Schedule shows that Spring-collection data (finance, fall
  enrollment) are first released as provisional data between November *t*+1 and January *t*+2, and
  as final data about a year later. The study uses final (`_rv`) values where available (D-01). The
  origin therefore matches provisional availability, but the values do not.
- **Correction:** The design is now described as a *publication-lag-adjusted retrospective
  evaluation* in all reports, the app and code docstrings. The schedule covers collection years from
  2018-19 onward; earlier years were not audited.
- **Amended by the final methodological verification (D-37):** the statement that provisional data
  were released "between November *t*+1 and January *t*+2" was not fully supported. The current
  schedule shows only each collection's latest status, so it documents one provisional Spring release
  (FY2024: 6 January 2026, five days after the 1 January *t*+2 origin) and final releases for
  FY2018–FY2023. The origin is now described as an approximate publication-lag convention.

**M4. Characterization of the prior study's rolling-origin result (D-29).**
- **Finding:** The reports stated that the prior study's rolling-origin performance "is not
  attainable in real time". The evidence supports a narrower claim.
- **Evidence, from the prior code** (`Integrated_Institution_Step6.ipynb`, cell 4):
  - `tr, te = d[d.year <= org], d[d.year == org+1]`.
  - `Integrated_Institution_Step4.ipynb`, cell 2: `target = 1` if the event occurs 1–2 years after
    the row year.
  - The latest training rows (year `org`) therefore carry outcomes for `org`+1 and `org`+2, and the
    test rows (year `org`+1) are scored on `org`+2 and `org`+3. An event in `org`+2 is a positive in
    both training and test for the same institution.
  - In the ablation on identical test rows, this cutoff raises AP for the replicated model (§6). Its
    mean per-origin AP comes close to the prior study's reported 0.2385.
- **Nuance:** Whether the overlap constitutes look-ahead depends on the prediction date assumed:
  - If predictions are made at the start of `org`+2, the training outcomes for `org`+2 are not yet
    observable.
  - If predictions are made after those outcomes are known, the first year of the test window has
    already passed.
  - In either case, the rolling score does not measure forecasting of outcomes unobserved at
    training time.
- **Correction:** The neutral description above replaces the earlier wording in every report and the
  app.

**M5. Attribution of the improvement to reserves (D-32).**
- **Finding:** The headline "Reserves, not the model, drive early warning" and the statement that "the
  gain comes mainly from balance-sheet features" attributed the improvement to reserves. No
  feature-group ablation was run.
- **Correction:** The improvement is attributed to the enhanced feature set as a whole. Reserve ratios
  are described as the strongest associations in the fitted hazard model, not as the source of the
  gain.
- **Follow-up (D-34):** a feature-group ablation was then run as an exploratory analysis, using the
  same model, splits, cohort and preprocessing. Only the balance-sheet group improves on the
  baseline: ΔAP +0.050 (0.021–0.088). It is statistically indistinguishable from all 21 features.
  The supported statement is that balance-sheet position relative to spending (reserves and
  leverage together) carries most of the added information
  (`reports/feature_engineering_sensitivity.md`).

**M6. Citation errors (D-31).** Each reference was checked against its original publication.
- "Kelchen & Evans (2024)", carried over from the prior study's reference list, could not be located.
  The work with that title is a single-authored article: Kelchen, R. (2025), *Journal of
  Postsecondary Student Success*, 4(3), 1–29, https://doi.org/10.33009/fsop_jpss137331. The reference
  was corrected.
- Kelchen (2020) is dated 23 November 2020 and its URL was added.
- Pedregosa et al. (2011) is JMLR 12(85).
- Lundberg & Lee (2017) is cited without page numbers, which the proceedings do not assign.
- DOIs were added where they exist.

## 4. Minor findings (all corrected or disclosed)

| ID | Finding | Action |
|---|---|---|
| m1 | E3b was reported without a bootstrap CI | Added to the bootstrap set (D-30). Paired bootstrap now asserts identical rows and labels for every model |
| m2 | An intermediate version of the censoring fix marked origin-2026 rows (window 2026–2027) as known negatives. No evaluation used them, because every consumer filters on the nominal window end, but the stored label file was wrong | Detected by the label comparison before any reported run. Fixed (truncation allowed only for windows ending in 2026); regression test added. The partial run `lag1_20261214_000320` is marked ABORTED |
| m3 | The "missed institutions had mid-range reserves" percentiles were computed ad hoc and were not reproducible from the pipeline | Now generated by `error_analysis.py` (`reserve_percentiles_captured_vs_missed_E4.csv`) for both definitions |
| m4 | 24 layer-2 events (prior-study adjudications) carry no source URL | Public sources located for the 11 dated 2018 or later (`event_source_supplement.csv`). All are in the recorded calendar year, so no label changes. Pre-2018 layer-2 events affect training only; disclosed |
| m5 | Wheelock College's recorded date (30 June 2018) differs from the documented merger date (1 June 2018) | Same calendar year, so no label effect. Documented; the event file is left unchanged to keep the frozen inputs |
| m6 | 6 events have a last HD year more than one year from the event year (e.g. Mills College and Pacific Northwest College of Art continue to report to IPEDS after absorption) | Reviewed. These reflect IPEDS reporting practice, not date errors. Rows after the event are excluded |
| m7 | The bootstrap holds the fitted models fixed, and per-origin AP has no CIs | Disclosed in methods and limitations |
| m8 | `evaluation_results.md` was hand-transcribed | Now generated from the run files (`src/reporting/write_evaluation_results.py`); wording that states whether an interval excludes zero is computed |
| m9 | Code docstrings and the app still said "real-time" | Revised (labels.py, app template) |
| m10 | The README test count (29) was out of date | Updated after the new tests |

## 4a. Data-quality audit of cleaning and feature engineering (D-33)

A targeted audit of the 21 features (`reports/final_data_quality_audit.md`;
`results/tables/data_quality_summary.csv`) found **no verified implementation error**. No check
failed. Verified properties:
- 1,600 of 1,600 sampled feature values recomputed from the raw IPEDS files match;
- every F2 code title is consistent across all 13 fiscal years;
- no special codes, infinite values or invalid negatives;
- blanks are never coerced to zero;
- 0.09% of rows contain an NCES-imputed core item;
- no duplicate keys, and completions aggregate exactly to the IPEDS grand total;
- features are unchanged when later data are removed; no gap is bridged and no post-event row is
  used;
- assets − liabilities = net assets in every row.

Three data treatments are disclosed, with sensitivity analyses showing that the primary
conclusions are robust:

| ID | Finding | Sensitivity (E4 ΔAP, 95% CI) |
|---|---|---|
| D1 | Endowment flagged "not applicable" (468 institution-years) is median-imputed, although most appear to be genuine zeros | Coded as zero: −0.011 to 0.021 |
| D2 | 16 negative-revenue rows invert the prior study's margin and tuition-dependence ratios | Bounded by winsorizing; definition kept for replication fidelity |
| D3 | Winsorizing clips event rows 4–11 times more often than non-events on the distress tail | No winsorizing: −0.064 to 0.001; 0.5/99.5: −0.017 to 0.006 |

## 5. Verification results (passed)

| # | Audit item | Method | Result |
|---|---|---|---|
| P1 | Every reported metric against saved predictions | `src/audit/verify_results.py` recomputes AP, ROC-AUC, Brier, prevalence, counts, top-k precision and recall, both capture definitions, calibration deciles and per-origin AP from first principles, without the project's metric code | Primary run: 226 of 226 checks passed; comparison run: 229 of 229 |
| P2 | Leakage in this study's rolling-origin design | Training windows from `rolling_splits.csv`: the latest HGB training window ends 31 Dec *O*−1, and the latest hazard interval ends 31 Dec *O*−1, for every origin; runtime assertions; unit tests | Passed |
| P3 | Leakage finding against the prior code | Read `Integrated_Institution_Step4/Step6` notebooks (M4) | Mechanism confirmed; wording revised |
| P4 | Outcome windows and origins | Labels re-derived from `verified_events.csv` and the window rule for every test row | 0 mismatches |
| P5 | Right censoring, incomplete follow-up, 2024/2025 cohorts | Origin 2024 (window 2024–2025) is fully observed: 815 of 817 rows known; 2 unknown, lost to follow-up. Origin 2025 is observed to 13 Dec 2026: 799 of 804 rows known; 5 unknown, of which 2 have pending announced events and 3 left IPEDS without a verified event. No evaluable row has an unobserved outcome treated as negative | Passed; sensitivity analysis added |
| P6 | CIs and repeated observations | Bootstrap resamples institutions with all their rows (cluster bootstrap); paired differences use identical resamples. Re-run with a different seed | Interval bounds stable; E4−E1 lower bound positive under both seeds |
| P7 | Feature definitions against IPEDS dictionaries | Each IPEDS code's title checked in every year's dictionary (`variable_dictionary.csv`) | 651 of 667 verified. 16 are expected absences: F1SYSCOD in 2012, the FLAGS 2025 finance and enrollment fields, and F2I05 before FY2020 |
| P8 | Event labels, effective dates, unitids, sources | `src/audit/audit_events.py`: unitid in HD, name match, date ≤ analysis date, successor in HD, duplicates, event types | 237/237 pass on unitid, name, date, successor, type and duplicates. Provenance and IPEDS-reporting flags in m4–m6 |
| P9 | Evaluation cohort consistency | Identical (unitid, origin, label) rows for all six models, asserted at bootstrap time; the ablation's O−2 arm reproduces E1 exactly | Passed |
| P10 | Calibration and top-decile calculations | Recomputed (P1) | Passed |
| P11 | Citations | Each reference checked against the publisher or DOI record (M6) | Corrected |
| P12 | Reproducibility from a clean environment | New virtual environment from `requirements.lock.txt` (uv; Python 3.12), then `run_pipeline.py` from the audit step onward (`results/logs/clean_env_full_run_20261214.log`) | Completed (exit 0). Labels identical to the pre-correction snapshot; out-of-time predictions of all six models bit-identical to the pre-audit run; all bootstrap intervals identical |
| P13 | Automated tests | `pytest` | 37 passed (29 before the audit; new tests cover censoring, truncated windows, pending events, both capture definitions, cohort identity and the variant preprocessing) |
| P14 | Prior-study figures used for comparison | Read from the frozen `table1.json` (7 August 2026) | Match the reported values |
| P15 | Naming policy for operating institutions | Reports, figures and app checked: no operating institution is named as at risk (D-24) | Passed |

## 6. Results after the audit

The numbers are unchanged from the pre-audit runs. They are restated here with their definitions.

| Quantity (lag 1, 6,583 rows, 135 positives, 75 event institutions) | E1 | E4 |
|---|---|---|
| Average precision (95% CI) | 0.110 (0.070–0.174) | 0.177 (0.116–0.269) |
| Paired Δ AP, E4 − E1 | — | +0.067 (0.008 to 0.140) |
| Capture A, top 10% (in window) | 40 / 75 | 56 / 75 |
| Capture B, top 10% (any prior flag) | 47 / 75 | 60 / 75 |
| Top-10% row precision | 0.091 | 0.124 |
| AP excluding origin 2025 (5,784 rows) | 0.121 (0.071–0.205) | 0.197 (0.128–0.293) |
| Paired Δ AP excluding 2025 | — | 0.001 to 0.163 |

Under lag 0 (the prior study's timing), the E4 − E1 interval is −0.003 to 0.120. Full tables:
`reports/evaluation_results.md`.

## 7. Review of claims in the report

| Earlier claim | Status | Current wording |
|---|---|---|
| "Every forecast uses only data public at the time" / "real-time" | Overstated (M3) | Publication-lag-adjusted retrospective evaluation |
| "That reported performance is therefore not attainable in real time" | Unsupported as stated (M4) | Overlapping outcome windows; measured effect in the ablation; depends on the assumed prediction date |
| "The gain comes mainly from balance-sheet features" | Unsupported without an ablation (M5) | The enhanced feature set improves ranking; reserve ratios are the strongest associations |
| "56 of 75 flagged before their event … median lead 3.3 years" | Mixed definitions (M2) | 56/75 in-window (A); 60/75 any prior flag (B); lead time uses B |
| "6 of 14 mergers missed, 9 of 61 closures" | Definition not stated (M2) | Stated for both definitions |
| "Achievable accuracy is roughly 30–40% lower than the prior study's figure" | Compared different populations and origins | Removed. Only the paired ablation is used to quantify the cutoff effect |
| "Kelchen and Evans (2024)" | Citation not located (M6) | Kelchen (2025) |
| "Institutions … were never in the top 10% before their event" | Definition B, unlabelled | Labelled |

Limitations added or sharpened: provisional vs final vintage; FY2025/FY2026 data absent; censoring
and truncation of the 2025 cohort; event provenance; scope of the bootstrap; no feature-group
ablation; E5 as future research (`research_limitations.md`).

## 8. E5 (regulatory indicators)

E5 was not run. Integrating heightened cash monitoring status and financial responsibility composite
scores requires a historical, point-in-time panel: what was published as of each forecast origin.
The coverage available to this study was insufficient to build that panel without look-ahead. E5 is
documented as future research.

## 9. Reproducibility

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.lock.txt --python .venv/bin/python
.venv/bin/python run_pipeline.py                 # audit → … → verify → event_audit → report → tests → app
.venv/bin/python -m src.audit.verify_results     # independent recomputation only
.venv/bin/python -m src.reporting.build_submission
```

The raw IPEDS ZIPs are read from `~/Downloads`, as configured in `configs/research_config.yaml`. They
are public NCES files and are not redistributed. Every modelling run writes to a new timestamped
folder.

**Superseded runs, kept for audit:**
- `lag1_20261213_213415` and `lag0_20261213_213732` (D-21);
- `lag1_20261213_230746`, `lag0_20261213_230904` and the `ablation_overlap_*_20261213_*` runs
  (pre-audit; identical predictions);
- `lag1_20261214_000320` (aborted, m2).
