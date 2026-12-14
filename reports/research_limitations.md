# Research Limitations

Revised after the pre-submission audit (`reports/final_audit_report.md`). Numbers are from the current
runs listed in `reports/evaluation_results.md`.

## Design and data vintage

1. **Publication-lag-adjusted retrospective evaluation, not a real-time simulation (D-01, D-28,
   D-37).** The primary origin (1 January *t*+2) is an approximate publication-lag convention, not a
   guaranteed availability date. The current NCES IPEDS Data Release Schedule lists one provisional
   Spring-collection date (FY2024 finance and fall-2024 enrollment: 6 January 2026, five days after
   the convention's origin for those data). For earlier years it lists only final releases (FY2018:
   2 February 2021; FY2019: 10 November 2021; FY2020: 17 November 2022; FY2021: 12 December 2023;
   FY2022: 5 December 2024; FY2023: 6 January 2026), and the provisional-release memos do not state
   dates. Earlier provisional dates were therefore not verified. The covariate values are mostly
   final (`_rv`) releases; a user in real time would have seen provisional values, which can differ.
2. **FY2025 and FY2026 finance data are absent.** FY2025 finance and fall-2025 enrollment belong to
   the 2025-26 Spring collection, for which the NCES schedule listed no release when checked
   (14 December 2026), and no file was available at acquisition; FY2026 has not been collected. Nothing was imputed. Under the one-year lag, the last
   evaluated origin (2025) uses FY2023 covariates, so the evaluated cohorts are unaffected. FY2024
   covariates (provisional) would score origin 2026, whose outcome window has not been observed.
3. **No cash or current-liquidity data.** The FASB F2 form does not collect cash, current assets or
   current liabilities. `unrestricted_na_to_expenses` is a solvency-based proxy that includes net
   plant.
3a. **Accounting definition of F2A04 (D-38).** The IPEDS line label ("Unrestricted net assets"), its
   instruction text and the data-dictionary description are unchanged from FY2012 to FY2024. From the
   2018-19 collection, NCES directed institutions that had adopted FASB ASU 2016-14 (effective for
   fiscal years beginning after 15 December 2017, FY2019 for most; early adoption permitted) to report
   "net assets without donor restrictions" on this line (NACUBO crosswalk). No level break is visible
   around FY2019 (median year-on-year change in unrestricted net assets / expenses −0.012, against −0.109 to +0.153 in other years), but
   other ASU 2016-14 classification changes could shift individual institutions' values; these were
   not quantified.
4. **Short series.** Expendable net assets (FY2020+) and DRVEF12 (2021+) were too short to use.
   Three-year trend features are undefined in the first panel years.
5. **Missing finance and imputation.** 0.86% of eligible institution-years have no F2 record, and
   0.09% contain an NCES-imputed core item. Missing feature values (6.6% of test rows, mostly
   three-year features) are imputed with the training median; missingness is not used as a signal
   (D-14).
5a. **Endowment "not applicable" (D-33).** 468 eligible institution-years flagged "A" by IPEDS have
   no endowment value and are median-imputed, although most appear to be genuine zeros. Coding them
   as zero does not change AP materially (E4 ΔAP −0.011 to 0.021).
5b. **Negative total revenue.** In 16 rows, investment losses make F2D16 negative, which inverts the
   sign of the prior study's margin and tuition-dependence ratios. They are kept in the primary
   specification for comparability and bounded by winsorizing. Treating both ratios as missing where
   F2D16 ≤ 0 (D-36; 14 test rows, no events) leaves E4's AP unchanged and changes E1's by −0.004
   (−0.013 to 0.002).
5c. **Winsorizing compresses extreme distress values.** Event rows are clipped 4–11 times more often
   than non-events on the distress tail. Removing winsorizing lowers AP for the hazard model.

## Events, labels and follow-up

6. **Small number of events.** The primary test set has few positives per origin (see the per-origin
   table). Confidence intervals are wide and single-origin results are noisy.
7. **Administrative censoring at 13 December 2026 (D-25, D-35).** The origin-2025 two-year window is
   observed for 712 of 730 days; events between 14 and 31 December 2026 cannot be observed. A 0 for
   origin 2025 therefore means no event observed in 712 days, not a fully observed two-year negative.
   Results for the complete-follow-up cohort (origins 2018–2024: E4 0.197, E1 0.121, E4 − E1 +0.076,
   0.001 to 0.163) are reported with equal prominence to the pooled result.
8. **Possible event under-count.** IPEDS does not reliably flag mergers or closures of institutions
   that leave the survey. Ever-eligible institutions that left HD without an official event or a
   verified source were censored, not labelled (D-10). If some in fact closed, prevalence is
   understated. The effect on measured recall and AP is not determined: it depends on how the models
   ranked the unrecorded events, which cannot be observed. Recent mergers completed without public
   notice could also be missing.
9. **Event provenance.** 24 events come from the prior study's documented adjudications without a
   stored source URL (evidence layer 2). For the 11 of these dated 2018 or later, a public source was
   located during the audit (`results/audit/event_source_supplement.csv`); every located date falls in
   the recorded calendar year, so no label changed. One recorded date (Wheelock College, 30 June
   2018) differs from the source (1 June 2018) within the same year. Events before 2018 in layer 2
   affect only training rows and were not re-sourced.
10. **Effective-date precision.** Some events have only year or month precision and were set to a
    conventional day (`verified_events.csv`, `date_precision`). Because windows are calendar years,
    this affects labels only if the true date falls in a different calendar year.
11. **Merger heterogeneity.** Absorption into a stronger partner can be a strategic choice rather than
    distress. Mergers are missed more often than closures under both capture definitions, and pooling
    them with closures mixes two processes.

## Methods and inference

12. **Calendar-year time scale.** Institutional age is not available in IPEDS. The baseline hazard is
    a linear calendar trend.
13. **Covariates held fixed within the forecast window (D-16).**
14. **No hyper-parameter tuning for HGB (D-19).** A tuned HGB might perform differently.
15. **Bootstrap scope.** Intervals come from an institution-level cluster bootstrap of the test rows
    with fitted models held fixed. They capture test-sample variability and the clustering of
    repeated observations of the same institution, but not training variability. Per-origin AP values
    have no intervals. No multiplicity adjustment is applied.
16. **Feature-group ablation is exploratory (D-34).** It finds the gain concentrated in the
    balance-sheet group but does not separate reserves from leverage, has no multiplicity adjustment,
    and rests on 75 event institutions. The 13-feature configuration is not adopted, because that
    would select features on final test results.
17. **Interpretation is associational.** Odds ratios describe multiplicative differences in the odds
    of the annual conditional event probability. They are risk markers, not causal effects, and not
    changes in probability.
    Collinear features should be read jointly (`vif_enhanced_lag1.csv`).
18. **Calibration drift.** Event rates in recent years exceed those in earlier training years.
    Probabilities should be recalibrated before use as absolute risks.
19. **Regulatory indicators not used (E5, D-22).** Heightened cash monitoring and financial
    responsibility composite scores were not integrated because historical point-in-time coverage
    was insufficient to build a leakage-free panel. This is left to future research. Whether they
    would improve accuracy is a hypothesis, not a finding.

## Comparison with the prior study

20. **The comparison is approximate.** Population rule (point-in-time vs whole-period median), test
    origins, event list and capture definition differ. The ablation (D-23) isolates the training-cutoff
    effect only. Whether the prior design's overlapping outcome windows amount to look-ahead depends
    on the prediction date assumed (D-29).

## Use of results

21. A top-decile score is a prompt for review, not a forecast of failure. Most flagged
    institution-years are not followed by an event within two years. No currently operating
    institution is named as at risk in any report (D-24).
