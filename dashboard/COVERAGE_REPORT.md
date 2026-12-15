# Dashboard coverage report

Every count below is computed from the artifacts by `build_data_mart.py`
(`artifacts/coverage_summary.csv`) and checked by test 12.

| Measure | Count |
|---|---:|
| **1. Searchable institutions** (UNITIDs in the IPEDS HD directory, 2012–2025) | **9,447** |
| Private not-for-profit four-year institutions in the research panel | 1,963 |
| **2. Historically eligible institutions** (any eligible year, FY2012–FY2024) | **990** |
| Eligible institution-years (FY2012–FY2024) | 10,972 |
| **3. Institutions with historical out-of-time risk estimates** (saved E4 predictions, origins 2018–2025) | **913** |
| Historical institution-origin estimates | 6,583 |
| Historical estimates with verified local explanations | 6,583 |
| **4. Institutions eligible for the latest forecast** (origin 1 Jan 2026, FY2024 predictors) | **800** |
| excluded: verified closure or absorption between 1 Jan 2026 and the status date, 13 Dec 2026 | 6 |
| excluded: absent from the 2025 IPEDS directory, operating status unverified | 2 |
| excluded: no longer private not-for-profit in the 2025 directory | 0 |
| **5. Institutions scored for the latest forecast** | **792** |
| of which in the top decile (relative screening flag) | 80 |
| of which with an announced but not completed event (scored; the announcement is shown, not modeled) | 2 |
| **6. Excluded institutions** | |
| Historically eligible but not scored at origin 2026 | 198 |
| with a verified event before 1 Jan 2026 | 101 |
| excluded from the origin-2026 cohort (rows above) | 8 |
| not eligible in FY2024, with no event (size band, exclusion rules or no FY2024 record) | 89 |
| Searchable institutions outside the validated population (never eligible) | 8,457 |

## Definitions

- **Validated population:** U.S. private not-for-profit (CONTROL = 2), four-year (ICLEVEL = 1) institutions with a
  trailing three-year median fall enrollment of 250–5,000. Graduate-only institutions, finance child records, branch
  campuses and the prior study's specialized-institution name patterns are excluded. Eligibility is point-in-time, by
  fiscal year.
- **Historical estimates** cover only the 913 institutions that had an evaluable two-year outcome at one or more of the
  research test origins, 2018–2025. Of the 990 eligible institutions, 77 have no saved out-of-time estimate:
  - 39 were last eligible in FY2015 or earlier, before the predictor year of the first test origin;
  - 10 have test-origin rows whose two-year outcome could not be evaluated;
  - 28 have no row at any test origin under the research risk-set rules. 12 of these are scored in the 2026
    application forecast.
- **The application forecast covers 792 institutions, not 990.** Most of the 198 unscored institutions had already
  closed or merged, or were no longer eligible in FY2024.
- Every institution outside these counts remains searchable. For those institutions the dashboard shows directory
  information and the reason no estimate is available. It never extrapolates a score.
