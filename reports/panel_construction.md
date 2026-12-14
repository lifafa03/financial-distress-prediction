# Phase 2–3: Schema Mapping and Institution-Year Panel

Code: `src/preprocessing/dictionaries.py`, `src/preprocessing/extract.py`, `src/preprocessing/panel.py`.
Mapping: `configs/feature_mapping.yaml`. Verification output: `reports/variable_dictionary.csv`.

## 1. Dictionary-driven schema mapping

- Every IPEDS variable is selected by **code**, and its title is checked against **each year's
  dictionary** with a regular expression. A code that is absent, or whose title does not match in some
  year, is reported in `variable_dictionary.csv` rather than silently used.
- 2012 dictionaries are legacy `.xls` files (read with `xlrd`).
- Revised `_rv` CSVs are used when the ZIP contains one (decision D-01).

**Facts established from the dictionaries:**

| Topic | Finding | Consequence |
|---|---|---|
| Liquidity | The FASB F2 form has **no** cash, current-asset or current-liability items. `F2A01` is long-term investments. | No true liquidity ratio can be built. `unrestricted_na_to_expenses` is a labelled proxy. |
| Revenue | `F2D16` ("total revenues and investment return") includes `F2D10` investment return. | The prior study's "operating margin" is a total margin. A core margin excluding `F2D10` was added. |
| Tuition | `F2D01` is tuition and fees **net** of allowances; `F2C08` is allowances applied to tuition. | Discount rate = `F2C08 / (F2D01 + F2C08)`. |
| Expendable net assets | `F2I05` exists only for FY2020–FY2024. | Not used as a model feature (it would be missing in all early training years). |
| Fall enrollment | `EF_A` rows are by level. `EFALEVEL=1` is the institution total. | Levels are never summed (tested). |
| 12-month enrollment | `EFFY` `EFFYLEV=1` covers July (*t*−1)–June *t* and is distinct from fall headcount. | Kept as a separate feature. |
| Completions | `C_A` contains a CIP `99` grand-total row. | Excluded, first majors only. Bucket sums match the CIP-99 total in 100% of institution-years. |
| Finance reporting | `FLAGS.PRCH_F` ∈ {2, 3, 5, 6} means finances are reported with a parent. | Excluded from eligibility (decision D-04). |

## 2. Period alignment (decision D-02)

| Panel year *t* | Source | Period covered |
|---|---|---|
| HD *t* | Directory | Status as of the *t*–*t*+1 collection |
| F2 file F(*t*−1)(*t*) | Finance | Fiscal year ending in *t* (typically 30 June *t*) |
| EF *t* A | Fall enrollment | Fall *t* census |
| EFFY *t*, C *t* A | 12-month enrollment, completions | July *t*−1 to June *t* |

The temporal metadata columns are `observation_year`, `financial_fiscal_year`,
`fall_enrollment_term`, `academic_year_12m` and `data_availability_date`.
`data_availability_date` = 1 January *t*+2, an approximate publication-lag convention for when FY *t*
finance and fall-*t* enrollment become public (close to the first, provisional NCES release where
documented; not a guaranteed earliest date, D-37).

## 3. Joins

- All joins are validated 1:1 left joins on (`unitid`, `year`) from the HD universe. A many-to-many
  join raises an error (tested).
- Match rates are in `results/tables/merge_diagnostics.csv`.

| Source | Match rate 2012–2024 | 2025 |
|---|---|---|
| F2 | 95.0–95.8% | 0% (FY2025 not released) |
| EF_A | 97.3–98.8% | 0% (fall 2025 not released) |
| Completions | 97.8–99.2% | 98.8% |
| EFFY | 97.8–99.2% | 98.6% |
| FLAGS | 100% | 100% |

Unmatched F2 rows are mostly finance child records and non-respondents. They stay in the panel
with missing finance and are not imputed at panel level.

## 4. Eligible population (decision D-04)

- **Universe:** HD `CONTROL=2` (private not-for-profit) and `ICLEVEL=1` (four-year or above).
- **Eligibility is evaluated point-in-time.** An institution-year is eligible when:
  - the trailing median of fall enrollment over years ≤ *t* (window of 3) is within 250–5,000;
  - it passes the prior study's name-pattern, branch-name and curated exclusions;
  - it is not graduate-only (`INSTCAT=1`);
  - it is not a finance child record.

| Year | PNP 4-year in HD | With F2 | In size band | Eligible |
|---|---|---|---|---|
| 2012 | 1,666 | 1,593 | 1,139 | 853 |
| 2015 | 1,721 | 1,638 | 1,164 | 867 |
| 2018 | 1,691 | 1,610 | 1,126 | 844 |
| 2021 | 1,658 | 1,585 | 1,086 | 829 |
| 2024 | 1,621 | 1,550 | 1,070 | 819 |

Full table: `results/tables/panel_coverage_by_year.csv` and Figure 2.

- 990 distinct institutions are eligible in at least one year, giving 10,972 eligible institution-years
  (2012–2024).
- The prior study reported 866–913 institutions per year (whole-period median, which uses future
  enrollment).
- There is no collapse in 2014 counts in the NCES files.

Output: `data/processed/institution_year_panel.parquet` (23,436 rows × 100 columns; all PNP 4-year
institution-years 2012–2025, with an `eligible` flag).
