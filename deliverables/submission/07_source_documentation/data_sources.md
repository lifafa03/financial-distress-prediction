# Data Sources

All sources are public. No paid services were used. Original downloads in `~/Downloads` were never
modified; canonical copies live under `data/raw/` and their SHA-256 hashes are in
`data/manifests/dataset_inventory.csv`.

## 1. IPEDS (National Center for Education Statistics)

Downloaded from the IPEDS Data Center complete data files. The exact URL of every file is recorded in
the two acquisition manifests (`data/manifests/IPEDS_2012_2022_manifest.json`,
`data/manifests/IPEDS_2023_2025_manifest.json`).
- 2012–2022: `https://nces.ed.gov/ipeds/datacenter/data/<FILE>.zip`
- 2023–2025: `https://nces.ed.gov/ipeds/complete-data-files/<FILE>.zip`

| Family | Survey component | Files used | Role |
|---|---|---|---|
| HD | Institutional characteristics: directory | HD2012–HD2025 | Control, level, name, state, `CLOSEDAT`, `NEWID`, `INSTCAT`, presence in the universe |
| IC | Institutional characteristics | IC2012–IC2025 | Audited; not used as a model feature |
| FLAGS | Response status | FLAGS2012–FLAGS2025 | `PRCH_F` (parent/child finance reporting), form type |
| F2 | Finance, FASB (private nonprofit) | F1112_F2 … F2324_F2 (FY2012–FY2024) | Revenue, expenses, balance sheet, endowment |
| EF_A | Fall enrollment by level | EF2012A–EF2024A | Fall headcount, first-time students |
| EFFY | 12-month unduplicated headcount | EFFY2012–EFFY2025 | Annual enrollment change |
| DRVEF12 | Derived 12-month enrollment | DRVEF122021–DRVEF122025 | Audited; too short to use as a feature |
| C_A | Completions by CIP and award level | C2012_A–C2025_A | Program mix (STEM, business, health shares) |

The release metadata (`IPEDS202425Tablesdoc.xlsx`, sheet `tables24`) confirms that F2324_F2 and EF2024A
are **provisional** releases. FY2025 finance and fall 2025 enrollment were not listed as released on the
NCES schedule when checked (14 December 2026). NCES IPEDS Data Release Schedule
(https://nces.ed.gov/ipeds/survey-components/data-release-schedule): The current schedule shows one date per collection year (its latest status). For the Spring
collection (finance, fall enrollment) it lists one provisional release, 2024-25 (FY2024, fall 2024):
6 January 2026, and final releases for 2018-19 (FY2018): 2 February 2021; 2019-20: 10 November 2021;
2020-21: 17 November 2022; 2021-22: 12 December 2023; 2022-23: 5 December 2024; 2023-24: 6 January
2026. The provisional-release memos for 2018-19 to 2024-25 give collection periods but no release
dates. Earlier provisional release dates were therefore **not verified** (D-37).
This motivates the primary design's one-year information lag (D-03), an approximate publication-lag
convention described as a publication-lag-adjusted retrospective evaluation (D-28, D-37); the values
used are mostly final releases.

**Accounting standard (D-38).** NACUBO/NCES, *Crosswalk of ASU 2016-14 (new reporting model) to IPEDS
Finance Survey for FY17 through FY19* (https://nces.ed.gov/ipeds/pdf/Crosswalk_FASB_ASU201614.pdf), and
the IPEDS F2 survey packages for 2017-18, 2018-19, 2019-20 and 2023-24
(https://nces.ed.gov/ipeds/use-the-data/download-survey-material/), were read for the definition of
line A04.

Dictionaries (`*_Dict.zip`) were used for every variable mapping. Each variable code's title was
checked against each year's dictionary (`reports/variable_dictionary.csv`).

## 2. Prior research (Nischal)

Copied from `~/Downloads/college_project/` into `data/raw/prior_research/`:
- the paper *Predicting Closure and Merger Risk in U.S. Private Nonprofit Colleges: An Interpretable
  Early-Warning System* (PDF) and README;
- 11 notebooks (Steps 1–8 and the dashboard);
- dated panels (2026-08-07, 2026-10-16) and frozen results (`table1.json`, `risk_scores.parquet`);
- reference files: `label_adjudication_worksheet.csv`, `closure_overrides.csv`,
  `closures_recent_seed.csv`, `teachout_ground_truth*.csv`, `stem_cip_dhs.csv` (DHS STEM CIP list),
  `fsa_closed_raw.xlsx`, `financialhealth_jun26.xlsx`, `relaffil.parquet`, `wiche_hs_grads.xlsx`.

Used for:
- reconstructing the baseline features;
- the curated structural exclusions;
- cited event adjudications (layer 2 of the event hierarchy);
- the comparison numbers.

The prior study's own Kelchen closure-list copy (`closures_sep24.xlsx`) was not present locally.

## 3. External event verification (layer 3)

`data/raw/closures_mergers/external_event_verification.csv` records each event checked against
public sources for this study. Every completed event has a source URL:

| Institution | Event | Effective date | Confidence | Source |
|---|---|---|---|---|
| Union Institute & University | closure | 2024-06-30 | high | [WVXU](https://www.wvxu.org/education/2024-06-20/union-institute-university-closes) |
| Northland College | closure | 2025-05-31 | high | [Northland College](https://www.northland.edu/news/northland-college-board-of-trustees-votes-to-close-the-college-at-end-of-academic-year) |
| Fontbonne University | closure | 2025-08-15 | high | [Higher Ed Dive](https://www.highereddive.com/news/fontbonne-university-to-close-in-2025/710065/) |
| St. Andrews University | closure | 2025-05-05 | high | [St. Andrews](https://sa.edu/closure) |
| Eastern Nazarene College | closure | 2025-05-31 | medium | [MVNU](https://mvnu.edu/enc/) |
| Limestone University | closure | 2025-05-31 | high | [Limestone](https://www.limestone.edu/node/52496) |
| The King's College | closure | 2023-08-31 | medium | [Higher Ed Dive](https://www.highereddive.com/news/the-kings-college-closes-after-2-years-without-classes/752976/) |
| Bacone College | closure | 2024-06-30 (year precision) | medium | [Higher Ed Dive](https://www.highereddive.com/news/bacone-college-shut-down-after-145-years-what-went-wrong/752742/) |
| Anna Maria College | closure | 2026-05-10 | high | [Anna Maria College](https://annamaria.edu/transition/) |
| Lourdes University | closure | 2026-05-31 | high | [Higher Ed Dive](https://www.highereddive.com/news/lourdes-university-ohio-closure/812164/) |
| Siena Heights University | closure | 2026-05-31 | high | [Siena Heights](https://www.sienaheights.edu/siena-heights-university-announces-closure/) |
| Trinity Christian College | closure | 2026-05-31 | high | [CBS Chicago](https://www.cbsnews.com/chicago/news/trinity-christian-college-palos-heights-closing) |
| University of Valley Forge | closure | 2026-08-26 | high | [MSCHE](https://www.msche.org/institutions/university-of-valley-forge-frequently-asked-questions-faq/) |
| Marymount Manhattan College | merger (absorbed) | 2026-07-09 | high | [Northeastern](https://news.northeastern.edu/2026/07/10/new-york-city-campus-launch/) |
| Peirce College | merger (absorbed) | 2025-06-30 | medium | [Lackawanna College](https://www.lackawanna.edu/lackawanna-peirce) |
| Cornish College of the Arts | merger (absorbed) | 2025-06-02 | high | [Seattle University](https://www.seattleu.edu/newsroom/2025/cornish-at-su-is-here.php) |
| Marlboro College | merger (absorbed) | 2020-07-23 | high | [Emerson College](https://today.emerson.edu/2020/07/23/emerson-college-and-marlboro-college-alliance-completed) |

Announced but not completed at the analysis date. These are **not** positives (decision D-08):
- Hampshire College, closure effective 2026-12-31 ([Hampshire College](https://hampshire.edu/closure-information));
- Queens University of Charlotte, merger with Elon ([Elon University](https://www.elon.edu/u/news/2026/09/23/elon-and-queens-announce-four-pledges-to-charlotte-unveil-queens-college-name-and-structure/)).

Unverified: Reformed University and NationsUniversity. No source was found; both are censored.

## 4. Literature cited

Only works that were actually consulted, or that are cited in the prior paper and named as such, are
listed. See `reports/final_research_report.md` §17.

## 5. Not used

- **Federal regulatory data** (heightened cash monitoring, financial-responsibility composite scores).
  Only a single current snapshot (`financialhealth_jun26.xlsx`) is available locally. Point-in-time
  history could not be assembled and validated, so E5 was not run (decision D-22).
- **DRVEF12:** available only for 2021–2025.
