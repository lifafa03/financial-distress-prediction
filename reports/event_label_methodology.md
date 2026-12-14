# Phase 5: Verified Closure and Merger Events, and Outcome Labels

Code:
- Events: `src/labels/events.py`, writing `data/processed/verified_events.csv` and
  `data/processed/unverified_event_candidates.csv`.
- Labels: `src/labels/labels.py`, writing `data/processed/risk_rows_lag{0,1}.parquet`.

## 1. What counts as an event

A positive event is either:
- the **closure** of the institution, or
- a **merger in which the institution is absorbed**, so it stops operating as an independent
  institution.

The event date is the effective date (last day of operation, or merger completion), not the
announcement date. Only completed events count. The following are not events (D-07, D-08, D-10):
- announcements of future closures or mergers;
- administrative changes of UNITID, renamings, and system or branch reporting consolidations;
- disappearance from IPEDS without corroboration.

## 2. Evidence hierarchy (D-06)

| Layer | Source | Rule | Events (all PNP 4-year) | Events (ever-eligible) |
|---|---|---|---|---|
| 1 | IPEDS HD `CLOSEDAT` / `NEWID` | Official closure date, or a successor UNITID. 17 `NEWID` records were reclassified as administrative. | 196 | 66 |
| 2 | Prior-study adjudications | Worksheet rows marked VERIFIED/HIGH, and override rows whose note starts "ADJUDICATED", "TYPE CORRECTION" or "RECONCILIATION". Rows marked NOT_AN_EVENT remove an event unless HD alone supports it. | 24 | 24 |
| 3 | This study's public-source verification | Each event has a URL, a publication date and a confidence level (`data_sources.md` §3). | 17 | 17 |
| | **Total** | | **237** | **107** (86 closures, 21 mergers) |

**Confidence:** 232 events are high-confidence and 5 are medium (Wheelock College, King's College, Bacone,
Eastern Nazarene, Peirce); all 5 belong to ever-eligible institutions (102 high, 5 medium).

**Date precision (ever-eligible):** 87 day, 7 month, 13 year. A year-precision date is set to
30 June of that year.

**Verified events among ever-eligible institutions, by year:**
2014: 6 · 2015: 4 · 2016: 8 · 2017: 4 · 2018: 9 · 2019: 9 · 2020: 10 · 2021: 6 · 2022: 8 · 2023: 11 ·
2024: 17 · 2025: 9 · 2026 (to 13 Dec): 6.

**Candidates not counted (54 among ever-eligible; `unverified_event_candidates.csv`):**

| Status | Count | Treatment |
|---|---|---|
| Absent from later HD with no closure flag and no source | 26 | Censored at 31 Dec of the last HD year |
| Administrative re-identification (e.g. 9 Baker College campuses) | 17 | Censored |
| Prior adjudication: not an event | 6 | Censored |
| Announced, not completed (Hampshire College; Queens–Elon) | 2 | Follow-up ends 13 Dec 2026 |
| Unverified (Reformed University, NationsUniversity) | 2 | Censored |
| Prior-study seed entry with no source | 1 | Censored |

## 3. Follow-up

Each institution's follow-up ends at the first applicable date:
1. the verified event date;
2. the analysis date, 13 Dec 2026, if listed in HD2025 with no event (D-09, D-25; 2026 events were
   verified from public sources up to that date);
3. the analysis date, 13 Dec 2026, if an announced event is pending; any window running past that date
   is then unknown (D-08, D-25);
4. otherwise 31 Dec of the last HD year (lost to follow-up, D-10).

## 4. Two-year labels

For a covariate year *t* and lag *L* ∈ {0, 1}:
- the origin is *o* = *t* + 1 + *L*;
- the nominal window runs from 1 Jan *o* to 31 Dec *o*+1;
- the observed window ends at the earlier of the nominal end and the analysis date, 13 Dec 2026 (D-25).
  Truncation is accepted only for windows whose nominal end is 31 Dec 2026 (origin 2025 for the
  two-year window): 18 of 730 days are unobserved. For these rows a 0 means no event observed in the
  first 712 days, not a fully observed two-year negative (D-35); results excluding origin 2025 are
  reported with equal prominence. Later windows are unknown unless an event has already occurred in
  them.

| Design | Covariates | Origin | Window | Rationale |
|---|---|---|---|---|
| **Primary (lag 1)** | FY *t*, fall *t* | 1 Jan *t*+2 | *t*+2 to *t*+3 | Approximate publication-lag convention close to the first (provisional) release; publication-lag-adjusted retrospective design (D-03, D-28, D-37) |
| Comparison (lag 0) | FY *t*, fall *t* | 1 Jan *t*+1 | *t*+1 to *t*+2 | The prior study's timing |

How each row is labelled:
- `y2 = 1` if the event date falls within the window.
- `y2 = 0` if follow-up covers the whole (observed) window without an event.
- Otherwise the label is unknown (`known2 = False`). Unknown rows are excluded from binary metrics,
  never treated as negatives.
- Rows whose origin is after the event are removed, because the institution is no longer at risk.
- Only eligible institution-years with *t* ≤ 2024 generate rows.

| | Lag 1 | Lag 0 |
|---|---|---|
| Risk rows | 10,817 | 10,904 |
| With known two-year outcome | 9,987 | 10,875 |
| Positive rows | 182 | 181 |
| Institutions with a positive row | 95 | 97 |
| Prevalence (known rows) | 1.82% | 1.66% |
| Origins | 2014–2026 | 2013–2025 |

- **Evaluation window:** only rows whose window ends by 31 Dec 2026 are evaluated, so origin 2026 is
  excluded.
- **Why lag 1 has more unknown rows:** the 2026 origin has only six known rows, all of them
  institutions that had already closed in 2026.

## 5. Survival format (hazard model)

- Each known row with a known one-year outcome becomes an annual interval.
- `interval_year` = origin year, and `event = 1` if the event falls in that calendar year.
- Entry is delayed until the institution becomes eligible.
- Intervals after the event are removed, and censored intervals are dropped.

## 6. Tests

`tests/test_pipeline.py` checks:
- window labelling;
- removal of rows after the event;
- right-censoring, where an unknown outcome is never negative;
- that survival intervals exclude censored years.
