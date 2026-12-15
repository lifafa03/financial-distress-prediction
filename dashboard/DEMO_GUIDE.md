# Demonstration guide for Professor Dunbar (about 10 minutes)

**Start:** from `~/Documents/financial_distress_research`, run
`dashboard/.venv/bin/streamlit run dashboard/app.py`, then open http://localhost:8501.

## 1. Look up a university by name (Institutional Risk Explorer)

1. The sidebar search starts at "Birmingham": 9 matches, each shown with its state and UNITID to tell apart institutions
   with similar names. Select **Birmingham-Southern College — AL** (UNITID 100937).
2. Under **Forecast origin**, choose **2024 · historical (FY2022)**. The page shows:
   - Annual probability: 8.46%.
   - Two-year probability: 16.32%.
   - Percentile: 97.8 of the 815 institutions scored at that origin.
   - Annual screening: top decile.
   - Data completeness: 21 of 21 features observed.
3. The grey box separates the **known outcome** (verified closure, 31 July 2024) from the forecast, which was made on
   1 January 2024 from FY2022 data. The trajectory chart shows the estimate for each origin from 2018 to 2024, against the
   cohort median and the top-decile threshold.
4. **Download institution assessment** saves the same figures as a Markdown file.

## 2. Contributing factors (Explainable Risk Analysis)

- The diverging chart shows each of the 21 features' contribution, β·z, to the annual event log-odds: red ▲ raises the
  estimate, green ▼ lowers it.
- For this example the strongest adverse factors are:
  - total operating margin: −126.9% in FY2022;
  - three-year cumulative core result: −75.5% of expenses;
  - unrestricted net assets: 0.14× expenses;
  - core operating margin;
  - endowment-to-expenses.
- The contributions come from the exact model that produced the score. Each origin's model was re-fitted and verified
  to reproduce the saved prediction.
- The cards and the "Mathematical explanation" panel show that intercept + time effect + Σ β·z reproduces the score.

## 3. Financial history (Financial Intelligence)

- Revenue and expenses, enrollment, total and core margins, and reserve ratios for FY2012–FY2024. Missing years are left
  as gaps.
- An expandable table compares all 21 features with the same-origin cohort median.

## 4. The sector and the latest forecast (Sector Overview)

- Choose **2026 (application)**: 792 institutions are scored and 80 are in the top decile. The page shows the risk
  distribution, state aggregates and indicator distributions.
- Institutions are compared only through deliberate selection; there is no public ranking list.

## 5. Scope and honesty (Research Methodology and Scope)

- The page gives the exact coverage counts and the frozen E1-versus-E4 results:
  - AP: E4 0.177 against E1 0.110;
  - 2018–2024 cohort, with complete follow-up: E4 0.197 against E1 0.121;
  - E4 caught 56 of 75 event institutions in the top decile.
- It also covers the ablation and the limitations.
- Try an out-of-scope institution: search "University of Alabama at Birmingham". It is a public university, so the
  dashboard explains why no estimate exists rather than producing one.

## Points to emphasize

- **Scope:** the model is validated only for private not-for-profit four-year colleges of 250–5,000 students. There are
  792 scored institutions for 2026 and 913 with historical estimates, while all 9,447 institutions are searchable.
- **The 2026 forecast** uses FY2024 data, the latest IPEDS release, so it is up to two years stale. It has not been
  prospectively validated.
- **Interpretation:** the top decile is a relative screening flag, not a diagnosis. Contributions are model associations,
  not causes.
